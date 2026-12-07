"""Export FCW students to Core ML with the app's learned-model contract: input `frames` float32 [1,16,224,224,3] RGB 0..255 (oldest first),
output `risk` float32 [1] = probability. Normalisation / layout / (per-frame models) 2-frame stacking + encoder x16 + head all inside the graph.
  python fcw_coreml_export.py --model x3d_u1 [--out DIR] [--precision fp16|fp32]
Parity: 20 real windows (last 16 frames of 20 official-test cache clips) torch fp32 vs Core ML per compute unit; latency median per window."""
import fastvit_env  # noqa: F401
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
R = Path("results")
V2 = R / "v2"
OUT = R / "coreml"
CACHE = "data/cache224"
THR = {"warn": 0.90, "danger": 0.9710154145956036}
UNITS = (("cpuOnly", "CPU_ONLY"), ("cpuAndGPU", "CPU_AND_GPU"), ("cpuAndNeuralEngine", "CPU_AND_NE"), ("all", "ALL"))


class Win01(nn.Module):  # window models fed [0,1] B x 3 x T x H x W
    def __init__(self, m, size=None, last=None):
        super().__init__(); self.m, self.size, self.last = m, size, last

    def forward(self, f):  # f: 1 x 16 x 224 x 224 x 3 raw 0..255
        x = f.permute(0, 4, 1, 2, 3) / 255.0
        return torch.sigmoid(self.m(x)).reshape(1)


class PerFrameV2(nn.Module):
    """16 frames in -> encoder on 16 two-frame stacks [current, previous] (previous of the oldest = itself, the training rule for a sequence's
    first frame) -> V2 head (or joint head) -> risk."""
    def __init__(self, model):
        super().__init__(); self.model = model

    def forward(self, f):  # 1 x 16 x H x W x 3
        x = f.permute(0, 1, 4, 2, 3)  # 1 x 16 x 3 x H x W
        prev = torch.cat([x[:, :1], x[:, :-1]], 1)
        st = torch.cat([x, prev], 2).flatten(0, 1)  # 16 x 6 x H x W
        g, t = self.model.encoder(st)
        return torch.sigmoid(self.model.head(g[None], t[None])).reshape(1)


class PerFrameV1(nn.Module):
    def __init__(self, model):
        super().__init__(); self.model = model

    def forward(self, f):
        x = f.permute(0, 1, 4, 2, 3)
        prev = torch.cat([x[:, :1], x[:, :-1]], 1)
        feat = self.model.encoder(torch.cat([x, prev], 2).flatten(0, 1))
        return torch.sigmoid(self.model.head(feat[None])).reshape(1)


def area_matrix(n_in, n_out):
    """torch 'area' (adaptive_avg_pool) weights as an n_out x n_in matrix (windows floor(i*n_in/n_out) .. ceil((i+1)*n_in/n_out))."""
    M = torch.zeros(n_out, n_in)
    for i in range(n_out):
        a, b = (i * n_in) // n_out, -((-(i + 1) * n_in) // n_out)
        M[i, a:b] = 1.0 / (b - a)
    return M


class AplusWin(nn.Module):
    """A+ (VideoMAEv2 ViT-S) on the last `frames` of the 16 input frames, optionally area-resized to `size` px inside the graph
    (exact adaptive-average-pool weights as two matmuls). pos_embed resampled from A+'s 8x14x14 table as in vits_cheaper.make_pos."""
    def __init__(self, frames, size):
        super().__init__()
        import fastvit_official_test as O
        sys.path.insert(0, O.VENDOR)
        import fcw_student as S, vits_cheaper as VC
        import modeling_finetune as M
        m = VC.build()
        VC.configure(m, M.get_sinusoid_encoding_table(1568, 384), size, frames, "last", "interp")
        self.net, self.frames, self.size = m.net, frames, size
        self.register_buffer("mean", (S.MEAN * 255).float()); self.register_buffer("std", (S.STD * 255).float())
        if size != 224:
            self.register_buffer("Wm", area_matrix(224, size))

    def forward(self, f):  # 1 x 16 x 224 x 224 x 3 raw 0..255
        x = ((f[:, -self.frames:] - self.mean) / self.std).permute(0, 4, 1, 2, 3)  # 1 x 3 x T x H x W
        if self.size != 224:
            x = torch.matmul(torch.matmul(self.Wm, x), self.Wm.t())  # area resize over H then W
        return torch.sigmoid(self.net(x).reshape(-1))


def static_head(head, t=16):
    """Replace the heads' shape-dependent trunk by constant-shape code (torch.jit.trace turns shape ints into tensors that Core ML cannot cast)."""
    import fastvit_v2_student as V
    nt, d = head.nt, head.d
    if isinstance(head, V.V2Head):
        def trunk(glob, tok):
            g = head.gproj(glob).unsqueeze(2)
            h = torch.cat([g, head.tproj(tok)], 2) if head.spatial else g
            h = (h + head.tpos[:, :t] + head.spos).reshape(1, t * nt, d)
            m = head.mask[: t * nt, : t * nt]
            for blk in head.layers: h = blk(h, m)
            return h.view(1, t, nt, d)
    else:
        def trunk(tok):
            h = (head.proj(tok) + head.tpos[:, :t] + head.spos).reshape(1, t * nt, d)
            h = torch.cat([head.cls, h], 1)
            for blk in head.layers: h = blk(h, 0.0)
            return h
    head.trunk = trunk
    return head


def _static_attn_forward(self, x):  # timm fastvit Attention with constant 7 x 7 map (224 px input, stage 4) so tracing has no shape casts
    C, H, W = self.proj.in_features, 7, 7
    N = H * W
    x = x.flatten(2).transpose(-2, -1)
    q, k, v = self.qkv(x).reshape(-1, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    x = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1) @ v
    x = self.proj(x.transpose(1, 2).reshape(-1, N, C))
    return x.transpose(-2, -1).reshape(-1, C, H, W)


def fuse(enc):
    import timm.models.fastvit as tf
    tf.Attention.forward = _static_attn_forward
    import timm
    return timm.utils.reparameterize_model(enc, inplace=False).eval()


def build(name):
    """-> (torch wrapper (eval, fp32), info dict)"""
    info = {}
    if name in ("x3d_m", "x3d_u1", "movinet_a2"):
        import vidstudent_train as VT
        m = VT.load_vid(str(V2 / name / "best.pt"), "cpu")
        info["cost"] = VT.cost_report(m, "cpu")
        if name == "movinet_a2":  # adaptive_avg_pool3d has no Core ML converter: the two uses are global (or time-kept) means
            def _aap3d(x, size):
                size = (size,) * 3 if isinstance(size, int) else tuple(size)
                dims = [d for d, sz in zip((2, 3, 4), size) if sz == 1]
                assert len(dims) >= 2, size
                return x.mean(dim=dims, keepdim=True)
            F.adaptive_avg_pool3d = _aap3d
        for mod in list(m.modules()):  # pytorchvideo Swish is a custom autograd function (not convertible); nn.SiLU is the same x*sigmoid(x)
            for k, c in list(mod.named_children()):
                if type(c).__name__ == "Swish": setattr(mod, k, nn.SiLU())
        return Win01(m).eval(), info
    if name in ("aplus8", "aplus8_160"):
        a = AplusWin(8, 224 if name == "aplus8" else 160).eval()
        info["note"] = "A+ last 8 frames" + ("" if name == "aplus8" else ", in-graph area resize 224->160")
        return a, info
    import fastvit_v2_student as V
    import fastvit_student as FS
    if name in ("u1_sa12", "j2_joint_mid_sa12"):
        m = V.load_v2(str(V2 / name / "best.pt"), "cpu")
        info["cost"] = V.cost_report(m)
        m.encoder = fuse(m.encoder); static_head(m.head)
        return PerFrameV2(m).eval(), info
    if name == "nb_badas":
        m = FS.load_student(str(Path("ckpt/nb_badas/best.pt")), "cpu")
        info["params_M"] = FS.count_params(m) / 1e6
        info["gflops_encoder_per_frame"] = FS.gflops(m.encoder, torch.zeros(1, 6, 224, 224))
        m.encoder = fuse(m.encoder)
        return PerFrameV1(m).eval(), info
    raise SystemExit(name)


def windows(n=20):
    files = sorted(glob.glob(CACHE + "/test-*_0.npy"))
    sel = files[:: max(1, len(files) // n)][:n]
    return np.stack([np.asarray(np.load(f, mmap_mode="r")[-16:]) for f in sel]).astype(np.float32), [Path(f).stem for f in sel]


def logit(p):
    p = np.clip(np.asarray(p, np.float64), 1e-7, 1 - 1e-7); return np.log(p / (1 - p))


def convert(ct, wrap, example, precision):
    traced = torch.jit.trace(wrap, example, check_trace=False)
    return ct.convert(traced, inputs=[ct.TensorType(name="frames", shape=tuple(example.shape))], outputs=[ct.TensorType(name="risk")],
                      compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32,
                      minimum_deployment_target=ct.target.iOS16, convert_to="mlprogram")


def evaluate(ct, pkg, wrap, W, runs=15, timeout=420):
    """Each compute unit runs in its own subprocess (a hung Neural Engine compile is killed after `timeout` s and marked INVALID)."""
    import subprocess, tempfile
    with torch.no_grad():
        tr = np.array([float(wrap(torch.from_numpy(W[i:i + 1]))[0]) for i in range(len(W))])
    d = tempfile.mkdtemp(dir=str(pkg.parent)); np.save(d + "/W.npy", W); np.save(d + "/tr.npy", tr)
    res = {}
    for uname, ucode in UNITS:
        try:
            r = subprocess.run([sys.executable, __file__, "--unit-worker", str(pkg), d, uname, ucode, str(runs)], capture_output=True, text=True, timeout=timeout)
            res[uname] = json.loads(r.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            res[uname] = dict(parity_ok=False, status=f"INVALID (load/compile > {timeout}s, killed)")
        except Exception as e:  # noqa: BLE001
            res[uname] = dict(parity_ok=False, status="INVALID", error=str(e)[:200])
        print(" ", uname, res[uname], flush=True)
    import shutil; shutil.rmtree(d)
    return res, tr


def unit_worker(pkg, d, uname, ucode, runs):
    import coremltools as ct
    W, tr = np.load(d + "/W.npy"), np.load(d + "/tr.npy")
    res = {}
    for _ in [0]:
        try:
            m = ct.models.MLModel(str(pkg), compute_units=getattr(ct.ComputeUnit, ucode))
            cr = np.array([float(m.predict({"frames": W[i:i + 1]})["risk"].reshape(-1)[0]) for i in range(len(W))])
            dl = float(np.abs(logit(cr) - logit(tr)).max()); dp = float(np.abs(cr - tr).max())
            sides = {k: bool(all((c >= t) == (r >= t) for c, r in zip(cr, tr))) for k, t in THR.items()}
            ok = bool(dl < 0.1 and all(sides.values()))
            ts = []
            x = {"frames": W[:1]}
            for _ in range(3): m.predict(x)
            for _ in range(runs):
                t0 = time.perf_counter(); m.predict(x); ts.append((time.perf_counter() - t0) * 1000)
            res[uname] = dict(
                parity_ok=ok, max_abs_logit_delta=round(dl, 4), max_abs_risk_delta=round(dp, 5), same_side_0_90=sides["warn"], same_side_0_971=sides["danger"],
                latency_ms_median=round(float(np.median(ts)), 1) if ok else None, **({} if ok else {"status": "INVALID (parity failed)"}))
        except Exception as e:  # noqa: BLE001
            res[uname] = dict(parity_ok=False, error=str(e)[:200], status="INVALID")
    print(json.dumps(res[uname]))


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--unit-worker":
        _, _, pkg, d, uname, ucode, runs = sys.argv
        return unit_worker(Path(pkg), d, uname, ucode, int(runs))
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", default=str(OUT)); ap.add_argument("--precision", default="fp16"); ap.add_argument("--skip-convert", action="store_true")
    a = ap.parse_args()
    import coremltools as ct
    torch.set_num_threads(8)
    wrap, info = build(a.model)
    wrap.requires_grad_(False)
    W, names = windows(20)
    ex = torch.from_numpy(W[:1])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pkg = out / f"fcw_{a.model}_{a.precision}.mlpackage"
    t0 = time.time()
    if not a.skip_convert: ml = convert(ct, wrap, ex, a.precision); ml.save(str(pkg))
    print(a.model, "converted", f"{time.time()-t0:.0f}s", flush=True)
    from torch.utils.flop_counter import FlopCounterMode
    with torch.no_grad(), FlopCounterMode(display=False) as fc: wrap(ex)
    info.update(model=a.model, precision=a.precision, package=pkg.name, package_mb=round(sum(f.stat().st_size for f in pkg.rglob("*") if f.is_file()) / 1e6, 1),
                params_M=round(sum(p.numel() for p in wrap.parameters()) / 1e6, 3), gflops_per_window_graph=round(fc.get_total_flops() / 1e9, 2),
                parity_windows=names, torch_risk=[round(float(x), 5) for x in []])
    res, tr = evaluate(ct, pkg, wrap, W)
    info["units"] = res; info["torch_risk_20"] = [round(float(v), 5) for v in tr]
    (out / f"fcw_{a.model}_{a.precision}.report.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k not in ("parity_windows", "units")}, indent=1))


if __name__ == "__main__":
    main()
