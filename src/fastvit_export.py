"""Export the FastViT student to two Core ML packages (fp16) for the phone and check them.

  python fastvit_export.py --ckpt best.pt --clip work/data/vn224/vn_<clip>_0.npy --out export/

  fastvit_encoder_fp16.mlpackage   input  `frames`  float32 [1, 3*stack, 224, 224]  (current RGB, then the frame 0.125 s earlier; raw 0..255,
                                            ImageNet mean/std inside the graph)  ->  output `feature` float32 [1, 1024]
  fastvit_head_fp16.mlpackage      input  `features` float32 [1, 16, 1024] (the last 16 encoder outputs, oldest first) -> output `risk` [1] (probability)

Phone use: one encoder call per 8 fps frame (the stack = the two newest frames of the 8 fps ring), push the feature into a 16-slot ring, call the head
once per window (every 0.125 s as FCWArbiter.intervalS). The head is tiny, so the cost per window is ONE encoder pass instead of the teacher's 16-frame ViT pass.
The backbone is fused (timm reparameterize_model) before export.

Checks, per export VARIANT x per COMPUTE UNIT, on about 20 REAL consecutive frames of one cached clip (--clip, an .npy from the frame cache; noise inputs
were not representative: with random noise the ANE looked fine, on real frames the .all / ANE encoder was wrong, relative error ~1.25):
  gate = max |logit delta| < 0.1 over the 5 windows ending at frames 15..19 (torch head on torch features vs torch head on Core ML features) AND the same side of
  the app thresholds 0.90 / 0.971 for every window. The Core ML head package is checked separately on the torch features (|delta prob| <= 0.01).
  Latency is printed for every unit but marked INVALID where the gate fails.
Variants: fp16 (default); fp16_normout (mean/std applied OUTSIDE the graph, the package takes normalised input); fp32 (diagnostic: whole encoder fp32);
fp16_stem32 (the first ~8 ops, i.e. normalisation + stem conv, kept fp32; experimental op_selector). The report lists which (variant, unit) pairs pass.
Also: parameters and GFLOPs of both parts. Re-run with the trained checkpoint: a random head's logits prove little about the threshold sides.
"""

import fastvit_env  # noqa: F401  (thread caps first)
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fastvit_student as FS  # noqa: E402


class EncoderWrap(torch.nn.Module):
    """norm_outside=False: input raw 0..255 (normalisation in the graph). True: input already (x - mean) / std."""

    def __init__(self, enc, norm_outside=False):
        super().__init__()
        self.enc, self.norm_outside = enc, norm_outside

    def forward(self, frames):
        return self.enc.backbone(frames) if self.norm_outside else self.enc(frames)


class HeadWrap(torch.nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, features):
        return torch.sigmoid(self.head(features))


UNITS = (("cpuOnly", "CPU_ONLY"), ("cpuAndGPU", "CPU_AND_GPU"), ("cpuAndNeuralEngine", "CPU_AND_NE"), ("all", "ALL"))


def sig(z):
    return 1 / (1 + np.exp(-np.asarray(z, np.float64)))


def convert_encoder(ct, fused, stack, variant, example):
    wrap = EncoderWrap(fused, norm_outside=variant == "fp16_normout").eval()
    traced = torch.jit.trace(wrap, example, check_trace=False)
    kw = dict(inputs=[ct.TensorType(name="frames", shape=tuple(example.shape))], outputs=[ct.TensorType(name="feature")], minimum_deployment_target=ct.target.iOS16, convert_to="mlprogram")
    if variant == "fp32":
        kw["compute_precision"] = ct.precision.FLOAT32
    elif variant == "fp16_stem32":
        seen = {"n": 0}

        def selector(op):  # True = may be cast to fp16; the first ~8 ops (input normalisation, stem conv, activation) stay fp32
            seen["n"] += 1
            return seen["n"] > 8

        kw["compute_precision"] = ct.transform.FP16ComputePrecision(op_selector=selector)
    else:
        kw["compute_precision"] = ct.precision.FLOAT16
    return ct.convert(traced, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="trained full student checkpoint (best.pt)")
    ap.add_argument("--clip", required=True, help="a cached clip .npy (uint8 n x 224 x 224 x 3, n >= 20): the REAL frames used for parity")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", default="fp16,fp16_normout,fp32,fp16_stem32")
    ap.add_argument("--runs", type=int, default=50)
    a = ap.parse_args()
    import coremltools as ct
    import timm

    FS.cap_threads()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cpu = torch.device("cpu")
    model = FS.load_student(a.ckpt, cpu)
    stack = model.stack
    fused = timm.utils.reparameterize_model(model.encoder, inplace=False).eval()
    head = model.head.eval()
    arr = np.load(a.clip, mmap_mode="r")
    assert len(arr) >= 20, "need >= 20 frames"
    mid = max(0, (len(arr) - 20) // 2)
    frames = np.asarray(arr[mid : mid + 20])  # 20 consecutive real frames
    stacks = np.stack([np.concatenate([frames[max(0, j - k)] for k in range(stack)], -1) for j in range(20)]).transpose(0, 3, 1, 2).astype(np.float32)  # 20 x 3*stack x H x W
    mean = np.array(FS.MEAN * stack, np.float32).reshape(1, -1, 1, 1)
    std = np.array(FS.STD * stack, np.float32).reshape(1, -1, 1, 1)
    x = torch.from_numpy(stacks[:1])
    with torch.no_grad():
        tfeat = torch.cat([fused(torch.from_numpy(stacks[j : j + 1])) for j in range(20)])  # 20 x 1024, torch fp32 (fused)
        tlog = np.array([float(head(tfeat[e - 15 : e + 1][None])) for e in range(15, 20)])
        print(f"fuse check: max |unfused - fused| feature = {float((model.encoder(x) - fused(x)).abs().max()):.2e}")
    info = dict(
        encoder_params_m=round(FS.count_params(fused) / 1e6, 3), head_params_m=round(FS.count_params(head) / 1e6, 3),
        encoder_gflops_fwd=round(FS.gflops(fused, x), 3), head_gflops_fwd=round(FS.gflops(head, torch.zeros(1, FS.FRAMES, FS.FEAT)), 4), stack=stack,
        note="GFLOPs = 2 x multiply-adds (torch FlopCounterMode); GMACs = half. Teacher kd_vn ~57 GMACs per window (not re-measured).",
        real_frames=f"{a.clip} frames {mid}..{mid + 19}", torch_logits_5_windows=tlog.tolist(), variants={},
    )
    ph = out / "fastvit_head_fp16.mlpackage"
    mh = ct.convert(torch.jit.trace(HeadWrap(head).eval(), torch.zeros(1, FS.FRAMES, FS.FEAT), check_trace=False), inputs=[ct.TensorType(name="features", shape=(1, FS.FRAMES, FS.FEAT))],
                    outputs=[ct.TensorType(name="risk")], compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS16, convert_to="mlprogram")
    mh.save(str(ph))
    hp = np.array([float(mh.predict({"features": tfeat[e - 15 : e + 1][None].numpy()})["risk"].reshape(-1)[0]) for e in range(15, 20)])
    info["head_package_vs_torch_max_abs_delta_prob"] = float(np.abs(hp - sig(tlog)).max())
    passing = []
    for variant in [v for v in a.variants.split(",") if v]:
        norm_in = variant == "fp16_normout"
        feed = ((stacks - mean) / std) if norm_in else stacks
        ex = torch.from_numpy(feed[:1])
        try:
            me = convert_encoder(ct, fused, stack, variant, ex)
        except Exception as ex_:  # noqa: BLE001
            info["variants"][variant] = dict(error=str(ex_)[:300])
            continue
        pe = out / f"fastvit_encoder_{variant}.mlpackage"
        me.save(str(pe))
        res = {}
        for uname, ucode in UNITS:
            try:
                m = ct.models.MLModel(str(pe), compute_units=getattr(ct.ComputeUnit, ucode))
                cf = np.concatenate([m.predict({"frames": feed[j : j + 1]})["feature"] for j in range(20)]).astype(np.float32)
                with torch.no_grad():
                    clog = np.array([float(head(torch.from_numpy(cf[e - 15 : e + 1])[None])) for e in range(15, 20)])
                dlog = float(np.abs(clog - tlog).max())
                sides = all((sig(c_) >= t) == (sig(t_) >= t) for c_, t_ in zip(clog, tlog) for t in FS.THRESHOLDS.values())
                rel = float(np.abs(cf - tfeat.numpy()).max() / (np.abs(tfeat.numpy()).max() + 1e-9))
                ok = bool(dlog < 0.1 and sides)
                xin = {"frames": feed[:1]}
                for _ in range(5):
                    m.predict(xin)
                ts = []
                for _ in range(a.runs):
                    t0 = time.perf_counter()
                    m.predict(xin)
                    ts.append((time.perf_counter() - t0) * 1000)
                res[uname] = dict(parity_ok=ok, max_abs_logit_delta=dlog, same_threshold_side=bool(sides), feature_rel_err=rel,
                                  encoder_ms_p50=round(float(np.median(ts)), 2), encoder_ms_p95=round(float(np.percentile(ts, 95)), 2),
                                  latency_valid=ok, **({} if ok else {"latency_note": "INVALID: parity failed on this compute unit"}))
                if ok:
                    passing.append(f"{variant}/{uname}")
            except Exception as ex_:  # noqa: BLE001
                res[uname] = dict(error=str(ex_)[:200])
        info["variants"][variant] = dict(input="normalised (x-mean)/std" if norm_in else "raw 0..255", units=res,
                                         package_mb=round(sum(f.stat().st_size for f in pe.rglob("*") if f.is_file()) / 1e6, 1))
        print(variant, {u: (r.get("parity_ok"), r.get("max_abs_logit_delta"), r.get("encoder_ms_p50")) for u, r in res.items()})
    info["passing_variant_unit_pairs"] = passing
    info["head_package_mb"] = round(sum(f.stat().st_size for f in ph.rglob("*") if f.is_file()) / 1e6, 1)
    (out / "export_report.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "variants"}, indent=1))


if __name__ == "__main__":
    main()
