"""Split-form Core ML export of u1_sa12: per-frame encoder package + head package (ring-buffer integration). See coreml/README_u1_split.md."""
import fastvit_env  # noqa: F401
import json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fcw_coreml_export as E
import fastvit_v2_student as V
import coremltools as ct

class Enc(nn.Module):
    def __init__(s, e): super().__init__(); s.e = e
    def forward(s, x): g, t = s.e(x); return g, t.reshape(1, 16, 64)
class Head(nn.Module):
    def __init__(s, h): super().__init__(); s.h = h
    def forward(s, g, t): return torch.sigmoid(s.h(g, t)).reshape(1)

m = V.load_v2(str(E.V2 / "u1_sa12" / "best.pt"), "cpu"); m.requires_grad_(False)
m.encoder = E.fuse(m.encoder); E.static_head(m.head)
enc, head = Enc(m.encoder).eval(), Head(m.head).eval()
out = E.OUT
files = sorted(__import__("glob").glob(E.CACHE + "/test-*_0.npy"))
arr = np.asarray(np.load(files[len(files) // 3], mmap_mode="r"))[-20:].astype(np.float32)  # 20 consecutive real frames
st = np.stack([np.concatenate([arr[max(j, 1) if False else j], arr[max(j - 1, 0)]], -1) for j in range(20)]).transpose(0, 3, 1, 2)  # [current, previous]
with torch.no_grad():
    tg = torch.cat([enc(torch.from_numpy(st[j:j + 1]))[0] for j in range(20)]); tt = torch.cat([enc(torch.from_numpy(st[j:j + 1]))[1] for j in range(20)])
    tr = np.array([float(head(tg[e - 15:e + 1][None], tt[e - 15:e + 1][None])) for e in range(15, 20)])
    eex = torch.from_numpy(st[:1]); hex_ = (tg[:16][None], tt[:16][None])
me = ct.convert(torch.jit.trace(enc, eex, check_trace=False), inputs=[ct.TensorType(name="frames", shape=(1, 6, 224, 224))], outputs=[ct.TensorType(name="glob"), ct.TensorType(name="tok")],
                compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS16, convert_to="mlprogram")
mh = ct.convert(torch.jit.trace(head, hex_, check_trace=False), inputs=[ct.TensorType(name="glob", shape=(1, 16, 1024)), ct.TensorType(name="tok", shape=(1, 16, 16, 64))], outputs=[ct.TensorType(name="risk")],
                compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS16, convert_to="mlprogram")
pe, ph = out / "fcw_u1_sa12_encoder_fp16.mlpackage", out / "fcw_u1_sa12_head_fp16.mlpackage"
me.save(str(pe)); mh.save(str(ph))
res = {}
for uname, ucode in E.UNITS:
    e = ct.models.MLModel(str(pe), compute_units=getattr(ct.ComputeUnit, ucode)); h = ct.models.MLModel(str(ph), compute_units=getattr(ct.ComputeUnit, ucode))
    t0 = time.perf_counter()
    o = [e.predict({"frames": st[j:j + 1]}) for j in range(20)]
    G = np.concatenate([x["glob"] for x in o]).astype(np.float32); T = np.concatenate([x["tok"] for x in o]).astype(np.float32)
    cr = np.array([float(h.predict({"glob": G[e_ - 15:e_ + 1][None], "tok": T[e_ - 15:e_ + 1][None]})["risk"].reshape(-1)[0]) for e_ in range(15, 20)])
    dl = float(np.abs(E.logit(cr) - E.logit(tr)).max())
    sides = all((c >= t) == (r >= t) for c, r in zip(cr, tr) for t in E.THR.values())
    x = {"frames": st[:1]}; ts = []
    for _ in range(3): e.predict(x)
    for _ in range(15): t0 = time.perf_counter(); e.predict(x); ts.append((time.perf_counter() - t0) * 1000)
    gx = {"glob": G[:16][None], "tok": T[:16][None]}; th = []
    for _ in range(15): t0 = time.perf_counter(); h.predict(gx); th.append((time.perf_counter() - t0) * 1000)
    ok = bool(dl < 0.1 and sides)
    res[uname] = dict(parity_ok=ok, max_abs_logit_delta=round(dl, 4), same_side_0_90_0_971=bool(sides), encoder_ms_median=round(float(np.median(ts)), 1) if ok else None,
                      head_ms_median=round(float(np.median(th)), 2) if ok else None, **({} if ok else {"status": "INVALID (parity failed)"}))
    print(uname, res[uname], flush=True)
mb = lambda p: round(sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6, 1)
(out / "fcw_u1_sa12_split.report.json").write_text(json.dumps(dict(encoder_mb=mb(pe), head_mb=mb(ph), units=res, parity_windows="ends 15..19 of 20 consecutive real frames", torch_risk=tr.tolist()), indent=1))
