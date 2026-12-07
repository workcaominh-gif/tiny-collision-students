"""Score FCW students on the OFFICIAL Nexar test with the exact rule the ViT-S students were scored with:
fcw_student.score_test (risk of the window ending at the LAST frame of each test clip; 16 frames at 8 fps, squashed
224 x 224, frames from the cache built by fcw_student.build_cache with T_TEST=24) + fcw_student.official (mean AP over
the groups of Nexar's solution.csv, public and private apart). No new metric; bootstrap CIs resample clips within group.
  python fastvit_official_test.py --cache "data/cache224" --out DIR \
      --vits NAME=path.pt ... --fastvit NAME=path.pt ...
  v2 checkpoints (one line, defaults for cache/out):  python fastvit_official_test.py --v2 CKPT --name LABEL
Test clips are for reporting only, never for a choice."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fcw_student as S  # noqa: E402

VENDOR = str(HERE / "vendor")
SOL = "data/nexar-test/solution.csv"


def vits_scores(path, clips, dev, batch=16):
    m = S.Student(None, code_dir=VENDOR)
    sd = torch.load(path, map_location="cpu", weights_only=False)
    r = m.load_state_dict(sd, strict=True)
    m.to(dev).eval()
    t = time.time()
    out = S.score_test(m, clips, dev)  # last-frame window, as before
    print(f"  vits {len(out)} clips {time.time()-t:.0f}s", flush=True)
    return out


def fastvit_scores(path, clips, dev):
    import fastvit_student as FS
    m = FS.load_student(path, dev)
    out, t = {}, time.time()
    for c in clips:
        f = FS.clip_features(m, np.load(c["array"], mmap_mode="r"), dev, m.stack, amp=False)
        e = c["frames"] - 1
        out[c["id"]] = float(torch.sigmoid(torch.tensor(FS.head_scores(m, f, [e], dev)[0])))
    print(f"  fastvit {len(out)} clips {time.time()-t:.0f}s", flush=True)
    return out


def v2_scores(path, clips, dev):
    """v2 checkpoint (fastvit_v2_student.save_v2 format): same frames and rule as fastvit_scores - one window, the 16 frames ending at the
    LAST frame of the clip (seq = frame 0 duplicated in front, as in training/eval), risk = sigmoid(logit), fp32 (no autocast)."""
    import fastvit_v2_student as V2
    m = V2.load_v2(path, dev)
    out, t = {}, time.time()
    with torch.no_grad():
        for c in clips:
            arr = np.asarray(np.load(c["array"], mmap_mode="r"))
            seq = np.concatenate([arr[:1], arr], 0)
            e = len(seq) - 1  # seq index of the last frame (= frames)
            if m.joint != "early":  # per-frame encoders are stateless: the last 17 frames give the identical window
                seq = seq[-17:]
                e = 16
            x = torch.from_numpy(np.ascontiguousarray(seq))[None].to(dev)
            ends = torch.tensor([[e]], device=dev)
            g, t_ = m.encode(x, ends)
            G, T = m.gather(g, t_, ends)
            out[c["id"]] = float(torch.sigmoid(m.head(G, T).float()[0]))
    print(f"  v2 {len(out)} clips {time.time()-t:.0f}s", flush=True)
    return out


def vid_scores(path, clips, dev):
    """vidstudent_train checkpoint: one window, the 16 frames ending at the LAST frame of the clip, risk = sigmoid(logit), fp32."""
    import vidstudent_train as VT
    m = VT.load_vid(path, dev)
    out, t = {}, time.time()
    with torch.no_grad():
        for c in clips:
            arr = np.asarray(np.load(c["array"], mmap_mode="r"))
            x = torch.from_numpy(np.ascontiguousarray(arr[-16:]))[None].to(dev)
            out[c["id"]] = float(torch.sigmoid(m(VT.to_input(x)).float()[0]))
    print(f"  vid {len(out)} clips {time.time()-t:.0f}s", flush=True)
    return out


def groups_ap(scores, boots=1000, seed=0):
    import pandas as pd
    from sklearn.metrics import average_precision_score as AP
    sol = pd.read_csv(SOL)
    sol["score"] = sol.id.map(lambda i: scores.get(f"{int(i):05d}", 0.0))
    rng = np.random.default_rng(seed)
    res = {}
    for u in ("Public", "Private"):
        part = sol[sol.Usage == u]
        gs = {g: (d.target.values, d.score.values) for g, d in part.groupby("group")}
        res[u] = {"groups": {int(g): float(AP(y, s)) for g, (y, s) in gs.items()}}
        res[u]["mAP"] = float(np.mean(list(res[u]["groups"].values())))
        bs = []
        for _ in range(boots):
            aps = []
            for y, s in gs.values():
                i = rng.integers(0, len(y), len(y))
                aps.append(AP(y[i], s[i]) if 0 < y[i].sum() < len(y) else np.nan)
            bs.append(np.nanmean(aps))
        res[u]["ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="data/cache224")
    ap.add_argument("--out", default="results/official_v2")
    ap.add_argument("--vits", nargs="*", default=[]); ap.add_argument("--fastvit", nargs="*", default=[])
    ap.add_argument("--v2", nargs="*", default=[], help="v2 checkpoint paths (best.pt / ema_last.pt); name via --name (one per ckpt) ")
    ap.add_argument("--vid", nargs="*", default=[], help="NAME=path.pt of vidstudent_train checkpoints")
    ap.add_argument("--name", nargs="*", default=[], help="labels for --v2 (same order)")
    ap.add_argument("--device", default="mps"); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(8)
    dev = torch.device(a.device)
    clips = S.load_cache(a.cache, "test-public") + S.load_cache(a.cache, "test-private")
    if a.limit: clips = clips[: a.limit]
    print(len(clips), "clips", flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    v2items = [f"{(a.name[i] if i < len(a.name) else Path(p).parent.name)}={p}" for i, p in enumerate(a.v2)]
    for kind, items in (("vits", a.vits), ("fastvit", a.fastvit), ("v2", v2items), ("vid", a.vid)):
        for it in items:
            name, path = it.split("=", 1)
            print(name, flush=True)
            sc = dict(vits=vits_scores, fastvit=fastvit_scores, v2=v2_scores, vid=vid_scores)[kind](path, clips, dev)
            res = dict(name=name, ckpt=path, device=a.device, official=S.official(sc, SOL), per_group=groups_ap(sc))
            (out / f"{name}.json").write_text(json.dumps(res, indent=1))
            np.savez(out / f"{name}_scores.npz", ids=np.array(list(sc)), risk=np.array(list(sc.values())))
            print(json.dumps(res["official"]), flush=True)

if __name__ == "__main__":
    main()
