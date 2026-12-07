"""Evaluate a v2 checkpoint ONCE, after all choices are made: the 300-video split test (our AP, 0.5/1/1.5 s cuts) and, if the cache
exists, the OFFICIAL Nexar test (Nexar's own solution.csv via fcw_student.official; same function as docs report_official.md).
No scorer from another agent had landed in this worktree when this was written; if eval/results/.../official_test.md + its script
exist, prefer them and keep this only for the 300 split.
  python fastvit_v2_eval.py --ckpt best.pt --nexar-cache DIR [--official-cache DIR --solution solution.csv] --out eval.json
Official cache = fcw_student cache parts 'test-public' / 'test-private' (last 40 frames of each test clip, 224 px)."""
import fastvit_env  # noqa: F401
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fastvit_student as FS  # noqa: E402
import fastvit_v2_student as V2  # noqa: E402
import fastvit_v2_train as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--nexar-cache", required=True)
    ap.add_argument("--official-cache", default=None)
    ap.add_argument("--solution", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    FS.cap_threads()
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    import fcw_student as S
    m = V2.load_v2(a.ckpt, dev)
    res = dict(ckpt=a.ckpt, cost=V2.cost_report(m))
    for part in ("val", "test"):
        clips = S.load_cache(a.nexar_cache, part)
        for c in clips:
            c["cls"] = "crash" if c["label"] else "normal"
        res[f"split_{part}_mAP"] = FS.val_map(T.evaluate(m, clips, dev), clips)
    if a.official_cache and a.solution:
        sc = {}
        for part in ("test-public", "test-private"):
            clips = S.load_cache(a.official_cache, part)
            sc.update({c["id"]: v for c, v in zip(clips, [T.evaluate(m, [c], dev)[FS.score_key(c, c["frames"] - 1)] for c in clips])})
        res["official"] = S.official({k: float(1 / (1 + np.exp(-v))) for k, v in sc.items()}, a.solution)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
