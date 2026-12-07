"""Decode the FULL length of Nexar TRAIN-split videos at 8 fps, squashed to 224 x 224 exactly as fcw_student.decode_rgb
(cv2.resize INTER_AREA, no crop), and write one pkl per video = dict(jpg=[JPEG bytes of the BGR frame, q95], fps=8)
-- the format fastvit_v2_teacher.py unlabelled / fastvit_v2_train.py --unlab read (they imdecode and flip to RGB).
Only ids whose split.json value is "train" are touched (val / test / official test never). Resumable (tmp + rename), no labels.

  python fastvit_v2_decode_full.py --split work/data/split.json --nexar work/data/nexar/train --out DIR --workers 8 [--limit N]
"""
import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path
import pickle

import cv2
import numpy as np

FPS, SIZE = 8, 224


def one(args):
    path, dst = args
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = sorted({int(round(k * fps / FPS)) for k in range(int(total / fps * FPS)) if int(round(k * fps / FPS)) < total})
    ws, jpg, at = set(want), [], 0
    last = want[-1] if want else -1
    while at <= last:
        if at in ws:
            ok, fr = cap.read()
            if not ok:
                break
            jpg.append(cv2.imencode(".jpg", cv2.resize(fr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        else:
            if not cap.grab():
                break
        at += 1
    cap.release()
    if len(jpg) < 37:
        return path, 0
    pickle.dump(dict(jpg=jpg, fps=FPS), open(dst + ".tmp", "wb"))
    os.replace(dst + ".tmp", dst)
    return path, len(jpg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--nexar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sp = json.load(open(a.split))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vids = sorted(p for d in ("positive", "negative") for p in Path(a.nexar).glob(f"{d}/*.mp4") if sp.get(p.stem) == "train")
    if a.limit:
        vids = vids[: a.limit]
    todo = [(str(p), str(out / f"{p.stem}.pkl")) for p in vids if not (out / f"{p.stem}.pkl").exists()]
    print(f"{len(vids)} train videos, {len(todo)} to do", flush=True)
    t0, n, fr = time.time(), 0, 0
    with Pool(min(a.workers, 8)) as pool:
        for path, k in pool.imap_unordered(one, todo):
            n, fr = n + 1, fr + k
            if n % 25 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} {time.time() - t0:.0f}s frames {fr} ({fr / 8 / 3600:.2f} h)", flush=True)
    print("DONE decode")


if __name__ == "__main__":
    main()
