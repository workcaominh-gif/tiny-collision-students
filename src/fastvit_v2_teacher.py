"""Cache the A+ (or kd_vn) teacher's LOGIT + 384-d pooled embedding + 4x4 token map for the v2 student. Resumable, time-capped.

  labelled   python fastvit_v2_teacher.py labelled --nexar-cache DIR --ckpt versionAplus_final.pt --code-dir CODE --out scores/aplus_lab.pt
             every stride-2 window of every Nexar train/val/test clip (cached 224 px .npy clips) -> {score_key: (logit, emb, tok)}
  unlabelled python fastvit_v2_teacher.py unlabelled --pkl-dirs DIR[,DIR] --ckpt ... --out DIR_OUT --segs-per-file 3 --max-min 45
             pkl = dict(jpg=[jpeg bytes], fps=8) as written by decode_long.py. A segment = 37 consecutive frames (frame 0 is only the
             "previous frame" of the stack); windows end at seq frames 16, 20, ..., 36 (stride 4 = 0.5 s) -> 6 windows per segment.
             Shards of --shard-size segments: DIR_OUT/shard_XXXXX.pt, skipped if present (resume). No label of any kind is used.
Teacher window = the 16 frames seg[e-15 : e+1], the same frames the student's window sees (no frame-phase mismatch).
Targets stored: logit float32, emb fp16 (fc_norm of the mean token), tok fp16 (16 x 384: time-mean of the 14x14 patch tokens, avg-pooled
to 4 x 4, layer-normalised, so the student's 4 x 4 grid maps one to one).
"""

import fastvit_env  # noqa: F401
import argparse
import glob
import os
import pickle
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fastvit_student as FS  # noqa: E402

SEG, ENDS_U = 37, (16, 20, 24, 28, 32, 36)


def load_teacher(ckpt, code_dir, device):
    import fcw_student as S

    m = S.Student(None, code_dir=code_dir)
    m.load_state_dict(torch.load(ckpt, map_location="cpu"))  # strict: A+ and kd_vn share this class
    m.net.with_cp = False
    return m.to(device).eval()


@torch.no_grad()
def teacher_out(model, x):
    """x: normalised B x 3 x 16 x 224 x 224 -> logit B, emb B x 384, tok B x 16 x 384."""
    net = model.net
    t = net.patch_embed(x)
    t = t + net.pos_embed.expand(t.size(0), -1, -1).type_as(t).to(t.device)
    for blk in net.blocks:
        t = blk(t)
    emb = net.fc_norm(t.mean(1))
    logit = net.head(emb).reshape(-1)
    B, N, C = t.shape
    g = t.view(B, N // 196, 14, 14, C).mean(1).permute(0, 3, 1, 2)
    tok = F.adaptive_avg_pool2d(g.float(), 4).flatten(2).transpose(1, 2)
    return logit.float(), emb.float(), F.layer_norm(tok, (C,))


def run(model, wins, device):
    """wins: uint8 N x 16 x 224 x 224 x 3 numpy -> logit, emb, tok (numpy)."""
    import fcw_student as S

    x = S.prep(torch.from_numpy(wins).to(device))
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        z, e, k = teacher_out(model, x)
    return z.cpu().numpy(), e.half().cpu().numpy(), k.half().cpu().numpy()


def decode_seg(path, start):
    z = pickle.load(open(path, "rb"))
    return np.stack([cv2.imdecode(np.frombuffer(z["jpg"][k], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for k in range(start, start + SEG)])


def pick_segments(files, per_file, seed=0):
    """Deterministic: per_file segments spread over each pkl (needs >= 37 frames). Returns [(path, start)]."""
    out = []
    for f in files:
        z = pickle.load(open(f, "rb"))
        n = len(z["jpg"])
        if n < SEG:
            continue
        rng = random.Random(f"{seed}:{Path(f).name}")
        k = max(1, min(per_file, n // SEG))
        span = (n - SEG + 1) / k
        out += [(f, int(i * span + rng.random() * span)) for i in range(k)]
    return out


def cmd_labelled(a, device):
    import fcw_student as S

    model = load_teacher(a.ckpt, a.code_dir, device)
    clips = [c for p in a.parts.split(",") for c in S.load_cache(a.nexar_cache, p)]
    if a.limit:
        clips = clips[: a.limit]
    out = torch.load(a.out) if Path(a.out).exists() else {}
    t0 = time.time()
    for i, c in enumerate(clips):
        if FS.clip_key(c) in out:
            continue
        if a.max_min and time.time() - t0 > a.max_min * 60:
            break
        arr = FS.array_of(c)
        ends = FS.window_ends(c["frames"], 2)
        zs, es, ks = [], [], []
        for s in range(0, len(ends), a.batch):
            w = np.stack([S._window(arr, e) for e in ends[s : s + a.batch]])
            z, e, k = run(model, w, device)
            zs.append(z), es.append(e), ks.append(k)
        out[FS.clip_key(c)] = dict(ends=np.array(ends), logit=np.concatenate(zs), emb=np.concatenate(es), tok=np.concatenate(ks))
        if i % 50 == 0:
            print(f"{i + 1}/{len(clips)} clips {time.time() - t0:.0f}s", flush=True)
            if i % 200 == 0:
                torch.save(out, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, a.out + ".tmp"); os.replace(a.out + ".tmp", a.out)
    print(f"DONE labelled: {len(out)}/{len(clips)} clips -> {a.out}")


def cmd_unlabelled(a, device):
    model = load_teacher(a.ckpt, a.code_dir, device)
    files = sorted(f for d in a.pkl_dirs.split(",") for f in glob.glob(f"{d}/*.pkl"))
    if a.split_file:  # {stem: part}; keep the train part only
        import json

        sp = json.load(open(a.split_file))
        files = [f for f in files if sp.get(Path(f).stem, "train") == "train"]
    segs = pick_segments(files, a.segs_per_file, a.seed)
    if a.limit:
        segs = segs[: a.limit]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} files, {len(segs)} segments, {len(segs) * len(ENDS_U)} windows", flush=True)
    t0, n_sh = time.time(), (len(segs) + a.shard_size - 1) // a.shard_size
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(min(a.workers, 8))
    for sh in range(n_sh):
        dst = out_dir / f"shard_{sh:05d}.pt"
        if dst.exists():
            continue
        if a.max_min and time.time() - t0 > a.max_min * 60:
            print(f"STOPPED at --max-min {a.max_min}: shard {sh}/{n_sh}; rerun to resume")
            sys.exit(3)
        part = segs[sh * a.shard_size : (sh + 1) * a.shard_size]
        Z, E, K = [], [], []
        for s in range(0, len(part), a.batch_seg):
            frames = list(pool.map(lambda fs: decode_seg(*fs), part[s : s + a.batch_seg]))
            w = np.stack([fr[e - 15 : e + 1] for fr in frames for e in ENDS_U])
            z, e_, k = run(model, w, device)
            nW = len(ENDS_U)
            Z.append(z.reshape(-1, nW)), E.append(e_.reshape(-1, nW, 384)), K.append(k.reshape(-1, nW, 16, 384))
        torch.save(dict(files=[p for p, _ in part], starts=[s for _, s in part], ends=list(ENDS_U), logit=np.concatenate(Z), emb=np.concatenate(E), tok=np.concatenate(K)),
                   str(dst) + ".tmp")
        os.replace(str(dst) + ".tmp", dst)
        print(f"shard {sh + 1}/{n_sh} {(time.time() - t0) / 60:.1f} min, {(sh + 1) * a.shard_size * len(ENDS_U) / (time.time() - t0):.0f} windows/s (incl. decode)", flush=True)
    print("DONE unlabelled")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["labelled", "unlabelled"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nexar-cache", default=None)
    ap.add_argument("--parts", default="train,val,test", help="labelled: cache prefixes (train / val / test = split.json parts)")
    ap.add_argument("--pkl-dirs", default=None)
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--segs-per-file", type=int, default=3)
    ap.add_argument("--shard-size", type=int, default=512)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--batch-seg", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-min", type=float, default=45)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    FS.cap_threads()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    (cmd_labelled if a.mode == "labelled" else cmd_unlabelled)(a, device)


if __name__ == "__main__":
    main()
