"""Score every window of the cached clips with a VideoMAEv2 teacher and cache the LOGITS once (GPU; CPU/MPS for the smoke).

  python fastvit_teacher_scores.py --model kdvn --ckpt student_vits_kd_vn.pt --code-dir <dir with modeling_finetune.py> \
      --nexar-cache /data/clips224 --vn-cache /data/vn224 --vn /data/vn-finetune --parts all --out scores/kdvn.npz
  --model r3 --ckpt AplusVN_probe.pt   scores R3 (attentive-probe student, kdvn_badas.make_model) the same way.

Windows: the 16 frames ending at e, e = n-1, n-1-stride, ... >= 15 (stride 2 = 0.25 s, 1 = every frame = the app's 0.125 s;
aligned to the last frame: the event for event clips; fastvit_student.window_ends). Output npz: keys "id|index|e", logit float32. Resumable (partial npz every
--save-min minutes). `--parts all` = Nexar train + val and VN train + val + test (so the same file also serves evaluation).
"""

import fastvit_env  # noqa: F401  (thread caps first)
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fastvit_student as FS  # noqa: E402


def load_teacher(kind, ckpt, code_dir, device):
    import fcw_student as S

    if kind == "kdvn":  # exactly vn_finetune.load_checkpoint
        m = S.Student(None, code_dir=code_dir)
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    else:  # r3: the attentive-probe student of kdvn_badas.py
        import kdvn_badas as K

        m = K.make_model(None, torch.device("cpu"), code_dir=code_dir)
        # R3 = "AplusVN_probe" (kdvn_badas.py header; r3b / r3h are other files). Strict: only the unused heat_head may be missing.
        r = m.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=False)
        assert not r.unexpected_keys and all(k.startswith("heat_head.") for k in r.missing_keys), f"R3 load mismatch: {r}"
        print("r3 loaded; missing only heat_head:", len(r.missing_keys), "keys")
    m.net.with_cp = False
    return m.to(device).eval()


@torch.no_grad()
def score_clips(model, clips, device, out, batch=16, log=print, save=None, save_s=300, stride=2, max_min=0):
    """Adds {score_key: logit} for every window of `clips` not in `out` yet."""
    import fcw_student as S

    items = [(c, e) for c in clips for e in FS.window_ends(c["frames"], stride) if FS.score_key(c, e) not in out]
    log(f"windows to score: {len(items)}")
    t0, last, last_save = time.time(), time.time(), time.time()
    for s in range(0, len(items), batch):
        part = items[s : s + batch]
        x = np.stack([S._window(FS.array_of(c), e) for c, e in part])
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            z = model(S.prep(torch.from_numpy(x).to(device))).float().cpu().numpy().reshape(-1)
        for (c, e), v in zip(part, z):
            out[FS.score_key(c, e)] = float(v)
        done = s + len(part)
        if max_min and time.time() - t0 > max_min * 60:
            log(f"STOPPED at --max-min {max_min}: {done}/{len(items)} windows done; rerun the same command to resume")
            FS.save_scores(save, out)
            sys.exit(3)
        if s == 0 or time.time() - last > 60:
            rate = done / (time.time() - t0)
            log(f"{done}/{len(items)} windows, {rate:.1f}/s, ETA {(len(items) - done) / rate / 60:.1f} min")
            last = time.time()
        if save and time.time() - last_save > save_s:
            FS.save_scores(save, out)
            last_save = time.time()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["kdvn", "r3"], default="kdvn")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--code-dir", required=True, help="folder with VideoMAEv2 modeling_finetune.py")
    FS.add_data_args(ap)
    ap.add_argument("--parts", default="all", help="comma list of nexar_train,nexar_val,nexar_test,vn_train,vn_val,vn_test or all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--stride", type=int, default=2, help="2 = 0.25 s grid (training windows); 1 = every frame, the app's 0.125 s rate (use for val/test)")
    ap.add_argument("--max-min", type=float, default=50, help="stop (resumably) after this many minutes; hard cap 1 h")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-clips", type=int, default=2)
    a = ap.parse_args()
    FS.check_data_args(a)
    FS.cap_threads()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = FS.load_data(a)
    names = (["nexar_train", "nexar_val", "nexar_test"] + ([] if a.nexar_only else ["vn_train", "vn_val", "vn_test"])) if a.parts == "all" else a.parts.split(",")
    if a.nexar_only and any(n.startswith("vn_") for n in names):
        sys.exit("--nexar-only: no vn_* parts")
    clips = [c for n in names for c in data[n]]
    out = FS.load_scores(a.out) if Path(a.out).exists() else {}
    model = load_teacher(a.model, a.ckpt, a.code_dir, device)
    t0 = time.time()
    score_clips(model, clips, device, out, a.batch, save=a.out, stride=a.stride, max_min=a.max_min)
    FS.save_scores(a.out, out)
    print(f"DONE {a.model}: {len(out)} windows from {len(clips)} clips in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
