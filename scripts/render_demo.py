"""Render a dashboard demo video: dashcam clip on top, risk-vs-time curve of the FastViT-T12 student below, WARNING banner.

The student curve is computed by running release/pt/fastvit_t12_badas_taught_best.pt (the same per-frame graph exported to Core ML) on
16-frame windows (8 fps, 224 px, squashed, RGB 0..255) every 0.125 s. The grey BADAS-Open (teacher) curve is a precomputed series
(results/nexar_demo_series.json); the teacher weights are not in this repo. Warn / danger levels are fixed illustration levels, not calibrated.

  python scripts/render_demo.py --ckpt release/pt/fastvit_t12_badas_taught_best.pt --clip media/clips/clip_00546.mp4 --out demo.mp4
"""
import argparse, json, subprocess, sys, tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fastvit_student as FS  # noqa: E402
import fcw_coreml_export as E  # noqa: E402

FPS_IN, FRAMES, SIZE, STEP = 8, 16, 224, 0.125
W, VH, PH = 640, 360, 180
COL = {"FastViT-T12": (60, 60, 230), "BADAS-Open": (150, 150, 150)}  # BGR


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_models(args, dev):
    """name -> (callable(B x 16 x 224 x 224 x 3 float RGB 0..255) -> risk tensor, warn, danger)"""
    m = FS.load_student(args.ckpt, "cpu")
    w = E.PerFrameV1(m).to(dev).eval()  # the exact per-frame graph that was exported to Core ML
    return {"FastViT-T12": (lambda x, w=w: torch.cat([w(x[i:i + 1]) for i in range(len(x))]), args.warn, args.danger)}


def read_frames(path):
    """All frames at the native rate (for display) and 8 fps 224x224 RGB frames (for the model), with their times."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    disp, small, ts = [], [], []
    i, next_t = 0, 0.0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t = i / fps
        disp.append(cv2.resize(fr, (W, VH), interpolation=cv2.INTER_AREA))
        if t >= next_t - 1e-6:
            small.append(cv2.cvtColor(cv2.resize(fr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            ts.append(t)
            next_t += 1.0 / FPS_IN
        i += 1
    return disp, fps, np.stack(small), np.array(ts)


@torch.no_grad()
def score(models, small, ts, dev):
    """risk of the window ending at every 8 fps frame from the 16th on (t >= 1.875 s)."""
    ends = list(range(FRAMES - 1, len(small)))
    wins = np.stack([small[e - FRAMES + 1:e + 1] for e in ends])  # N x 16 x 224 x 224 x 3
    out = {n: [] for n in models}
    for s in range(0, len(ends), 8):
        x = torch.from_numpy(wins[s:s + 8]).float().to(dev)
        for n, (f, _, _) in models.items():
            out[n] += f(x).float().cpu().tolist()
    return ts[ends], {n: np.array(v) for n, v in out.items()}


def meta_for(clip, series_file):
    cid = Path(clip).stem.replace("clip_", "")
    if not series_file or not Path(series_file).exists():
        return None
    return json.load(open(series_file)).get(cid)


def px(t, dur, x0=36, x1=W - 8):
    return int(x0 + (x1 - x0) * t / dur)


def render_clip(clip, models, args, dev, end_text):
    disp, fps, small, ts = read_frames(clip)
    t_end, curves = score(models, small, ts, dev)
    dur = len(disp) / fps
    meta = meta_for(clip, args.series)
    if meta and "BADAS-Open" in meta["series"]:
        curves["BADAS-Open"] = (np.array(meta["series"]["BADAS-Open"]["t"]), np.array(meta["series"]["BADAS-Open"]["v"]))
    prim = next(iter(models))
    warn, danger = models[prim][1], models[prim][2]
    tmp = tempfile.mkdtemp()
    vw = cv2.VideoWriter(str(Path(tmp) / "raw.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, VH + PH))
    for k, fr in enumerate(disp):
        t = k / fps
        img = np.zeros((VH + PH, W, 3), np.uint8)
        img[:VH] = fr
        states = {}
        for n in models:
            c = curves[n]
            cur = float(np.interp(t, t_end, c)) if t >= t_end[0] else 0.0
            states[n] = (cur, "DANGER" if cur >= models[n][2] else "WARNING" if cur >= models[n][1] else None)
        worst = [n for n in models if states[n][1]]
        if worst:
            top = "DANGER" if any(states[n][1] == "DANGER" for n in worst) else "WARNING"
            cv2.rectangle(img, (0, 0), (W, 34), (0, 0, 200) if top == "DANGER" else (0, 120, 240), -1)
            cv2.putText(img, top + "  (" + ", ".join(worst) + ")", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cx = 10
        for n in models:
            st = states[n][1]
            col = (0, 0, 200) if st == "DANGER" else (0, 120, 240) if st else (90, 90, 90)
            cv2.rectangle(img, (cx, 42), (cx + 14 + 9 * len(n) + 52, 62), col, -1)
            cv2.putText(img, f"{n} {states[n][0]:.2f}", (cx + 5, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            cx += 14 + 9 * len(n) + 60
        cv2.putText(img, f"{Path(clip).stem}  t={t:4.1f}s", (10, VH - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        p = img[VH:]
        p[:] = (28, 28, 28)
        y0, y1 = 12, PH - 24
        Y = lambda v: int(y1 - (y1 - y0) * float(np.clip(v, 0, 1)))
        for lv, c in ((warn, (0, 170, 255)), (danger, (0, 0, 230))):
            for xx in range(36, W - 8, 10):
                cv2.line(p, (xx, Y(lv)), (xx + 5, Y(lv)), c, 1)
        cv2.putText(p, f"{danger:g}", (2, Y(danger) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 230), 1)
        cv2.putText(p, f"{warn:g}", (2, Y(warn) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 170, 255), 1)
        if meta and meta.get("label") == 1:
            cv2.line(p, (px(meta["anchor"], dur), y0), (px(meta["anchor"], dur), y1), (255, 255, 255), 1)
            cv2.putText(p, "event", (px(meta["anchor"], dur) - 38, y0 + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        lx = 40
        for n, c in curves.items():
            tt, vv = (t_end, c) if not isinstance(c, tuple) else c
            m = tt <= t
            pts = np.array([[px(a, dur), Y(b)] for a, b in zip(tt[m], vv[m])], np.int32)
            if len(pts) > 1:
                cv2.polylines(p, [pts], False, COL.get(n, (200, 200, 0)), 1 if n == "BADAS-Open" else 2, cv2.LINE_AA)
            cv2.putText(p, n, (lx, PH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, COL.get(n, (200, 200, 0)), 1, cv2.LINE_AA)
            lx += 14 + 8 * len(n)
        cv2.line(p, (px(t, dur), y0), (px(t, dur), y1), (255, 255, 255), 1)
        vw.write(img)
    vw.release()
    return Path(tmp) / "raw.mp4", curves, None


def end_card(text_lines, path, secs=4):
    img = np.full((VH + PH, W, 3), 20, np.uint8)
    for i, l in enumerate(text_lines):
        cv2.putText(img, l, (24, 70 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55 if i else 0.75, (255, 255, 255), 1, cv2.LINE_AA)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, VH + PH))
    for _ in range(secs * 30):
        vw.write(img)
    vw.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="release/pt/fastvit_t12_badas_taught_best.pt")
    ap.add_argument("--clip", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--series", default=str(ROOT / "results" / "nexar_demo_series.json"), help="precomputed BADAS-Open curves")
    ap.add_argument("--warn", type=float, default=0.5)
    ap.add_argument("--danger", type=float, default=0.9)
    ap.add_argument("--gif", help="also write a GIF preview here")
    a = ap.parse_args()
    dev = device()
    models = load_models(a, dev)
    parts = []
    for c in a.clip:
        raw, curves, _ = render_clip(c, models, a, dev, "")
        parts.append(raw)
        print(c, {n: round(float(np.max(v if not isinstance(v, tuple) else v[1])), 3) for n, v in curves.items()}, flush=True)
    card = Path(tempfile.mkdtemp()) / "card.mp4"
    end_card(["Dashcam clips: Nexar Collision Prediction dataset", "Moura, Daniel C., and Zvitia, Orly. 'Nexar Collison Dataset.'",
              "Hugging Face, 2025, huggingface.co/datasets/nexar-ai/nexar_collision_prediction", "Curves are model output on 16-frame windows;",
              "dashed lines: fixed illustration levels (not calibrated). BADAS-Open: precomputed."], card)
    lst = Path(tempfile.mkdtemp()) / "list.txt"
    lst.write_text("".join(f"file '{p}'\n" for p in parts + [card]))
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-vcodec", "libx264", "-crf", "28",
                    "-preset", "slow", "-pix_fmt", "yuv420p", "-r", "30", "-an", a.out], check=True)
    print("wrote", a.out)
    if a.gif:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "4", "-t", "8", "-i", a.out, "-vf",
                        "fps=8,scale=480:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse", a.gif], check=True)
        print("wrote", a.gif)


if __name__ == "__main__":
    main()
