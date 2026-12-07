"""v2 FastViT student training: sequence windows, A+ teacher (logit + feature KD), optional unlabelled-video distillation.

One time-budgeted job (<= 55 min, resumable: rerun the same command; last.pt every --ckpt-min). No head-only stage (v1's head stage
overfit: head val 0.74 on cached features).  Cosine LR runs on elapsed TIME.

Batches (each step = one labelled batch [+ one unlabelled batch]):
  labelled    a cached Nexar clip (40 frames, + a duplicated first frame as the "previous frame") is encoded ONCE; the head scores
              every stride-2 window (13 per clip) -> 13 supervised windows for ~41 encoder passes (v1: 1 window for 17).
              y = fcw_student._plan label rule (1 within 1.5 s of the event, 0 for normal clips / >= 2.5 s early, unlabelled gap);
              positives drawn twice; teacher = A+ cache (--teacher-cache, logit + emb + tok) or kd_vn logits (--kd npz, logit only);
              BADAS-Open prob (--badas-nexar teacher_soft_train.json) where present.
  unlabelled  (--unlab SHARD_DIR) 37-frame segments cut from long driving video, windows ending at seq 16,20,..,36; targets = teacher
              shards from fastvit_v2_teacher.py; NO labels: KD terms only.
Loss = alpha*BCE(y) + (1-alpha)*[Huber(z, teacher logit clipped +-8) (BADAS KL where present)] + lam_emb*(1-cos emb) + lam_tok*(1-cos tok 4x4).
Selection: EMA weights, Nexar val (150) mean mAP at 0.5/1/1.5 s cuts (FS.val_map). The 300 test videos and the official test are NOT read here.
Ablation flags: --no-spatial (global token only = v1-like), --lam-emb 0 --lam-tok 0 (no feature KD), --teacher-cache vs --kd, --unlab, --backbone.
"""

import fastvit_env  # noqa: F401
import argparse
import copy
import json
import math
import os
import pickle
import random
import subprocess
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
import fastvit_v2_student as V2  # noqa: E402

NAN = float("nan")


def log_to(path):
    def log(s):
        line = f"{time.strftime('%H:%M:%S')} {s}"
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")

    return log


# ----------------------------------------------------------------------------- data


class LabelledSet(torch.utils.data.Dataset):
    def __init__(self, clips, teacher, badas, labels, single=False):
        self.single = single
        self.items = []
        for c in clips:
            k = FS.clip_key(c)
            tk = teacher.get(k)
            if tk is None:
                continue
            ends = [int(e) for e in tk["ends"]]
            reps = 2 if c["label"] == 1 else 1  # positives drawn twice (fcw_student._plan)
            self.items += [(c, ends, tk)] * reps
        self.labels, self.badas = labels, badas

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, ends, tk = self.items[i]
        arr = np.asarray(FS.array_of(c))
        seq = np.concatenate([arr[:1], arr], 0)  # frame 0 doubles as its own predecessor (as FS.clip_features)
        k = FS.clip_key(c)
        lab = self.labels.get(k, {})
        y = [lab.get(e, NAN) for e in ends]
        pb = [self.badas.get(FS.score_key(c, e), NAN) for e in ends]
        em, tkk, zt = tk.get("emb"), tk.get("tok"), tk["logit"].tolist()
        fut, fm = np.zeros((len(ends), 2, 384), np.float16), np.zeros((len(ends), 2), bool)
        if em is not None:  # future targets = the teacher's own embedding of the window ending +1 s / +2 s later (already cached)
            pos = {int(e): j for j, e in enumerate(tk["ends"])}
            for j, e in enumerate(ends):
                for h, dt in enumerate((8, 16)):
                    if e + dt in pos:
                        fut[j, h], fm[j, h] = em[pos[e + dt]], True
        e1 = [e + 1 for e in ends]
        if self.single:  # v1-like: ONE window per clip, 17 frames
            j = random.randrange(len(ends))
            lo = e1[j] - 16
            seq, e1, y, pb, zt = seq[lo : e1[j] + 1], [16], [y[j]], [pb[j]], [zt[j]]
            em, tkk, fut, fm = (em[j : j + 1] if em is not None else None), (tkk[j : j + 1] if tkk is not None else None), fut[j : j + 1], fm[j : j + 1]
        return dict(frames=torch.from_numpy(seq), ends=e1, y=y, zt=zt, pb=pb, emb=em, tok=tkk, fut=fut, fm=fm)


class UnlabelledSet(torch.utils.data.Dataset):
    def __init__(self, shard_dir, max_segs=0):
        self.files, self.starts, L, E, K, self.ends = [], [], [], [], [], None
        for p in sorted(Path(shard_dir).glob("shard_*.pt")):
            d = torch.load(p, weights_only=False)
            self.files += d["files"]
            self.starts += d["starts"]
            L.append(d["logit"]), E.append(d["emb"]), K.append(d["tok"])
            self.ends = d["ends"]
        if not self.files:
            raise SystemExit(f"no shards in {shard_dir}")
        self.logit, self.emb, self.tok = np.concatenate(L), np.concatenate(E), np.concatenate(K)
        if max_segs:
            self.files, self.starts = self.files[:max_segs], self.starts[:max_segs]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        z = pickle.load(open(self.files[i], "rb"))
        s = self.starts[i]
        fr = np.stack([cv2.imdecode(np.frombuffer(z["jpg"][k], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for k in range(s, s + 37)])
        w = len(self.ends)
        return dict(frames=torch.from_numpy(np.ascontiguousarray(fr)), ends=list(self.ends), y=[NAN] * w, zt=self.logit[i].tolist(), pb=[NAN] * w,
                    emb=self.emb[i], tok=self.tok[i], fut=None, fm=None)


def collate(items):
    B, W = len(items), max(len(it["ends"]) for it in items)
    Lm = max(it["frames"].shape[0] for it in items)
    fr = torch.zeros(B, Lm, 224, 224, 3, dtype=torch.uint8)
    ends = torch.zeros(B, W, dtype=torch.long)
    valid = torch.zeros(B, W, dtype=torch.bool)
    t = {k: torch.full((B, W), NAN) for k in ("y", "zt", "pb")}
    emb, tok = torch.zeros(B, W, 384), torch.zeros(B, W, 16, 384)
    hasf = torch.zeros(B, W, dtype=torch.bool)
    fut, fmask = torch.zeros(B, W, 2, 384), torch.zeros(B, W, 2, dtype=torch.bool)
    for b, it in enumerate(items):
        n, w = it["frames"].shape[0], len(it["ends"])
        fr[b, :n] = it["frames"]
        fr[b, n:] = it["frames"][-1]
        ends[b, :w], ends[b, w:] = torch.tensor(it["ends"]), it["ends"][-1]
        valid[b, :w] = True
        if it.get("fut") is not None:
            fut[b, :w], fmask[b, :w] = torch.as_tensor(np.asarray(it["fut"])).float(), torch.as_tensor(it["fm"])
        for k in t:
            t[k][b, :w] = torch.tensor(it[k], dtype=torch.float32)
        if it["emb"] is not None and it["tok"] is not None:
            emb[b, :w], tok[b, :w], hasf[b, :w] = torch.as_tensor(np.asarray(it["emb"])).float(), torch.as_tensor(np.asarray(it["tok"])).float(), True
    return dict(frames=fr, ends=ends, valid=valid, hasf=hasf & valid, emb=emb, tok=tok, fut=fut, fmask=fmask & valid[..., None], **t)


def augment(x, crop):
    """uint8 B x T x H x W x 3 (device) -> float 0..255. One flip / photometric / crop draw per sequence."""
    import fcw_student as S

    x = x.float() / 255
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1, 1), torch.flip(x, dims=[3]), x)
    x = S.photometric(x)
    if crop < 1:  # same zoom + shift for all frames of a sequence, applied via an affine grid
        s = torch.empty(B, device=x.device).uniform_(crop, 1)
        tx, ty = [(torch.rand(B, device=x.device) * 2 - 1) * (1 - s) for _ in range(2)]
        th = torch.zeros(B, 2, 3, device=x.device)
        th[:, 0, 0], th[:, 1, 1], th[:, 0, 2], th[:, 1, 2] = s, s, tx, ty
        T = x.shape[1]
        flat = x.permute(0, 1, 4, 2, 3).flatten(0, 1)
        grid = F.affine_grid(th.repeat_interleave(T, 0), flat.shape, align_corners=False)
        x = F.grid_sample(flat, grid, mode="bilinear", padding_mode="border", align_corners=False).view(B, T, 3, 224, 224).permute(0, 1, 3, 4, 2)
    return x * 255


# ----------------------------------------------------------------------------- loss


def cos_loss(p, t):
    return 1 - F.cosine_similarity(p.float(), t.float(), dim=-1)


def pick_windows(batch, k):
    """joint variants: keep K random window columns of the clip (the encoder still runs once per frame on the whole clip)."""
    W = batch["ends"].shape[1]
    if not k or W <= k:
        return batch
    cols = torch.randperm(W)[:k].sort().values
    return {n: (v[:, cols] if n != "frames" else v) for n, v in batch.items()}


def compute_loss(model, batch, a, device, labelled):
    full_ends = batch["ends"]
    if a.joint != "none":
        batch = pick_windows(batch, a.k_windows)
    fr = augment(batch["frames"].to(device, non_blocking=True), a.crop)
    amp = device.type == "cuda"
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        g, t = model.encode(fr, full_ends.to(device))
        G, T = model.gather(g, t, batch["ends"].to(device))
        z, emb, tk, fu = model.head.forward_aux(G, T)
    z = z.float()
    v = batch["valid"].flatten().to(device)
    y, zt, pb = (batch[k].flatten().to(device) for k in ("y", "zt", "pb"))
    terms = {}
    m = v & ~torch.isnan(y)
    terms["bce"] = F.binary_cross_entropy_with_logits(z[m], y[m]) if m.any() else z.sum() * 0
    m = v & ~torch.isnan(zt)
    kd = F.smooth_l1_loss(z, torch.nan_to_num(zt).clamp(-8, 8), reduction="none")
    if a.badas_weight > 0 and (v & ~torch.isnan(pb)).any():
        p = torch.nan_to_num(pb, nan=0.5).clamp(1e-4, 1 - 1e-4)
        T_ = a.temperature
        qt, qs = torch.sigmoid((torch.log(p) - torch.log1p(-p)) / T_), torch.sigmoid(z / T_)
        kl = (qt * (torch.log(qt) - torch.log(qs.clamp(1e-6))) + (1 - qt) * (torch.log1p(-qt) - torch.log((1 - qs).clamp(1e-6)))) * T_ * T_
        kd = torch.where(torch.isnan(pb), kd, (1 - a.badas_weight) * kd + a.badas_weight * kl)
    terms["kd"] = kd[m].mean() if m.any() else z.sum() * 0
    hf = batch["hasf"].flatten().to(device)
    if hf.any() and (a.lam_emb > 0 or a.lam_tok > 0 or a.lam_fut > 0):
        terms["emb"] = cos_loss(emb[hf], batch["emb"].flatten(0, 1).to(device)[hf]).mean()
        terms["tok"] = cos_loss(tk[hf], batch["tok"].flatten(0, 1).to(device)[hf]).mean()
    else:
        terms["emb"] = terms["tok"] = z.sum() * 0
    fm = batch["fmask"].flatten(0, 1).to(device)
    terms["fut"] = cos_loss(fu[fm], batch["fut"].flatten(0, 1).to(device)[fm]).mean() if (a.lam_fut > 0 and fm.any()) else z.sum() * 0
    alpha = a.alpha_bce if labelled else 0.0
    wkd = (1 - alpha) if (a.kd_weight is None or not labelled) else a.kd_weight  # BADAS-2.0 balance: --kd-weight 0.6 (unlabelled batches keep 1-alpha=1: KD only)
    loss = alpha * terms["bce"] + wkd * terms["kd"] + a.lam_emb * terms["emb"] + a.lam_tok * terms["tok"] + a.lam_fut * terms["fut"]
    return loss, {k: float(v_) for k, v_ in terms.items()}


# ----------------------------------------------------------------------------- eval


@torch.no_grad()
def evaluate(model, clips, device):
    model.eval()
    out = {}
    for c in clips:
        arr = np.asarray(FS.array_of(c))
        seq = torch.from_numpy(np.concatenate([arr[:1], arr], 0))[None].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            ends = FS.window_ends(c["frames"], 2)
            e1 = torch.tensor([[e + 1 for e in ends]], device=device)
            g, t = model.encode(seq, e1)
            G, T = model.gather(g, t, e1)
            z = model.head(G, T).float().cpu().numpy()
        out.update({FS.score_key(c, e): float(v) for e, v in zip(ends, z)})
    return out


def val_score(model, data, device):
    return FS.val_map(evaluate(model, data["nexar_val"], device), data["nexar_val"])


# ----------------------------------------------------------------------------- main


def build_labels(clips):
    import fcw_student as S

    lab = {}
    for c, ends, y, _ in S._plan(clips):
        d = lab.setdefault(FS.clip_key(c), {})
        d.update({e: y for e in ends})
    return lab


def load_teacher_cache(a, clips):
    if a.teacher_cache:
        raw = torch.load(a.teacher_cache, weights_only=False)
        return {k: dict(ends=v["ends"], logit=v["logit"], emb=v["emb"], tok=v["tok"]) for k, v in raw.items()}
    kd = FS.load_scores(a.kd)  # kd_vn logits only: no feature targets
    out = {}
    for c in clips:
        ends = [e for e in FS.window_ends(c["frames"], 2) if FS.score_key(c, e) in kd]
        if ends:
            out[FS.clip_key(c)] = dict(ends=np.array(ends), logit=np.array([kd[FS.score_key(c, e)] for e in ends], np.float32), emb=None, tok=None)
    return out


def main():
    ap = argparse.ArgumentParser()
    FS.add_data_args(ap)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-cache", default=None, help="fastvit_v2_teacher.py labelled output (A+ logit + emb + tok)")
    ap.add_argument("--kd", default=None, help="alternative: kd_vn logit npz (no feature targets)")
    ap.add_argument("--badas-nexar", default=None)
    ap.add_argument("--unlab", default=None, help="shard dir from fastvit_v2_teacher.py unlabelled")
    ap.add_argument("--backbone", default="fastvit_t12.apple_in1k")
    ap.add_argument("--no-spatial", dest="spatial", action="store_false")
    ap.add_argument("--head-d", type=int, default=128)
    ap.add_argument("--joint", choices=["none", "mid", "early"], default="none", help="mid: FastViT stages 1-3 per frame, 7x7 tokens, joint space-time blocks over 16 x 49; early: 8 tubelets x 49")
    ap.add_argument("--head-layers", type=int, default=2)
    ap.add_argument("--k-windows", type=int, default=4, help="joint variants: windows per clip scored per step (of 13); memory knob")
    ap.add_argument("--accum", type=int, default=1, help="gradient accumulation: effective batch = batch * accum")
    ap.add_argument("--grad-ckpt", action="store_true", help="recompute the encoder in backward (memory for time)")
    ap.add_argument("--alpha-bce", type=float, default=0.3)
    ap.add_argument("--badas-weight", type=float, default=0.3)
    ap.add_argument("--temperature", type=float, default=4.0)
    ap.add_argument("--lam-emb", type=float, default=1.0)
    ap.add_argument("--lam-tok", type=float, default=1.0)
    ap.add_argument("--lam-fut", type=float, default=0.0, help="predict the teacher embedding 1 s / 2 s ahead (needs --teacher-cache)")
    ap.add_argument("--single-window", action="store_true", help="v1-like: one window per clip (no sequence training)")
    ap.add_argument("--kd-weight", type=float, default=None, help="weight of the logit-KD term on labelled batches (default 1-alpha-bce); BADAS-2.0: 0.6 with --alpha-bce 0.3 and --lam-emb+--lam-tok = 0.1")
    ap.add_argument("--labonly-frac", type=float, default=0.0, help="last fraction of the budget uses labelled batches only (BADAS-2.0 final labels-only phase)")
    ap.add_argument("--unlab-weight", type=float, default=1.0)
    ap.add_argument("--crop", type=float, default=0.9, help="min zoom of the random crop (1 = off)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-decay", type=float, default=0.8)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--batch", type=int, default=6, help="labelled clips per step")
    ap.add_argument("--batch-unlab", type=int, default=6)
    ap.add_argument("--budget-min", type=float, default=45)
    ap.add_argument("--ckpt-min", type=float, default=5)
    ap.add_argument("--sync-min", type=float, default=10)
    ap.add_argument("--sync-cmd", default=os.environ.get("V2_SYNC_CMD"), help="shell command run (detached) every --sync-min, e.g. rsync/rclone of --out")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--warm", type=float, default=0.05, help="LR warm-up as a fraction of the budget (joint variants: use 0.15)")
    ap.add_argument("--enc-delay", type=float, default=0.0, help="fraction of the budget during which the ENCODER is frozen (no grad, lr 0) while the new head warms up; then it is unfrozen")
    ap.add_argument("--init-enc", default=None, help="init ONLY the encoder from a trained v2 checkpoint (strict=False; e.g. the distilled per-frame SA12 for a joint mid variant)")
    ap.add_argument("--init", default=None, help="init weights from a v2 checkpoint (model key only)")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-clips", type=int, default=2)
    a = ap.parse_args()
    if a.budget_min > 55:
        sys.exit("budget over 55 min: hard cap per job")
    a.nexar_only = True
    FS.cap_threads()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = log_to(out / "train_v2.log")
    torch.manual_seed(0)
    data = FS.load_data(a)
    tr = data["nexar_train"]
    labels = build_labels(tr)
    teacher = load_teacher_cache(a, tr)
    badas = {k: float(v) for k, v in json.load(open(a.badas_nexar)).items()} if a.badas_nexar and Path(a.badas_nexar).exists() else {}
    lab_ds = LabelledSet(tr, teacher, badas, labels, a.single_window)
    uns_ds = UnlabelledSet(a.unlab) if a.unlab else None
    log(f"v2 | device {device} | labelled clips {len(lab_ds)} (train {len(tr)}, val {len(data['nexar_val'])}) | unlabelled segments {len(uns_ds) if uns_ds else 0} | "
        f"teacher {'A+ cache (feature KD)' if a.teacher_cache else 'kd_vn logits'} | BADAS targets {len(badas)} | spatial {a.spatial} | lam_emb {a.lam_emb} lam_tok {a.lam_tok}")
    model = V2.V2Student(a.backbone, pretrained=True, d=a.head_d, layers=a.head_layers, spatial=a.spatial, joint=None if a.joint == "none" else a.joint)
    model = model.to(device).to(memory_format=torch.channels_last)
    model.gc = a.grad_ckpt
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
    if a.init_enc:
        sd = torch.load(a.init_enc, map_location="cpu", weights_only=False)["model"]
        sd = {k: v for k, v in sd.items() if k.startswith("encoder.enc.") and k in model.state_dict() and model.state_dict()[k].shape == v.shape}
        log(f"init-enc: {len(sd)} encoder tensors loaded from {a.init_enc}")
        model.load_state_dict(sd, strict=False)
    log(f"cost {json.dumps(V2.cost_report(model))}")
    ema = copy.deepcopy(model).eval()
    ema.gc = False
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.groups(a.lr, a.head_lr, a.lr_decay))
    peak = [g["lr"] for g in opt.param_groups]
    head_ids = {id(p) for n, p in model.named_parameters() if n.startswith("head.") or n.startswith("encoder.tokconv")}
    is_head = [all(id(p) in head_ids for p in g["params"]) for g in opt.param_groups]
    state = dict(elapsed=0.0, step=0, best=dict(score=-1))
    last = out / "last.pt"
    if last.exists() and not a.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]), ema.load_state_dict(ck["ema"]), opt.load_state_dict(ck["opt"])
        state = ck["state"]
        log(f"RESUMED at {state['elapsed'] / 60:.1f} min step {state['step']}")

    def loader(ds, bs):
        return iter(torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=True, num_workers=min(a.workers, 8), collate_fn=collate, drop_last=True,
                                                persistent_workers=a.workers > 0, prefetch_factor=2 if a.workers else None))

    def endless(ds, bs):
        while True:
            yield from loader(ds, bs)

    lab_it = endless(lab_ds, a.batch)
    uns_it = endless(uns_ds, a.batch_unlab) if uns_ds else None
    budget, t_start = a.budget_min * 60, time.time() - state["elapsed"]
    last_ck, last_sync, seen, t0 = time.time(), time.time(), 0, time.time()

    def checkpoint():
        state["elapsed"] = time.time() - t_start
        sc = val_score(ema, data, device)
        print("VAL", json.dumps(dict(minutes=round(state["elapsed"] / 60, 2), step=state["step"], val=sc)), flush=True)
        with open(out / "val_history.jsonl", "a") as vf:
            vf.write(json.dumps(dict(minutes=round(state["elapsed"] / 60, 2), step=state["step"], val=sc)) + "\n")
        log(f"CKPT step {state['step']} {state['elapsed'] / 60:.1f} min | EMA val mean mAP {sc:.4f} (Nexar val {len(data['nexar_val'])} clips)")
        if sc is not None and sc > state["best"]["score"]:
            state["best"] = dict(score=sc, step=state["step"], minutes=round(state["elapsed"] / 60, 1))
            V2.save_v2(ema, out / "best.pt", best=state["best"])
        V2.save_v2(ema, out / "ema_last.pt", state=state)
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), state=state), str(last) + ".tmp")
        os.replace(str(last) + ".tmp", last)
        json.dump(dict(state, val_history_note="see train_v2.log"), open(out / "state.json", "w"))
        model.train()
        _freeze_bn(model)

    model.train()
    _freeze_bn(model)
    while True:
        el = time.time() - t_start
        frac = el / budget
        if frac >= 1 or (a.max_steps and state["step"] >= a.max_steps):
            break
        scale = min(1, frac / a.warm) * 0.5 * (1 + math.cos(math.pi * frac))
        frozen = frac < a.enc_delay
        model.enc_frozen = frozen
        for g, p, hd in zip(opt.param_groups, peak, is_head):
            g["lr"] = p * max(scale, 0.01) * (0.0 if (frozen and not hd) else 1.0)
        opt.zero_grad(set_to_none=True)
        for _ in range(a.accum):
            loss, parts = compute_loss(model, next(lab_it), a, device, True)
            (loss / a.accum).backward()  # separate backward per batch: peak memory = one batch's graph
            if uns_it is not None and frac < 1 - a.labonly_frac:
                lu, pu = compute_loss(model, next(uns_it), a, device, False)
                (a.unlab_weight * lu / a.accum).backward()
                parts.update({"u_" + k: v for k, v in pu.items()})
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        if not torch.isfinite(gn) or not torch.isfinite(loss):  # a non-finite step would write NaN into every weight (the early-variant crash)
            log(f"step {state['step']}: non-finite loss/grad ({loss.item()}, {gn.item()}), step skipped")
            opt.zero_grad(set_to_none=True)
            state["skipped"] = state.get("skipped", 0) + 1
            continue
        opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + state["step"]) / (10 + state["step"]))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
        state["step"] += 1
        seen += a.accum * (a.batch + (a.batch_unlab if uns_it else 0))
        if state["step"] in (20,) or state["step"] % 100 == 0:
            log(f"step {state['step']} {el / 60:.1f}/{a.budget_min} min | {seen / (time.time() - t0):.1f} seq/s | loss {loss.item():.4f} | " + " ".join(f"{k} {v:.3f}" for k, v in parts.items()))
        if time.time() - last_ck > a.ckpt_min * 60:
            checkpoint()
            last_ck = time.time()
        if a.sync_cmd and time.time() - last_sync > a.sync_min * 60:
            subprocess.Popen(a.sync_cmd, shell=True)
            last_sync = time.time()
    checkpoint()
    json.dump(state["best"], open(out / "v2_best.json", "w"))
    if a.sync_cmd:
        subprocess.run(a.sync_cmd, shell=True)
    log(f"DONE v2: best {state['best']}")


def _freeze_bn(model):
    for m in model.encoder.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()


if __name__ == "__main__":
    main()
