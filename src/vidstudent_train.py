"""Video-pretrained window student (X3D-M / MoViNet-A2) distilled from the A+ teacher on Nexar clips.

Question: is the missing piece of the FastViT students video (motion) pretraining of the backbone?
One window = the 16 cached frames ending at window end e (arr[e-15 : e+1], 8 fps, 224 px), fed as B x 3 x 16 x 224 x 224 to a
Kinetics-pretrained 3D backbone (its own normalisation) -> pooled feature -> head: logit (MLP) + linear projection to 384-d.
Loss (BADAS-2.0 recipe): 0.3 * BCE(label) + 0.6 * Huber(student logit, A+ logit clipped +-8)   [logit Huber, NOT Bernoulli KL]
                         + 0.1 * (1 - cos(proj(feature), A+ 384-d embedding)).
AdamW (backbone lr --lr, head lr 1e-3, wd 0.05), warm-up + cosine on elapsed TIME, grad clip 5, EMA, bf16, flip + photometric aug,
positive clips drawn twice. Labels = fcw_student._plan rule (same as the FastViT students). Selection = EMA on Nexar val mean mAP at
0.5/1/1.5 s cuts (FS.val_map). Official test is never read here. Resumable (last.pt), checkpoints + val every --ckpt-min.
  python vidstudent_train.py --nexar-cache DIR --teacher-cache aplus_lab.pt --backbone x3d_m --out OUT --budget-min 40
Scoring the official test: fastvit_official_test.py --vid NAME=best.pt
"""

import fastvit_env  # noqa: F401
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fastvit_student as FS  # noqa: E402

NAN = float("nan")
T_WIN = 16

# ----------------------------------------------------------------------------- model


class Backbone3D(nn.Module):
    """x: B x 3 x T x H x W in [0, 1]  ->  B x dim pooled feature (the backbone's own normalisation is applied here)."""

    def __init__(self, name, pretrained=True):
        super().__init__()
        self.name = name
        if name.startswith("x3d"):
            from pytorchvideo.models import hub

            m = getattr(hub, name)(pretrained=pretrained)
            pp = m.blocks[-1].pool  # ProjectedPool: pre_conv -> BN -> ReLU -> AvgPool3d(T,7,7) -> post_conv -> ReLU
            self.body = nn.Sequential(*m.blocks[:-1])
            self.pre = nn.Sequential(pp.pre_conv, pp.pre_norm, pp.pre_act)
            self.post = nn.Sequential(pp.post_conv, pp.post_act)
            self.dim = pp.post_conv.out_channels
            mean, std = (0.45,) * 3, (0.225,) * 3
        elif name.startswith("movinet"):
            from movinets import MoViNet
            from movinets.config import _C

            cfg = dict(movinet_a0=_C.MODEL.MoViNetA0, movinet_a1=_C.MODEL.MoViNetA1, movinet_a2=_C.MODEL.MoViNetA2)[name]
            self.m = MoViNet(cfg, causal=False, pretrained=pretrained)
            self.dim = 640  # MoViNet-A2 conv7 output channels (A0/A1: 480)
            mean, std = (0.0,) * 3, (1.0,) * 3  # MoViNet (Atze00 port) takes raw 0..1 frames
        else:
            raise SystemExit(f"unknown backbone {name}")
        self.register_buffer("mu", torch.tensor(mean).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("sd", torch.tensor(std).view(1, 3, 1, 1, 1), persistent=False)

    def forward(self, x):
        x = (x - self.mu) / self.sd
        if self.name.startswith("x3d"):
            x = self.pre(self.body(x)).mean((2, 3, 4), keepdim=True)  # global average over T, H, W (== the AvgPool3d at 16 x 7 x 7)
            return self.post(x).flatten(1)
        m = self.m
        x = m.avg(m.conv7(m.blocks(m.conv1(x))))
        return x.flatten(1)


class VidStudent(nn.Module):
    def __init__(self, backbone="x3d_m", pretrained=True, emb_dim=384, drop=0.2):
        super().__init__()
        self.backbone_name = backbone
        self.enc = Backbone3D(backbone, pretrained)
        d = self.enc.dim
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(d, 256), nn.GELU(), nn.Dropout(drop), nn.Linear(256, 1))
        self.proj = nn.Linear(d, emb_dim)

    def forward(self, x, aux=False):  # x: B x 3 x T x H x W in [0, 1]
        f = self.enc(x)
        z = self.head(f).squeeze(-1)
        return (z, self.proj(f)) if aux else z

    def groups(self, lr, head_lr, wd=0.05):
        bb = [p for p in self.enc.parameters() if p.requires_grad]
        hd = list(self.head.parameters()) + list(self.proj.parameters())
        return [dict(params=bb, lr=lr, weight_decay=wd), dict(params=hd, lr=head_lr, weight_decay=wd)]


def to_input(frames_u8):
    """uint8 B x T x H x W x 3 (device) -> float B x 3 x T x H x W in [0, 1]."""
    return frames_u8.float().div(255).permute(0, 4, 1, 2, 3).contiguous()


def save_vid(model, path, **extra):
    torch.save(dict(backbone=model.backbone_name, model=model.state_dict(), **extra), str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def load_vid(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = VidStudent(ck["backbone"], pretrained=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def cost_report(model, device):
    from torch.utils.flop_counter import FlopCounterMode

    model.eval()
    x = torch.zeros(1, 3, T_WIN, 224, 224, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    n_enc = sum(p.numel() for p in model.enc.parameters())
    return dict(params_M=round(sum(p.numel() for p in model.parameters()) / 1e6, 3), backbone_params_M=round(n_enc / 1e6, 3),
                gflops_16f_224=round(fc.get_total_flops() / 1e9, 2), note="GFLOPs = 2 per MAC (torch FlopCounterMode, conv/matmul); one 16-frame 224 px window")


# ----------------------------------------------------------------------------- data


class WinSet(torch.utils.data.Dataset):
    """One random cached window per draw (teacher windows of the clip, stride 2). Positive clips twice."""

    def __init__(self, clips, teacher, labels):
        self.items = []
        for c in clips:
            tk = teacher.get(FS.clip_key(c))
            if tk is None:
                continue
            self.items += [(c, tk)] * (2 if c["label"] == 1 else 1)
        self.labels = labels

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, tk = self.items[i]
        ends = [int(e) for e in tk["ends"]]
        j = random.randrange(len(ends))
        e = ends[j]
        arr = FS.array_of(c)
        fr = np.ascontiguousarray(arr[e - T_WIN + 1 : e + 1])
        y = self.labels.get(FS.clip_key(c), {}).get(e, NAN)
        return dict(frames=torch.from_numpy(fr), y=torch.tensor(y, dtype=torch.float32), zt=torch.tensor(float(tk["logit"][j])), emb=torch.as_tensor(np.asarray(tk["emb"][j])).float())


def augment(x01):
    """x: B x 3 x T x H x W in [0, 1]: flip (per clip) + photometric (per clip, fcw_student.photometric)."""
    import fcw_student as S

    B = x01.shape[0]
    flip = torch.rand(B, device=x01.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1, 1), torch.flip(x01, dims=[4]), x01)
    return S.photometric(x)


def build_labels(clips):
    import fcw_student as S

    lab = {}
    for c, ends, y, _ in S._plan(clips):
        lab.setdefault(FS.clip_key(c), {}).update({e: y for e in ends})
    return lab


@torch.no_grad()
def evaluate(model, clips, device, bs=16):
    """Windows needed by FS.val_map: ends n-1 (negatives, positives at the event) and n-1-{4,8,12} (0.5/1/1.5 s before the event)."""
    model.eval()
    req = []
    for c in clips:
        n = c["frames"]
        for e in [n - 1] + [n - 1 - int(round(cut * FS.FPS)) for cut in (0.5, 1.0, 1.5)]:
            if e >= T_WIN - 1:
                req.append((c, e))
    out = {}
    for i in range(0, len(req), bs):
        chunk = req[i : i + bs]
        x = torch.from_numpy(np.stack([np.ascontiguousarray(FS.array_of(c)[e - T_WIN + 1 : e + 1]) for c, e in chunk])).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z = model(to_input(x)).float().cpu().numpy()
        out.update({FS.score_key(c, e): float(v) for (c, e), v in zip(chunk, z)})
    return out


# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    FS.add_data_args(ap)
    ap.add_argument("--out", required=True)
    ap.add_argument("--teacher-cache", required=True)
    ap.add_argument("--backbone", default="x3d_m")
    ap.add_argument("--alpha-bce", type=float, default=0.3)
    ap.add_argument("--kd-weight", type=float, default=0.6)
    ap.add_argument("--lam-emb", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--ema", type=float, default=0.998)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--budget-min", type=float, default=40)
    ap.add_argument("--ckpt-min", type=float, default=5)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--warm", type=float, default=0.05)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-clips", type=int, default=2)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    a.nexar_only = True
    if a.budget_min > 55:
        sys.exit("budget over 55 min: hard cap per job")
    FS.cap_threads()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def log(s):
        line = f"{time.strftime('%H:%M:%S')} {s}"
        print(line, flush=True)
        with open(out / "train_vid.log", "a") as f:
            f.write(line + "\n")

    torch.manual_seed(0)
    random.seed(0)
    data = FS.load_data(a)
    tr = data["nexar_train"]
    raw = torch.load(a.teacher_cache, weights_only=False)
    teacher = {k: dict(ends=v["ends"], logit=v["logit"], emb=v["emb"]) for k, v in raw.items()}
    if a.smoke:  # smoke clips are official-test clips: their teacher entries are absent -> synthetic teacher (smoke only)
        for c in tr + data["nexar_val"]:
            if FS.clip_key(c) not in teacher:
                ends = [e for e in FS.window_ends(c["frames"], 2)]
                teacher[FS.clip_key(c)] = dict(ends=np.array(ends), logit=np.random.randn(len(ends)).astype(np.float32), emb=np.random.randn(len(ends), 384).astype(np.float32))
    labels = build_labels(tr)
    ds = WinSet(tr, teacher, labels)
    model = VidStudent(a.backbone, pretrained=True).to(device)
    cost = cost_report(model, device)
    log(f"vid | {a.backbone} | device {device} | draws/epoch {len(ds)} (train clips {len(tr)}, val {len(data['nexar_val'])}) | cost {json.dumps(cost)}")
    json.dump(cost, open(out / "cost.json", "w"))
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.groups(a.lr, a.head_lr))
    peak = [g["lr"] for g in opt.param_groups]
    state = dict(elapsed=0.0, step=0, best=dict(score=-1))
    last = out / "last.pt"
    if last.exists() and not a.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]), ema.load_state_dict(ck["ema"]), opt.load_state_dict(ck["opt"])
        state = ck["state"]
        log(f"RESUMED at {state['elapsed'] / 60:.1f} min step {state['step']}")

    def endless():
        while True:
            yield from torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                                   persistent_workers=a.workers > 0, prefetch_factor=3 if a.workers else None)

    it = endless()
    budget, t_start = a.budget_min * 60, time.time() - state["elapsed"]
    last_ck, t0, seen = time.time(), time.time(), 0

    def checkpoint():
        state["elapsed"] = time.time() - t_start
        sc = FS.val_map(evaluate(ema, data["nexar_val"], device), data["nexar_val"])
        rec = dict(minutes=round(state["elapsed"] / 60, 2), step=state["step"], val=sc)
        print("VAL", json.dumps(rec), flush=True)
        with open(out / "val_history.jsonl", "a") as vf:
            vf.write(json.dumps(rec) + "\n")
        log(f"CKPT step {state['step']} {state['elapsed'] / 60:.1f} min | EMA val mean mAP {sc}")
        if sc is not None and sc > state["best"]["score"]:
            state["best"] = dict(score=sc, step=state["step"], minutes=round(state["elapsed"] / 60, 1))
            save_vid(ema, out / "best.pt", best=state["best"])
        save_vid(ema, out / "ema_last.pt", state=state)
        torch.save(dict(model=model.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), state=state), str(last) + ".tmp")
        os.replace(str(last) + ".tmp", last)
        model.train()

    model.train()
    while True:
        el = time.time() - t_start
        frac = el / budget
        if frac >= 1 or (a.max_steps and state["step"] >= a.max_steps):
            break
        scale = min(1, frac / a.warm) * 0.5 * (1 + math.cos(math.pi * frac))
        for g, p in zip(opt.param_groups, peak):
            g["lr"] = p * max(scale, 0.01)
        b = next(it)
        x = augment(to_input(b["frames"].to(device, non_blocking=True)))
        y, zt, et = (b[k].to(device) for k in ("y", "zt", "emb"))
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z, e = model(x, aux=True)
        z, e = z.float(), e.float()
        m = ~torch.isnan(y)
        bce = F.binary_cross_entropy_with_logits(z[m], y[m]) if m.any() else z.sum() * 0
        kd = F.smooth_l1_loss(z, zt.clamp(-8, 8))
        ce = (1 - F.cosine_similarity(e, et, dim=-1)).mean()
        loss = a.alpha_bce * bce + a.kd_weight * kd + a.lam_emb * ce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        if not torch.isfinite(gn) or not torch.isfinite(loss):
            log(f"step {state['step']}: non-finite, skipped")
            opt.zero_grad(set_to_none=True)
            continue
        opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + state["step"]) / (10 + state["step"]))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(d).add_(pm.detach(), alpha=1 - d)
            for be, bm in zip(ema.buffers(), model.buffers()):  # BN running stats follow the live model
                be.copy_(bm)
        state["step"] += 1
        seen += a.batch
        if state["step"] in (5, 20) or state["step"] % 50 == 0:
            log(f"step {state['step']} {el / 60:.1f}/{a.budget_min} min | {seen / (time.time() - t0):.1f} win/s | loss {loss.item():.4f} bce {bce.item():.3f} kd {kd.item():.3f} cos {ce.item():.3f}")
        if time.time() - last_ck > a.ckpt_min * 60:
            checkpoint()
            last_ck = time.time()
    checkpoint()
    json.dump(state["best"], open(out / "vid_best.json", "w"))
    log(f"DONE: best {state['best']}")


if __name__ == "__main__":
    main()
