"""Train the FastViT-T12 student from the kd_vn teacher. Two stages, each time-budgeted (each job has a hard time budget).

  features  freeze the backbone, cache the per-frame features of EVERY frame of every train/val clip once   (~5 min, 4090, UNVERIFIED)
  head      train the temporal head on the cached features (no augmentation)                                 (--budget-min 8)
  e2e       fine-tune backbone + head end to end with layer-wise LR decay, from the head checkpoint          (--budget-min 40)

Targets per window (clip, e), recipe of vn_finetune / fcw_student.train_student:
  label y   window ends within 1.5 s before the event = 1 (near-miss counted positive); ends >= 2.5 s before it, or any
            window of a normal clip = 0 (fcw_student._plan; the gap between is not drawn). Positives drawn twice.
  kd_vn     logit of the teacher on the same window (fastvit_teacher_scores.py).
  BADAS     BADAS-Open probability where the recipe has it: Nexar windows (teacher_soft_train.json) and VN windows
            (teacher_vn.npz, the R3 recipe's real BADAS targets).
Loss = 0.4 * BCE(y) + 0.6 * KD,  KD = (1 - w_b) * Huber(z, z_kdvn) + w_b * T^2 * KL_T(BADAS || student) where BADAS exists.
Why Huber on LOGITS for the kd_vn term (default; --kd-loss kl gives the recipe's KL at T = 4): the app thresholds 0.90 / 0.971
sit in the saturated tail of the sigmoid (logits 2.2 and 3.5). A KL at T = 4 flattens exactly that region; matching the
logit, clipped to +-8, keeps the operating points where kd_vn has them. Huber (delta 1) keeps a few very confident teacher
outliers from dominating. Hyper-parameters are first guesses, UNVERIFIED.

Time budget: the LR schedule (warm-up 5 %, cosine) runs on elapsed TIME, so a run always ends inside --budget-min whatever the
throughput. Checkpoints every --ckpt-min minutes (last.pt, resumable: rerun the same command), validation at each one
(mean of Nexar val mAP and VN val mAP, the kd_vn epoch rule) keeps best.pt. Throughput + ETA are printed within the first 2 minutes.
Dataloader workers and CPU threads are capped at 8.
"""

import fastvit_env  # noqa: F401  (thread caps first)
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fastvit_student as FS  # noqa: E402


def log_to(path):
    def log(s):
        line = f"{time.strftime('%H:%M:%S')} {s}"
        print(line, flush=True)
        with open(path, "a") as f:
            f.write(line + "\n")

    return log


# ----------------------------------------------------------------------------- targets


def load_badas(a):
    """{score_key: BADAS-Open probability}: Nexar json (id|index|e) + VN npz (keys id|index|e)."""
    out = {}
    if a.badas_nexar and Path(a.badas_nexar).exists():
        out.update({k: float(v) for k, v in json.load(open(a.badas_nexar)).items()})
    if a.badas_vn and Path(a.badas_vn).exists():
        z = np.load(a.badas_vn)
        out.update(dict(zip(z["keys"].tolist(), z["p"].astype(float).tolist())))
    return out


def plan_samples(clips, kd):
    """[(clip, [ends the teacher scored], label, draws)] from fcw_student._plan, drawn only on kd_vn-scored windows."""
    import fcw_student as S

    out = []
    for c, ends, y, draws in S._plan(clips):
        ends = [e for e in ends if FS.score_key(c, e) in kd]
        if ends:
            out.append((c, ends, y, draws))
    return out


def log_coverage(plan, badas, log):
    n = sum(len(e) * d for _, e, _, d in plan)
    have = sum(FS.score_key(c, e) in badas for c, ends, _, d in plan for e in ends for _ in range(d))
    log(f"planned window draws {n}; with a BADAS-Open target {have} ({100 * have / max(1, n):.1f} %); the rest use only labels + kd_vn")
    if badas and have == 0:
        sys.exit("BADAS file(s) given but cover 0 planned windows: key mismatch, fix before spending GPU time")


def draw_epoch(plan, rng):
    s = [(c, rng.choice(ends), y) for c, ends, y, draws in plan for _ in range(draws)]
    rng.shuffle(s)
    return s


def loss_fn(z, y, zt, pb, a):
    """z student logits; y labels; zt kd_vn logits; pb BADAS prob (nan where missing)."""
    bce = F.binary_cross_entropy_with_logits(z, y)
    if a.kd_loss == "kl":
        T = a.temperature
        qt, qs = torch.sigmoid(zt / T), torch.sigmoid(z / T)
        kd = (qt * (torch.log(qt.clamp(1e-6)) - torch.log(qs.clamp(1e-6))) + (1 - qt) * (torch.log((1 - qt).clamp(1e-6)) - torch.log((1 - qs).clamp(1e-6)))) * T * T
    else:
        kd = F.smooth_l1_loss(z, zt.clamp(-8, 8), reduction="none")
    have = ~torch.isnan(pb)
    if have.any() and a.badas_weight > 0:
        T = a.temperature
        p = torch.where(have, pb, torch.full_like(pb, 0.5)).clamp(1e-4, 1 - 1e-4)  # no NaN may enter the graph (torch.where grads)
        qt, qs = torch.sigmoid((torch.log(p) - torch.log1p(-p)) / T), torch.sigmoid(z / T)
        kl = (qt * (torch.log(qt) - torch.log(qs.clamp(1e-6))) + (1 - qt) * (torch.log1p(-qt) - torch.log((1 - qs).clamp(1e-6)))) * T * T
        kd = torch.where(have, (1 - a.badas_weight) * kd + a.badas_weight * kl, kd)
    return a.alpha_bce * bce + (1 - a.alpha_bce) * kd.mean()


def batch_targets(part, kd, badas, device):
    y = torch.tensor([v for _, _, v in part], device=device, dtype=torch.float32)
    zt = torch.tensor([kd[FS.score_key(c, e)] for c, e, _ in part], device=device, dtype=torch.float32)
    pb = torch.tensor([badas.get(FS.score_key(c, e), float("nan")) for c, e, _ in part], device=device, dtype=torch.float32)
    return y, zt, pb


# ----------------------------------------------------------------------------- validation


def evaluate(model, clips, device, feats=None, bs=64):
    """{score_key: logit} for every window of `clips` (stride 2 grid). With `feats` (cached per-frame features) only the head runs."""
    out = {}
    for c in clips:
        arr = FS.array_of(c)
        f = feats[FS.clip_key(c)].float() if feats is not None else FS.clip_features(model, arr, device, model.stack, bs)
        ends = FS.window_ends(c["frames"])
        for e, v in zip(ends, FS.head_scores(model, f, ends, device)):
            out[FS.score_key(c, e)] = float(v)
    return out


def select_score(model, data, device, feats=None):
    nx = FS.val_map(evaluate(model, data["nexar_val"], device, feats), data["nexar_val"])
    vn = FS.val_map(evaluate(model, data["vn_val"], device, feats), data["vn_val"])
    have = [v for v in (nx, vn) if v is not None]
    return (float(np.mean(have)) if have else 0.0), nx, vn


# ----------------------------------------------------------------------------- stage: features


def stage_features(a, data, device, log):
    model = FS.FastViTStudent(stack=a.stack, pretrained=True).to(device).eval()
    clips = [c for k in ("nexar_train", "nexar_val", "vn_train", "vn_val") for c in data[k]]
    Path(a.feat_file).parent.mkdir(parents=True, exist_ok=True)
    out = torch.load(a.feat_file) if Path(a.feat_file).exists() else {}
    t0, frames, saved = time.time(), 0, time.time()
    total = sum(c["frames"] for c in clips)
    for i, c in enumerate(clips):
        if FS.clip_key(c) in out:
            frames += c["frames"]
            continue
        if time.time() - t0 > a.max_min * 60:
            torch.save(out, a.feat_file + ".tmp"); os.replace(a.feat_file + ".tmp", a.feat_file)
            sys.exit(f"STOPPED at --max-min {a.max_min}: {len(out)}/{len(clips)} clips saved; rerun to resume")
        if time.time() - saved > 300:
            torch.save(out, a.feat_file + ".tmp"); os.replace(a.feat_file + ".tmp", a.feat_file); saved = time.time()
        f = FS.clip_features(model, FS.array_of(c), device, a.stack, a.batch)
        out[FS.clip_key(c)] = f.half()
        frames += c["frames"]
        if i == 0 or (i + 1) % 50 == 0 or i + 1 == len(clips):
            rate = frames / (time.time() - t0)
            log(f"features {i + 1}/{len(clips)} clips, {rate:.0f} frames/s, ETA {(total - frames) / rate / 60:.1f} min")
    torch.save(out, a.feat_file + ".tmp")
    os.replace(a.feat_file + ".tmp", a.feat_file)
    log(f"DONE features: {len(out)} clips, {total} frames, {(time.time() - t0) / 60:.1f} min -> {a.feat_file}")


# ----------------------------------------------------------------------------- stage: head (cached features)


def stage_head(a, data, kd, badas, device, log):
    feats = torch.load(a.feat_file)
    # pretrained encoder (the one the cached features came from) + the head being trained: head_best.pt is therefore a valid
    # full student (frozen ImageNet backbone), usable by fastvit_eval / fastvit_export as the 'frozen' ablation.
    model = FS.FastViTStudent(stack=a.stack, pretrained=True).to(device)
    head = model.head
    opt = torch.optim.AdamW(head.parameters(), lr=a.head_lr, weight_decay=0.05)
    plan = plan_samples(data["nexar_train"] + data["vn_train"] * a.vn_repeat, kd)
    log_coverage(plan, badas, log)
    rng, budget = random.Random(0), a.budget_min * 60
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    best, t0, step, epoch = dict(score=-1), time.time(), 0, 0
    meter = FS.Meter(budget, log)
    log(f"head: {FS.count_params(head) / 1e6:.2f} M parameters, {sum(len(p[1]) * p[3] for p in plan)} window draws per epoch")
    while time.time() - t0 < budget and (not a.epochs or epoch < a.epochs):
        epoch += 1
        head.train()
        samples = draw_epoch(plan, rng)
        run = 0.0
        for s in range(0, len(samples), a.batch):
            frac = (time.time() - t0) / budget
            if frac >= 1:
                break
            lr_scale = min(1, frac / 0.05) * (0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g["lr"] = a.head_lr * max(lr_scale, 0.01)
            part = samples[s : s + a.batch]
            x = torch.stack([feats[FS.clip_key(c)][e - FS.FRAMES + 1 : e + 1].float() for c, e, _ in part]).to(device)
            if a.feat_noise:
                x = x + a.feat_noise * torch.randn_like(x) * x.std()
            y, zt, pb = batch_targets(part, kd, badas, device)
            loss = loss_fn(head(x), y, zt, pb, a)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step()
            run += loss.item() * len(part)
            step += 1
            meter.tick(len(part), step)
        score, nx, vn = select_score(model, data, device, feats)
        log(f"head epoch {epoch} loss {run / max(1, len(samples)):.4f} | val mean mAP {score:.4f} (nexar {nx}, vn {vn}) | {(time.time() - t0) / 60:.1f} min")
        if score > best["score"]:
            best = dict(score=score, epoch=epoch, nexar=nx, vn=vn)
            FS.save_student(model, out_dir / "head_best.pt", stage="head", **{"best": best})
    json.dump(best, open(out_dir / "head_best.json", "w"))
    log(f"DONE head: best {best}")


# ----------------------------------------------------------------------------- stage: end to end


class WindowSet(torch.utils.data.Dataset):
    def __init__(self, samples, stack):
        self.s, self.stack = samples, stack

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        c, e, _ = self.s[i]
        return torch.from_numpy(FS.window_frames(FS.array_of(c), e, self.stack)), i


def augment(x):
    """x uint8 B x T x H x W x 3 on the device -> float 0..255 with flip + photometric (as fcw_student.prep(train=True))."""
    import fcw_student as S

    x = x.float() / 255
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1, 1), torch.flip(x, dims=[3]), x)
    return S.photometric(x) * 255


def stage_e2e(a, data, kd, badas, device, log):
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = FS.FastViTStudent(stack=a.stack, pretrained=True).to(device)
    if a.init:
        if not Path(a.init).exists():
            sys.exit(f"--init {a.init} does not exist (run the head stage first); refusing to start from a random head")
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        print("init from head stage:", model.head.load_state_dict({k[5:]: v for k, v in ck["model"].items() if k.startswith("head.")}))
    opt = torch.optim.AdamW(model.groups(a.lr, a.head_lr_e2e, a.lr_decay))
    peak = [g["lr"] for g in opt.param_groups]
    budget, ckpt_s = a.budget_min * 60, a.ckpt_min * 60
    state = dict(elapsed=0.0, step=0, epoch=0, best=dict(score=-1))
    last = out_dir / "last.pt"
    if last.exists() and not a.fresh:
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        log(f"RESUMED at {state['elapsed'] / 60:.1f} min, step {state['step']}")
    plan = plan_samples(data["nexar_train"] + data["vn_train"] * a.vn_repeat, kd)
    log_coverage(plan, badas, log)
    log(f"e2e: encoder {FS.count_params(model.encoder) / 1e6:.2f} M + head {FS.count_params(model.head) / 1e6:.2f} M parameters | "
        f"{sum(len(p[1]) * p[3] for p in plan)} window draws per epoch | batch {a.batch} x 16 frames | budget {a.budget_min} min")
    workers = min(a.workers, 8)
    meter = FS.Meter(budget - state["elapsed"], log)
    t_start = time.time() - state["elapsed"]
    last_ckpt = time.time()
    rng = random.Random(1000 + state["epoch"])
    amp = device.type == "cuda"

    def checkpoint(final=False):
        state["elapsed"] = time.time() - t_start
        score, nx, vn = select_score(model, data, device)
        log(f"CKPT step {state['step']} elapsed {state['elapsed'] / 60:.1f} min | val mean mAP {score:.4f} (nexar {nx}, vn {vn})")
        if score > state["best"]["score"]:
            state["best"] = dict(score=score, nexar=nx, vn=vn, step=state["step"], minutes=round(state["elapsed"] / 60, 1))
            FS.save_student(model, out_dir / "best.pt", stage="e2e", best=state["best"])
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), state=state), str(last) + ".tmp")
        os.replace(str(last) + ".tmp", last)
        FS.set_train(model, a.freeze_bn)

    FS.set_train(model, a.freeze_bn)
    done = False
    while not done:
        state["epoch"] += 1
        samples = draw_epoch(plan, rng)
        loader = torch.utils.data.DataLoader(WindowSet(samples, a.stack), batch_size=a.batch, shuffle=False, num_workers=workers,
                                             persistent_workers=False, prefetch_factor=2 if workers else None)
        for x, idx in loader:
            el = time.time() - t_start
            frac = el / budget
            if frac >= 1:
                done = True
                break
            lr_scale = min(1, frac / 0.05) * (0.5 * (1 + math.cos(math.pi * frac)))
            for g, p in zip(opt.param_groups, peak):
                g["lr"] = p * max(lr_scale, 0.01)
            part = [samples[i] for i in idx.tolist()]
            y, zt, pb = batch_targets(part, kd, badas, device)
            x = augment(x.to(device))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                z = model(x).float()
            loss = loss_fn(z, y, zt, pb, a)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            state["step"] += 1
            meter.tick(len(part), state["step"], f"| loss {loss.item():.4f}")
            if time.time() - last_ckpt > ckpt_s:
                checkpoint()
                last_ckpt = time.time()
        if a.epochs and state["epoch"] >= a.epochs:
            done = True
    checkpoint(final=True)
    json.dump(state["best"], open(out_dir / "e2e_best.json", "w"))
    log(f"DONE e2e: best {state['best']}")


# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["features", "head", "e2e"])
    FS.add_data_args(ap)
    ap.add_argument("--kd", help="npz of kd_vn logits (fastvit_teacher_scores.py)")
    ap.add_argument("--badas-nexar", help="teacher_soft_train.json")
    ap.add_argument("--badas-vn", help="teacher_vn.npz (keys, p)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--feat-file", default=None)
    ap.add_argument("--init", default=None, help="e2e: head checkpoint from the head stage")
    ap.add_argument("--stack", type=int, default=2, choices=[1, 2])
    ap.add_argument("--kd-loss", choices=["huber", "kl"], default="huber")
    ap.add_argument("--alpha-bce", type=float, default=0.4)
    ap.add_argument("--badas-weight", type=float, default=0.3)
    ap.add_argument("--temperature", type=float, default=4.0)
    ap.add_argument("--vn-repeat", type=int, default=1)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=2e-4, help="e2e: top backbone layer; earlier layers decay by --lr-decay per layer")
    ap.add_argument("--lr-decay", type=float, default=0.8)
    ap.add_argument("--head-lr-e2e", type=float, default=5e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--feat-noise", type=float, default=0.0)
    ap.add_argument("--budget-min", type=float, default=None)
    ap.add_argument("--ckpt-min", type=float, default=5.0)
    ap.add_argument("--epochs", type=int, default=0, help="0 = until the time budget ends")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--no-freeze-bn", dest="freeze_bn", action="store_false", help="e2e: let the backbone BatchNorm update (default: frozen, see FS.set_train)")
    ap.add_argument("--max-min", type=float, default=50, help="features stage: stop (resumably) after this many minutes")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-clips", type=int, default=2)
    a = ap.parse_args()
    a.batch = a.batch or (256 if a.stage == "head" else 16 if a.stage == "e2e" else 128)
    a.budget_min = a.budget_min or (8 if a.stage == "head" else 40)
    if a.stage == "head" and not a.epochs:
        a.epochs = 40  # head epoch cap
    if a.budget_min > 55:
        sys.exit("budget over 55 min: hard cap of 1 h per job")
    FS.check_data_args(a)
    FS.cap_threads()
    a.feat_file = a.feat_file or str(Path(a.out) / f"feats_stack{a.stack}.pt")
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    log = log_to(Path(a.out) / f"train_{a.stage}.log")
    torch.manual_seed(0)
    data = FS.load_data(a)
    log(f"{a.stage} | device {device} | stack {a.stack} | nexar train {len(data['nexar_train'])} val {len(data['nexar_val'])} | "
        f"vn train {len(data['vn_train'])} val {len(data['vn_val'])} (vn test {len(data['vn_test'])} is NOT used here)"
        + (" | NEXAR-ONLY: epoch chosen on Nexar val mAP only; nexar_test is not used for training or selection" if a.nexar_only else ""))
    if a.stage == "features":
        return stage_features(a, data, device, log)
    if not a.kd or not Path(a.kd).exists():
        sys.exit(f"--kd {a.kd} missing: run fastvit_teacher_scores.py first")
    for flag in ("badas_nexar", "badas_vn"):
        if getattr(a, flag) and not Path(getattr(a, flag)).exists():
            sys.exit(f"--{flag.replace('_', '-')} {getattr(a, flag)} does not exist")
    kd = FS.load_scores(a.kd)
    badas = load_badas(a)
    log(f"kd_vn windows {len(kd)} | BADAS windows {len(badas)}")
    (stage_head if a.stage == "head" else stage_e2e)(a, data, kd, badas, device, log)


if __name__ == "__main__":
    main()
