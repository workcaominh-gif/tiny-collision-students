"""Domain-adaptive self-supervised pre-training of the FCW student, then the unchanged distillation recipe.

Question (BADAS-2.0, arXiv 2604.05767: domain SSL of the small model before distillation was the largest lever):
does continued VideoMAE-style masked autoencoding on driving video help OUR student?

  Stage 1  `pretrain`: VideoMAE V2 ViT-S, started from the K710 distilled weights (the baseline's init), trained as a
           masked autoencoder on unlabelled 16-frame windows (8 fps, 224 px squashed, as the student sees them) from
           the Nexar TRAIN videos of our split.json only. Tube masking at 90%, a 4-block decoder (dim 192) trained from
           scratch, loss = MSE on per-patch normalised pixels of the masked tubes.
  export   `export`: the K710 checkpoint with patch_embed.* and blocks.* replaced by the SSL encoder, same file layout,
           so `fcw_student.Student(path)` loads it with no code change (fc_norm stays K710's; head is not loaded).
  Stage 2  `distill`: the baseline distillation cell of notebooks/FCW_riskprop_nexar.ipynb (3.6) with only the init path
           and the output names changed (`student_vits_ssl_kd`), then the official Nexar test scoring.
  `compare`: baseline vs new on the official test, with a paired bootstrap of the AP difference.

Data hygiene: Stage 1 trains on the `train` part of split.json only (1,050 videos). The `val` part (150 videos) gives
fixed held-out windows for the reconstruction-loss probe (no gradients); our `test` part and the official Nexar test
videos are never read by Stage 1.

Every long command writes `<name>_status.json` (step, percent, last line, time) next to its log, so a notebook cell
can poll it after the notebook connection drops.

  python fcw_ssl.py cache    --data work/nexar --split OUT/split.json --cache work/ssl224
  python fcw_ssl.py pretrain --cache work/ssl224 --weights K710.pth --run OUT/ssl
  python fcw_ssl.py export   --run OUT/ssl --weights K710.pth --dst OUT/ssl/vit_s_ssl_nexar.pth
  python fcw_ssl.py distill  --init OUT/ssl/vit_s_ssl_nexar.pth --out OUT --name student_vits_ssl_kd
  python fcw_ssl.py compare  --out OUT
"""

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

FPS, SIZE, FRAMES, TUBELET, PATCH = 8, 224, 16, 2, 16
GRID = SIZE // PATCH  # 14
SPATIAL = GRID * GRID  # 196 tubes per window
TOKENS = SPATIAL * FRAMES // TUBELET  # 1568
PROBE_FRACTIONS = (0.2, 0.4, 0.6, 0.8)  # Positions of the held-out val windows inside each val video.


# ----------------------------------------------------------------------------- progress


class Progress:
    """Prints a line and rewrites {run}/{name}_status.json atomically; optional JSON-lines log."""

    def __init__(self, folder, name, jsonl=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.status = self.folder / f"{name}_status.json"
        self.jsonl = self.folder / jsonl if jsonl else None
        self.started = time.time()

    def __call__(self, line, step=None, total=None, **extra):
        print(line, flush=True)
        state = dict(
            step=step,
            total=total,
            percent=None if not total or step is None else round(100.0 * step / total, 1),
            last=str(line)[-400:],
            time=time.strftime("%Y-%m-%d %H:%M:%S"),
            minutes=round((time.time() - self.started) / 60, 1),
            pid=os.getpid(),
            **extra,
        )
        tmp = self.status.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        os.replace(tmp, self.status)

    def record(self, row):
        if self.jsonl is not None:
            with open(self.jsonl, "a") as f:
                f.write(json.dumps(row) + "\n")


# ----------------------------------------------------------------------------- cache


def ssl_videos(data_dir, split):
    """[(id, path, part)] for every Nexar training video, part = its split.json part (train / val / test)."""
    import fcw_student as S

    return [(r["id"], r["path"], r["split"]) for r in S.train_rows(data_dir, split, negative_windows=1)]


def decode_video(path, max_frames=320):
    """The whole video (at most `max_frames`) at 8 fps, each frame squashed to 224 x 224 RGB uint8 (T x 224 x 224 x 3),
    with the same frame spacing and resize as fcw_student.decode_rgb."""
    import cv2

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = {int(round(k * fps / FPS)) for k in range(max_frames) if round(k * fps / FPS) < max(total, 1)}
    last = max(want) if want else -1
    frames, at = [], 0
    while at <= last:
        if at in want:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(
                cv2.cvtColor(cv2.resize(frame, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            )
        elif not cap.grab():
            break
        at += 1
    cap.release()
    return np.stack(frames) if len(frames) >= FRAMES else None


def _probe_windows(frames):
    return [min(frames - FRAMES, int(round(f * (frames - FRAMES)))) for f in PROBE_FRACTIONS]


def build_ssl_cache(data_dir, split_path, cache_dir, workers=None, max_frames=320, limit=None, log=print):
    """train videos -> {cache}/train/{id}.npy (whole video, 8 fps, uint8) + index.json;
    val videos -> {cache}/val_probe.npy (4 fixed windows each, for the held-out loss probe only).
    Resumable: finished videos are skipped. Disk: ~150 KB per frame, ~48 MB per 40 s video, ~50 GB for 1,050 videos."""
    split = json.loads(Path(split_path).read_text())
    cache = Path(cache_dir)
    (cache / "train").mkdir(parents=True, exist_ok=True)
    videos = ssl_videos(data_dir, split)
    train = [v for v in videos if v[2] == "train"][:limit]
    val = [v for v in videos if v[2] == "val"][: (None if limit is None else max(2, limit // 4))]
    workers = workers or max(2, (os.cpu_count() or 2) - 1)
    todo = [v for v in train if not (cache / "train" / f"{v[0]}.npy").exists()]
    log(
        f"cache: {len(train)} train videos ({len(todo)} to decode), {len(val)} val videos for the probe, {workers} workers"
    )

    def one(v):
        arr = decode_video(v[1], max_frames)
        if arr is None:
            return v[0], 0
        tmp = cache / "train" / f"{v[0]}.tmp.npy"
        np.save(tmp, arr)
        os.replace(tmp, cache / "train" / f"{v[0]}.npy")
        return v[0], len(arr)

    started, done, total = time.time(), 0, len(todo) + len(val)
    with ThreadPoolExecutor(workers) as pool:
        for vid, n in pool.map(one, todo):
            done += 1
            if done % 25 == 0 or done == len(todo):
                rate = done / (time.time() - started)
                log(
                    f"cache {done}/{len(todo)} videos, {rate:.2f} videos/s, {(len(todo) - done) / max(rate, 1e-9) / 60:.0f} min left",
                    step=done,
                    total=total,
                )
            if n == 0:
                log(f"cache: {vid} too short or unreadable, skipped")
    index = {}
    for v in train:
        p = cache / "train" / f"{v[0]}.npy"
        if p.exists():
            index[v[0]] = int(np.load(p, mmap_mode="r").shape[0])
    probe_path = cache / "val_probe.npy"
    if not probe_path.exists() and val:
        windows = []
        for arr in pool_map(decode_video, [v[1] for v in val], workers, max_frames):
            if arr is not None:
                windows += [arr[s : s + FRAMES] for s in _probe_windows(len(arr))]
        np.save(cache / "val_probe.tmp.npy", np.stack(windows))
        os.replace(cache / "val_probe.tmp.npy", probe_path)
    probe = int(np.load(probe_path, mmap_mode="r").shape[0]) if probe_path.exists() else 0
    gb = sum(index.values()) * SIZE * SIZE * 3 / 2**30
    summary = dict(
        train_videos=len(index),
        frames=sum(index.values()),
        windows_possible=sum(n - FRAMES + 1 for n in index.values()),
        probe_windows=probe,
        gb=round(gb, 1),
        minutes=round((time.time() - started) / 60, 1),
        split_parts_used={"pretrain": "train", "probe": "val (no gradients)"},
    )
    (cache / "index.json").write_text(json.dumps(dict(videos=index, summary=summary)))
    log(f"cache done: {json.dumps(summary)}", step=total, total=total)
    return summary


def pool_map(fn, items, workers, *args):
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda x: fn(x, *args), items))


# ----------------------------------------------------------------------------- model


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def build_mae(weights, code_dir="vendor", dec_dim=192, dec_depth=4, dec_heads=3):
    """VideoMAE-style masked autoencoder around fcw_student.Student's VisionTransformer.

    The fine-tuning ViT has no mask support, so only visible tokens are fed through its own patch_embed, pos_embed
    (fixed sinusoid) and blocks; the encoder therefore has exactly the student's parameter names
    (encoder.patch_embed.*, encoder.blocks.*) and exports back without renaming."""
    torch, nn, F = _torch()  # noqa: N806
    import fcw_student as S

    class DecoderBlock(nn.Module):
        def __init__(self, dim, heads):
            super().__init__()
            self.heads = heads
            self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
            self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
            self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

        def forward(self, x):
            b, n, d = x.shape
            q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
            x = x + self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
            return x + self.mlp(self.norm2(x))

    class MAE(nn.Module):
        def __init__(self):
            super().__init__()
            student = S.Student(weights, code_dir=code_dir, drop_path=0.0)
            self.loaded = student.loaded
            self.encoder = student.net
            dim = self.encoder.embed_dim
            self.enc_norm = nn.LayerNorm(dim, eps=1e-6)  # VideoMAE pre-training encoder's final norm (not exported).
            self.to_dec = nn.Linear(dim, dec_dim, bias=False)
            self.mask_token = nn.Parameter(torch.zeros(1, 1, dec_dim))
            self.dec_blocks = nn.ModuleList(DecoderBlock(dec_dim, dec_heads) for _ in range(dec_depth))
            self.dec_norm = nn.LayerNorm(dec_dim, eps=1e-6)
            self.dec_head = nn.Linear(dec_dim, TUBELET * PATCH * PATCH * 3)
            import modeling_finetune as M

            self.register_buffer("dec_pos", M.get_sinusoid_encoding_table(TOKENS, dec_dim), persistent=False)
            self.register_buffer("enc_pos", self.encoder.pos_embed.clone(), persistent=False)
            for m in [self.to_dec, self.dec_head, *self.dec_blocks.modules()]:
                if isinstance(m, nn.Linear):
                    nn.init.trunc_normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            nn.init.trunc_normal_(self.mask_token, std=0.02)
            with torch.no_grad():  # Start the encoder's output norm from K710's fc_norm: it is tuned to these blocks.
                self.enc_norm.load_state_dict(self.encoder.fc_norm.state_dict())

        def encoder_parameters(self):
            return [p for n, p in self.encoder.named_parameters() if n.startswith(("patch_embed.", "blocks."))]

        def decoder_parameters(self):
            mine = {id(p) for p in self.encoder.parameters()}
            return [p for p in self.parameters() if id(p) not in mine]

        def forward(self, x, vis, hid):
            """x: B x 3 x 16 x 224 x 224 (normalised); vis / hid: B x Nv / B x Nm token indices -> B x Nm x 1536."""
            t = self.encoder.patch_embed(x) + self.enc_pos.to(x.dtype)
            t = t.gather(1, vis[..., None].expand(-1, -1, t.shape[-1]))
            for blk in self.encoder.blocks:
                t = blk(t)
            t = self.to_dec(self.enc_norm(t))
            d = t.shape[-1]
            pos = self.dec_pos.expand(t.shape[0], -1, -1).to(t.dtype)
            z = torch.cat(
                [
                    t + pos.gather(1, vis[..., None].expand(-1, -1, d)),
                    self.mask_token.to(t.dtype) + pos.gather(1, hid[..., None].expand(-1, -1, d)),
                ],
                1,
            )
            for blk in self.dec_blocks:
                z = blk(z)
            return self.dec_head(self.dec_norm(z[:, vis.shape[1] :]))

    return MAE()


def tube_masks(batch, ratio, generator, device):
    """Tube masking: the same spatial patches are hidden in all 8 temporal slots. Returns (visible, hidden) indices."""
    torch, _, _ = _torch()
    keep = SPATIAL - int(ratio * SPATIAL)  # 0.9 -> 20 of 196, as VideoMAE.
    order = torch.rand(batch, SPATIAL, generator=generator).argsort(1)
    slots = torch.arange(FRAMES // TUBELET).view(1, -1, 1) * SPATIAL

    def tokens(s):
        return (s[:, None, :] + slots).reshape(batch, -1).sort(1).values.to(device)

    return tokens(order[:, :keep]), tokens(order[:, keep:])


def targets(x_uint8, hid):
    """Normalised-pixel targets of the hidden tubes: B x 16 x 224 x 224 x 3 uint8 -> B x Nm x (2*16*16*3)."""
    b = x_uint8.shape[0]
    x = x_uint8.float() / 255
    x = x.view(b, FRAMES // TUBELET, TUBELET, GRID, PATCH, GRID, PATCH, 3).permute(0, 1, 3, 5, 2, 4, 6, 7)
    x = x.reshape(b, TOKENS, TUBELET * PATCH * PATCH, 3)
    x = (x - x.mean(2, keepdim=True)) / (x.var(2, unbiased=True, keepdim=True).sqrt() + 1e-6)
    x = x.reshape(b, TOKENS, -1)
    return x.gather(1, hid[..., None].expand(-1, -1, x.shape[-1]))


# ----------------------------------------------------------------------------- data


class Windows:
    """Index i -> one random 16-frame window (uint8 16 x 224 x 224 x 3) from a uniformly drawn train video, random
    horizontal flip; deterministic in (seed, i) so a resumed run continues the same stream."""

    def __init__(self, cache_dir, seed=0):
        index = json.loads((Path(cache_dir) / "index.json").read_text())["videos"]
        self.items = [(str(Path(cache_dir) / "train" / f"{k}.npy"), n) for k, n in sorted(index.items()) if n >= FRAMES]
        self.seed, self.arrays = seed, {}

    def __getitem__(self, i):
        torch, _, _ = _torch()
        rng = np.random.default_rng([self.seed, int(i)])
        path, n = self.items[int(rng.integers(len(self.items)))]
        arr = self.arrays.get(path)
        if arr is None:
            arr = self.arrays[path] = np.load(path, mmap_mode="r")
        s = int(rng.integers(0, n - FRAMES + 1))
        w = arr[s : s + FRAMES]
        if rng.random() < 0.5:
            w = w[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(w))


class _From:
    """Infinite sampler starting at a given sample index (for resuming)."""

    def __init__(self, start):
        self.start = start

    def __iter__(self):
        i = self.start
        while True:
            yield i
            i += 1


# ----------------------------------------------------------------------------- stage 1


def _lr(step, total, peak, warmup, start=0):
    """Linear warm-up from `start` over `warmup` steps, then cosine to 1% at `total`; 0 before `start`."""
    if step < start:
        return 0.0
    s = step - start
    if s < warmup:
        return peak * (s + 1) / warmup
    return peak * max(0.01, 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - start - warmup)))))


def probe_loss(model, probe, device, ratio, batch=32, amp_dtype=None):
    """Mean reconstruction loss on the fixed held-out val windows with fixed masks (seed 1234)."""
    torch, _, _ = _torch()
    import fcw_student as S

    if probe is None or len(probe) == 0:
        return None
    model.eval()
    g, losses = torch.Generator().manual_seed(1234), []
    with torch.no_grad():
        for s in range(0, len(probe), batch):
            x = torch.from_numpy(np.array(probe[s : s + batch])).to(device)
            vis, hid = tube_masks(x.shape[0], ratio, g, device)
            with torch.autocast(device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                pred = model(S.prep(x), vis, hid).float()
            losses.append(float(((pred - targets(x, hid)) ** 2).mean()) * x.shape[0])
    model.train()
    return sum(losses) / len(probe)


def pretrain(
    cache_dir,
    weights,
    run_dir,
    code_dir="vendor",
    batch=64,
    minutes=130.0,
    steps=None,
    lr_decoder=6e-4,
    lr_encoder=1.5e-4,
    freeze_steps=500,
    warmup=1000,
    mask_ratio=0.9,
    weight_decay=0.05,
    clip=1.0,
    workers=None,
    log_every=50,
    probe_every=1000,
    ckpt_minutes=10.0,
    calibrate=(20, 120),
    device=None,
    seed=0,
    max_steps_this_run=None,
):
    """Stage 1, resumable from {run}/ssl_last.pt. Total steps = `steps`, or fixed after `calibrate` steps from the
    measured throughput so the loop ends after about `minutes`. The encoder's lr is 0 for the first `freeze_steps`
    (the from-scratch decoder learns against the K710 encoder first; the probe at that step is the frozen-K710
    reference), then warms up over `warmup` steps; both groups end on a cosine to 1%."""
    torch, nn, _ = _torch()
    import fcw_student as S

    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    log = Progress(run, "pretrain", jsonl="pretrain_log.jsonl")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cuda = device.type == "cuda"
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cuda else None
    config = dict(
        cache_dir=str(cache_dir), weights=str(weights), batch=batch, minutes=minutes, steps=steps,
        lr_decoder=lr_decoder, lr_encoder=lr_encoder, freeze_steps=freeze_steps, warmup=warmup,
        mask_ratio=mask_ratio, weight_decay=weight_decay, clip=clip, seed=seed, amp=str(amp_dtype),
        decoder=dict(dim=192, depth=4, heads=3), frames=FRAMES, fps=FPS, size=SIZE,
    )  # fmt: skip
    torch.manual_seed(seed)
    model = build_mae(weights, code_dir).to(device)
    enc, dec = model.encoder_parameters(), model.decoder_parameters()

    def groups(params, lr):
        return [
            dict(params=[p for p in params if p.ndim > 1], weight_decay=weight_decay, peak=lr),
            dict(params=[p for p in params if p.ndim <= 1], weight_decay=0.0, peak=lr),
        ]

    opt = torch.optim.AdamW(groups(enc, lr_encoder) + groups(dec, lr_decoder), lr=0.0, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)
    last, step, total, history = run / "ssl_last.pt", 0, steps, dict(probe=[], loss=[])
    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, total, history = ck["step"], ck["total"], ck["history"]
        config = ck["config"]
        log(f"resumed at step {step} of {total}", step=step, total=total)
    else:
        log(f"start: K710 tensors loaded into the encoder: {model.loaded}; config {json.dumps(config)}", step=0)
    probe_path = Path(cache_dir) / "val_probe.npy"
    probe = np.load(probe_path, mmap_mode="r") if probe_path.exists() else None

    def save(path):
        tmp = Path(str(path) + ".tmp")
        state = dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), step=step)
        torch.save(dict(state, total=total, history=history, config=config), tmp)
        os.replace(tmp, path)

    def run_probe(tag):
        v = probe_loss(model, probe, device, config["mask_ratio"], amp_dtype=amp_dtype)
        if v is not None:
            history["probe"].append(dict(step=step, tag=tag, loss=round(v, 5)))
            log.record(dict(step=step, probe_loss=v, tag=tag))
            log(f"probe step {step} ({tag}): held-out val reconstruction loss {v:.4f}", step=step, total=total)

    if step == 0:
        run_probe("random decoder, K710 encoder")
    data = Windows(cache_dir, seed=seed)
    loader = torch.utils.data.DataLoader(
        data,
        batch_size=config["batch"],
        sampler=_From(step * config["batch"]),
        num_workers=min(8, max(1, (os.cpu_count() or 2) - 1)) if workers is None else workers,
        pin_memory=cuda,
        drop_last=True,
        persistent_workers=False,
        prefetch_factor=2 if (workers is None or workers > 0) else None,
    )
    gen = torch.Generator().manual_seed(seed * 1_000_003 + step)
    model.train()
    started, ckpt_at, interval, waited, t_mark = time.time(), time.time(), [], 0.0, time.time()
    rate_t0, done_here = None, 0
    for x in loader:
        if total is not None and step >= total:
            break
        if max_steps_this_run is not None and done_here >= max_steps_this_run:
            break
        waited += time.time() - t_mark
        x = x.to(device, non_blocking=True)
        enc_lr = _lr(step, total or 10**9, config["lr_encoder"], config["warmup"], start=config["freeze_steps"])
        dec_lr = _lr(step, total or 10**9, config["lr_decoder"], config["freeze_steps"])
        for i, g in enumerate(opt.param_groups):
            g["lr"] = enc_lr if i < 2 else dec_lr
        vis, hid = tube_masks(x.shape[0], config["mask_ratio"], gen, device)
        with torch.autocast(device.type, dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            pred = model(S.prep(x), vis, hid).float()
        loss = ((pred - targets(x, hid)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), config["clip"])
        scaler.step(opt)
        scaler.update()
        step, done_here = step + 1, done_here + 1
        interval.append(loss.item())
        if done_here == calibrate[0]:
            if cuda:
                torch.cuda.synchronize()
            rate_t0 = time.time()
        if done_here == calibrate[1] and rate_t0 is not None:
            if cuda:
                torch.cuda.synchronize()
            rate = (calibrate[1] - calibrate[0]) * config["batch"] / (time.time() - rate_t0)
            fixed = total is not None
            if total is None:
                total = max(step + 1, int(rate / config["batch"] * config["minutes"] * 60))
            mem = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0
            log(
                f"THROUGHPUT {rate:.1f} clips/s ({rate / config['batch']:.2f} steps/s), data-wait "
                f"{100 * waited / max(1e-9, time.time() - started):.0f}% of wall time, peak GPU {mem:.1f} GB -> "
                f"total {total} steps ({'given' if fixed else 'fitted to ' + str(config['minutes']) + ' min'}), "
                f"about {(total - step) / (rate / config['batch']) / 60:.0f} min left",
                step=step,
                total=total,
            )
        if step % log_every == 0 or step == total:
            row = dict(
                step=step,
                loss=round(float(np.mean(interval)), 5),
                lr_enc=enc_lr,
                lr_dec=dec_lr,
                minutes=round((time.time() - started) / 60, 2),
                data_wait=round(waited / max(1e-9, time.time() - started), 3),
            )
            history["loss"].append([step, row["loss"]])
            log.record(row)
            log(
                f"step {step}/{total} loss {row['loss']:.4f} lr enc {enc_lr:.2e} dec {dec_lr:.2e}",
                step=step,
                total=total,
            )
            interval = []
        if step == config["freeze_steps"]:
            run_probe("end of decoder-only phase: K710 encoder, trained decoder")
        elif step % probe_every == 0:
            run_probe("training")
        if time.time() - ckpt_at > ckpt_minutes * 60:
            save(last)
            ckpt_at = time.time()
            log(f"checkpoint saved at step {step}", step=step, total=total)
        t_mark = time.time()
    finished = total is not None and step >= total
    if finished and (not history["probe"] or history["probe"][-1]["step"] != step):
        run_probe("final")
    save(last)
    if finished:
        torch.save(dict(model=model.state_dict(), step=step, config=config), run / "ssl_final.pt")
        losses = [v for _, v in history["loss"]]
        k = max(1, len(losses) // 10)
        report = dict(
            config=config,
            steps=step,
            clips_seen=step * config["batch"],
            wall_minutes_this_session=round((time.time() - started) / 60, 1),
            loss_first_10pct=round(float(np.mean(losses[:k])), 4) if losses else None,
            loss_last_10pct=round(float(np.mean(losses[-k:])), 4) if losses else None,
            probe=history["probe"],
            loss_curve=history["loss"][:: max(1, len(history["loss"]) // 50)],
        )
        (run / "pretrain_report.json").write_text(json.dumps(report, indent=1))
        log(f"pretrain finished: {step} steps; report in {run / 'pretrain_report.json'}", step=step, total=total)
    return step, total


# ----------------------------------------------------------------------------- export


def _unwrap(state):
    """(inner state dict, path of keys to it) as fcw_student.Student unwraps a checkpoint."""
    path = []
    for k in ("module", "model", "state_dict"):
        if isinstance(state, dict) and k in state:
            state, path = state[k], path + [k]
    return state, path


def export_encoder(run_dir, weights, dst, source="ssl_final.pt"):
    """K710 checkpoint with patch_embed.* and blocks.* replaced by the SSL encoder, same nesting and key names, so
    `Student(dst)` loads it exactly as it loads the K710 file (fc_norm kept from K710, head not loaded)."""
    torch, _, _ = _torch()
    src = Path(run_dir) / source
    if not src.exists():
        src = Path(run_dir) / "ssl_last.pt"
    ck = torch.load(src, map_location="cpu", weights_only=False)
    ssl = {k[len("encoder.") :]: v for k, v in ck["model"].items() if k.startswith("encoder.")}
    ssl = {k: v for k, v in ssl.items() if k.startswith(("patch_embed.", "blocks."))}
    original = torch.load(weights, map_location="cpu", weights_only=False)
    inner, path = _unwrap(original)
    missing = sorted(k for k in ssl if k not in inner)
    if missing:
        raise KeyError(f"SSL encoder keys absent from the K710 checkpoint: {missing[:5]} ...")
    bad = [k for k in ssl if inner[k].shape != ssl[k].shape]
    if bad:
        raise ValueError(f"shape mismatch: {bad[:5]}")
    replaced = dict(inner)
    for k, v in ssl.items():  # keep the SSL dtype (fp32): the K710 file stores fp16, a cast would round the encoder
        replaced[k] = v.clone()
    out = replaced
    for k in reversed(path):
        out = {k: out}
    torch.save(out, dst)
    summary = dict(
        source=str(src),
        step=ck.get("step"),
        replaced=len(ssl),
        kept_from_k710=sorted(set(inner) - set(ssl)),
        dst=str(dst),
    )
    Path(str(dst) + ".json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "kept_from_k710"}), "| kept:", summary["kept_from_k710"])
    return summary


def check_export(dst, run_dir=None, code_dir="vendor", source="ssl_final.pt"):
    """Student(dst) must load every encoder tensor (missing = head only) and, if `run_dir` is given, they must equal
    the SSL encoder's."""
    torch, _, _ = _torch()
    import fcw_student as S

    st = S.Student(str(dst), code_dir=code_dir)
    enc_missing = [k for k in st.missing if not k.startswith("head.")]
    assert not enc_missing, f"encoder keys not loaded: {enc_missing}"
    if run_dir is not None:
        src = Path(run_dir) / source
        src = src if src.exists() else Path(run_dir) / "ssl_last.pt"
        ssl = torch.load(src, map_location="cpu", weights_only=False)["model"]
        own = st.net.state_dict()
        diff = [
            k
            for k in own
            if k.startswith(("patch_embed.", "blocks."))
            and not torch.equal(own[k], ssl["encoder." + k].to(own[k].dtype))
        ]
        assert not diff, f"loaded tensors differ from the SSL encoder: {diff[:5]}"
    return dict(loaded=st.loaded, missing=st.missing)


# ----------------------------------------------------------------------------- stage 2 and comparison


def distill(out, data, cache, init, name, report, code_dir="vendor", epochs=20, batch=8):
    """Notebook 3.6 (the baseline student_vits_kd cell), unchanged except `init` and the output names. The teacher's
    soft labels are read from {out}/teacher_soft_train.json (made by that cell; temperature 2.0)."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    torch, _, _ = _torch()
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import fcw_student as S

    log = Progress(Path(out) / "ssl", name)  # Next to the Stage 1 status files, where the poll cell looks.

    def say(line):  # train_student logs "<name> epoch k/20 ..." -> percent in the status file.
        k = line.split(" epoch ")[1].split("/")[0] if " epoch " in line else None
        log(line, step=int(k) if k and k.isdigit() else None, total=epochs)

    OUT, DATA, CACHE = out, data, cache  # noqa: N806  (the notebook's names, so its lines stay verbatim)
    split = json.load(open(OUT + "/split.json"))  # The same train / validation / test videos as every earlier model.
    workers = max(2, (os.cpu_count() or 2) - 1)
    S.build_cache(S.train_rows(DATA, split), CACHE, workers=workers, log=say)
    S.build_cache(S.test_rows(DATA), CACHE, workers=workers, log=say)
    clips = {p: S.load_cache(CACHE, p) for p in ("train", "val", "test", "test-public", "test-private")}
    say(str({p: (len(c), sum(x["label"] for x in c)) for p, c in clips.items()}))
    tclips = clips["test-public"] + clips["test-private"]
    device = torch.device("cuda")
    soft_json = json.load(open(OUT + "/teacher_soft_train.json"))
    soft = {(k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])): v for k, v in soft_json.items()}
    say(f"teacher labels: {len(soft)} (baseline: 20,467)")
    student = S.Student(init, code_dir=code_dir).to(device)
    student.net.with_cp = True
    say(f"init {init}: tensors loaded {student.loaded}, not loaded {student.missing}")
    best = S.train_student(
        student, clips["train"], clips["val"], device, OUT, name, epochs=epochs, batch=batch, soft=soft, log=say
    )
    scores = S.score_test(student, tclips, device)
    json.dump(scores, open(f"{OUT}/{name}_test.json", "w"))
    row = S.official(scores, DATA + "/solution.csv")
    row.update(best_epoch=best["epoch"], val_mAP=best["score"], teacher_temperature=2.0, init=str(init))
    json.dump(row, open(f"{OUT}/{report}", "w"))
    say("DISTILLED " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}))
    log("done", step=epochs, total=epochs)
    return row


def compare(out, data, base="student_vits_kd", new="student_vits_ssl_kd", reports=None, n_boot=2000):
    """Table of the official numbers (saved baseline vs new) and a paired bootstrap over the 1,344 test clips of the
    all-clip AP difference."""
    import pandas as pd
    from sklearn.metrics import average_precision_score

    reports = reports or {base: "report_student_kd.json", new: "report_student_ssl_kd.json"}
    rows = {k: json.loads((Path(out) / v).read_text()) for k, v in reports.items() if (Path(out) / v).exists()}
    keys = ["official public mAP", "official private mAP", "all AP", "all AUC", "FA rate @80% recall"]
    keys += ["recall @5% FA", "best_epoch", "val_mAP"]
    table = pd.DataFrame({k: {m: r.get(m) for m in keys} for k, r in rows.items()})
    if len(rows) == 2:
        table["new - base"] = table[new].astype(float) - table[base].astype(float)
    print(table.round(4).to_string())
    a, b = Path(out) / f"{base}_test.json", Path(out) / f"{new}_test.json"
    result = dict(table=table.round(4).to_dict())
    if a.exists() and b.exists():
        sa, sb = json.loads(a.read_text()), json.loads(b.read_text())
        sol = pd.read_csv(Path(data) / "solution.csv")
        ids = [f"{int(i):05d}" for i in sol.id]
        y, pa, pb = sol.target.values, np.array([sa.get(i, 0.0) for i in ids]), np.array([sb.get(i, 0.0) for i in ids])
        rng, diffs = np.random.default_rng(0), []
        for _ in range(n_boot):
            k = rng.integers(0, len(y), len(y))
            if y[k].min() != y[k].max():
                diffs.append(average_precision_score(y[k], pb[k]) - average_precision_score(y[k], pa[k]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        result["bootstrap_all_AP_diff"] = dict(
            mean=round(float(np.mean(diffs)), 4), ci95=[round(float(lo), 4), round(float(hi), 4)],
            p_new_better=round(float(np.mean(np.array(diffs) > 0)), 3),
        )  # fmt: skip
        print("paired bootstrap, all-clip AP (new - base):", result["bootstrap_all_AP_diff"])
    (Path(out) / "report_ssl_comparison.json").write_text(json.dumps(result, indent=1, default=str))
    return result


# ----------------------------------------------------------------------------- command line


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("--data", default="work/nexar")
    c.add_argument("--split", default="work/split.json")
    c.add_argument("--cache", default="work/ssl224")
    c.add_argument("--status", default="work/ssl")
    c.add_argument("--workers", type=int)
    c.add_argument("--max-frames", type=int, default=320)
    c.add_argument("--limit", type=int, help="first N train videos only (smoke tests)")
    t = sub.add_parser("pretrain")
    t.add_argument("--cache", default="work/ssl224")
    t.add_argument("--weights", default="work/videomae2/distill/vit_s_k710_dl_from_giant.pth")
    t.add_argument("--run", default="work/ssl")
    t.add_argument("--code-dir", default="vendor")
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--minutes", type=float, default=130.0, help="training-loop budget used to fix the step count")
    t.add_argument("--steps", type=int, help="total steps (overrides --minutes)")
    t.add_argument("--lr-decoder", type=float, default=6e-4)
    t.add_argument("--lr-encoder", type=float, default=1.5e-4)
    t.add_argument("--freeze-steps", type=int, default=500)
    t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--mask-ratio", type=float, default=0.9)
    t.add_argument("--workers", type=int)
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--probe-every", type=int, default=1000)
    t.add_argument("--ckpt-minutes", type=float, default=10.0)
    t.add_argument("--device")
    t.add_argument("--max-steps-this-run", type=int, help="stop after N steps in this process (smoke tests)")
    e = sub.add_parser("export")
    e.add_argument("--run", default="work/ssl")
    e.add_argument("--weights", default="work/videomae2/distill/vit_s_k710_dl_from_giant.pth")
    e.add_argument("--dst", default="work/ssl/vit_s_ssl_nexar.pth")
    e.add_argument("--code-dir", default="vendor")
    e.add_argument("--source", default="ssl_final.pt")
    d = sub.add_parser("distill")
    d.add_argument("--out", default="work")
    d.add_argument("--data", default="work/nexar")
    d.add_argument("--cache", default="work/clips224")
    d.add_argument("--init", default="work/ssl/vit_s_ssl_nexar.pth")
    d.add_argument("--name", default="student_vits_ssl_kd")
    d.add_argument("--report", default="report_student_ssl_kd.json")
    d.add_argument("--code-dir", default="vendor")
    m = sub.add_parser("compare")
    m.add_argument("--out", default="work")
    m.add_argument("--data", default="work/nexar")
    a = p.parse_args(argv)
    if a.cmd == "cache":
        build_ssl_cache(a.data, a.split, a.cache, a.workers, a.max_frames, a.limit, log=Progress(a.status, "cache"))
    elif a.cmd == "pretrain":
        pretrain(
            a.cache, a.weights, a.run, a.code_dir, a.batch, a.minutes, a.steps, a.lr_decoder, a.lr_encoder,
            a.freeze_steps, a.warmup, a.mask_ratio, workers=a.workers, log_every=a.log_every,
            probe_every=a.probe_every, ckpt_minutes=a.ckpt_minutes, device=a.device,
            max_steps_this_run=a.max_steps_this_run,
        )  # fmt: skip
    elif a.cmd == "export":
        export_encoder(a.run, a.weights, a.dst, a.source)
        print("check:", check_export(a.dst, a.run, a.code_dir, a.source))
    elif a.cmd == "distill":
        distill(a.out, a.data, a.cache, a.init, a.name, a.report, a.code_dir)
    elif a.cmd == "compare":
        compare(a.out, a.data)


if __name__ == "__main__":
    main()
