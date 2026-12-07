"""FastViT-T12 per-frame FCW student with a small causal temporal head (phone-cost model).

Why: the phone model kd_vn (VideoMAEv2 ViT-S/16, tubelet 2, 16 frames at 8 fps -> 1568 tokens, joint space-time attention,
about 57 GMACs per window, recomputed for every window) costs ~150 % CPU on an iPhone 15 Pro. This model encodes every
frame ONCE (FastViT-T12, about 1.4 GMACs at 224) and keeps the last 16 feature vectors (2 s at 8 fps) in a ring; a small
causal transformer reads the ring and outputs one risk logit for the newest frame, like the teacher.

Variants
  stack=2 (variant b, default): the encoder sees the current frame and the frame 0.125 s earlier as a 6-channel image
          (motion cue, as the teacher's tubelets and as openpilot's two-frame input).
  stack=1 (variant a, ablation): the current frame only.

Input convention (identical to the teacher's and to the phone): RGB, float 0..255, squashed to 224 x 224 (fcw_student.decode_rgb);
ImageNet mean/std normalisation is INSIDE the encoder, so the Core ML package takes raw 0..255 values.

Licence of the pretrained backbone (timm `fastvit_t12.apple_in1k`, Apple ml-fastvit): the repository LICENSE is Apple's
"Sample Code" licence: a personal, non-exclusive licence to use, reproduce, modify and redistribute, no use of Apple's
name, and an explicit "no patent rights granted". The Hugging Face card says "license: other, observe the original
license". No separate weights licence was found (UNVERIFIED that the weights carry no extra restriction). Fine for our
research and for a private phone build; get a legal read before shipping it in a public product.
"""

import math
import os
import sys
import time
from pathlib import Path

import fastvit_env  # noqa: F401  (thread caps, must precede numpy / torch / cv2)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

FPS, SIZE, FRAMES = 8, 224, 16
FEAT = 1024  # fastvit_t12 pooled feature size
MEAN = (0.485 * 255, 0.456 * 255, 0.406 * 255)
STD = (0.229 * 255, 0.224 * 255, 0.225 * 255)
THRESHOLDS = {"warn": 0.90, "danger": 0.9710154145956036}  # the app's operating points (Thresholds.swift)
MAX_THREADS = 8  # Cloud GPU boxes report 255 vCPUs; never fork or thread more than this


def cap_threads(n=MAX_THREADS):
    n = max(1, min(int(n), MAX_THREADS))
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(min(n, 4))  # raises if parallel work already started; harmless then
    except RuntimeError:
        pass
    try:
        import cv2

        cv2.setNumThreads(1)  # decode already runs in up to 8 workers; no nested thread pools
    except ImportError:
        pass
    return n


def set_train(model, freeze_bn=True):
    """model.train(), but with the backbone's BatchNorm layers kept in eval mode (running stats frozen) when freeze_bn.
    Reason: an end-to-end batch is 16 near-identical consecutive frames per sample, so batch statistics are heavily
    correlated and drift from the ImageNet statistics; frozen BN is the safe default (UNVERIFIED that it is also the best)."""
    model.train()
    if freeze_bn:
        for m in model.encoder.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()
    return model


# ----------------------------------------------------------------------------- model


class Encoder(nn.Module):
    """x: B x (3 * stack) x 224 x 224, float 0..255, channels = [current RGB, previous RGB] -> B x 1024."""

    def __init__(self, stack=2, pretrained=True, name="fastvit_t12.apple_in1k"):
        super().__init__()
        import timm

        self.stack = stack
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0)
        stem = self.backbone.stem[0]  # MobileOneBlock: fuse its branches into ONE conv, then widen it to 3 * stack channels
        stem.reparameterize()
        conv = stem.reparam_conv
        if stack > 1:
            new = nn.Conv2d(3 * stack, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None)
            with torch.no_grad():
                # Duplicated and split: each frame gets w / stack, so on a still scene (two equal frames) the output is
                # exactly the pretrained one; training then learns the difference (motion).
                new.weight.copy_(conv.weight.repeat(1, stack, 1, 1) / stack)
                if conv.bias is not None:
                    new.bias.copy_(conv.bias)
            stem.reparam_conv = new
        self.register_buffer("mean", torch.tensor(MEAN * stack).view(1, 3 * stack, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD * stack).view(1, 3 * stack, 1, 1), persistent=False)

    def forward(self, x):
        return self.backbone((x - self.mean) / self.std)


class _Block(nn.Module):
    """Pre-norm transformer block with explicit causal attention (plain matmuls: converts cleanly to Core ML)."""

    def __init__(self, d, heads, drop):
        super().__init__()
        self.h, self.dh = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):  # mask: T x T additive (0 / -1e4)
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dh) + mask, dim=-1)
        x = x + self.drop(self.proj((att @ v).transpose(1, 2).reshape(B, T, D)))
        return x + self.drop(self.mlp(self.ln2(x)))


class TemporalHead(nn.Module):
    """16 per-frame features -> one risk logit for the newest frame. Causal transformer, learned positions."""

    def __init__(self, dim=FEAT, d=192, layers=2, heads=4, T=FRAMES, drop=0.1):
        super().__init__()
        self.T = T
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d))
        self.pos = nn.Parameter(torch.zeros(1, T, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.layers = nn.ModuleList(_Block(d, heads, drop) for _ in range(layers))
        self.register_buffer("mask", torch.triu(torch.full((T, T), -1e4), 1), persistent=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, f):  # B x T x 1024 -> B logits
        t = f.shape[1]
        h = self.proj(f) + self.pos[:, :t]
        for blk in self.layers:
            h = blk(h, self.mask[:t, :t])
        return self.out(h[:, -1]).reshape(-1)


class FastViTStudent(nn.Module):
    def __init__(self, stack=2, pretrained=True, head_dim=192, head_layers=2):
        super().__init__()
        self.stack = stack
        self.encoder = Encoder(stack, pretrained)
        self.head = TemporalHead(d=head_dim, layers=head_layers)

    def stacks(self, frames):
        """frames: B x (T + stack - 1) x H x W x 3 float 0..255 (uint8 ok) -> (B * T) x (3 * stack) x H x W.
        Frame j of the window is paired with frame j - 1 (0.125 s earlier); the caller supplies the extra leading frame."""
        x = frames.float().permute(0, 1, 4, 2, 3)  # B x T' x 3 x H x W
        T = x.shape[1] - (self.stack - 1)
        cur = x[:, self.stack - 1 :]
        parts = [cur] + [x[:, self.stack - 1 - k : self.stack - 1 - k + T] for k in range(1, self.stack)]
        return torch.cat(parts, 2).flatten(0, 1)

    def features(self, frames):
        return self.encoder(self.stacks(frames)).view(frames.shape[0], -1, FEAT)

    def forward(self, frames):  # B x (16 + stack - 1) x 224 x 224 x 3 -> B logits
        return self.head(self.features(frames))

    def groups(self, lr, head_lr, decay=0.8, weight_decay=0.05):
        """Layer-wise LR decay over the backbone: stem, stages 0..3, final conv; the head learns at head_lr."""
        out = {}
        for name, p in self.named_parameters():
            if name.startswith("head."):
                lr_p, key = head_lr, "head"
            else:
                n = name[len("encoder.backbone.") :]
                layer = 0 if n.startswith("stem") else int(n.split(".")[1]) + 1 if n.startswith("stages.") else 5
                lr_p, key = lr * decay ** (5 - layer), layer
            wd = 0.0 if p.ndim == 1 else weight_decay
            g = out.setdefault((key, wd), dict(params=[], lr=lr_p, weight_decay=wd))
            g["params"].append(p)
        return list(out.values())


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def gflops(module, *inputs):
    """Forward FLOPs (2 per multiply-add) counted by torch's FlopCounterMode: conv, matmul, attention. GMACs = half."""
    from torch.utils.flop_counter import FlopCounterMode

    module.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        module(*inputs)
    return fc.get_total_flops() / 1e9


# ----------------------------------------------------------------------------- frames, windows


def window_frames(array, e, stack=2, T=FRAMES):
    """uint8 (T + stack - 1) x 224 x 224 x 3: the 16 frames ending at index e, plus the frame(s) before them.
    Indices before the clip start repeat frame 0 (never needed for scored windows, which end at e >= 15)."""
    idx = [max(0, e - T + 1 - (stack - 1) + j) for j in range(T + stack - 1)]
    return np.asarray(array[idx])


def window_ends(n, stride=2):
    """Window ends of a clip of n frames, aligned to the LAST frame (the impact for event clips): n-1, n-3, ... >= 15."""
    return sorted(range(n - 1, FRAMES - 2, -stride))


def clip_key(c):
    return f"{c['split']}_{c['id']}_{c['index']}"


def score_key(c, e):
    return f"{c['id']}|{c['index']}|{e}"


@torch.no_grad()
def clip_features(model, array, device, stack=2, bs=64, amp=None):
    """Features of EVERY frame of a clip (n x 1024 float32): frame j is paired with frame j - 1 (frame 0 with itself)."""
    model.eval()
    n = len(array)
    out = []
    for s in range(0, n, bs):
        idx = list(range(s, min(n, s + bs)))
        x = torch.from_numpy(np.stack([np.stack([array[max(0, j - k)] for k in range(stack)], 0) for j in idx])).to(device)
        x = x.float().permute(0, 1, 4, 2, 3).flatten(1, 2)  # frames stacked on channels: current first
        with torch.autocast(device.type, enabled=device.type == "cuda" if amp is None else amp):
            out.append(model.encoder(x).float().cpu())
    return torch.cat(out)


def head_scores(model, feats, ends, device):
    """Risk logits of the windows ending at `ends` from per-frame features (n x 1024)."""
    model.eval()
    x = torch.stack([feats[e - FRAMES + 1 : e + 1] for e in ends]).to(device)
    with torch.no_grad():
        return model.head(x).float().cpu().numpy()


def load_student(path, device, stack=2, **kw):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck or not any(k.startswith("encoder.") for k in ck["model"]):
        sys.exit(f"{path} is not a full student checkpoint (encoder + head)")
    stack = ck.get("stack", stack)
    m = FastViTStudent(stack=stack, pretrained=False, **{**ck.get("head_cfg", {}), **kw})
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def save_student(model, path, **extra):
    tmp = str(path) + ".tmp"
    torch.save(dict(model=model.state_dict(), stack=model.stack, head_cfg=dict(head_dim=model.head.out[1].in_features, head_layers=len(model.head.layers)), **extra), tmp)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- data (reuses fcw_student / vn_finetune)


def add_data_args(ap):
    """Common data args. --vn-cache / --vn are required unless --nexar-only (then they are ignored)."""
    ap.add_argument("--nexar-cache", required=True)
    ap.add_argument("--vn-cache", default=None)
    ap.add_argument("--vn", default=None, help="vn-finetune folder (manifest.jsonl); not needed with --nexar-only")
    ap.add_argument("--nexar-only", action="store_true", help="Nexar-only mode: train/select/evaluate on Nexar split.json train/val/test only; no VN data is read")


def check_data_args(a):
    if not a.nexar_only and not (a.vn_cache and a.vn):
        sys.exit("--vn-cache and --vn are required unless --nexar-only")


def load_data(a):
    """Clip lists with labels. Returns dict: nexar_train, nexar_val, vn_train, vn_val, vn_test (+ vn manifest rows).
    Label rule of the kd_vn recipe: vn_finetune.with_labels(near_miss='positive', min_confidence=0.5) + fcw_student._plan.
    --smoke: a few Nexar OFFICIAL TEST clips stand in for Nexar train/val (smoke only, never for a real run)."""
    import fcw_student as S
    import vn_finetune as V

    nexar_only = getattr(a, "nexar_only", False)  # NEXAR-ONLY mode: no VN data is read at all (the box has none); vn_* parts are empty lists
    if nexar_only:
        manifest, vn = [], []
    else:
        manifest = V.read_manifest(a.vn)
        vn = V.with_labels(V.attach(S.load_cache(a.vn_cache, "vn"), manifest), "positive", 0.5)
        vn = [c for c in vn if not c.get("foreign")] if getattr(a, "exclude_foreign", False) else vn
    if a.smoke:
        vn = V._smoke_subset(vn, a.smoke_clips) if vn else vn
        pub, priv = S.load_cache(a.nexar_cache, "test-public"), S.load_cache(a.nexar_cache, "test-private")
        n = a.smoke_clips
        pick = lambda cl, lab, i, j: [c for c in cl if c["label"] == lab][i:j]  # noqa: E731
        nx = dict(
            nexar_train=pick(pub, 1, 0, n) + pick(pub, 0, 0, n),
            nexar_val=pick(pub, 1, n, 2 * n) + pick(pub, 0, n, 2 * n),
        )
        nx["nexar_test"] = list(nx["nexar_val"])  # SMOKE ONLY: too few cached clips to separate val and test
    else:
        # nexar_test = the 300 "test" videos of split.json (cache prefix "test_", NOT the official test-public/private clips)
        nx = dict(nexar_train=S.load_cache(a.nexar_cache, "train"), nexar_val=S.load_cache(a.nexar_cache, "val"), nexar_test=S.load_cache(a.nexar_cache, "test"))
    for k, cl in nx.items():
        for c in cl:
            c["cls"] = "crash" if c["label"] else "normal"
            c["source_video"] = c["id"]
    parts = dict(vn_train=[c for c in vn if c["part"] == "train"], vn_val=[c for c in vn if c["part"] == "val"], vn_test=[c for c in vn if c["part"] == "test"])
    return dict(**nx, **parts, manifest=manifest)


def array_of(c, cache={}):  # noqa: B006  (small per-process memo of mmaps)
    if c["array"] not in cache:
        cache[c["array"]] = np.load(c["array"], mmap_mode="r")
    return cache[c["array"]]


def event_times(c, alerts=None):
    """(E, A) on the clip's own timeline (seconds from its first frame; window end e is at e / 8). Event clips end at the event."""
    if c["cls"] == "normal":
        return None, None
    E = (c["frames"] - 1) / FPS
    A = None
    if c.get("alert") is not None:  # Nexar: alert relative to the event (negative)
        A = E + c["alert"]
    elif alerts and c["id"] in alerts:  # VN: manifest event_time vs labelled time_of_alert
        ev, al = alerts[c["id"]]
        A = E - (ev - al)
    if A is not None and A < 0:
        A = None
    return E, A


def load_alerts(path):
    import json

    out = {}
    if path and Path(path).exists():
        for line in Path(path).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("time_of_alert") is not None and r.get("event_time") is not None:
                    out[r["clip"]] = (float(r["event_time"]), float(r["time_of_alert"]))
    return out


def load_scores(path):
    """{score_key: logit}. Non-finite logits are an error (a broken teacher pass must not train a student); |z| > 8 is counted and warned."""
    z = np.load(path, allow_pickle=False)
    v = z["logit"].astype(np.float32)
    bad = int((~np.isfinite(v)).sum())
    if bad:
        sys.exit(f"{path}: {bad} non-finite teacher logits of {len(v)}; rescore")
    big = int((np.abs(v) > 8).sum())
    if big:
        print(f"WARNING {path}: {big} of {len(v)} logits have |z| > 8 (the KD term clips the target to +-8)", flush=True)
    return dict(zip(z["keys"].tolist(), v))


def save_scores(path, d):
    """Atomic: parent folder made first, written to <path>.tmp.npz, then renamed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ks = list(d)
    tmp = path.with_name(path.name.replace(".npz", "") + ".tmp.npz")
    np.savez(tmp, keys=np.array(ks), logit=np.array([d[k] for k in ks], np.float32))
    os.replace(tmp, path)


def val_map(scores, clips):
    """kd_vn-recipe selection metric on one part: label-1 clips at 0.5 / 1.0 / 1.5 s before the event against label-0 clips'
    last window, mean AP over the cuts (fcw_student.validate). scores: {score_key: logit}."""
    from sklearn.metrics import average_precision_score

    pos_c = [c for c in clips if c["label"] == 1]
    neg_c = [c for c in clips if c["label"] == 0]
    if not pos_c or not neg_c:
        return None
    neg = [scores.get(score_key(c, c["frames"] - 1)) for c in neg_c]
    aps = []
    for cut in (0.5, 1.0, 1.5):
        pos = [scores.get(score_key(c, c["frames"] - 1 - int(round(cut * FPS)))) for c in pos_c]
        s = [v for v in pos + neg if v is not None]
        y = [1] * sum(v is not None for v in pos) + [0] * sum(v is not None for v in neg)
        if len(set(y)) < 2:
            return None
        aps.append(float(average_precision_score(y, s)))
    return float(np.mean(aps))


class Meter:
    """Prints throughput after 20 steps and the ETA within the first 2 minutes, then every `every` seconds."""

    def __init__(self, budget_s, log=print, every=120):
        self.t0, self.budget, self.log, self.every, self.last, self.n, self.said = time.time(), budget_s, log, every, 0, 0, False

    def tick(self, samples, step, extra=""):
        self.n += samples
        el = time.time() - self.t0
        if (not self.said and step >= 20) or el - self.last >= self.every:
            self.said = True
            self.last = el
            rate = self.n / max(el, 1e-9)
            self.log(f"throughput {rate:.1f} samples/s | step {step} | elapsed {el / 60:.1f} min | ETA {max(0, self.budget - el) / 60:.1f} min {extra}")
