"""FastViT v2 student: spatial-token temporal head + feature-distillation outputs (phone-cost FCW model).

v1 (fastvit_student.py) pooled each frame to ONE 1024-d vector, so "where is the car and is it growing" was gone before the
temporal head saw it. v2 keeps, per frame, one global token + a 4 x 4 grid of low-dim spatial tokens (from the last stage map,
7 x 7 -> 1x1 conv -> 3x3 stride-2 conv -> 4 x 4). The encoder still runs ONCE per frame (ring buffer of 16 x 17 tokens).
The causal head attends over space-time tokens (frame-causal mask: a token sees every token of its own and earlier frames).

Aux outputs (training only, dropped at export): emb (384) and tok (16 x 384) to match the teacher's pooled embedding and
4 x 4 token map (feature KD). Core ML: encoder package (frames -> glob, tok) and head package (ring -> logit); explicit
matmul attention (fastvit_student._Block), no nn.MultiheadAttention.

Sequence convention (shared with the trainer): a sequence has L + 1 uint8 frames; encoder frame k (k = 1..L) is stacked with
frame k - 1; feats[i] belongs to seq frame i + 1; the window ending at seq frame e (16 <= e <= L) uses feats[e-16 : e].
"""

import fastvit_env  # noqa: F401
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fastvit_student as FS  # noqa: E402

FRAMES, GRID = FS.FRAMES, 4
NTOK = GRID * GRID + 1  # 16 spatial + 1 global per frame
TEACHER_DIM = 384


class V2Encoder(nn.Module):
    """x: B x 3*stack x 224 x 224 (0..255) -> glob B x 1024, tok B x 16 x tok_dim."""

    def __init__(self, name="fastvit_t12.apple_in1k", stack=2, pretrained=True, tok_dim=64):
        super().__init__()
        self.enc = FS.Encoder(stack, pretrained, name)  # widened stem, normalisation inside
        self.fdim = self.enc.backbone.num_features if hasattr(self.enc.backbone, "num_features") else 1024
        self.tokconv = nn.Sequential(nn.Conv2d(self.fdim, tok_dim, 1), nn.GELU(), nn.Conv2d(tok_dim, tok_dim, 3, 2, 1))

    def forward(self, x):
        b = self.enc.backbone
        m = b.forward_features((x - self.enc.mean) / self.enc.std)  # B x 1024 x 7 x 7
        tok = self.tokconv(m).flatten(2).transpose(1, 2)  # B x 16 x tok_dim
        return m.mean((2, 3)), tok


class V2Head(nn.Module):
    """glob (B,T,fdim), tok (B,T,16,td) -> logit B (newest frame). spatial=False keeps only the global token (v1-like ablation)."""

    def __init__(self, fdim=1024, td=64, d=128, layers=2, heads=4, T=FRAMES, drop=0.1, spatial=True):
        super().__init__()
        self.T, self.d, self.spatial = T, d, spatial
        self.nt = NTOK if spatial else 1
        self.gproj = nn.Sequential(nn.LayerNorm(fdim), nn.Linear(fdim, d))
        self.tproj = nn.Sequential(nn.LayerNorm(td), nn.Linear(td, d))
        self.tpos = nn.Parameter(torch.zeros(1, T, 1, d))
        self.spos = nn.Parameter(torch.zeros(1, 1, self.nt, d))
        nn.init.trunc_normal_(self.tpos, std=0.02)
        nn.init.trunc_normal_(self.spos, std=0.02)
        self.layers = nn.ModuleList(FS._Block(d, heads, drop) for _ in range(layers))
        fr = torch.arange(T * self.nt) // self.nt  # frame index of each token
        self.register_buffer("mask", torch.where(fr[None, :] <= fr[:, None], 0.0, -1e4), persistent=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.emb = nn.Linear(d, TEACHER_DIM)  # aux (feature KD), not exported
        self.tokout = nn.Linear(d, TEACHER_DIM)  # aux
        self.fut = nn.Linear(d, 2 * TEACHER_DIM)  # aux: teacher embedding of the window ending +1 s and +2 s later

    def trunk(self, glob, tok):
        B, t = glob.shape[:2]
        g = self.gproj(glob).unsqueeze(2)  # B,t,1,d
        h = g if not self.spatial else torch.cat([g, self.tproj(tok)], 2)  # B,t,17,d
        h = (h + self.tpos[:, :t] + self.spos).reshape(B, t * self.nt, self.d)
        m = self.mask[: t * self.nt, : t * self.nt]
        for blk in self.layers:
            h = blk(h, m)
        return h.view(B, t, self.nt, self.d)

    def forward(self, glob, tok):
        return self.out(self.trunk(glob, tok)[:, -1, 0]).reshape(-1)

    def forward_aux(self, glob, tok):
        h = self.trunk(glob, tok)
        z = self.out(h[:, -1, 0]).reshape(-1)
        emb = self.emb(h[:, -1, 0])
        tk = self.tokout(h[:, :, 1:].mean(1)) if self.spatial else self.tokout(h[:, :, :1].mean(1)).expand(-1, GRID * GRID, -1)
        return z, emb, tk, self.fut(h[:, -1, 0]).view(-1, 2, TEACHER_DIM)  # B, B x 384, B x 16 x 384, B x 2 x 384


class JointEncoder(nn.Module):
    """Joint-variant per-frame (mid) / per-tubelet (early) encoder -> (mean token B x C, tokens B x 49 x C).
    mid: FastViT stem + stages 1-3 only (stage 4 and the 1024-d expansion conv are dropped), 14 x 14 map avg-pooled to 7 x 7.
    early: whole FastViT on a 6-channel tubelet (frame k stacked with k - 1), its 7 x 7 x 1024 map is the token grid."""

    def __init__(self, name="fastvit_t12.apple_in1k", stack=2, pretrained=True, mode="mid"):
        super().__init__()
        self.mode = mode
        self.enc = FS.Encoder(stack, pretrained, name)
        b = self.enc.backbone
        if mode == "mid":
            b.stages = b.stages[:3]
            b.final_conv = nn.Identity()
            b.head = nn.Identity()
        self.fdim = 256 if mode == "mid" else 1024
        if mode == "mid":
            with torch.no_grad():
                self.fdim = self.map(torch.zeros(1, 3 * stack, 224, 224)).shape[1]

    def map(self, x):
        b = self.enc.backbone
        x = (x - self.enc.mean) / self.enc.std
        if self.mode == "early":
            return b.forward_features(x)  # B x 1024 x 7 x 7
        x = b.stem(x)
        for st in b.stages:
            x = st(x)  # B x C x 14 x 14
        return F.avg_pool2d(x, 2)  # B x C x 7 x 7

    def forward(self, x):
        t = self.map(x).flatten(2).transpose(1, 2)  # B x 49 x C
        return t.mean(1), t


class _LSBlock(FS._Block):
    """Pre-norm block with LayerScale (residual branches start at gamma = ls_init, i.e. ~identity) so a from-scratch joint stack cannot
    destroy the pretrained features in the first steps."""

    def __init__(self, d, heads, drop, ls_init=0.1):
        super().__init__(d, heads, drop)
        self.g1, self.g2 = nn.Parameter(torch.full((d,), ls_init)), nn.Parameter(torch.full((d,), ls_init))

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dh) + mask, dim=-1)
        x = x + self.g1 * self.drop(self.proj((att @ v).transpose(1, 2).reshape(B, T, D)))
        return x + self.g2 * self.drop(self.mlp(self.ln2(x)))


class JointHead(nn.Module):
    """tokens (B, T, 49, C) of T time steps -> ONE joint space-time transformer over T x 49 (+1 CLS) tokens; no causal mask inside the
    window (its output is read for the newest frame through the CLS token). Explicit matmul attention (Core ML friendly)."""

    def __init__(self, cin, d=192, layers=4, heads=4, T=FRAMES, nt=49, drop=0.1):
        super().__init__()
        self.T, self.d, self.nt = T, d, nt
        self.proj = nn.Sequential(nn.LayerNorm(cin), nn.Linear(cin, d))
        self.tpos = nn.Parameter(torch.zeros(1, T, 1, d))
        self.spos = nn.Parameter(torch.zeros(1, 1, nt, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        for p in (self.tpos, self.spos, self.cls):
            nn.init.trunc_normal_(p, std=0.02)
        self.layers = nn.ModuleList(_LSBlock(d, heads, drop) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.emb = nn.Linear(d, TEACHER_DIM)  # aux (feature KD), not exported
        self.tokout = nn.Linear(d, TEACHER_DIM)  # aux
        self.fut = nn.Linear(d, 2 * TEACHER_DIM)  # aux

    def trunk(self, tok):
        B, t = tok.shape[:2]
        h = (self.proj(tok) + self.tpos[:, :t] + self.spos).reshape(B, t * self.nt, self.d)
        h = torch.cat([self.cls.expand(B, -1, -1), h], 1)
        for blk in self.layers:
            h = blk(h, 0.0)  # no mask: full attention inside the window
        return h

    def forward(self, glob, tok):
        return self.out(self.trunk(tok)[:, 0]).reshape(-1)

    def forward_aux(self, glob, tok):
        h = self.trunk(tok)
        c = h[:, 0]
        last = h[:, -self.nt :].transpose(1, 2).reshape(-1, self.d, 7, 7)  # newest time step, 7 x 7 grid
        tk = self.tokout(F.adaptive_avg_pool2d(last, GRID).flatten(2).transpose(1, 2))  # B x 16 x 384 (train-only: pool 7 -> 4)
        return self.out(c).reshape(-1), self.emb(c), tk, self.fut(c).view(-1, 2, TEACHER_DIM)


class V2Student(nn.Module):
    def __init__(self, name="fastvit_t12.apple_in1k", stack=2, pretrained=True, d=128, layers=2, tok_dim=64, spatial=True, joint=None):
        super().__init__()
        self.stack, self.joint, self.gc, self.enc_frozen = stack, joint, False, False
        self.cfg = dict(name=name, d=d, layers=layers, tok_dim=tok_dim, spatial=spatial, joint=joint)
        if joint:
            self.encoder = JointEncoder(name, stack, pretrained, joint)
            self.head = JointHead(self.encoder.fdim, d, layers, T=FRAMES if joint == "mid" else FRAMES // 2)
        else:
            self.encoder = V2Encoder(name, stack, pretrained, tok_dim)
            self.head = V2Head(self.encoder.fdim, tok_dim, d, layers, spatial=spatial)

    def stacks(self, frames):
        """B x (L+1) x H x W x 3 -> (B*L) x 3*stack x H x W; frame k stacked with k-1 (same as FS.FastViTStudent.stacks)."""
        x = frames.float().permute(0, 1, 4, 2, 3)
        L = x.shape[1] - (self.stack - 1)
        parts = [x[:, self.stack - 1 :]] + [x[:, self.stack - 1 - k : self.stack - 1 - k + L] for k in range(1, self.stack)]
        return torch.cat(parts, 2).flatten(0, 1)

    def encode(self, frames, ends=None):
        """frames B x (L+1) x H x W x 3. joint=early encodes only every second stack (the tubelets whose parity matches `ends`, which all
        share one parity); features are then compact: slot j = seq frame par + 1 + 2j."""
        B = frames.shape[0]
        x = self.stacks(frames)
        if self.joint == "early":
            L = x.shape[0] // B
            par = int(ends[0, 0] - 1) % 2
            x = x.view(B, L, *x.shape[1:])[:, par::2].flatten(0, 1)
        x = x.contiguous(memory_format=torch.channels_last)
        if self.enc_frozen:
            with torch.no_grad():  # frozen encoder: no activations kept, ~3x faster, tiny memory
                g, t = self.encoder(x)
        elif self.gc and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            outs = [checkpoint(self.encoder, c, use_reentrant=False) for c in x.split(48)]
            g, t = torch.cat([o[0] for o in outs]), torch.cat([o[1] for o in outs])
        else:
            g, t = self.encoder(x)
        return g.view(B, -1, g.shape[-1]), t.view(B, -1, *t.shape[1:])

    def gather(self, glob, tok, ends):
        """ends: B x W long (seq frame index e, 16 <= e <= L) -> (B*W) x T windows of features."""
        B, W = ends.shape
        ar = torch.arange(FRAMES, device=ends.device)
        if self.joint == "early":
            par = int(ends[0, 0] - 1) % 2
            idx = (ends.unsqueeze(-1) - 1 - 2 * (FRAMES // 2 - 1) + 2 * ar[: FRAMES // 2] - par) // 2  # 8 tubelets ending at seq frame e
        else:
            idx = ends.unsqueeze(-1) - 16 + ar  # feats[e-16 : e]
        b = torch.arange(B, device=ends.device).view(B, 1, 1)
        return glob[b, idx].flatten(0, 1), tok[b, idx].flatten(0, 1)

    def forward(self, frames):  # B x 17 x H x W x 3 -> B logits (newest window)
        e = torch.full((frames.shape[0], 1), frames.shape[1] - 1, device=frames.device)
        g, t = self.encode(frames, e)
        G, T = self.gather(g, t, e)
        return self.head(G, T)

    def groups(self, lr, head_lr, decay=0.8, weight_decay=0.05):
        out = {}
        for name, p in self.named_parameters():
            if name.startswith("head.") or name.startswith("encoder.tokconv"):
                lr_p, key = head_lr, "head"
            else:
                n = name[len("encoder.enc.backbone.") :]
                layer = 0 if n.startswith("stem") else int(n.split(".")[1]) + 1 if n.startswith("stages.") else 5
                lr_p, key = lr * decay ** (5 - layer), layer
            wd = 0.0 if p.ndim == 1 else weight_decay
            g = out.setdefault((key, wd), dict(params=[], lr=lr_p, weight_decay=wd))
            g["params"].append(p)
        return list(out.values())


def save_v2(model, path, **extra):
    tmp = str(path) + ".tmp"
    torch.save(dict(model=model.state_dict(), stack=model.stack, cfg=model.cfg, v2=True, **extra), tmp)
    import os

    os.replace(tmp, path)


def load_v2(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = V2Student(stack=ck["stack"], pretrained=False, **ck["cfg"])
    m.load_state_dict(ck["model"])
    return m.to(device).eval()


def cost_report(model):
    """params and GFLOPs (2 per MAC) per NEW frame at steady state. v2 / joint=mid: the per-frame encoder once + the head once per window.
    joint=early: one new tubelet (stack of 2 frames) per frame step through the whole FastViT + the joint blocks (the other parity's tubelets are cached)."""
    dev = next(model.parameters()).device
    x = torch.zeros(1, 3 * model.stack, 224, 224, device=dev)
    ge = FS.gflops(model.encoder, x)
    T = model.head.T if model.joint else FRAMES
    if model.joint:
        g, t = torch.zeros(1, T, model.encoder.fdim, device=dev), torch.zeros(1, T, 49, model.encoder.fdim, device=dev)
    else:
        g, t = torch.zeros(1, FRAMES, model.encoder.fdim, device=dev), torch.zeros(1, FRAMES, 16, model.cfg["tok_dim"], device=dev)
    gh = FS.gflops(model.head, g, t)
    aux = sum(FS.count_params(getattr(model.head, k)) for k in ("emb", "tokout", "fut"))
    pe, ph = FS.count_params(model.encoder), FS.count_params(model.head) - aux
    return dict(params_encoder_M=pe / 1e6, params_head_M=ph / 1e6, gflops_encoder=ge, gflops_head=gh, gflops_per_frame=ge + gh)
