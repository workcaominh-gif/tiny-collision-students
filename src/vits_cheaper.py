"""Zero-shot cost sweep of A+ (VideoMAEv2 ViT-S) on the official Nexar test: lower resolution / fewer frames.
Position embedding is a FIXED sinusoid table (not in the checkpoint). Resolution/frames change the token grid, so the A+ table
(8 x 14 x 14 x 384, as built for 1568 tokens) is resampled: temporal linear (or slice of the last tubelets for 'last N'), spatial bicubic."""
import json, sys, time, argparse
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fcw_student as S
import fastvit_official_test as O
CK = "ckpt/versionAplus_final.pt"
OUT = Path("results/vits_cheaper")

def build():
    m = S.Student(None, code_dir=O.VENDOR)
    m.load_state_dict(torch.load(CK, map_location="cpu", weights_only=False), strict=True)
    return m.eval()

def make_pos(base, T, g, mode):
    D = base.shape[-1]
    b = base.view(8, 14, 14, D)
    if mode == "last":            # keep temporal positions of the last T tubelets
        b = b[8 - T:]
    elif T != 8:                  # linear temporal resample
        b = F.interpolate(b.permute(1, 2, 3, 0).reshape(1, 14 * 14 * D, 8), size=T, mode="linear", align_corners=False)
        b = b.reshape(14, 14, D, T).permute(3, 0, 1, 2)
    if g != 14:
        b = F.interpolate(b.permute(0, 3, 1, 2), size=(g, g), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
    return b.reshape(1, T * g * g, D).contiguous()

def configure(m, base, size, frames, tmode, pmode="interp"):
    g, T = size // 16, frames // 2
    n = m.net
    n.patch_embed.img_size = (size, size)
    n.pos_embed = make_pos(base, T, g, tmode) if pmode == "interp" else S_sin(T * g * g)
    return T * g * g

def S_sin(n):
    import modeling_finetune as M
    return M.get_sinusoid_encoding_table(n, 384)

def sel(arr, frames, tmode):
    n = len(arr)
    if tmode == "last": idx = [n - frames + j for j in range(frames)]
    else: idx = [n - 1 - 2 * (frames - 1 - j) for j in range(frames)]  # every 2nd frame ending at last
    return arr[idx]

def run(m, clips, size, frames, tmode, dev, batch=16):
    out = {}
    for s in range(0, len(clips), batch):
        part = clips[s:s + batch]
        x = torch.from_numpy(np.stack([sel(np.load(c["array"], mmap_mode="r"), frames, tmode) for c in part])).to(dev)
        x = S.prep(x)  # B,3,T,224,224
        if size != 224:
            B, C, T, H, W = x.shape
            x = F.interpolate(x.cpu().reshape(B, C * T, H, W), size=(size, size), mode="area").reshape(B, C, T, size, size).to(dev)
        with torch.no_grad():
            r = torch.sigmoid(m(x).float()).cpu().numpy()
        for c, v in zip(part, r): out[c["id"]] = float(v)
    return out

def gmacs(m, size, frames):
    from torch.utils.flop_counter import FlopCounterMode
    mc = m.cpu()
    x = torch.zeros(1, 3, frames, size, size)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        mc(x)
    return fc.get_total_flops() / 2 / 1e9

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    dev = torch.device("mps"); torch.set_num_threads(8)
    clips = S.load_cache("data/cache224", "test-public") + S.load_cache("data/cache224", "test-private")
    if a.limit: clips = clips[:a.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    m = build()
    base = S.get_sin = None
    import modeling_finetune as M
    base = M.get_sinusoid_encoding_table(1568, 384)
    cfgs = [("224x16", 224, 16, "last", "interp"),
            ("192x16", 192, 16, "last", "interp"), ("160x16", 160, 16, "last", "interp"),
            ("128x16", 128, 16, "last", "interp"), ("112x16", 112, 16, "last", "interp"),
            ("224x8_last", 224, 8, "last", "interp"), ("224x8_every2", 224, 8, "every2", "interp"),
            ("160x8_last", 160, 8, "last", "interp"), ("160x8_every2", 160, 8, "every2", "interp"),
            ("128x8_last", 128, 8, "last", "interp"), ("128x8_every2", 128, 8, "every2", "interp"),
            ("160x16_regenSin", 160, 16, "last", "regen"), ("160x8_every2_regenSin", 160, 8, "every2", "regen")]
    for name, size, fr, tm, pm in cfgs:
        if a.only and name not in a.only.split(","): continue
        if (OUT / f"{name}.json").exists() and not a.limit: continue
        t0 = time.time(); m.cpu()
        tok = configure(m, base, size, fr, tm, pm)
        gm = gmacs(m, size, fr)
        m.to(dev)
        sc = run(m, clips, size, fr, tm, dev)
        res = dict(name=name, size=size, frames=fr, tmode=tm, pos=pm, tokens=tok, gmacs=gm, official=S.official(sc, O.SOL), per_group=O.groups_ap(sc, boots=20))
        if not a.limit: (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
        print(name, tok, round(gm, 1), {k: round(v, 4) for k, v in res["official"].items() if "mAP" in k}, {u: {g: round(v, 3) for g, v in res["per_group"][u]["groups"].items()} for u in ("Public", "Private")}, f"{time.time()-t0:.0f}s", flush=True)
