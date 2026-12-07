"""R3 "AplusVN_probe": the kd_vn recipe (vn_finetune.py) from the A+ checkpoint, with
  (1) real BADAS-Open teacher targets on the Vietnamese windows instead of the 0.995 / 0.005 stand-ins, with per-class
      ceilings (normal <= 0.2, near-miss <= 0.6 with soft hard-label 0.6, crash as is);
  (2) an attentive-probe head (one learned query, multi-head cross attention over the 1568 spatio-temporal tokens, then
      LayerNorm + MLP) instead of mean pooling + linear, trained at 10x the backbone lr;
  (3) attention distillation: KL(BADAS probe attention resampled to 14x14 || student probe attention).
Everything else is kd_vn: 6 epochs, lr 5e-5, batch 8, warm-up 1, LLRD 0.75, alpha 0.6, T 4, label rule of fcw_student._plan,
near-miss positive, min confidence 0.5, epoch kept = best mean(Nexar val mAP, VN val mAP).
Box script (torch). Subcommands: teacher | train | eval.
"""
import argparse, json, math, os, random, sys, time
from pathlib import Path
import numpy as np

R = Path("work/ramp")
sys.path[:0] = [str(R / "code")]
CODE = str(R / "code")
NEXAR_CACHE, VN_CACHE = str(R / "clips224"), str(R / "vn224")
VN_DIR = "data/vn-finetune"
ATTN_DIR = R / "badas_attn"
CEIL = {"normal": 0.2, "near_miss": 0.6, "crash": 1.0}
NM_HARD = 0.6
NORMAL_STANDIN = None  # R3b: VN normal windows get this teacher target (0.005, as kd_vn) instead of min(BADAS, 0.2)
HARDNEG = {}  # R3b: {(id,index,end): loss weight}
TEMP = 2.0


def status(**kw):
    f = R / "status.json"
    d = json.loads(f.read_text()) if f.exists() else {}
    d.update(kw, updated=time.time())
    f.write_text(json.dumps(d))


# ----------------------------------------------------------------------------- BADAS teacher pass

def load_teacher(dev):
    sys.path.insert(0, str(R / "badas_open" / "src"))
    from models.vjepa import VJEPAModel
    t = VJEPAModel(model_name="facebook/vjepa2-vitl-fpc16-256-ssv2", checkpoint_path=str(R / "badas_open/weights/badas_open.pth"),
                   frame_count=16, img_size=224, target_fps=8.0, use_sliding_window=False)
    t.load()
    return t.model.eval()


def teacher_prep(x, dev):  # uint8 B x 16 x 224 x 224 x 3 -> B x 16 x 3 x 256 x 256 (BADAS processor: resize 292, centre crop 256)
    import torch, torch.nn.functional as F
    M = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 1, 3, 1, 1)
    Sd = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 1, 3, 1, 1)
    b, t = x.shape[:2]
    x = x.permute(0, 1, 4, 2, 3).reshape(b * t, 3, 224, 224).float() / 255
    x = F.interpolate(x, size=(292, 292), mode="bilinear", antialias=True, align_corners=False)[:, :, 18:274, 18:274]
    return (x.reshape(b, t, 3, 256, 256) - M) / Sd


def hook_teacher(tnet):
    """BADAS-Open has NO query-token probe: backbone (V-JEPA2 ViT-L, 2048 present tokens + 512 tokens predicted by its V-JEPA2 predictor) -> temporal_processor = AttentionProcessor
    (nn.MultiheadAttention self-attention over all 2560 tokens, then LayerNorm, then mean over tokens) -> MLPHead -> 2 logits.
    The map we keep is the attention each token RECEIVES (column mean of the head-averaged 2560x2560 self-attention, present tokens only, i.e.
    the weight of that token's value in the pooled vector), averaged over the 8 time steps -> 16x16."""
    cap = {}
    tnet.temporal_processor.attention.register_forward_hook(lambda m, i, o: cap.__setitem__("w", o[1].detach()))
    return cap


def teacher_batch(tnet, cap, x, dev):
    import torch
    with torch.no_grad(), torch.autocast("cuda"):
        z = tnet(teacher_prep(torch.from_numpy(x).to(dev), dev)).float()
    w = cap["w"].float()  # B x 2048 x 2048 (query x key), heads averaged
    assert w.shape[1] == w.shape[2] == 2560, w.shape  # 2048 present tokens + 512 predicted-future tokens (use_future_prediction)
    cm = w.mean(1)
    cap["future_mass"] = (cm[:, 2048:].sum(1) / cm.sum(1)).cpu().numpy()
    col = cm[:, :2048].reshape(len(x), 8, 16, 16).mean(1)
    return torch.softmax(z / TEMP, 1)[:, 1].cpu().numpy(), z.cpu().numpy(), col.cpu().numpy()


def check(args):
    """~20 VN windows: map statistics, 3 overlays in work/ramp/attn_check."""
    import torch, cv2
    import fcw_student as S
    import vn_finetune as vf
    dev = torch.device("cuda")
    tnet = load_teacher(dev); cap = hook_teacher(tnet)
    vn = vf.attach(S.load_cache(VN_CACHE, "vn"), vf.read_manifest(VN_DIR))
    pick = [c for c in vn if c["cls"] == "crash"][:5] + [c for c in vn if c["cls"] == "near_miss"][:5] + [c for c in vn if c["cls"] == "normal"][:2]
    items = [(c, e) for c in pick for e in (c["frames"] - 1, c["frames"] - 9)]
    x = np.stack([S._window(np.load(c["array"], mmap_mode="r"), e) for c, e in items])
    p, z, m = teacher_batch(tnet, cap, x, dev)
    out = R / "attn_check"; out.mkdir(exist_ok=True)
    for i, (c, e) in enumerate(items):
        mm = m[i] / m[i].sum()
        print(f"{c['id']} {c['cls']} end {e} p={p[i]:.3f} map max/uniform={mm.max() * 256:.2f} entropy/ln256={-(mm * np.log(mm + 1e-12)).sum() / math.log(256):.3f} peak(row,col)={np.unravel_index(mm.argmax(), mm.shape)} future_token_share={cap['future_mass'][i]:.2f}", flush=True)
    for i in (0, 2, 12):
        c, e = items[i]
        fr = np.asarray(np.load(c["array"], mmap_mode="r")[e])[:, :, ::-1].copy()
        a14 = attn_to_14(m[i]); h = cv2.resize(a14 / a14.max(), (224, 224), interpolation=cv2.INTER_CUBIC).clip(0, 1)
        heat = cv2.applyColorMap((h * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cv2.imwrite(str(out / f"{i:02d}_{c['cls']}_{c['id']}_p{p[i]:.2f}.png"), cv2.resize(np.hstack([fr, cv2.addWeighted(fr, 0.5, heat, 0.5, 0)]), None, fx=2, fy=2))
    print("CHECK DONE")


def teacher(args):
    import torch
    import fcw_student as S
    import vn_finetune as vf
    dev = torch.device("cuda")
    tnet = load_teacher(dev)
    cap = hook_teacher(tnet)
    manifest = vf.read_manifest(VN_DIR)
    vn = vf.attach(S.load_cache(VN_CACHE, "vn"), manifest)
    ATTN_DIR.mkdir(exist_ok=True)
    items = []
    for c in vn:
        stride = 1 if (c["cls"] != "normal" or c["part"] == "train") else 2
        items += [(c, e) for e in range(c["frames"] - 1, S.FRAMES - 2, -stride)]
    if args.nexar:  # Nexar train windows: the same stride-2 windows teacher_soft_train.json covers
        nx = S.load_cache(NEXAR_CACHE, "train")
        items += [(c, e) for c in nx for e in range(c["frames"] - 1, S.FRAMES - 2, -2)]
    out_f = R / "teacher_vn.npz"
    n = len(items)
    P = np.zeros(n, np.float32); A = np.zeros((n, 16, 16), np.float16); Z = np.zeros((n, 2), np.float32)
    t0, B, arrays = time.time(), 16, {}
    status(step="teacher", teacher_total=n, teacher_done=0, teacher_t0=t0)
    for s in range(0, n, B):
        part = items[s:s + B]
        x = np.stack([S._window(arrays.setdefault(c["array"], np.load(c["array"], mmap_mode="r")), e) for c, e in part])
        pr, z, m = teacher_batch(tnet, cap, x, dev)
        P[s:s + len(part)] = pr; Z[s:s + len(part)] = z; A[s:s + len(part)] = m.astype(np.float16)
        if (s // B) % 50 == 0:
            status(teacher_done=s + len(part))
            print(f"teacher {s + len(part)}/{n} {(time.time() - t0) / 60:.1f} min", flush=True)
    keys = [f"{c['id']}|{c['index']}|{e}" for c, e in items]
    np.savez(out_f, keys=np.array(keys), p=P, attn=A, z=Z)
    status(teacher_done=n, teacher_finished=True)
    print("TEACHER DONE", n, flush=True)


# ----------------------------------------------------------------------------- student with attentive probe

def make_model(init, dev, code_dir=CODE):
    import torch, torch.nn as nn, torch.nn.functional as F
    import fcw_student as S

    class Probe(nn.Module):
        def __init__(self, d=384, h=192, heads=4):
            super().__init__()
            self.heads, self.dh = heads, h // heads
            self.ln = nn.LayerNorm(d)
            self.k, self.v = nn.Linear(d, h), nn.Linear(d, h)
            self.q = nn.Parameter(torch.randn(heads, self.dh) * 0.02)
            self.out_ln = nn.LayerNorm(h)
            self.mlp = nn.Sequential(nn.Linear(h, 96), nn.GELU(), nn.Linear(96, 1))

        def forward(self, tok):  # B x 1568 x 384 -> logit B, attn B x 8 x 14 x 14 (heads averaged)
            t = self.ln(tok)  # static shapes (1568 tokens) so the graph traces for Core ML
            k = self.k(t).view(-1, 1568, self.heads, self.dh)
            v = self.v(t).view(-1, 1568, self.heads, self.dh)
            a = torch.softmax(torch.einsum("hd,bnhd->bhn", self.q, k) / math.sqrt(self.dh), dim=-1)
            o = torch.einsum("bhn,bnhd->bhd", a, v).reshape(-1, self.heads * self.dh)
            return self.mlp(self.out_ln(o)).reshape(-1), a.mean(1).reshape(-1, 8, 14, 14)

    class HeatHead(nn.Module):
        """Collision heatmap head (R3b): time-averaged 14x14x384 patch tokens -> 2 x (3x3 conv 384->128, GELU) -> 1x1 -> per-cell SIGMOID
        (14x14 independent probabilities, so calm scenes can be all ~0)."""
        def __init__(self, d=384, h=128):
            super().__init__()
            self.c1, self.c2, self.c3 = nn.Conv2d(d, h, 3, padding=1), nn.Conv2d(h, h, 3, padding=1), nn.Conv2d(h, 1, 1)

        def forward(self, tok):  # B x 1568 x 384 -> B x 14 x 14 in [0, 1]
            x = tok.reshape(-1, 8, 14, 14, 384).mean(1).permute(0, 3, 1, 2)
            x = F.gelu(self.c1(x)); x = F.gelu(self.c2(x))
            return torch.sigmoid(self.c3(x)).reshape(-1, 14, 14)

    class ProbeStudent(nn.Module):
        def __init__(self):
            super().__init__()
            base = S.Student(None, code_dir=code_dir)
            self.net = base.net
            self.probe = Probe()
            self.heat_head = HeatHead()

        def tokens(self, x):
            n = self.net
            B = x.size(0)
            x = n.patch_embed(x)
            if n.pos_embed is not None:
                x = x + n.pos_embed.expand(B, -1, -1).type_as(x).to(x.device).clone().detach()
            x = n.pos_drop(x)
            import torch.utils.checkpoint as cp
            for blk in n.blocks:
                x = cp.checkpoint(blk, x) if (n.with_cp and self.training) else blk(x)
            return x

        def forward_attn(self, x):
            return self.probe(self.tokens(x))

        def forward_all(self, x):  # logit, probe attention (B,8,14,14), heat head map (B,14,14); the heat head never sends gradients into the backbone
            tok = self.tokens(x)
            z, a = self.probe(tok)
            return z, a, self.heat_head(tok.detach())

        def forward(self, x):
            return self.forward_attn(x)[0]

    m = ProbeStudent()
    if init:
        sd = torch.load(init, map_location="cpu")
        own = m.net.state_dict()
        keep = {k[4:]: v for k, v in sd.items() if k.startswith("net.") and k[4:] in own and v.shape == own[k[4:]].shape}
        m.net.load_state_dict(keep, strict=False)
        print("backbone tensors loaded from init:", len(keep), "of", len(own), flush=True)
    m.net.with_cp = True
    return m.to(dev)


def param_groups(model, lr, head_mult=10.0, decay=0.75, weight_decay=0.05):
    """Backbone: LLRD as Student.groups; probe head: lr * head_mult, no decay below it."""
    depth = len(model.net.blocks) + 1
    out = {}
    for name, p in model.net.named_parameters():
        if name.startswith(("head.", "fc_norm.")) or not p.requires_grad:
            continue
        layer = 0 if name.startswith(("patch_embed", "pos_embed", "cls_token")) else int(name.split(".")[1]) + 1 if name.startswith("blocks.") else depth
        wd = 0.0 if p.ndim == 1 else weight_decay
        g = out.setdefault((layer, wd), dict(params=[], lr=lr * decay ** (depth - layer), weight_decay=wd))
        g["params"].append(p)
    groups = list(out.values())
    for wd, ps in ((0.0, [p for p in model.probe.parameters() if p.ndim == 1]), (weight_decay, [p for p in model.probe.parameters() if p.ndim > 1])):
        groups.append(dict(params=ps, lr=lr * head_mult, weight_decay=wd))
    return groups


# ----------------------------------------------------------------------------- targets

def attn_to_14(a16):
    """BADAS 16x16 map over the centre crop (256 of the 292-px resized square) -> 14x14 map over the whole squashed frame."""
    import torch, torch.nn.functional as F
    a = torch.as_tensor(np.asarray(a16, np.float32)).clamp_min(0)[None, None]
    inner = F.interpolate(a, size=(98, 98), mode="bilinear", align_corners=False)
    canvas = torch.zeros(1, 1, 112, 112)
    canvas[:, :, 7:105, 7:105] = inner
    m = F.adaptive_avg_pool2d(canvas, 14)[0, 0]
    return (m / m.sum().clamp_min(1e-9)).numpy().astype(np.float32)


MASKS, EVENT = {}, {}


def load_masks(path):
    """R4 hook: work/ramp/hazard_masks.npz via work/hz/hazard_masks.py (load, mask_at; mask already dilated by 1 cell).
    Its t1/t2 are seconds from the start of the VN source clip file; our windows carry times relative to the event, so
    t_abs = event_time (manifest) + clip["times"][e]."""
    sys.path.insert(0, "work/hz")
    from hazard_masks import load
    MASKS.update(load(path))
    import vn_finetune as vf
    EVENT.update({m["clip"]: float(m["event_time"]) for m in vf.read_manifest(VN_DIR) if m["class"] != "normal"})
    return len(MASKS)


def hazard_mask(clip_id, t_rel):
    from hazard_masks import mask_at
    if clip_id not in EVENT:
        return None
    m = mask_at(MASKS, clip_id, EVENT[clip_id] + t_rel)
    return None if m is None else m.astype(np.float32)


def build_targets(S, vf, plan_clips, tdata, soft_nexar, log):
    """returns run_soft {(id,index,e): teacher used}, hard {(id,index,e): hard target override}, attn {(id,index,e): 14x14}, rows"""
    keys = tdata["keys"]; P = tdata["p"]; A = tdata["attn"]
    idx = {}
    for i, k in enumerate(keys):
        a, b, c = k.split("|"); idx[(a, int(b), int(c))] = i
    run_soft = dict(soft_nexar); hard = {}; attn = {}; rows = []
    cov = dict(vn_windows=0, vn_hit=0, vn_neighbour=0, vn_miss=0, no_window_badas_gt_0_5=0)
    for c, ends, y, d in S._plan(plan_clips):
        for e in ends:
            k = (c["id"], c["index"], e)
            i = idx.get(k)
            if c.get("vn"):
                cls = c["cls"]; cov["vn_windows"] += 1
                if i is not None: cov["vn_hit"] += 1
                if i is None:  # odd-offset normal window with no teacher value: nearest scored neighbour
                    for dd in (1, -1):
                        i = idx.get((c["id"], c["index"], e + dd))
                        if i is not None: cov["vn_neighbour"] += 1; break
                    else: cov["vn_miss"] += 1
                raw = float(P[i]) if i is not None else (0.995 if y else 0.005)
                used = min(raw, CEIL[cls])
                if y == 0.0:  # kd_vn rule: the stand-in 0.005 on every "no" window of every VN class; BADAS values only on "yes" windows
                    if raw > 0.5 and cls != "normal": cov["no_window_badas_gt_0_5"] += 1
                    used = 0.005
                run_soft[k] = used
                h = NM_HARD if (cls == "near_miss" and y == 1.0) else y
                if h != y: hard[k] = h
                rows.append(dict(clip=c["id"], cls=cls, part=c.get("part"), end_frame=e, t=float(c["times"][e]), hard=h, teacher_raw=raw, teacher_used=used))
            if i is not None:
                a14 = attn_to_14(A[i])
                if MASKS and c.get("vn") and y == 1.0:
                    hm = hazard_mask(c["id"], float(c["times"][e]))
                    if hm is not None:
                        a14 = a14 * hm + 0.05; a14 = (a14 / a14.sum()).astype(np.float32)
                attn[k] = a14
    log(f"targets: soft {len(run_soft)} | VN rows {len(rows)} | hard overrides {len(hard)} | attention maps {len(attn)} | coverage {cov}")
    if cov["vn_windows"]:
        rate_ = (cov["vn_hit"] + cov["vn_neighbour"]) / cov["vn_windows"]
        assert rate_ > 0.99, f"VN teacher coverage too low: {rate_:.4f} {cov}"
    return run_soft, hard, attn, rows


# ----------------------------------------------------------------------------- training (fcw_student.train_student + probe + attention loss)

def train(args):
    import torch, torch.nn as nn, torch.nn.functional as F
    import fcw_student as S
    import vn_finetune as vf
    dev = torch.device("cuda")
    out = R / "out_kd"; out.mkdir(exist_ok=True)
    lf = open(out / f"{args.name}.log", "a")
    global CEIL, NM_HARD, NORMAL_STANDIN
    if args.variant == "r3b":
        CEIL = {"normal": 0.2, "near_miss": 0.7, "crash": 1.0}; NM_HARD = 0.7; NORMAL_STANDIN = 0.005
        hn = json.load(open(args.hardneg)) if args.hardneg and Path(args.hardneg).exists() else {}
        HARDNEG.update({(k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])): args.hardneg_w for k in hn})

    def log(s):
        line = f"{time.strftime('%H:%M:%S')} {s}"; print(line, flush=True); lf.write(line + "\n"); lf.flush()

    manifest = vf.read_manifest(VN_DIR)
    vn = vf.with_labels(vf.attach(S.load_cache(VN_CACHE, "vn"), manifest), "positive", 0.5)
    train_c, val_c, test_c = vf.parts(vn, "split"); vf.check_groups(train_c, val_c, test_c)
    ntr, nva = S.load_cache(NEXAR_CACHE, "train"), S.load_cache(NEXAR_CACHE, "val")
    if args.nexar_fraction < 1:
        ntr = [c for i, c in enumerate(ntr) if (i * 7919) % 1000 < 1000 * args.nexar_fraction]
    log(f"CONFIG {args.name} init={args.init} epochs={args.epochs} batch={args.batch} lr={args.lr} warmup=1 alpha=0.6 T=4 near_miss=positive "
        f"variant={args.variant} normal_standin={NORMAL_STANDIN} hardneg_windows={len(HARDNEG)} w={args.hardneg_w} ceilings={CEIL} nm_hard={NM_HARD} attn_w={args.attn_w} head_mult=10 nexar_fraction={args.nexar_fraction} FCW_ALERT=0")
    log(f"clips: VN train {len(train_c)} val {len(val_c)} test {len(test_c)} | Nexar train {len(ntr)} val {len(nva)}")
    soft = {(k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])): v for k, v in json.load(open("ckpt/teacher_soft_train.json")).items()}
    tdata = np.load(R / "teacher_vn.npz" if (R / "teacher_vn.npz").exists() else "ckpt/teacher_vn.npz")
    if args.masks: log(f"R4: hazard masks for {load_masks(args.masks)} clips ({args.masks})")
    clips = ntr + train_c
    run_soft, hard, attn, rows = build_targets(S, vf, clips, tdata, soft, log)
    nx_plan = [(c, ends) for c, ends, y, d in S._plan(ntr)]
    nx_clips_cov = sum(any((c["id"], c["index"], e) in soft for e in ends) for c, ends in nx_plan)
    nx_win = sum(len(ends) for _, ends in nx_plan); nx_win_cov = sum((c["id"], c["index"], e) in soft for c, ends in nx_plan for e in ends)
    log(f"Nexar teacher_soft coverage: plan entries with >=1 scored window {nx_clips_cov}/{len(nx_plan)} ({nx_clips_cov / max(len(nx_plan), 1):.4f}); candidate windows scored {nx_win_cov}/{nx_win} (stride-2 by design)")
    assert nx_clips_cov / max(len(nx_plan), 1) > 0.99, "Nexar ids/ends do not match teacher_soft_train.json"
    (R / "targets.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    # val windows of VN get targets too
    _, _, _, rows_v = build_targets(S, vf, val_c + test_c, tdata, {}, log)
    with open(R / "targets.jsonl", "a") as f:
        f.write("\n" + "\n".join(json.dumps(r) for r in rows_v))
    model = make_model(args.init, dev)
    log(f"probe params: {sum(p.numel() for p in model.probe.parameters())}")

    base_val = S.validate
    ep = [0]

    def validate(m, cl, device):
        ep[0] += 1
        nx, v = [c for c in cl if not c.get("vn")], [c for c in cl if c.get("vn")]
        a, b = base_val(m, nx, device), base_val(m, v, device)
        r = vf.combine_validation(a, b)
        log(f"VAL epoch {ep[0]} nexar_mAP {a['mAP']:.4f} vn_mAP {b['mAP']:.4f} vn_AUC {b['AUC']:.4f} sel {r['mAP']:.4f}")
        status(val=dict(status_get(), **{f"e{ep[0]}": dict(nexar=a["mAP"], vn=b["mAP"], vn_auc=b["AUC"], sel=r["mAP"])}))
        return r

    def status_get():
        f = R / "status.json"
        return (json.loads(f.read_text()).get("val") or {}) if f.exists() else {}

    val_clips = nva + val_c
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    plan = S._plan(clips)
    plan = [(c, ends, y, d) for c, ends, y, d in plan]  # no dropping of windows the teacher did not score (VN fully covered)
    nex_only = lambda c, e: (c["id"], c["index"], e) in soft
    plan = [(c, ([e for e in ends if nex_only(c, e)] or ends) if not c.get("vn") else ends, y, d) for c, ends, y, d in plan]
    arrays = {c["array"]: np.load(c["array"], mmap_mode="r") for c in clips}
    opt = torch.optim.AdamW(param_groups(model, args.lr))
    steps_epoch = math.ceil(sum(p[3] for p in plan) / args.batch); total = args.epochs * steps_epoch
    peak = [g["lr"] for g in opt.param_groups]
    scaler = torch.amp.GradScaler()
    best, step, started = {"score": -1.0, "epoch": 0}, 0, time.time()
    seen = {"nexar": 0, "vn": 0, "attn_windows": 0}
    status(step="train", train_total=total, train_step=0, train_t0=started, epochs=args.epochs, steps_epoch=steps_epoch, name=args.name)
    weights, done = out / f"{args.name}.pt", out / f"{args.name}.json"
    alpha, temperature = 0.6, 4.0
    for epoch in range(args.epochs):
        model.train()
        def draw(c, ends):
            if HARDNEG and c.get("vn") and c["cls"] == "normal":
                hard_ends = [e for e in ends if (c["id"], c["index"], e) in HARDNEG]
                if hard_ends and random.random() < 0.5: return random.choice(hard_ends)
            return random.choice(ends)
        samples = [(c, draw(c, ends), y) for c, ends, y, d in plan for _ in range(d)]
        random.shuffle(samples)
        running = 0.0; run_attn = 0.0; n_attn = 0
        for s in range(0, len(samples), args.batch):
            part = samples[s:s + args.batch]
            scale = ((step + 1) / (1 * steps_epoch) if step < steps_epoch else 0.5 * (1 + math.cos(math.pi * (step - steps_epoch) / max(1, total - steps_epoch))))
            for g, p in zip(opt.param_groups, peak): g["lr"] = p * max(scale, 0.01)
            x = torch.from_numpy(np.stack([S._window(arrays[c["array"]], e) for c, e, _ in part])).to(dev)
            y = torch.tensor([hard.get((c["id"], c["index"], e), v) for c, e, v in part], device=dev)
            with torch.autocast("cuda"):
                fl = torch.rand(len(part), device=dev) < 0.5  # mirror the clip HERE (not in S.prep) so the attention target can be mirrored with it
                xf = torch.where(fl.view(-1, 1, 1, 1, 1), x.flip(3), x)
                xn = S.photometric(xf.float() / 255)
                z, a = model.forward_attn(((xn - S.MEAN.to(dev)) / S.STD.to(dev)).permute(0, 4, 1, 2, 3))
                z = z.float()
                wts = torch.tensor([HARDNEG.get((c["id"], c["index"], e), 1.0) for c, e, _ in part], device=dev)
                per = F.binary_cross_entropy_with_logits(z, y, reduction="none")
                if step < 0.75 * total:
                    p_t = torch.tensor([run_soft.get((c["id"], c["index"], e), v) for c, e, v in part], device=dev).clamp(1e-4, 1 - 1e-4)
                    z_t = torch.log(p_t) - torch.log1p(-p_t)
                    q_t, q_s = torch.sigmoid(z_t / temperature), torch.sigmoid(z / temperature)
                    kl = q_t * (torch.log(q_t) - torch.log(q_s.clamp(1e-6))) + (1 - q_t) * (torch.log1p(-q_t) - torch.log((1 - q_s).clamp(1e-6)))
                    per = (1 - alpha) * per + alpha * temperature ** 2 * kl
                loss = (wts * per).mean()
                if args.attn_w > 0:
                    tg = [(i, attn.get((c["id"], c["index"], e))) for i, (c, e, _) in enumerate(part)]
                    tg = [(i, t) for i, t in tg if t is not None]
                    if tg:
                        T = torch.from_numpy(np.stack([t for _, t in tg])).to(dev)
                        ti = torch.tensor([i for i, _ in tg], device=dev)
                        T = torch.where(fl[ti].view(-1, 1, 1), T.flip(-1), T).reshape(len(tg), -1)
                        A = a.float().mean(1)[[i for i, _ in tg]].reshape(len(tg), -1)
                        A = A / A.sum(1, keepdim=True).clamp_min(1e-9)
                        al = (T * (torch.log(T.clamp_min(1e-8)) - torch.log(A.clamp_min(1e-8)))).sum(1).mean()
                        loss = loss + args.attn_w * al
                        run_attn += al.item() * len(tg); n_attn += len(tg)
            for c, e, _ in part: seen["vn" if c.get("vn") else "nexar"] += 1
            seen["attn_windows"] += n_attn if False else 0
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            running += loss.item() * len(part); step += 1
            if step % 50 == 0:
                sps = (time.time() - started) / step
                status(train_step=step, loss=running / (s + len(part)), attn_kl=run_attn / max(n_attn, 1), s_per_step=sps, epoch=epoch + 1, seen=seen)
                if step % 200 == 0: log(f"TRAIN epoch {epoch + 1}/{args.epochs} step {step}/{total} loss {running / (s + len(part)):.4f} attnKL {run_attn / max(n_attn, 1):.4f} {sps:.2f} s/step")
        S.validate = validate
        m = validate(model, val_clips, dev)
        S.validate = base_val
        log(f"{args.name} epoch {epoch + 1}/{args.epochs} loss {running / len(samples):.4f} attnKL {run_attn / max(n_attn, 1):.4f} val mAP {m['mAP']:.4f} AUC {m['AUC']:.4f} ({(time.time() - started) / 60:.1f} min)")
        if m["mAP"] > best["score"]:
            best.update(score=m["mAP"], epoch=epoch + 1, val=m); torch.save(model.state_dict(), weights)
    best["minutes"] = round((time.time() - started) / 60, 1)
    done.write_text(json.dumps(best))
    log(f"{args.name}: best epoch {best['epoch']} sel {best['score']:.4f}")
    status(step="train_done")


# ----------------------------------------------------------------------------- evaluation

def load_plain(path, dev):
    import torch
    import fcw_student as S
    m = S.Student(None, code_dir=CODE); m.load_state_dict(torch.load(path, map_location="cpu")); return m.to(dev).eval()


def load_probe(path, dev):
    import torch
    m = make_model(None, dev); print("load_probe missing/unexpected:", m.load_state_dict(torch.load(path, map_location="cpu"), strict=False)); return m.eval()


def fa_threshold_table(val_scores, vclips, budgets=(0.5, 1.0, 2.0), stride=2):
    """thresholds so that alerts/h on VN val normal driving <= budget (alert = rising crossing)."""
    normal = [c for c in vclips if c["cls"] == "normal" and c["id"] in val_scores]
    hours = sum(len(val_scores[c["id"]][1]) for c in normal) * stride / 8 / 3600
    grid = np.unique(np.r_[np.linspace(0.02, 0.98, 97), np.linspace(0.98, 0.9999, 40)])
    def rate(thr):
        n = 0
        for c in normal:
            ab = np.asarray(val_scores[c["id"]][1]) >= thr
            n += int(ab[0]) + int((ab[1:] & ~ab[:-1]).sum()) if len(ab) else 0
        return n / hours
    out = {}
    for b in budgets:
        ok = [t for t in grid if rate(t) <= b]
        out[b] = float(min(ok)) if ok else 1.0
    return out, hours


def event_recall(scores, clips, cls_set, thr):
    det, leads = [], []
    for c in clips:
        if c["cls"] in cls_set and c["id"] in scores:
            t, r = (np.asarray(v) for v in scores[c["id"]])
            hit = np.nonzero((r >= thr) & (t <= 0))[0]
            det.append(len(hit) > 0)
            if len(hit): leads.append(float(-t[hit[0]]))
    return dict(n=len(det), recall=float(np.mean(det)) if det else None, lead_median_s=float(np.median(leads)) if leads else None)


def jumpiness(scores, clips):
    ev = [c for c in clips if c["cls"] in ("crash", "near_miss") and c["id"] in scores]
    d50_90, jumps, n_reach = [], 0, 0
    for c in ev:
        t, r = (np.asarray(v) for v in scores[c["id"]])
        i5 = np.nonzero(r >= 0.5)[0]; i9 = np.nonzero(r >= 0.9)[0]
        if len(i5) and len(i9) and i9[0] >= i5[0]:
            d50_90.append(float(t[i9[0]] - t[i5[0]])); n_reach += 1
        j = False
        for i in range(len(r)):
            k = np.nonzero(t[i:] <= t[i] + 0.25 + 1e-6)[0]
            if r[i] < 0.3 and np.any(r[i:i + 1 + len(k)] > 0.9): j = True; break
        jumps += j
    normal = [c for c in clips if c["cls"] == "normal" and c["id"] in scores]
    w = np.concatenate([np.asarray(scores[c["id"]][1]) for c in normal]) if normal else np.zeros(1)
    return dict(events=len(ev), reach_09=n_reach, median_s_from_05_to_09=float(np.median(d50_90)) if d50_90 else None,
                share_jump_lt03_to_gt09_in_025s=jumps / max(len(ev), 1), normal_share_windows_gt09=float((w > 0.9).mean()))


def separation_peaks(scores, clips, level=0.9):
    out = {}
    for cls in ("near_miss", "crash"):
        pk = [float(np.max(scores[c["id"]][1])) for c in clips if c["cls"] == cls and c["id"] in scores]
        out[cls] = dict(n=len(pk), peak_below_level=float(np.mean([p < level for p in pk])) if pk else None, peak_median=float(np.median(pk)) if pk else None)
    return out


def gradmap(args):
    """BADAS-Open's own sharp map as a TRAINING target for the student's heat head: gradient x activation on the last-layer PRESENT patch tokens
    (d positive-class logit / d tokens * tokens, summed over channels, ReLU), averaged over the 8 time steps -> 16x16 (raw, float16).
    --which vn: all VN crash + near-miss clips, windows every 4th frame (0.5 s). --which nexar: Nexar train positive clips, windows within 1.5 s of the collision, every 4th frame."""
    import torch
    import fcw_student as S
    import vn_finetune as vf
    dev = torch.device("cuda")
    tnet = load_teacher(dev)
    for p in tnet.parameters(): p.requires_grad_(False)
    if args.which == "vn":
        clips = [c for c in vf.attach(S.load_cache(VN_CACHE, "vn"), vf.read_manifest(VN_DIR)) if c["cls"] != "normal"]
        items = [(c, e) for c in clips for e in range(c["frames"] - 1, S.FRAMES - 2, -4)]
    else:
        clips = [c for c in S.load_cache(NEXAR_CACHE, "train") if c["label"] == 1]
        items = [(c, e) for c in clips for e in range(c["frames"] - 1, S.FRAMES - 2, -4) if c["times"][e] >= -S.WINDOW]
    n = len(items); M = np.zeros((n, 16, 16), np.float16); arrays = {}; t0 = time.time(); B = 8
    status(step=f"gradmap_{args.which}", gm_total=n, gm_done=0, gm_t0=t0)
    def grad_forward(x):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            f = tnet._extract_video_features(teacher_prep(torch.from_numpy(x).to(dev), dev))
        f = f.detach().float().requires_grad_(True)
        h = f
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if tnet.has_predictor and tnet.use_future_prediction:
                h = tnet._combine_present_and_future(f, tnet._predict_future_features(f))
            z = tnet.classifier(tnet._apply_temporal_processing(h)).float()
        return f, z
    for s in range(0, n, B):
        part = items[s:s + B]
        x = np.stack([S._window(arrays.setdefault(c["array"], np.load(c["array"], mmap_mode="r")), e) for c, e in part])
        f, z = grad_forward(x)
        g, = torch.autograd.grad(z[:, 1].sum(), f)
        cam = torch.relu((g * f).sum(-1)).reshape(len(part), 8, 16, 16).mean(1)
        M[s:s + len(part)] = cam.detach().cpu().numpy().astype(np.float16)
        if (s // B) % 25 == 0:
            status(gm_done=s + len(part)); print(f"gradmap {s + len(part)}/{n} {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez(R / f"badas_gradmap_{args.which}.npz", keys=np.array([f"{c['id']}|{c['index']}|{e}" for c, e in items]), maps=M)
    status(gm_done=n, step=f"gradmap_{args.which}_done")
    if args.which == "vn":  # sanity: 20 spread windows, overlays + peak / entropy vs the pooler attention
        import cv2
        tdata = np.load(R / "teacher_vn.npz" if (R / "teacher_vn.npz").exists() else "ckpt/teacher_vn.npz"); idx = {k: i for i, k in enumerate(tdata["keys"])}
        res = Path(args.res_dir) / "heat_check"; res.mkdir(parents=True, exist_ok=True)
        def stats(m):
            m = m / max(m.sum(), 1e-12); return float(m.max() * m.size), float(-(m * np.log(m + 1e-12)).sum() / math.log(m.size))
        rows = []
        for k_i in np.linspace(0, n - 1, 20).astype(int):
            c, e = items[k_i]; g = M[k_i].astype(np.float32); ia = idx.get(f"{c['id']}|{c['index']}|{e}")
            sg = stats(g); sa = stats(np.asarray(tdata["attn"][ia], np.float32)) if ia is not None else (None, None)
            rows.append(dict(clip=c["id"], cls=c["cls"], end=e, gradmap_peak_over_uniform=round(sg[0], 2), gradmap_entropy=round(sg[1], 3),
                             pooler_peak_over_uniform=None if sa[0] is None else round(sa[0], 2), pooler_entropy=None if sa[1] is None else round(sa[1], 3)))
            if k_i in np.linspace(0, n - 1, 20).astype(int)[::2]:
                fr = np.asarray(arrays[c["array"]][e])[:, :, ::-1].copy(); g14 = attn_to_14(g)
                u = cv2.resize(g14 / max(g14.max(), 1e-12), (224, 224), interpolation=cv2.INTER_CUBIC).clip(0, 1)
                cv2.imwrite(str(res / f"badas_gradmap_{c['cls']}_{c['id']}_{e}.png"), cv2.resize(np.hstack([fr, cv2.addWeighted(fr, 0.5, cv2.applyColorMap((u * 255).astype(np.uint8), cv2.COLORMAP_JET), 0.5, 0)]), None, fx=2, fy=2))
        summ = {k: round(float(np.mean([r[k] for r in rows if r[k] is not None])), 3) for k in ("gradmap_peak_over_uniform", "gradmap_entropy", "pooler_peak_over_uniform", "pooler_entropy")}
        json.dump(dict(mean=summ, rows=rows), open(res / "badas_gradmap_stats.json", "w"), indent=1); print("GRADMAP STATS", summ, flush=True)
    print("GRADMAP DONE", args.which, n, flush=True)


def heat_stage(args):
    """R3b stage 2: train ONLY the heat head (everything else frozen, detached) to say where the hazard is, and to say NOTHING on calm scenes.
    Per-cell sigmoid; BCE (positive cells weighted) + soft dice on positive windows.
      positive windows : VN crash / near-miss clips from the danger start (alert label time_of_alert, else event - 1.5 s) to the event, and Nexar
                         positive windows within 1.5 s of the collision. target = BADAS gradmap14 (x dilated hazard mask where the VN clip has one), max = 1.
      zero windows     : the same VN clips more than 0.5 s before the danger start (0.5 s gap ignored), VN normal clips, Nexar windows >= 2.5 s before a
                         collision / normal Nexar clips. Weight 0.5; they make ~40 % of the windows drawn each epoch.
    Then: sharpness (share of map mass inside the dilated hazard box) on VN test positives in the danger window, quiet metric (mean of the max cell) on
    VN test normal clips / pre-danger windows, overlays across time."""
    import torch, torch.nn.functional as F
    import cv2
    import fcw_student as S
    import vn_finetune as vf
    dev = torch.device("cuda")
    out = R / "out_kd"; res = Path(args.res_dir); res.mkdir(parents=True, exist_ok=True); (res / "heat_check").mkdir(exist_ok=True)
    lf = open(out / f"{args.heat_name}.log", "a")
    def log(s_):
        line = f"{time.strftime('%H:%M:%S')} {s_}"; print(line, flush=True); lf.write(line + "\n"); lf.flush()
    manifest = vf.read_manifest(VN_DIR)
    ev_time = {m["clip"]: float(m["event_time"]) for m in manifest if m["class"] != "normal" and m["event_time"] not in ("", None)}
    alert = {}
    for l in open(Path(VN_DIR) / "alert_labels_2026-11-28.jsonl"):
        if l.strip():
            r_ = json.loads(l)
            ok_ = (r_.get("confidence") or 0) >= 0.35 and "visible_from_start" not in (r_.get("flags") or [])
            if r_.get("time_of_alert") is not None and r_["clip"] in ev_time and ok_: alert[r_["clip"]] = float(r_["time_of_alert"]) - ev_time[r_["clip"]]
    vn = vf.with_labels(vf.attach(S.load_cache(VN_CACHE, "vn"), manifest), "positive", 0.5)
    train_c, val_c, test_c = vf.parts(vn, "split")
    log(f"hazard masks: {load_masks(args.masks)} clips; alert-labelled VN clips: {len(alert)}")
    tdata = np.load(R / "teacher_vn.npz" if (R / "teacher_vn.npz").exists() else "ckpt/teacher_vn.npz")
    idx = {k: i for i, k in enumerate(tdata["keys"])}
    gm = {}
    for w in ("vn", "nexar"):
        f_ = R / f"badas_gradmap_{w}.npz"
        if f_.exists():
            z = np.load(f_)
            for k, m_ in zip(z["keys"], z["maps"]):
                a_, b_, c_ = k.split("|"); gm.setdefault((a_, int(b_)), []).append((int(c_), m_))
    for v in gm.values(): v.sort(key=lambda t: t[0])
    log(f"gradmaps for {len(gm)} clips")
    def gnear(c, e):
        L = gm.get((c["id"], c["index"]))
        if not L: return None
        j = min(L, key=lambda t: abs(t[0] - e)); return j[1] if abs(j[0] - e) <= 2 else None
    Z14 = np.zeros((14, 14), np.float32)
    def vn_windows(clips):
        pos, pre, zero = [], [], []
        for c in clips:
            ends = list(range(c["frames"] - 1, S.FRAMES - 2, -2))
            if c["cls"] == "normal":
                zero += [(c, e, Z14, Z14, None, "vn_normal") for e in ends[::2]]; continue
            d = min(alert.get(c["id"], -1.5), -0.25)
            for e in ends:
                t = float(c["times"][e])
                if t >= d:
                    g16 = gnear(c, e)
                    if g16 is None: continue
                    hm = hazard_mask(c["id"], t)
                    g14 = attn_to_14(g16); g14 = g14 / max(float(g14.max()), 1e-12)
                    tg = g14 * hm if hm is not None else g14
                    if float(tg.max()) < 0.05: tg = g14  # gradmap peak outside the labelled box: use the plain gradmap, never an all-zero positive
                    tg = (tg / max(float(tg.max()), 1e-12)).astype(np.float32)
                    pos.append((c, e, tg, hm if hm is not None else Z14, g14, "vn_pos"))
                elif t <= d - 0.5:
                    pre.append((c, e, Z14, Z14, None, "vn_pre"))
        return pos, pre, zero
    ptr, prt, ztr = vn_windows(train_c); pte, prte, zte = vn_windows(test_c)
    nx_pos, nx_neg = [], []
    if (R / "badas_gradmap_nexar.npz").exists():
        for c in S.load_cache(NEXAR_CACHE, "train"):
            for e in range(c["frames"] - 1, S.FRAMES - 2, -2):
                t = float(c["times"][e])
                if c["label"] == 1 and t >= -S.WINDOW:
                    g16 = gnear(c, e)
                    if g16 is None: continue
                    g14 = attn_to_14(g16); g14 = g14 / max(float(g14.max()), 1e-12)
                    nx_pos.append((c, e, g14.astype(np.float32), Z14, g14, "nx_pos"))
                elif (c["label"] == 1 and t <= -S.SAFE) or c["label"] == 0:
                    nx_neg.append((c, e, Z14, Z14, None, "nx_neg"))
    pos_all = ptr + nx_pos
    log(f"heat windows: positives VN {len(ptr)} (with hazard mask {sum(1 for w in ptr if w[3].sum() > 0)}) + Nexar {len(nx_pos)}; zeros: VN pre-danger {len(prt)}, VN normal {len(ztr)}, Nexar {len(nx_neg)}")
    model = make_model(None, dev); print(model.load_state_dict(torch.load(args.r3b, map_location="cpu"), strict=False)); model.net.with_cp = False
    for p in model.parameters(): p.requires_grad = False
    model.heat_head = model.heat_head.to(dev)
    for p in model.heat_head.parameters(): p.requires_grad = True
    torch.manual_seed(0); random.seed(0)
    opt = torch.optim.AdamW(model.heat_head.parameters(), lr=1e-3, weight_decay=0.01)
    arrays = {}
    def arr(c): return arrays.setdefault(c["array"], np.load(c["array"], mmap_mode="r"))
    n_zero = int(len(pos_all) * 0.4 / 0.6)
    steps = args.heat_epochs * math.ceil((len(pos_all) + n_zero) / 8); step = 0
    for ep in range(args.heat_epochs):
        model.eval(); model.heat_head.train()
        zq = [(prt, 0.3), (ztr, 0.4), (nx_neg, 0.3)]
        zs = [w for lst, q in zq if lst for w in random.sample(lst, min(len(lst), int(n_zero * q)))]
        batch_all = pos_all + zs; random.shuffle(batch_all); tot = 0.0
        for s_ in range(0, len(batch_all), 8):
            part = batch_all[s_:s_ + 8]
            for g in opt.param_groups: g["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * step / steps))
            x = torch.from_numpy(np.stack([S._window(arr(c), e) for c, e, _, _, _, _ in part])).to(dev)
            T = torch.from_numpy(np.stack([t for _, _, t, _, _, _ in part])).to(dev)
            is_pos = torch.tensor([k.endswith("pos") for *_, k in part], device=dev)
            with torch.no_grad(), torch.autocast("cuda"):
                tok = model.tokens(S.prep(x, False))
            h = model.heat_head(tok.float().detach()).clamp(1e-6, 1 - 1e-6)
            bce = -(T * torch.log(h) + (1 - T) * torch.log(1 - h)) * (1 + 7 * T)  # positive cells weigh up to 8x
            dice = 1 - (2 * (h * T).sum((1, 2)) + 1) / (h.sum((1, 2)) + T.sum((1, 2)) + 1)
            w = torch.where(is_pos, torch.ones_like(dice), torch.full_like(dice, 0.5))
            loss = (w * (bce.mean((1, 2)) + 0.5 * dice * is_pos.float())).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(part); step += 1
        log(f"heat epoch {ep + 1}/{args.heat_epochs} windows {len(batch_all)} (positives {len(pos_all)}, zeros {len(zs)}) loss {tot / len(batch_all):.4f}")
    torch.save(model.state_dict(), out / f"{args.heat_name}.pt")
    # evaluation on VN test
    r3 = load_probe(args.r3, dev); model.eval(); r3.eval()
    def run(items):
        hs, ats = [], []
        with torch.no_grad():
            for s_ in range(0, len(items), 16):
                part = items[s_:s_ + 16]
                x = torch.from_numpy(np.stack([S._window(arr(c), e) for c, e, *_ in part])).to(dev)
                with torch.autocast("cuda"):
                    _, _, h = model.forward_all(S.prep(x)); _, a = r3.forward_attn(S.prep(x))
                hs.append(h.float().cpu().numpy()); ats.append(a.float().mean(1).cpu().numpy())
        return np.concatenate(hs), np.concatenate(ats)
    pm = [w for w in pte if w[3].sum() > 0]
    h, a = run(pm)
    ins = dict(badas_gradmap=[], r3b_heat=[], r3_probe_attention=[], badas_pooler_attention=[], uniform=[]); kinds = []
    for j, (c, e, t, hm, g14, _) in enumerate(pm):
        m = hm > 0
        ins["badas_gradmap"].append(float(g14[m].sum() / g14.sum())); ins["r3b_heat"].append(float(h[j][m].sum() / max(h[j].sum(), 1e-9)))
        aj = a[j] / a[j].sum(); ins["r3_probe_attention"].append(float(aj[m].sum()))
        b14 = attn_to_14(tdata["attn"][idx[f"{c['id']}|{c['index']}|{e}"]]) if f"{c['id']}|{c['index']}|{e}" in idx else None
        ins["badas_pooler_attention"].append(float(b14[m].sum()) if b14 is not None else float("nan")); ins["uniform"].append(float(m.mean())); kinds.append(c["cls"])
    summ = {k: dict(mean=round(float(np.nanmean(v)), 3), median=round(float(np.nanmedian(v)), 3)) for k, v in ins.items()}
    for cls in ("crash", "near_miss"):
        summ[f"by_{cls}"] = {k: round(float(np.nanmean([x for x, kk in zip(v, kinds) if kk == cls])), 3) for k, v in ins.items() if any(kk == cls for kk in kinds)}
    summ["sharpness_windows"] = len(pm)
    maxcell = lambda items: (lambda hh: dict(mean_max_cell=round(float(hh.reshape(len(hh), -1).max(1).mean()), 3), share_windows_max_gt_0_5=round(float((hh.reshape(len(hh), -1).max(1) > 0.5).mean()), 3), windows=len(hh)))(run(items)[0]) if items else None
    summ["quiet_vn_test_normal"] = maxcell(zte); summ["quiet_vn_test_pre_danger"] = maxcell(prte); summ["loud_vn_test_danger_window"] = maxcell(pte)
    log("HEAT EVAL " + json.dumps(summ)); json.dump(summ, open(res / "heat_sharpness.json", "w"), indent=1)
    # overlays across time: 1 crash + 1 near-miss test clip with a hazard mask, 3 moments each
    def overlay(c, e, name):
        x = torch.from_numpy(np.stack([S._window(arr(c), e)])).to(dev)
        with torch.no_grad(), torch.autocast("cuda"):
            z, a_, hh = model.forward_all(S.prep(x))
        hh = hh.float().cpu().numpy()[0]; fr = np.asarray(arr(c)[e])[:, :, ::-1].copy()
        u = cv2.resize(hh, (224, 224), interpolation=cv2.INTER_CUBIC).clip(0, 1)[:, :, None]
        heat = cv2.applyColorMap((u[:, :, 0] * 255).astype(np.uint8), cv2.COLORMAP_JET).astype(np.float32)
        o = (fr * (1 - 0.7 * u) + heat * 0.7 * u).astype(np.uint8)
        cv2.putText(o, f"t={float(c['times'][e]):.2f}s max={hh.max():.2f} risk={float(torch.sigmoid(z.float())[0]):.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.imwrite(str(res / "heat_check" / name), cv2.resize(np.hstack([fr, o]), None, fx=2, fy=2))
    for cls in ("crash", "near_miss"):
        cl = [c for c in test_c if c["cls"] == cls and c["id"] in alert and hazard_mask(c["id"], -0.5) is not None]
        if not cl: continue
        c = cl[0]; d = min(alert[c["id"]], -0.25)
        for tag, tt in (("1_before_danger", d - 1.0), ("2_danger_start", d + 0.25), ("3_just_before_impact", -0.25)):
            e = min(range(S.FRAMES - 1, c["frames"]), key=lambda k: abs(float(c["times"][k]) - tt)); overlay(c, e, f"{cls}_{c['id']}_{tag}.png")
    log("HEAT STAGE DONE")


def hardneg(args):
    """R3b step 1: score every window of the VN train normal clips that the plan can draw with R3 (AplusVN_probe.pt); keep those above 0.4."""
    import torch
    import fcw_student as S
    import vn_finetune as vf
    dev = torch.device("cuda")
    vn = vf.with_labels(vf.attach(S.load_cache(VN_CACHE, "vn"), vf.read_manifest(VN_DIR)), "positive", 0.5)
    train_c, _, _ = vf.parts(vn, "split")
    items = [(c, e) for c, ends, y, d in S._plan([c for c in train_c if c["cls"] == "normal"]) for e in ends]
    m = K_load_probe(args.r3, dev)
    r = S.score_windows(m, items, dev, batch=64)
    keep = {f"{c['id']}|{c['index']}|{e}": float(v) for (c, e), v in zip(items, r) if v > 0.4}
    json.dump(keep, open(args.hardneg, "w"))
    print(f"HARDNEG windows scored {len(items)} | above 0.4: {len(keep)} ({len(keep) / len(items):.1%}) | clips with any: {len({k.split('|')[0] for k in keep})}", flush=True)


def K_load_probe(path, dev):
    return load_probe(path, dev)


def evaluate(args):
    import torch
    import fcw_student as S
    import vn_finetune as vf
    dev = torch.device("cuda")
    manifest = vf.read_manifest(VN_DIR)
    vn = vf.with_labels(vf.attach(S.load_cache(VN_CACHE, "vn"), manifest), "positive", 0.5)
    train_c, val_c, test_c = vf.parts(vn, "split")
    test_v, val_v = vf.vietnamese_only(test_c), vf.vietnamese_only(val_c)
    nte = S.load_cache(NEXAR_CACHE, "test")
    out_dir = R / "out_kd"; out_dir.mkdir(exist_ok=True)
    res = {}
    for spec in args.models.split(","):
        name, path = spec.split("=")
        st = time.time()
        m = load_probe(path, dev) if name.startswith("AplusVN_probe") else load_plain(path, dev)
        sc, sv = vf.score_clips(S, m, test_c, dev), vf.score_clips(S, m, val_c, dev)
        thr, hours = fa_threshold_table(sv, val_v)
        r = dict(name=name, thresholds_at_fa_per_h=thr, val_normal_hours=hours, vn_metrics=vf.vn_metrics(sc, test_v),
                 recall={str(b): dict(crash_and_near_miss=event_recall(sc, test_v, ("crash", "near_miss"), t), crash=event_recall(sc, test_v, ("crash",), t),
                                      near_miss=event_recall(sc, test_v, ("near_miss",), t)) for b, t in thr.items()},
                 jumpiness=jumpiness(sc, test_v), peaks=separation_peaks(sc, test_v), nexar_test_proxy=S.validate(m, nte, dev))
        res[name] = r
        json.dump({k: (v if k != "scores" else None) for k, v in r.items()}, open(out_dir / f"eval_{name}.json", "w"), indent=1)
        np.savez_compressed(out_dir / f"scores_{name}.npz", **{cid: np.stack(v) for cid, v in sc.items()})
        print("EVAL", name, f"{time.time() - st:.0f}s", flush=True)
        status(eval_done=list(res))
        del m; torch.cuda.empty_cache()
    json.dump(res, open(out_dir / "eval_all.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("cmd")
    p.add_argument("--name", default="AplusVN_probe"); p.add_argument("--init", default="ckpt/versionAplus_final.pt")
    p.add_argument("--epochs", type=int, default=6); p.add_argument("--batch", type=int, default=8); p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--attn-w", type=float, default=0.5); p.add_argument("--nexar", action="store_true"); p.add_argument("--nexar-fraction", type=float, default=1.0)
    p.add_argument("--models", default=""); p.add_argument("--variant", default="r3"); p.add_argument("--hardneg", default=""); p.add_argument("--hardneg-w", type=float, default=3.0); p.add_argument("--r3", default="ckpt/AplusVN_probe.pt"); p.add_argument("--r3b", default="work/ramp/out_kd/AplusVN_probe_r3b.pt"); p.add_argument("--heat-epochs", type=int, default=3); p.add_argument("--which", default="vn"); p.add_argument("--heat-name", default="AplusVN_probe_r3b_heat"); p.add_argument("--res-dir", default="work/ramp/res"); p.add_argument("--masks", default="")
    a = p.parse_args()
    {"teacher": teacher, "train": train, "eval": evaluate, "check": check, "hardneg": hardneg, "heat": heat_stage, "gradmap": gradmap}[a.cmd](a)
