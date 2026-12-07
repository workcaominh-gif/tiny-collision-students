"""Event-level recall at fixed false-alarm budgets, per model, on VN test and Nexar val.

Models: aplus (fine-tuned A+ encoder, old crash head), base (baseline danger head + its old head), C (memory + predictor run).
Scores are one logit per window (window ends every 0.25 s = every 2 frames of the 8 fps cache). Cached to /root/scores/<model>_<split>.npz
(keys: clip, e, old (N,), new (N,6); new is NaN for aplus). eval_final_C.py writes the caches for all three models; anything missing is computed here.

Definitions
- alert: first window of a clip with score >= thr, or any later window that crosses thr from below.
- thr(budget): smallest threshold on the candidate grid (normal-window scores) whose false alerts per hour on NORMAL clips <= budget; hours = windows * 0.25 s / 3600.
  If the normal hours are so few that budget*hours < 1 alert, the threshold sits above every normal score (zero false alerts) and is reported with allowed_alerts.
- event: one crash or near-miss clip with E known. Window range: max(A-1 s, 0) <= t < E when A known, else 0 <= t < E (t = window end time).
  Warned = some window in the range has score >= thr (a rising crossing; if the alert is already on at range start it counts from range start).
  lead = E - t of that first window. recall_ge_X = share of ALL events warned with lead >= X s. median_lead over warned events.
- CIs: 1000 bootstrap resamples; events resampled within each group, normal clips resampled too (threshold re-picked every resample).
- hit groups (VN): motorbike = motorbike+bicycle, pedestrian, car = car+truck+bus, other = other.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BUDGETS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
PLAIN = {"kd": "/root/code/kd.pt", "kdvn": "/root/code/kd_vn.pt", "versionA": "/root/code/versionA.pt"}  # plain fcw_student.Student state_dicts, single logit
LEADS = (0.5, 1.0, 2.0, 3.0)
SCORES = "/root/scores"
HITMAP = {"motorbike": "motorbike", "bicycle": "motorbike", "pedestrian": "pedestrian",
          "car": "car", "truck": "car", "bus": "car", "other": "other"}

# ---------------------------------------------------------------- scoring / cache
def cache_file(model, split): return f"{SCORES}/{model}_{split}.npz"

def save_scores(model, split, W, old, new):
    os.makedirs(SCORES, exist_ok=True)
    np.savez(cache_file(model, split), clip=np.array([w[0] for w in W]), e=np.array([w[1] for w in W]),
             old=np.asarray(old, np.float32), new=np.full((len(W), 6), np.nan, np.float32) if new is None else np.asarray(new, np.float32))

def compute_scores(model, split, sub, labels):
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model == "C":
        import dtrain_C as C
        C.USE_CUDA = dev.type == "cuda"
        m, teacher = C.load_models(dev)
        ck = torch.load(f"{C.OUT}/danger_model.pt", map_location="cpu", weights_only=False)
        m.kact = ck.get("kact", C.KH); m.load_state_dict(ck["model"]); m.ema.load_state_dict(ck["ema"]); m.eval()
        W = C.build_windows(sub); old, new = C.score(m, sub, W, dev)
    elif model in PLAIN:
        # app model "Video 16 khung - tinh chinh VN": fcw_student.Student state_dict, single risk logit; windows as C/C2 (dtrain_C.build_windows)
        import dtrain as B, dtrain_C as C
        kd = B.Danger(0.0).to(dev); kd.student.load_state_dict(torch.load(PLAIN[model], map_location="cpu")); kd.eval()
        W = C.build_windows(sub); old, _ = B.score(kd, sub, W, dev); new = None
    elif model == "C2":
        raise SystemExit("C2 scores must come from eval_final_C2.py cache")
    else:
        import dtrain as B
        if model == "aplus":
            _, t = B.load_models(dev); W = B.build_windows(sub); old, new = B.score(t, sub, W, dev); new = None
        else:
            base = B.Danger(0.0).to(dev); ck = torch.load("/root/out/danger_model.pt", map_location="cpu", weights_only=False)
            base.student.load_state_dict(ck["student"]); base.head.load_state_dict(ck["danger_head"]); base.eval()
            W = B.build_windows(sub); old, new = B.score(base, sub, W, dev)
    return W, old, new

# ---------------------------------------------------------------- metrics
def clip_index(clips, es):
    by = {}
    for i, (c, e) in enumerate(zip(clips, es)): by.setdefault(str(c), []).append(i)
    return {c: np.array(sorted(ix, key=lambda i: es[i])) for c, ix in by.items()}

def candidates(normal_scores):
    u = np.unique(np.concatenate(normal_scores)) if normal_scores else np.zeros(1)
    c = np.concatenate([u[-1500:], np.quantile(u, np.linspace(0, 1, 1500))])
    return np.concatenate([np.unique(c), [np.inf]]).astype(np.float64)

def analyse(meta, by, es, sc, groups, nboot=1000, seed=0, hpw=0.25):
    """meta: key -> dict(cls,E,A); sc: logits aligned with window arrays. groups: name -> list of event keys."""
    normal = [k for k in by if meta[k]["cls"] == "normal"]
    nsc = [sc[by[k]] for k in normal]
    cand = candidates(nsc); K = len(cand)
    Cm = np.zeros((len(normal), K), np.float32); hrs = np.zeros(len(normal))
    for j, s in enumerate(nsc):
        ab = s[:, None] >= cand[None, :]
        Cm[j] = ab[0].astype(np.int32) + (ab[1:] & ~ab[:-1]).sum(0)
        hrs[j] = len(s) * hpw / 3600  # hpw = seconds between scored windows (0.25 = every 2nd frame; 0.125 = the app's rate)
    evk = sorted({k for g in groups.values() for k in g})
    Lm = np.full((len(evk), K), -np.inf, np.float32); eix = {k: i for i, k in enumerate(evk)}
    for k in evk:
        E, A = meta[k]["E"], meta[k]["A"]; ix = by[k]; ts = es[ix] / 8.0
        lo = max(A - 1.0, 0.0) if A is not None else 0.0
        m = (ts >= lo - 1e-9) & (ts < E - 1e-9)
        if not m.any(): continue
        s = sc[ix][m]; t = ts[m]; ab = s[:, None] >= cand[None, :]
        anyv = ab.any(0); first = ab.argmax(0)
        Lm[eix[k]] = np.where(anyv, E - t[first], -np.inf)
    def pick(cnt):
        h = cnt @ hrs; a = cnt @ Cm
        out = []
        for b in BUDGETS:
            ok = a <= b * h + 1e-12
            out.append(int(np.argmax(ok)))  # inf column always ok
        return out, h, a
    def stats(ids, ti):
        L = Lm[ids, ti]; w = L > -np.inf
        r = dict(recall=float(w.mean()) if len(ids) else None)
        for x in LEADS: r[f"recall_ge{x}s"] = float((L >= x - 1e-9).mean()) if len(ids) else None
        r["median_lead_s"] = float(np.median(L[w])) if w.any() else None
        return r
    keys = ["recall"] + [f"recall_ge{x}s" for x in LEADS] + ["median_lead_s"]
    gids = {g: np.array([eix[k] for k in ks], dtype=int) for g, ks in groups.items()}
    ti0, h0, a0 = pick(np.ones(len(normal)))
    res = dict(n_normal_clips=len(normal), normal_hours=float(h0), budgets={})
    for bi, b in enumerate(BUDGETS):
        thr = cand[ti0[bi]]
        d = dict(threshold_logit=None if np.isinf(thr) else float(thr), threshold_prob=None if np.isinf(thr) else float(1 / (1 + np.exp(-thr))),
                 alerts=int(a0[ti0[bi]]), allowed_alerts=float(b * h0), fa_per_hour=float(a0[ti0[bi]] / max(h0, 1e-9)), groups={})
        for g, ids in gids.items():
            d["groups"][g] = dict(n=int(len(ids)), **stats(ids, ti0[bi]))
        res["budgets"][str(b)] = d
    rng = np.random.default_rng(seed)
    boot = {(g, bi): {k: [] for k in keys} for g in gids for bi in range(len(BUDGETS))}
    for _ in range(nboot):
        cnt = np.bincount(rng.integers(0, len(normal), len(normal)), minlength=len(normal)).astype(np.float32) if normal else np.zeros(0)
        ti, _, _ = pick(cnt)
        for g, ids in gids.items():
            if len(ids) == 0: continue
            sid = ids[rng.integers(0, len(ids), len(ids))]
            for bi in range(len(BUDGETS)):
                s = stats(sid, ti[bi])
                for k in keys: boot[(g, bi)][k].append(s[k])
    for bi, b in enumerate(BUDGETS):
        for g in gids:
            gd = res["budgets"][str(b)]["groups"][g]
            for k in keys:
                v = [x for x in boot[(g, bi)][k] if x is not None]
                gd[k + "_ci95"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
    return res

# ---------------------------------------------------------------- driver
def make_groups(meta, hit_of, keys_events):
    g = {"all": [], "crash": [], "near_miss": []}
    for k in keys_events:
        g["all"].append(k); g[meta[k]["cls"]].append(k)
        if hit_of is not None:
            h = hit_of.get(k, "other"); g.setdefault(f"hit_{h}", []).append(k); g.setdefault(f"hit_{h}_{meta[k]['cls']}", []).append(k)
    return {k: v for k, v in g.items() if v or k in ("all", "crash", "near_miss")}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="kd,kdvn,versionA,aplus,base,C2"); ap.add_argument("--splits", default="vn_test,nexar_val")
    ap.add_argument("--subset", type=int, default=0, help="dry run: N events + N normal clips per split, scores cached in /root/scores_dry")
    ap.add_argument("--nboot", type=int, default=1000); ap.add_argument("--out", default="/root/out_recall")
    ap.add_argument("--labels", default=None); ap.add_argument("--no-compute", action="store_true")
    a = ap.parse_args()
    global SCORES
    if a.subset: SCORES = "/root/scores_dry"
    import dtrain as B
    lab = a.labels or ("/root/alert_labels_C.jsonl" if os.path.exists("/root/alert_labels_C.jsonl") else "/root/alert_labels.jsonl")
    meta = B.load_all(lab, need_ext=False)
    man = {m["clip"]: m for m in (json.loads(l) for l in open("/root/vn224/manifest.jsonl") if l.strip())}
    hit_of = {f"vn:{c}": HITMAP.get(m.get("hit", ""), "other") for c, m in man.items() if m["class"] != "normal"}
    out = dict(labels=lab, budgets_per_hour=BUDGETS, leads_s=LEADS, nboot=a.nboot, subset=a.subset, results={})
    for split in a.splits.split(","):
        src, sp = split.split("_")
        sub = {k: v for k, v in meta.items() if v["src"] == src and v["split"] == sp}
        if a.subset:
            ev = [k for k, v in sub.items() if v["cls"] != "normal" and v["E"] is not None]
            if src == "vn":   # one crash + one near-miss
                ev = [k for k in ev if sub[k]["cls"] == "crash"][:a.subset // 2 or 1] + [k for k in ev if sub[k]["cls"] == "near_miss"][:a.subset - a.subset // 2]
            else: ev = ev[:a.subset]
            nm = [k for k, v in sub.items() if v["cls"] == "normal"][:a.subset]
            sub = {k: sub[k] for k in ev + nm}
        for model in a.models.split(","):
            f = cache_file(model, split)
            if os.path.exists(f):
                z = np.load(f); clips, es, old, new = z["clip"], z["e"], z["old"], z["new"]
            else:
                if a.no_compute: print("missing", f); continue
                t0 = time.time(); W, old, new = compute_scores(model, split, sub, lab)
                if new is None: new = np.full((len(W), 6), np.nan, np.float32)
                clips, es = np.array([w[0] for w in W]), np.array([w[1] for w in W])
                save_scores(model, split, W, old, new)
                print(f"scored {model} {split} {len(W)} windows {time.time()-t0:.0f}s", flush=True)
            es = np.asarray(es); by = clip_index(clips, es)
            by = {k: v for k, v in by.items() if k in sub}
            m2 = {k: sub[k] for k in by}
            events = [k for k, v in m2.items() if v["cls"] != "normal" and v["E"] is not None]
            groups = make_groups(m2, hit_of if src == "vn" else None, events)
            if model in PLAIN:   # window-level APs, single logit used as the score of every output (same labels/metric as eval_final_C2)
                import dtrain_C as C
                Wl = C.build_windows(sub); pos = {(c, int(e)): i for i, (c, e) in enumerate(zip(clips, es))}
                keep = [(j, pos[(w[0], int(w[1]))]) for j, w in enumerate(Wl) if (w[0], int(w[1])) in pos]
                Wk = [Wl[j] for j, _ in keep]; lg = np.asarray(old, np.float64)[[i for _, i in keep]]
                dap, hz, hzs = C.head_metrics(Wk, np.repeat(lg[:, None], 6, 1))
                out.setdefault("aps", {})[f"{split}/{model}"] = dict(danger_AP=dap, hz_meanAP=hz, hz_AP=hzs, n_windows=len(Wk))
                print("APS", split, out["aps"][f"{split}/{model}"], flush=True)
            streams = {"old_head": old}
            if not np.isnan(new[:, 0]).all(): streams["danger_now"] = new[:, 0]
            for sname, sc in streams.items():
                key = f"{split}/{model}/{sname}"
                out["results"][key] = analyse(m2, by, es, np.asarray(sc, np.float64), groups, a.nboot)
                print("done", key, flush=True)
    os.makedirs(a.out, exist_ok=True)
    sfx = "_dry" if a.subset else ""
    json.dump(out, open(f"{a.out}/recall{sfx}.json", "w"), indent=1)
    with open(f"{a.out}/recall{sfx}.md", "w") as f:
        f.write("# Event-level recall at fixed false-alarm budgets\n\nRecall = share of events warned before E (window range max(A-1s,0)..E). `>=Xs` = warned with lead >= X s. 95% CI bootstrap in brackets.\n")
        for key, r in out["results"].items():
            f.write(f"\n## {key}  (normal clips {r['n_normal_clips']}, {r['normal_hours']:.3f} h)\n")
            for b, d in r["budgets"].items():
                f.write(f"\n{b} false alerts/h: threshold p={d['threshold_prob']} (alerts {d['alerts']}, allowed {d['allowed_alerts']:.2f}, measured {d['fa_per_hour']:.2f}/h)\n\n| group | n | recall | >=0.5s | >=1s | >=2s | >=3s | median lead s |\n|---|---|---|---|---|---|---|---|\n")
                for g, s in d["groups"].items():
                    def c(k, pct=True):
                        v = s[k]; ci = s.get(k + "_ci95")
                        if v is None: return "-"
                        return f"{100*v:.0f}% [{100*ci[0]:.0f}-{100*ci[1]:.0f}]" if pct and ci else (f"{v:.2f}" if not pct else f"{100*v:.0f}%")
                    f.write(f"| {g} | {s['n']} | {c('recall')} | {c('recall_ge0.5s')} | {c('recall_ge1.0s')} | {c('recall_ge2.0s')} | {c('recall_ge3.0s')} | {c('median_lead_s', False)} |\n")
    # recall-vs-false-alert curves (VN test), crash / near-miss / all, one line per model+stream
    curves = {}
    for key, r in out["results"].items():
        if not key.startswith("vn_test/"): continue
        curves[key] = {g: {b: r["budgets"][str(b)]["groups"][g]["recall"] for b in BUDGETS} for g in ("all", "crash", "near_miss") if g in r["budgets"][str(BUDGETS[0])]["groups"]}
    out["curves_vn_test"] = curves; json.dump(out, open(f"{a.out}/recall{sfx}.json", "w"), indent=1)
    if curves:
        with open(f"{a.out}/recall{sfx}.md", "a") as f:
            f.write("\n## Recall vs false alerts/hour, VN test (columns = budgets " + ", ".join(str(b) for b in BUDGETS) + ")\n\n| model/stream | group | " + " | ".join(str(b) for b in BUDGETS) + " |\n|---|---|" + "---|" * len(BUDGETS) + "\n")
            for key, gs in curves.items():
                for g, d in gs.items(): f.write(f"| {key} | {g} | " + " | ".join("-" if d[b] is None else f"{100*d[b]:.0f}%" for b in BUDGETS) + " |\n")
        try:
            import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
            fig, axs = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
            for ax, g in zip(axs, ("all", "crash", "near_miss")):
                for key, gs in curves.items():
                    if g in gs: ax.plot(BUDGETS, [gs[g][b] if gs[g][b] is not None else np.nan for b in BUDGETS], marker="o", label=key.replace("vn_test/", ""))
                ax.set_xscale("log", base=2); ax.set_xticks(BUDGETS); ax.set_xticklabels([str(b) for b in BUDGETS]); ax.set_title(f"VN test: {g} events"); ax.set_xlabel("false alerts / hour (normal clips)"); ax.grid(alpha=.3)
            axs[0].set_ylabel("recall (warned before impact)"); axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(f"{a.out}/recall_curve{sfx}.png", dpi=110)
        except Exception as ex: print("plot failed", ex)
    if out.get("aps"):
        with open(f"{a.out}/recall{sfx}.md", "a") as f:
            f.write("\n## Window-level AP (single logit as score for every output; labels as eval_final_C2)\n\n| split/model | danger_AP | hz_meanAP | hz_AP 1..5s |\n|---|---|---|---|\n")
            for k, v in out["aps"].items():
                hzs = ", ".join("%.3f" % x for x in v["hz_AP"])
                f.write(f"| {k} | {v['danger_AP']:.4f} | {v['hz_meanAP']:.4f} | {hzs} |\n")
    print("wrote", a.out)

if __name__ == "__main__":
    main()
