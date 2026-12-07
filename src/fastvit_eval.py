"""Evaluate the FastViT student side by side with kd_vn and R3 on IDENTICAL windows.

  python fastvit_eval.py --fastvit b=best.pt --kdvn scores/kdvn_s1.npz --r3 scores/r3_s1.npz \
      --nexar-cache ... --vn-cache ... --vn ... --alerts alert_labels_2026-11-28.jsonl --out results/

kdvn.npz / r3.npz come from fastvit_teacher_scores.py run over the same clips (--parts all covers vn_test and nexar_val).
The VN TEST part is read here and nowhere else: never used for thresholds, epoch choice or hyper-parameters.
Windows: the stride-2 grid aligned to the last frame (fastvit_student.window_ends), 16 real frames each.

Metrics per split and model
  AP: crash-vs-normal / crash-or-near-miss-vs-normal at 0.5, 1.0, 1.5 s before the event (vn_finetune.vn_metrics; Nexar: fcw_student.validate rule),
  event recall at 0.5 / 1 / 2 false alerts per hour (danger/recall_eval.analyse: rising-crossing alerts on normal clips, threshold
  chosen on the normal clips of the same split), recall with lead >= 0.5 / 1 / 2 s, median lead, crash vs near-miss split and the hit-type groups,
  the app's fixed operating points (warn 0.90, danger 0.971): crash recall and false alerts per hour,
  agreement with kd_vn on common windows: |delta risk| median / p95, and the difference in first-warn / first-danger time per event.
"""

import fastvit_env  # noqa: F401  (thread caps first)
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "danger"))
import fastvit_student as FS  # noqa: E402

LEADS_KEYS = ("recall", "recall_ge0.5s", "recall_ge1.0s", "recall_ge2.0s", "median_lead_s")
HITMAP = {"motorbike": "motorbike", "bicycle": "motorbike", "pedestrian": "pedestrian", "car": "car", "truck": "car", "bus": "car", "other": "other"}


def sigmoid(z):
    return 1 / (1 + np.exp(-np.asarray(z, np.float64)))


def fastvit_scores(ckpt, clips, device, stride=1):
    m = FS.load_student(ckpt, device)
    out = {}
    for c in clips:
        f = FS.clip_features(m, FS.array_of(c), device, m.stack)
        ends = FS.window_ends(c["frames"], stride)
        for e, v in zip(ends, FS.head_scores(m, f, ends, device)):
            out[FS.score_key(c, e)] = float(v)
    return out


def _ends(c, scores, stride):
    return [e for e in FS.window_ends(c["frames"], stride) if FS.score_key(c, e) in scores]


def _alerts(s, thr):
    """Rising crossings of thr, plus 1 when the first window is already above (danger/recall_eval's convention)."""
    ab = np.asarray(s) >= thr
    return int(ab[0]) + int((ab[1:] & ~ab[:-1]).sum()) if len(ab) else 0


def normal_arrays(clips, scores, stride):
    return [np.array([scores[FS.score_key(c, e)] for e in _ends(c, scores, stride)], np.float64) for c in clips if c["cls"] == "normal" and _ends(c, scores, stride)]


def pick_threshold(arrays, hours, budget):
    """Smallest threshold (logit) whose alerts per hour on `arrays` (normal clips) <= budget. May sit above every normal window."""
    allv = np.concatenate(arrays) if arrays else np.zeros(1)
    u = np.unique(allv)
    cand = np.concatenate([np.unique(np.concatenate([u[-1500:], np.quantile(u, np.linspace(0, 1, 1500))])), [np.inf]])
    counts = np.zeros(len(cand))
    for s in arrays:
        ab = s[:, None] >= cand[None, :]
        counts += ab[0].astype(int) + (ab[1:] & ~ab[:-1]).sum(0)
    ok = counts <= budget * hours + 1e-12
    return float(cand[int(np.argmax(ok))])


def events_at(clips, scores, thr, alerts, stride, hit_of=None):
    """Recall / lead of the events at one fixed threshold: window range max(A-1, 0) <= t < E (A when labelled), as recall_eval.analyse."""
    groups = {}
    for c in clips:
        if c["cls"] == "normal":
            continue
        E, A = FS.event_times(c, alerts)
        ends = _ends(c, scores, stride)
        lo = max(A - 1.0, 0.0) if A is not None else 0.0
        rng = [e for e in ends if lo - 1e-9 <= e / FS.FPS < E - 1e-9]
        hit = [E - e / FS.FPS for e in rng if scores[FS.score_key(c, e)] >= thr]
        lead = hit[0] if hit else None
        hk = c["id"] + "|" + str(c["index"])
        names = ["all", c["cls"]] + (["hit_" + hit_of.get(hk, "other")] if hit_of else [])
        for n in names:
            groups.setdefault(n, []).append(lead)
    out = {}
    for n, leads in groups.items():
        w = [x for x in leads if x is not None]
        out[n] = dict(n=len(leads), recall=len(w) / len(leads), recall_ge0_5s=sum(x >= 0.5 for x in w) / len(leads), recall_ge1s=sum(x >= 1 for x in w) / len(leads),
                      recall_ge2s=sum(x >= 2 for x in w) / len(leads), median_lead_s=float(np.median(w)) if w else None)
    return out


def calibrated_block(val_sets, test_sets, scores, alerts, hit_of, stride, budgets=(0.5, 1.0, 2.0)):
    """Thresholds chosen on VAL normal clips (VN val + Nexar val negatives pooled), applied unchanged to each TEST set."""
    hpw = stride / FS.FPS
    arrays = [x for clips in val_sets for x in normal_arrays(clips, scores, stride)]
    hours = sum(len(x) for x in arrays) * hpw / 3600
    out = dict(calibration_normal_hours=hours, calibration_normal_clips=len(arrays), budgets={})
    for b in budgets:
        thr = pick_threshold(arrays, hours, b)
        d = dict(threshold_logit=None if np.isinf(thr) else thr, threshold_prob=None if np.isinf(thr) else float(sigmoid(thr)),
                 allowed_alerts_on_val=b * hours, val_resolvable=bool(b * hours >= 1), val_alerts=sum(_alerts(x, thr) for x in arrays), test={})
        for name, clips in test_sets.items():
            na = normal_arrays(clips, scores, stride)
            th = sum(len(x) for x in na) * hpw / 3600
            al = sum(_alerts(x, thr) for x in na)
            d["test"][name] = dict(normal_hours=th, test_alerts=al, realised_fa_per_hour=(al / th if th else None),
                                   resolvable=bool(b * th >= 1), events=events_at(clips, scores, thr, alerts, stride, hit_of if name.startswith("vn") else None))
        out["budgets"][str(b)] = d
    return out


def oracle_block(clips, scores, alerts, hit_of, nboot, stride):
    """ORACLE: danger/recall_eval.analyse picks the threshold on the TEST normals themselves. Optimistic; never a choice, only a ceiling."""
    import recall_eval as R

    meta, by, es, sc = {}, {}, [], []
    for c in clips:
        E, A = FS.event_times(c, alerts)
        k = f"{c['id']}|{c['index']}"
        ends = _ends(c, scores, stride)
        if not ends:
            continue
        meta[k] = dict(cls=c["cls"], E=E, A=A)
        by[k] = np.arange(len(es), len(es) + len(ends))
        es += ends
        sc += [scores[FS.score_key(c, e)] for e in ends]
    es, sc = np.array(es), np.array(sc, np.float64)
    events = [k for k, v in meta.items() if v["cls"] != "normal" and v["E"] is not None]
    groups = R.make_groups(meta, hit_of, events)
    res = R.analyse(meta, by, es, sc, groups, nboot, hpw=stride / FS.FPS)
    out = {b: dict(threshold_prob=res["budgets"][b]["threshold_prob"], fa_per_hour=res["budgets"][b]["fa_per_hour"],
                   groups={g: {k: x[k] for k in LEADS_KEYS} | {"n": x["n"]} for g, x in res["budgets"][b]["groups"].items()}) for b in ("0.5", "1.0", "2.0")}
    out["normal_hours"] = res["normal_hours"]
    return out


def onset(clips, scores, thr):
    """{clip id: seconds before the event of the first window with risk >= thr, or None} for event clips."""
    out = {}
    for c in clips:
        if c["cls"] == "normal":
            continue
        ends = [e for e in FS.window_ends(c["frames"], 1) if FS.score_key(c, e) in scores]
        hit = [e for e in ends if sigmoid(scores[FS.score_key(c, e)]) >= thr]
        out[c["id"]] = None if not hit else (c["frames"] - 1 - hit[0]) / FS.FPS
    return out


def agreement(clips, a, b):
    mine = {FS.score_key(c, e) for c in clips for e in FS.window_ends(c["frames"], 1)}  # only this set's windows
    keys = sorted(set(a) & set(b) & mine)
    if not keys:
        return None
    d = np.abs(sigmoid([a[k] for k in keys]) - sigmoid([b[k] for k in keys]))
    out = dict(windows=len(keys), abs_delta_risk_median=float(np.median(d)), abs_delta_risk_p95=float(np.percentile(d, 95)))
    for name, thr in FS.THRESHOLDS.items():
        oa, ob = onset(clips, a, thr), onset(clips, b, thr)
        both = [abs(oa[k] - ob[k]) for k in oa if oa[k] is not None and ob.get(k) is not None]
        out[f"{name}_onset"] = dict(events=len(oa), both_fire=len(both), only_a=sum(oa[k] is not None and ob.get(k) is None for k in oa),
                                  only_b=sum(oa[k] is None and ob.get(k) is not None for k in oa),
                                  abs_diff_s_median=float(np.median(both)) if both else None, abs_diff_s_p95=float(np.percentile(both, 95)) if both else None)
    return out


def report(sc, clips_of, vals, tests, alerts, hit_of, stride, nboot, NO, smoke, outdir, out, V=None):
    """sc = {model name: {score_key: logit}} (must contain "kdvn"). Scores only the windows common to all models; writes eval.json / eval.md.
    Shared by fastvit_eval.py and op_head/head_mixed.py eval --nexar-only so both pipelines get byte-identical metrics."""
    common = set.intersection(*[set(v) for v in sc.values()])  # identical windows for every model
    out["common_windows"] = len(common)
    for name, s in sc.items():
        s = {k: v for k, v in s.items() if k in common}
        r = dict(calibrated=calibrated_block([clips_of[k] for k in vals], {k: clips_of[k] for k in tests}, s, alerts, hit_of, stride),
                 oracle_test_tuned={k: oracle_block(clips_of[k], s, alerts, hit_of if k.startswith("vn") else None, nboot, stride) for k in tests},
                 ap_cuts_mean={k: FS.val_map(s, clips_of[k]) for k in tests},
                 ap_cuts_mean_val_info_only={k: FS.val_map(s, clips_of[k]) for k in vals})
        if not NO:
            tp = {}
            for c in clips_of["vn_test"]:
                ends = _ends(c, s, stride)
                if ends:
                    tp[c["id"]] = (np.array([c["times"][e] for e in ends]), sigmoid([s[FS.score_key(c, e)] for e in ends]))
            r["vn_metrics_app_thresholds"] = V.vn_metrics(tp, [c for c in clips_of["vn_test"] if not c.get("foreign")])
        if name != "kdvn":
            r["agreement_with_kdvn"] = {k: agreement(clips_of[k], s, {kk: v for kk, v in sc["kdvn"].items() if kk in common}) for k in tests}
        out["models"][name] = r
    (Path(outdir) / "eval.json").write_text(json.dumps(out, indent=1, default=float))
    f = lambda v: "-" if v is None else f"{100 * v:.0f}%"  # noqa: E731
    L = [f"# FastViT eval{' (SMOKE: plumbing only)' if smoke else ''}", "",
         f"Windows scored every {stride / FS.FPS:.3f} s ({'the app rate' if stride == 1 else 'coarser than the app'}); {out['common_windows']} identical windows for all models.",
         "Thresholds are chosen on VN val + Nexar val NORMAL clips only, then applied unchanged to the test sets. The 'oracle' rows pick the threshold on the test normals themselves: ceiling only, never a result.", ""]
    ref = out["models"]["kdvn"]["calibrated"]
    L.append(f"Calibration normals: {ref['calibration_normal_clips']} clips, {ref['calibration_normal_hours']:.3f} h. A budget b is only resolvable on a set when b x its normal hours >= 1 alert.")
    L.append("Val-side resolvability (calibration set): " + ", ".join(f"{b} FA/h: {'ok' if d['val_resolvable'] else 'UNRESOLVED on val (threshold sits above nearly every val normal window)'}" for b, d in ref["budgets"].items()))
    if NO:
        L.append("NEXAR-ONLY run on the Linux/GPU path. Selection and thresholds: Nexar val only. Report set: Nexar split.json test (300). No VN data.")
    for k in tests:
        h = ref["budgets"]["0.5"]["test"][k]["normal_hours"]
        L.append(f"- {k}: {h:.3f} normal hours" + (" -> 0.5 and 1 FA/h are NOT resolvable here (fewer than 1 allowed alert); only the realised rate at the val-chosen threshold means anything." if h < 2 else ""))
    for k in tests:
        L += ["", f"## {k}", "", "| model | budget FA/h | thr prob (from val) | realised FA/h (test) | recall all | >=0.5s | >=1s | >=2s | median lead s | crash | near-miss |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, r in out["models"].items():
            for b, d in r["calibrated"]["budgets"].items():
                t = d["test"][k]
                ev = t["events"]
                al = ev.get("all", {})
                L.append(f"| {name} | {b} | {d['threshold_prob'] if d['threshold_prob'] is None else round(d['threshold_prob'], 4)} | {'-' if t['realised_fa_per_hour'] is None else round(t['realised_fa_per_hour'], 2)}{'' if t['resolvable'] else ' (unresolved)'} | "
                         f"{f(al.get('recall'))} | {f(al.get('recall_ge0_5s'))} | {f(al.get('recall_ge1s'))} | {f(al.get('recall_ge2s'))} | {al.get('median_lead_s')} | {f(ev.get('crash', {}).get('recall'))} | {f(ev.get('near_miss', {}).get('recall'))} |")
        L += ["", f"AP (mean of the 0.5/1/1.5 s cuts): " + ", ".join(f"{n} {r['ap_cuts_mean'][k] if r['ap_cuts_mean'][k] is None else round(r['ap_cuts_mean'][k], 3)}" for n, r in out["models"].items())]
        L += ["", "Agreement with kd_vn (identical windows): " + "; ".join(f"{n}: |dRisk| med {r['agreement_with_kdvn'][k]['abs_delta_risk_median']:.3f} p95 {r['agreement_with_kdvn'][k]['abs_delta_risk_p95']:.3f}" for n, r in out["models"].items() if "agreement_with_kdvn" in r and r["agreement_with_kdvn"][k])]
        L += ["", "ORACLE (threshold tuned on the test normals): " + "; ".join(f"{n}: recall@0.5/1/2 FA/h = " + "/".join(f(r["oracle_test_tuned"][k][b]["groups"].get("all", {}).get("recall")) for b in ("0.5", "1.0", "2.0")) for n, r in out["models"].items())]
    (Path(outdir) / "eval.md").write_text("\n".join(L))
    print("\n".join(L))
    print("wrote", outdir)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fastvit", action="append", default=[], help="name=ckpt (repeat, e.g. b=best_stack2.pt a=best_stack1.pt)")
    ap.add_argument("--kdvn", required=True, help="kd_vn scores npz at --stride (fastvit_teacher_scores.py --stride 1 for val + test)")
    ap.add_argument("--r3")
    ap.add_argument("--extra-scores", action="append", default=[], help="name=npz of precomputed logits {id|index|e} on the same windows (e.g. op_head=...; from head_mixed.py eval --nexar-only)")
    FS.add_data_args(ap)
    ap.add_argument("--alerts", default=None, help="alert_labels_2026-11-28.jsonl (VN time_of_alert)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1, help="1 = every frame = the app's 0.125 s FCW rate; 2 = 0.25 s grid. Hours = windows x stride / 8 / 3600")
    ap.add_argument("--nboot", type=int, default=200)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-clips", type=int, default=2)
    a = ap.parse_args()
    FS.check_data_args(a)
    FS.cap_threads()
    NO = a.nexar_only  # Nexar-only: val = Nexar val negatives, test = Nexar split.json "test" (300); no VN anywhere
    V = None if NO else __import__("vn_finetune")

    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = FS.load_data(a)  # test sets: vn_test (locked) and nexar_test = the 300 "test" videos of split.json (not nexar_val: val picked epochs)
    alerts = FS.load_alerts(a.alerts)
    hit_of = {f"{m['clip']}|0": HITMAP.get(m.get("hit", ""), "other") for m in data["manifest"] if m["class"] != "normal"}
    models = {}
    for spec in a.fastvit:
        name, ck = spec.split("=", 1)
        models[f"fastvit_{name}"] = ck
    sets = ["nexar_val", "nexar_test"] if NO else ["vn_val", "nexar_val", "vn_test", "nexar_test"]
    tests = ["nexar_test"] if NO else ["vn_test", "nexar_test"]
    vals = ["nexar_val"] if NO else ["vn_val", "nexar_val"]
    clips_of = {k: data[k] for k in sets}
    allclips = [c for k in sets for c in clips_of[k]]
    prov_nx = ("NEXAR-ONLY (Linux/GPU path). FastViT trained on Nexar split.json train (1050) only; epoch chosen on Nexar val AP; thresholds chosen on Nexar val NEGATIVES; "
               "reported once on the 300 split.json 'test' videos. kd_vn (the teacher) and R3 were trained by their own recipes (VN included for R3/kd_vn per their docs, UNVERIFIED); "
               "all models are scored on IDENTICAL windows (stride-1 grid aligned to the last frame). No VN data was used or evaluated here.")
    out = dict(nexar_only=NO, smoke=a.smoke, note="SMOKE: plumbing only, numbers mean nothing" if a.smoke else "", nboot=a.nboot, stride=a.stride, seconds_per_window=a.stride / FS.FPS,
               provenance=prov_nx if NO else ("kd_vn (vn_finetune recipe) trained on Nexar split.json train (1050) + VN train, epoch picked on Nexar val + VN val; it never saw "
                           "split.json 'test' (300) or VN test, per the recipe docs (UNVERIFIED beyond them). R3 = AplusVN_probe, same data rule. "
                           "FastViT thresholds are chosen on VN val + Nexar val normals only."), models={})
    Path(a.out).mkdir(parents=True, exist_ok=True)
    sc = {"kdvn": FS.load_scores(a.kdvn)}
    if a.r3:
        sc["r3"] = FS.load_scores(a.r3)
    for spec in a.extra_scores:
        n_, p_ = spec.split("=", 1)
        sc[n_] = FS.load_scores(p_)
    for name, ck in models.items():
        sc[name] = fastvit_scores(ck, allclips, device, a.stride)
        FS.save_scores(Path(a.out) / f"{name}_scores.npz", sc[name])
    report(sc, clips_of, vals, tests, alerts, hit_of, a.stride, a.nboot, NO, a.smoke, a.out, out, V)


if __name__ == "__main__":
    main()
