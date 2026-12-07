"""Fine-tune the distilled FCW student (student_vits_kd) on Nexar-train + Vietnamese-train, and score it before / after.

Question: does adding Vietnamese dashcam clips (eval/fcw/vn_dataset.py: crash, near-miss, normal) make the phone model
better on Vietnamese roads without losing what it learned on Nexar?

Reused, not rewritten (fcw_student.py): the frame cache (`build_cache`, `decode_rgb`: 16 frames at 8 fps, 224 px
squash), the label rule (`_plan`: a window is "yes" when it ends within 1.5 s before the event, "no" when it ends
2.5 s or more before it or anywhere in a label-0 clip), the training loop (`train_student`: AdamW, layer-wise lr decay,
warm-up, cosine, flip + photometric augmentation, optional teacher soft labels), `validate`, `score_windows`,
`score_test` and `official` (Nexar's own grouping in solution.csv). This file adds only: the Vietnamese rows, the two
label settings, the fold logic, and the Vietnamese metrics.

Label settings (--near-miss)
  positive   a near-miss is warn-worthy: its clip is labelled like a crash (windows ending within 1.5 s before the
             closest moment are "yes").
  negative   a near-miss is a hard negative: every window of its clip, up to the closest moment, is "no".
Crash clips are always positive, normal clips always negative.

Not forgetting: every epoch trains on the whole Nexar train part (split.json) together with the Vietnamese train part,
with the BADAS-Open teacher's soft labels on the Nexar windows when teacher_soft_train.json is there (--no-kd turns
that off; the Vietnamese windows get stand-in teacher values, see `vn_teacher_targets`); the epoch kept is the one with the best mean of Nexar val mAP and Vietnamese val mAP.

Scored before (the checkpoint) and after, on clips the fine-tuned model never trained on:
  a. Vietnamese held-out part: AP / AUC (positives cut 0.5, 1.0, 1.5 s before the impact, as `validate`), and the
     share of crashes (and near-misses) whose risk reaches the app's thresholds in the 1.5 s before the impact;
  b. the official Nexar test (1,344 clips): `official`; a drop of more than --regress in all-clip AP is flagged;
  c. false alerts per hour on held-out normal Vietnamese driving: a window every 0.25 s (the app's interval), an alert
     = the risk crossing a threshold from below.
Clips the labellers marked as foreign footage (manifest column `foreign`) are trained on, but the reported Vietnamese
numbers (`vn`) leave them out; `vn_with_foreign` has them in. Events labelled below --min-confidence (0.5, the
dataset's floor) and replays are not used at all.
--mode split uses the manifest's train / val / test column (one run); --mode folds runs the grouped folds (fold k is
the test part, fold k+1 the val part, the rest train) and pools the held-out scores of all folds.

  python vn_finetune.py cache --data work/nexar --split OUT/split.json --nexar-cache work/clips224 \
                              --vn work/vn-finetune --vn-cache work/vn224
  python vn_finetune.py run --near-miss positive --mode split  --checkpoint OUT/student_vits_kd.pt ...
  python vn_finetune.py run --near-miss negative --mode folds  ...
  python vn_finetune.py summary --run OUT/vn_ft
  python vn_finetune.py run --smoke ...        # CPU, a handful of clips, one epoch: checks the plumbing only

torch is imported only inside the functions that need it (the tests and the dataset tools run without it).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

FPS, SIZE, FRAMES = 8, 224, 16  # The student's input; checked against fcw_student in the tests.
WINDOW = float(os.environ.get("FCW_WINDOW", 1.5))  # fcw_student.WINDOW: an alert this close before the impact counts as a warning.
N_NORMAL = 80  # Frames cached for a normal clip: its whole 10 s.
STRIDE = 2  # Frames between scored windows on normal driving: 0.25 s (ios FCWArbiter intervalS).
CUTS = (0.5, 1.0, 1.5)  # Seconds before the impact at which a positive clip is scored (fcw_student.validate).
# The app's operating points (ios/DistanceCamera/Thresholds.swift: learnedRiskWarning, learnedRiskDanger).
THRESHOLDS = {"warn": 0.90, "danger": 0.9710154145956036}
OUT = "work"


# ----------------------------------------------------------------------------- Vietnamese clips (no torch)


def read_manifest(vn_dir):
    return [json.loads(line) for line in (Path(vn_dir) / "manifest.jsonl").read_text().splitlines() if line.strip()]


def vn_rows(vn_dir, manifest, t_train=40):
    """Rows for fcw_student.build_cache. Event clips: the 5 s that end at the impact (as the Nexar collision
    videos). Normal clips: the whole clip (end = None is the end of the video)."""
    rows = []
    for m in manifest:
        if not int(m["usable"]):
            continue
        event = m["class"] != "normal"
        rows.append(
            dict(
                id=m["clip"],
                index=0,
                path=str(Path(vn_dir) / m["file"]),
                label=int(event),
                split="vn",
                end=float(m["event_time"]) if event else None,
                n=t_train if event else N_NORMAL,
                alert=None,
            )
        )
    return rows


def attach(clips, manifest):
    """Cached clips (fcw_student.load_cache) + their manifest fields."""
    by_id = {m["clip"]: m for m in manifest}
    out = []
    for c in clips:
        m = by_id.get(c["id"])
        if m is None:  # A cache from an older manifest.
            continue
        c = dict(c, vn=True, fold=int(m["fold"]), part=m["split"], source_video=m["source_video"])
        c["cls"], c["source_kind"], c["foreign"] = m["class"], m["source_kind"], int(m.get("foreign") or 0)
        c["confidence"] = m["confidence"] if m["confidence"] not in ("", None) else None
        out.append(c)
    return out


def with_labels(clips, near_miss, min_confidence=0.0):
    """Copies with the training label of the chosen setting. Events labelled below `min_confidence` are left out."""
    assert near_miss in ("positive", "negative")
    out = []
    for c in clips:
        if c["cls"] != "normal" and c["confidence"] is not None and c["confidence"] < min_confidence:
            continue
        label = 1 if c["cls"] == "crash" else 0 if c["cls"] == "normal" else int(near_miss == "positive")
        out.append(dict(c, label=label))
    return out


def parts(clips, mode, fold=None, folds=5):
    """(train, val, test). mode "split": the manifest's column. mode "folds": fold k = test, k + 1 = val."""
    if mode == "split":
        return tuple([c for c in clips if c["part"] == p] for p in ("train", "val", "test"))
    val = (fold + 1) % folds
    return (
        [c for c in clips if c["fold"] not in (fold, val)],
        [c for c in clips if c["fold"] == val],
        [c for c in clips if c["fold"] == fold],
    )


def check_groups(train, val, test):
    """No source video in two parts."""
    sets = [{c["source_video"] for c in p} for p in (train, val, test)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]), "a source video is in two parts"


# ----------------------------------------------------------------------------- metrics from saved scores (no torch)


def _ap_auc(pos, neg):
    """(average precision, ROC AUC) or (None, None) when a class is empty."""
    if not len(pos) or not len(neg):
        return None, None
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, s = np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]
    return float(average_precision_score(y, s)), float(roc_auc_score(y, s))


def _at(times, risks, seconds_before):
    """The risk of the window that ends nearest to `seconds_before` the impact."""
    return float(risks[int(np.argmin(np.abs(np.asarray(times) + seconds_before)))])


def separation(scores, clips, positive, negative):
    """AP and AUC of `positive` classes against `negative` classes, scored like fcw_student.validate: a positive at
    0.5, 1.0 and 1.5 s before its impact; a normal clip at its last window; a near-miss used as a negative at the
    same cut as the positives. Mean over the three cuts."""
    have = [c for c in clips if c["id"] in scores]
    aps, aucs, n_pos, n_neg = [], [], 0, 0
    for cut in CUTS:
        pos = [_at(*scores[c["id"]], cut) for c in have if c["cls"] in positive]
        neg = [
            _at(*scores[c["id"]], cut) if c["cls"] != "normal" else float(scores[c["id"]][1][-1])
            for c in have
            if c["cls"] in negative
        ]
        ap, auc = _ap_auc(pos, neg)
        n_pos, n_neg = len(pos), len(neg)
        if ap is None:
            return dict(AP=None, AUC=None, positives=n_pos, negatives=n_neg)
        aps.append(ap)
        aucs.append(auc)
    return dict(AP=float(np.mean(aps)), AUC=float(np.mean(aucs)), positives=n_pos, negatives=n_neg)


def recall_at(scores, clips, cls, thresholds=None):
    """Share of `cls` clips whose risk reaches each threshold in a window ending in the last 1.5 s before the impact."""
    thresholds = thresholds or THRESHOLDS
    peaks = {}
    for c in clips:
        if c["cls"] == cls and c["id"] in scores:
            t, r = (np.asarray(v) for v in scores[c["id"]])
            late = r[t >= -WINDOW - 1e-6]
            peaks[c["id"]] = float(late.max()) if len(late) else float(r[-1])
    out = {"clips": len(peaks), "peak_risk": {k: round(v, 4) for k, v in sorted(peaks.items())}}
    for name, thr in thresholds.items():
        out[name] = None if not peaks else float(np.mean([v >= thr for v in peaks.values()]))
    return out


def false_alerts(scores, clips, thresholds=None, stride=STRIDE):
    """Normal driving: alerts per hour (an alert = the risk reaching a threshold after a window below it, or in the
    first window of a clip) and the share of windows at or above it. By kind of source and over all."""
    thresholds = thresholds or THRESHOLDS
    out = {}
    for kind in ("all", "compilation", "drive"):
        chosen = [c for c in clips if c["cls"] == "normal" and c["id"] in scores and kind in ("all", c["source_kind"])]
        windows = sum(len(scores[c["id"]][1]) for c in chosen)
        hours = windows * stride / FPS / 3600
        row = dict(clips=len(chosen), windows=windows, hours=round(hours, 4))
        for name, thr in thresholds.items():
            alerts = high = 0
            for c in chosen:
                above = np.asarray(scores[c["id"]][1]) >= thr
                high += int(above.sum())
                alerts += int(above[0]) + int((above[1:] & ~above[:-1]).sum()) if len(above) else 0
            row[name] = dict(
                alerts=alerts,
                per_hour=None if not hours else round(alerts / hours, 2),
                share_of_windows=None if not windows else round(high / windows, 5),
            )
        out[kind] = row
    return out


def vn_metrics(scores, clips, thresholds=None):
    """Everything reported on a set of held-out Vietnamese clips. scores: {clip id: (times, risks)}."""
    return dict(
        clips={k: sum(c["cls"] == k and c["id"] in scores for c in clips) for k in ("crash", "near_miss", "normal")},
        crash_vs_normal=separation(scores, clips, ("crash",), ("normal",)),
        crash_or_near_miss_vs_normal=separation(scores, clips, ("crash", "near_miss"), ("normal",)),
        crash_vs_near_miss_or_normal=separation(scores, clips, ("crash",), ("near_miss", "normal")),
        near_miss_vs_normal=separation(scores, clips, ("near_miss",), ("normal",)),
        crash_recall=recall_at(scores, clips, "crash", thresholds),
        near_miss_alert_rate=recall_at(scores, clips, "near_miss", thresholds),
        false_alerts=false_alerts(scores, clips, thresholds),
    )


def vietnamese_only(clips):
    """Held-out clips without the foreign footage (manifest column `foreign`): the set the headline numbers use."""
    return [c for c in clips if not c.get("foreign")]


def combine_validation(nexar, vn):
    """The number the kept epoch is chosen by: the mean of the Nexar val mAP and the Vietnamese val mAP (either alone
    when the other part has no positives or no negatives)."""
    have = [m for m in (nexar, vn) if m]
    if not have:
        return dict(mAP=0.0, AUC=0.0, nexar=None, vn=None)
    out = dict(mAP=float(np.mean([m["mAP"] for m in have])), AUC=float(np.mean([m["AUC"] for m in have])))
    out.update(nexar=nexar, vn=vn)
    return out


def vn_teacher_targets(plan, value):
    """Stand-in teacher values for the Vietnamese windows, which BADAS-Open never scored: `value` for a "yes" window
    and 1 - value for a "no" window (0.995 is what the teacher gives a clear Nexar collision). Without them
    train_student uses the hard label itself as the teacher target, i.e. a logit of +-9.2, and the 0.6 x 16 x KL
    term then pulls the Vietnamese windows much harder than any Nexar window.
    plan: fcw_student._plan(clips) = [(clip, end frames, label, draws)]."""
    return {(c["id"], c["index"], e): (value if y else 1.0 - value) for c, ends, y, _ in plan for e in ends}


def regressed(before, after, tolerance):
    """True when the official Nexar test all-clip AP fell by more than `tolerance`."""
    return bool(before["all AP"] - after["all AP"] > tolerance)


# ----------------------------------------------------------------------------- torch side


def _student(code_dir):
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import fcw_student as S  # noqa: N812

    assert (S.FPS, S.SIZE, S.FRAMES, S.WINDOW) == (FPS, SIZE, FRAMES, WINDOW)
    return S


def load_checkpoint(S, checkpoint, code_dir, device):  # noqa: N803
    """The distilled student exactly as edge/export/student_io.load_student builds it."""
    import torch

    model = S.Student(None, code_dir=code_dir)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.net.with_cp = True  # Gradient checkpointing, as in the distillation run (memory, not results).
    return model.to(device)


def score_clips(S, model, clips, device, batch=32):  # noqa: N803
    """{clip id: (seconds before the clip's end or impact, risk)} for every scored window: all 16-frame windows of
    an event clip, one every STRIDE frames of a normal clip (the last frame always included)."""
    items = []
    for c in clips:
        step = 1 if c["cls"] != "normal" else STRIDE
        ends = list(range(c["frames"] - 1, FRAMES - 2, -step))[::-1]
        items += [(c, e) for e in ends]
    risks = S.score_windows(model, items, device, batch=batch)
    out = {}
    for (c, e), r in zip(items, risks):
        t, v = out.setdefault(c["id"], ([], []))
        t.append(float(c["times"][e]))
        v.append(float(r))
    return out


def cache(args):
    S = _student(args.code_dir)  # noqa: N806
    from fcw_ssl import Progress

    log = Progress(args.run, "vn_cache")
    workers = args.workers or max(2, (os.cpu_count() or 2) - 1)
    if args.data and not args.skip_nexar:
        split = json.load(open(args.split))
        S.build_cache(S.train_rows(args.data, split), args.nexar_cache, workers=workers, log=log)
        S.build_cache(S.test_rows(args.data), args.nexar_cache, workers=workers, log=log)
    manifest = read_manifest(args.vn)
    S.build_cache(vn_rows(args.vn, manifest, S.T_TRAIN), args.vn_cache, workers=workers, log=log)
    clips = attach(S.load_cache(args.vn_cache, "vn"), manifest)
    counts = {k: sum(c["cls"] == k for c in clips) for k in ("crash", "near_miss", "normal")}
    usable = sum(int(m["usable"]) for m in manifest)
    log(f"cache done | Vietnamese clips cached {len(clips)} of {usable} usable: {counts}", step=1, total=1)


def _nexar_parts(S, args, log):  # noqa: N803
    """(train, val, official test) clips of the Nexar cache. --smoke: a few official test clips stand in for the
    train and val parts (the Mac has no Nexar train videos); nothing scored in a smoke run means anything."""
    if not args.smoke:
        train, val = S.load_cache(args.nexar_cache, "train"), S.load_cache(args.nexar_cache, "val")
        test = S.load_cache(args.nexar_cache, "test-public") + S.load_cache(args.nexar_cache, "test-private")
        if args.nexar_fraction < 1:
            train = [c for i, c in enumerate(train) if (i * 7919) % 1000 < 1000 * args.nexar_fraction]
        return train, val, test
    public, private = S.load_cache(args.nexar_cache, "test-public"), S.load_cache(args.nexar_cache, "test-private")
    n = args.smoke_clips

    def some(clips, label, a, b):
        return [c for c in clips if c["label"] == label][a:b]

    train = some(public, 1, 0, n) + some(public, 0, 0, n)
    val = some(public, 1, n, 2 * n) + some(public, 0, n, 2 * n)
    test = some(private, 1, 0, n) + some(private, 0, 0, n)
    log(f"SMOKE: Nexar stand-ins from the official test cache: train {len(train)}, val {len(val)}, test {len(test)}")
    return train, val, test


def _smoke_subset(clips, n):
    """A handful of Vietnamese clips of every class in every part of the fixed split."""
    out = []
    for part in ("train", "val", "test"):
        for cls in ("crash", "near_miss", "normal"):
            out += [c for c in clips if c["part"] == part and c["cls"] == cls][:n]
    return out


def run(args):
    import torch

    S = _student(args.code_dir)  # noqa: N806
    from fcw_ssl import Progress

    name = args.name or f"vn_ft_{args.near_miss}_{args.mode}" + ("_smoke" if args.smoke else "")
    run_dir = Path(args.run)
    run_dir.mkdir(parents=True, exist_ok=True)
    progress = Progress(run_dir, name)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.smoke:
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        args.epochs, args.batch, args.warmup, args.vn_repeat = 1, 2, 0, 1
    state = dict(run=0, runs=1)

    def log(line):  # train_student prints "<name> epoch k/N ...": percent over all runs.
        k = line.split(" epoch ")[1].split("/")[0] if " epoch " in line else None
        done = state["run"] * args.epochs + (int(k) if k and k.isdigit() else 0)
        progress(line, step=done, total=state["runs"] * args.epochs)

    manifest = read_manifest(args.vn)
    vn = with_labels(attach(S.load_cache(args.vn_cache, "vn"), manifest), args.near_miss, args.min_confidence)
    if args.exclude_foreign:
        vn = vietnamese_only(vn)
    if args.smoke:
        vn = _smoke_subset(vn, args.smoke_clips)
    nexar_train, nexar_val, nexar_test = _nexar_parts(S, args, log)
    log(
        f"{name}: device {device} | near-miss {args.near_miss} | Vietnamese clips {len(vn)} | Nexar train "
        f"{len(nexar_train)} val {len(nexar_val)} test {len(nexar_test)}"
    )
    soft = None
    if args.soft and not args.no_kd and Path(args.soft).exists():
        soft = {
            (k.split("|")[0], int(k.split("|")[1]), int(k.split("|")[2])): v
            for k, v in json.load(open(args.soft)).items()
        }
        log(f"teacher soft labels for the Nexar windows: {len(soft)}")
    else:
        log("no teacher soft labels: hard labels only")

    # Before: the checkpoint, on every Vietnamese clip and on the official Nexar test (once).
    before_file = run_dir / f"{name}_before.json"
    if before_file.exists():
        before = json.loads(before_file.read_text())
    else:
        model = load_checkpoint(S, args.checkpoint, args.code_dir, device)
        before = dict(
            vn_scores=score_clips(S, model, vn, device),
            nexar_scores=S.score_test(model, nexar_test, device),
        )
        before_file.write_text(json.dumps(before))
        del model
    before["nexar"] = S.official(before["nexar_scores"], args.solution)
    log(f"before: Nexar official {json.dumps({k: round(v, 4) for k, v in before['nexar'].items()})}")

    base_validate = S.validate

    def validate(model, clips, device):
        """Nexar val and Vietnamese val apart; the mean of their mAPs picks the epoch."""

        def both(part):
            return part if {c["label"] for c in part} == {0, 1} else None

        nx, v = both([c for c in clips if not c.get("vn")]), both([c for c in clips if c.get("vn")])
        return combine_validation(
            base_validate(model, nx, device) if nx else None, base_validate(model, v, device) if v else None
        )

    folds = sorted({int(m["fold"]) for m in manifest})
    todo = ["split"] if args.mode == "split" else [int(f) for f in (args.folds.split(",") if args.folds else folds)]
    state["runs"] = len(todo)
    runs, pooled_after, held_out = [], {}, []
    for index, fold in enumerate(todo):
        state["run"] = index
        run_name = name if fold == "split" else f"{name}_fold{fold}"
        done_file = run_dir / f"{run_name}_run.json"
        train, val, test = parts(vn, args.mode, None if fold == "split" else fold, len(folds))
        check_groups(train, val, test)
        if done_file.exists():
            result = json.loads(done_file.read_text())
            log(f"{run_name}: already done")
        else:
            started = time.time()
            model = load_checkpoint(S, args.checkpoint, args.code_dir, device)
            run_soft = soft
            if soft is not None and args.vn_teacher > 0:
                run_soft = {**soft, **vn_teacher_targets(S._plan(train), args.vn_teacher)}
                log(f"{run_name}: stand-in teacher values for {len(run_soft) - len(soft)} Vietnamese windows")
            if run_soft is not None and args.kd_pos_floor > 0:  # longer horizon: positive windows the teacher scores low
                raised = 0
                for c, ends, y, d in S._plan(nexar_train + train):
                    if y == 1.0:
                        for e in ends:
                            key = (c["id"], c["index"], e)
                            if run_soft.get(key, 1.0) < args.kd_pos_floor:
                                run_soft[key] = args.kd_pos_floor; raised += 1
                log(f"{run_name}: horizon {S.WINDOW} s, teacher targets raised to {args.kd_pos_floor} on {raised} positive windows")
            S.validate = validate
            try:
                best = S.train_student(
                    model,
                    nexar_train + train * args.vn_repeat,
                    nexar_val + val,
                    device,
                    str(run_dir),
                    run_name,
                    epochs=args.epochs,
                    batch=args.batch,
                    lr=args.lr,
                    warmup=args.warmup,
                    log=log,
                    soft=run_soft,
                )
            finally:
                S.validate = base_validate
            result = dict(
                run=run_name,
                fold=fold,
                best=best,
                train_clips=_counts(train),
                val_clips=_counts(val),
                test_clips=_counts(test),
                vn_scores=score_clips(S, model, test, device),
                nexar_scores=S.score_test(model, nexar_test, device),
                minutes=round((time.time() - started) / 60, 1),
            )
            done_file.write_text(json.dumps(result))
            if fold != "split" and not args.keep_fold_weights:
                (run_dir / f"{run_name}.pt").unlink(missing_ok=True)
            del model
        result["nexar"] = S.official(result["nexar_scores"], args.solution)
        result["vn_after"] = vn_metrics(result["vn_scores"], vietnamese_only(test))
        result["vn_before"] = vn_metrics(before["vn_scores"], vietnamese_only(test))
        pooled_after.update(result["vn_scores"])
        held_out += test
        runs.append({k: v for k, v in result.items() if not k.endswith("_scores")})
        a, b = result["vn_after"]["crash_vs_normal"], result["vn_before"]["crash_vs_normal"]
        log(
            f"{run_name}: held-out crash vs normal AP {b['AP']} -> {a['AP']} | Nexar all AP "
            f"{before['nexar']['all AP']:.4f} -> {result['nexar']['all AP']:.4f}"
        )

    nexar_after = {k: float(np.mean([r["nexar"][k] for r in runs])) for k in before["nexar"] if k != "missing clips"}
    worst = min(runs, key=lambda r: r["nexar"]["all AP"])["nexar"]
    report = dict(
        name=name,
        smoke=bool(args.smoke),
        note="SMOKE RUN: plumbing only, the numbers mean nothing" if args.smoke else "",
        near_miss=args.near_miss,
        mode=args.mode,
        checkpoint=Path(args.checkpoint).name,
        device=str(device),
        thresholds=THRESHOLDS,
        settings=dict(
            epochs=args.epochs,
            batch=args.batch,
            lr=args.lr,
            warmup=args.warmup,
            vn_repeat=args.vn_repeat,
            nexar_fraction=args.nexar_fraction,
            kd=soft is not None,
            vn_teacher=args.vn_teacher,
            exclude_foreign=args.exclude_foreign,
            min_confidence=args.min_confidence,
            regress_tolerance=args.regress,
        ),
        held_out_clips=_counts(vietnamese_only(held_out)),
        held_out_clips_with_foreign=_counts(held_out),
        before=dict(
            vn=vn_metrics(before["vn_scores"], vietnamese_only(held_out)),
            vn_with_foreign=vn_metrics(before["vn_scores"], held_out),
            nexar=before["nexar"],
        ),
        after=dict(
            vn=vn_metrics(pooled_after, vietnamese_only(held_out)),
            vn_with_foreign=vn_metrics(pooled_after, held_out),
            nexar_mean=nexar_after,
            nexar_worst_run=worst,
        ),
        nexar_regressed=regressed(before["nexar"], worst, args.regress),
        runs=runs,
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    results = Path(args.results or run_dir)
    results.mkdir(parents=True, exist_ok=True)
    target = results / (("vn_finetune_smoke" if args.smoke else f"vn_finetune_{args.near_miss}_{args.mode}") + ".json")
    target.write_text(json.dumps(report, indent=1))
    state["run"] = len(todo)
    log(f"DONE {target} | " + headline(report))
    return report


def _counts(clips):
    return {k: sum(c["cls"] == k for c in clips) for k in ("crash", "near_miss", "normal")}


def headline(report):
    b, a = report["before"], report["after"]

    def f(v):
        return "n/a" if v is None else f"{v:.3f}"

    return (
        f"crash vs normal AP {f(b['vn']['crash_vs_normal']['AP'])} -> {f(a['vn']['crash_vs_normal']['AP'])} | "
        f"crash recall at warn {f(b['vn']['crash_recall']['warn'])} -> {f(a['vn']['crash_recall']['warn'])} | "
        f"false alerts/h at warn {b['vn']['false_alerts']['all']['warn']['per_hour']} -> "
        f"{a['vn']['false_alerts']['all']['warn']['per_hour']} | Nexar all AP {f(b['nexar']['all AP'])} -> "
        f"{f(a['nexar_mean']['all AP'])} (worst run {f(a['nexar_worst_run']['all AP'])}) | "
        f"Nexar regressed: {report['nexar_regressed']}"
    )


def summary(args):
    """One table over every finished vn_finetune_*.json in --run; also written as vn_finetune_summary.json."""
    rows = []
    for path in sorted(Path(args.run).glob("vn_finetune_*.json")):
        if path.name in ("vn_finetune_summary.json", "vn_finetune_smoke.json"):
            continue
        r = json.loads(path.read_text())
        print(f"{r['name']}: {headline(r)}")
        rows.append(
            dict(
                name=r["name"],
                near_miss=r["near_miss"],
                mode=r["mode"],
                held_out_clips=r["held_out_clips"],
                before=r["before"],
                after=r["after"],
                nexar_regressed=r["nexar_regressed"],
                settings=r["settings"],
            )
        )
    target = Path(args.results or args.run) / "vn_finetune_summary.json"
    target.write_text(json.dumps(dict(thresholds=THRESHOLDS, runs=rows), indent=1))
    print("written", target)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(c):
        c.add_argument("--vn", default="work/vn-finetune", help="the folder vn_dataset.py wrote (unzipped)")
        c.add_argument("--vn-cache", default="work/vn224")
        c.add_argument("--nexar-cache", default="work/clips224")
        c.add_argument("--run", default=OUT + "/vn_ft", help="status files, weights, per-run results")
        c.add_argument("--code-dir", default="vendor", help="folder with modeling_finetune.py")

    c = sub.add_parser("cache")
    common(c)
    c.add_argument("--data", default="work/nexar")
    c.add_argument("--split", default=OUT + "/split.json")
    c.add_argument("--skip-nexar", action="store_true", help="only the Vietnamese clips")
    c.add_argument("--workers", type=int)
    r = sub.add_parser("run")
    common(r)
    r.add_argument("--near-miss", choices=("positive", "negative"), default="positive")
    r.add_argument("--mode", choices=("split", "folds"), default="split")
    r.add_argument("--folds", help="comma-separated folds to run in --mode folds (default: all)")
    r.add_argument("--checkpoint", default=OUT + "/student_vits_kd.pt")
    r.add_argument("--soft", default=OUT + "/teacher_soft_train.json")
    r.add_argument("--no-kd", action="store_true")
    r.add_argument("--kd-pos-floor", type=float, default=0.0, help="minimum teacher target on positive windows (FCW_WINDOW=3 runs)")
    r.add_argument("--vn-teacher", type=float, default=0.995, help="stand-in teacher value of a Vietnamese yes-window")
    r.add_argument("--solution", default="work/nexar/solution.csv")
    r.add_argument("--results", help="folder for vn_finetune_<setting>_<mode>.json (default: --run)")
    r.add_argument("--name")
    r.add_argument("--epochs", type=int, default=6)
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--lr", type=float, default=5e-5, help="the distillation run used 3e-4 from the K710 weights")
    r.add_argument("--warmup", type=int, default=1)
    r.add_argument("--vn-repeat", type=int, default=1, help="times each Vietnamese train clip is drawn per epoch")
    r.add_argument("--nexar-fraction", type=float, default=1.0, help="share of the Nexar train clips used")
    r.add_argument(
        "--min-confidence", type=float, default=0.5, help="events labelled below this are left out (vn_dataset floor)"
    )
    r.add_argument("--exclude-foreign", action="store_true", help="do not train on clips marked foreign either")
    r.add_argument("--regress", type=float, default=0.01, help="allowed drop of the official Nexar all-clip AP")
    r.add_argument("--keep-fold-weights", action="store_true")
    r.add_argument("--device")
    r.add_argument("--smoke", action="store_true", help="CPU plumbing check: a handful of clips, one epoch")
    r.add_argument("--smoke-clips", type=int, default=2)
    s = sub.add_parser("summary")
    s.add_argument("--run", default=OUT + "/vn_ft")
    s.add_argument("--results")
    args = p.parse_args(argv)
    {"cache": cache, "run": run, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
