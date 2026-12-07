# FastViT students on the official Nexar test (4/12/2026)

Official test = 1344 clips (public 672 / private 672 with solution.csv groups), score = mean AP over the 3 groups of solution.csv, public and private apart. Rule reused from `fcw_student.score_test` + `fcw_student.official` (risk of the window ending at the last frame of each clip; 16 frames at 8 fps, squashed 224x224). No new metric. Test clips were used for reporting only, never for any choice.

Script: `src/fastvit_official_test.py` (+ `fastvit_official_report.py`). Scores/json: local scores folder. Device: Apple MPS, fp32.
Frames: the local frame cache `export/cache224` (24 frames per clip, built by `fcw_student.build_cache`). A fresh `decode_rgb` of 3 clips differs from the cache by at most 4 grey levels (decoder noise).

## Results

| model | public mAP [95% CI] | private mAP [95% CI] | recorded pub / priv | public AP 0.5 / 1.0 / 1.5 s | private AP 0.5 / 1.0 / 1.5 s |
|---|---|---|---|---|---|
| BADAS-Open (published, not rerun) | 0.908 | 0.900 | 0.908 / 0.900 | n/a | n/a |
| ViT-S A+ (versionAplus_final.pt) | 0.9109 [0.881, 0.938] | 0.9030 [0.874, 0.930] | 0.9111 / 0.9023 | 0.9282 / 0.9270 / 0.8775 | 0.9183 / 0.9081 / 0.8826 |
| ViT-S kd_vn | 0.9037 [0.871, 0.933] | 0.8755 [0.842, 0.908] | none found | 0.9212 / 0.9206 / 0.8694 | 0.9075 / 0.8905 / 0.8286 |
| ViT-S kd (before VN fine-tune) | 0.8928 [0.855, 0.928] | 0.8868 [0.853, 0.917] | 0.8926 / 0.8858 (from student_vits_kd_test.json) | 0.9164 / 0.9070 / 0.8550 | 0.9045 / 0.8982 / 0.8579 |
| FastViT-T12 taught by kd_vn | 0.7980 [0.749, 0.848] | 0.8561 [0.817, 0.888] | none found | 0.8455 / 0.8049 / 0.7435 | 0.8980 / 0.8479 / 0.8225 |
| FastViT-T12 taught by BADAS-Open | 0.8016 [0.755, 0.846] | 0.8638 [0.828, 0.896] | none found | 0.8566 / 0.8109 / 0.7374 | 0.8986 / 0.8893 / 0.8034 |
| FastViT-SA12 v2 g_all_sa12 (40 min, val 0.811) | 0.8001 [0.754, 0.846] | 0.8481 [0.813, 0.884] | none | 0.8489 / 0.7756 / 0.7759 | 0.8700 / 0.8623 / 0.8119 |
| FastViT-SA12 v2 r2_g_all_sa12 (best.pt as of 05:52 box time, val 0.833) | 0.8085 [0.762, 0.854] | 0.8551 [0.821, 0.890] | none | 0.8490 / 0.7886 / 0.7880 | 0.8827 / 0.8603 / 0.8223 |

95 % intervals: 1000 bootstrap resamples of clips within each group, mean over groups (percentile). Intervals are wide (about +-0.03), so differences below about 0.02 between ViT-S models are not significant on their own.
Group order 0 / 1 / 2 is read as 0.5 / 1.0 / 1.5 s (UNVERIFIED: solution.csv gives only the index 0, 1, 2; the order matches the 0.5 / 1.0 / 1.5 s rule in the repo, and AP falls with the index as expected).

Other numbers (all clips): all-AP / AUC / recall at 5 % false alarms
- A+: 0.9062 / 0.9092 / 0.586
- kd_vn: 0.8917 / 0.8970 / 0.579
- kd: 0.8916 / 0.9033 / 0.600
- FastViT taught by kd_vn: 0.8322 / 0.8440 / 0.363
- FastViT taught by BADAS-Open: 0.8419 / 0.8450 / 0.415

## Harness check against recorded numbers

- A+ : mine 0.9109 / 0.9030, recorded 0.9111 / 0.9023 (diff 0.0002 / 0.0007): reproduced.
- kd (pre-VN): mine 0.8928 / 0.8868, recorded 0.8926 / 0.8858 (scores in models/student_vits_kd_test.json rescored with the same `official`): reproduced; all-AP 0.8916 vs "about 0.891".
- kd_vn: no recorded official-test number found in the repo or docs (UNVERIFIED reference); 0.9037 / 0.8755 is new here. Its all-AP 0.8917 is close to the "about 0.891" noted earlier, which is what kd gives too.
- Small differences come from MPS fp32 vs the original GPU run.

## Reading

- Both FastViT students are clearly below the ViT-S students and BADAS-Open on the official test: about 0.80 public / 0.86 private, about 0.10 (public) and 0.04 (private) under kd_vn, outside the intervals on public.
- The two teachers give nearly the same result (BADAS-Open teacher +0.004 public, +0.008 private, inside the noise).
- FastViT is weakest at the 1.5 s group (0.74 public).
- Checkpoints were trained on Nexar train only (no VN fine-tune), so the comparison with kd_vn mixes model size and VN fine-tuning; the pre-VN ViT-S kd (0.893 / 0.887) is the fairer ViT-S reference.

## v2 checkpoints (added 4/12/2026)

Rerun for any v2 checkpoint with one line (cache and output defaults are set; MPS fp32, about 3.5 min per checkpoint):
`python fastvit_official_test.py --v2 CKPT.pt --name LABEL`  (from `eval/fcw`, python `python`). Json + scores land in `official_v2/<LABEL>.json` next to this file; several `--v2 a.pt b.pt --name A B` also work.
Same frames and rule as the v1 path: the 16 frames ending at the last frame of each clip (frame 0 duplicated as the predecessor, as in training), risk = sigmoid(logit), same `official`. The v2 rows were scored in MPS fp32, training validation used bf16 on CUDA (Nexar-val 225 clips: 0.811 and 0.833).
Reading: both v2 SA12 rows are far below A+ (0.911 / 0.903) and BADAS-Open. r2 (0.809 / 0.855) is level with FastViT-T12 v1 (0.80 / 0.86) inside the CI of about 0.03: no gain over v1 on the official test so far.
