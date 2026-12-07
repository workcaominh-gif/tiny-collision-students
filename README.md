# tiny-collision-students

A failed attempt, documented honestly: shrink a collision-anticipation video model so it runs on a phone and still reaches
about 0.90 mAP on the Nexar official test. The big teacher family (ViT-S, ~22 M parameters) reaches 0.90 to 0.91. Six small students
(FastViT-T12 and SA12, X3D-M, MoViNet-A2, 4 to 11 M parameters, 6 to 22 MB as Core ML fp16) distilled from those teachers
reached 0.77 to 0.82 public and 0.83 to 0.86 private. The goal was not met, and on a Mac GPU the small students were not even faster
than the ViT-S model run on its last 8 frames. The repo also records a real deployment bug: all 16-frame Core ML packages declare a
Float16 input, and an app loader that required Float32 rejected them. The work was stopped on 5 Dec 2026.

## Demo

<!-- inline-videos -->
**Full demo video (media/demo.mp4, 34 s)** ([full-quality file](media/demo.mp4))

https://github.com/user-attachments/assets/df548960-55a9-4b7d-92b9-02cab28d2e74


[Full demo video (media/demo.mp4, 34 s)](media/demo.mp4): three Nexar test clips (two collisions at about 8 s, one normal drive), video on top, risk over time below. The red curve is the FastViT-T12 student (7.3 M parameters, `release/pt/fastvit_t12_badas_taught_best.pt`) run on 16-frame windows every 0.125 s, through the same per-frame graph that was exported to Core ML. The grey curve is the BADAS-Open teacher, read from a precomputed series (`results/nexar_demo_series.json`); its weights are not in this repo. The WARNING banner shows when the student is at or above 0.5 (danger 0.9): these are fixed illustration levels, not calibrated thresholds. On these clips the student reaches 0.99 near both collisions and peaks at 0.08 on the normal clip (3 clips; the clips may overlap the Nexar train data the student learned from, unverified). Footage: Nexar Collision Prediction dataset excerpts, cited in the video end card and under Data and licences. This is a Mac render with PyTorch; there is no phone screen recording of these models (none was found) and no on-phone latency was measured (unverified: the app logged per-model milliseconds, but no log with numbers was found). Latency in the chart below is from the Mac, not the phone.

![latency and size versus official-test mAP](media/latency_size_vs_ap.png)

The chart is made by `scripts/make_chart.py` from `results/students.csv`.

## Results

Nexar official test (1344 clips, public 672 / private 672; score = mean AP over the three groups of `solution.csv`, which are read as the 0.5 / 1.0 / 1.5 s horizons (unverified); the risk of the window ending at the last frame of each clip; Mac, MPS fp32) [1][2]. The 95 % bootstrap intervals are about +-0.03 (public) so differences below about 0.02 are not significant [1].

| model | teacher | params (M) | Core ML fp16 | GFLOPs / window | Mac latency, GPU (ms) | public mAP | private mAP |
|---|---|---|---|---|---|---|---|
| BADAS-Open (published number, not re-run) | n/a | n/a | n/a | n/a | n/a | 0.908 | 0.900 |
| ViT-S "A+", last 8 frames, 224 px (reference) | n/a | 21.9 | 44.5 MB | 45.6 | 29.5 | 0.9134 | 0.9013 |
| ViT-S "A+", last 8 frames, 160 px (reference) | n/a | 21.9 | 44.3 MB | 21.1 | 17.6 | 0.888 | 0.878 |
| MoViNet-A2, 16x224 | A+ | 5.7 | 6.0 MB | 7.4 | 29.4 | 0.8043 | 0.8297 |
| X3D-M, 16x224 (v2 run) | A+ | 4.3 | 7.2 MB | 9.5 | 28.8 | 0.7719 | 0.8356 |
| X3D-M, 16x224 (v1 run) | A+ | 4.3 | 7.2 MB | 9.5 | 27.3 | 0.758 | 0.847 |
| FastViT joint-mid SA12, 16 frames | A+ | 5.3 | 10.1 MB | 41.3 | 35.3 | 0.7999 | 0.8559 |
| FastViT-T12 + temporal head (v1) | BADAS-Open | 7.3 | 14.7 MB | 34.8 | 37.7 | 0.8016 | 0.8638 |
| FastViT-T12 + temporal head (v1) | kd_vn | 7.3 | not exported | n/a | n/a | 0.7980 | 0.8561 |
| FastViT-SA12 v2 (`u1_sa12`) | A+ | 11.2 | 22.4 MB | 48.4 | 40.5 | 0.8192 | 0.8622 |
| FastViT-T12 v2 (`u1_t12`) | A+ | 7.3 | not exported | n/a | n/a | 0.7474 | 0.8272 |

Goal: 0.90. Not reached by any student. Package sizes are exact bytes in decimal MB (a `du` listing in MiB gives smaller numbers, e.g. 21.3 for SA12). "GFLOPs / window" counts two per multiply-add for the whole exported 16-frame graph, so per-frame students re-run the encoder on all 16 frames [3]. The X3D-M v1 pair comes from a hard-coded value in the export script and a plan note; no per-model result file for that run was found [3][6]. Parameter counts are from the export reports (the PyTorch model with its training head counts 7.33 M for T12).

Own 300-video Nexar split (held out from the 1500 labelled training videos; AP = mean of the 0.5 / 1.0 / 1.5 s cuts; this split is not the official test and its numbers are not comparable with the table above) [4]:

| model | AP |
|---|---|
| BADAS-Open | 0.905 |
| ViT-S R3 | 0.852 |
| ViT-S kd_vn (teacher of the first students) | 0.836 |
| FastViT-T12 taught by BADAS-Open | 0.769 |
| FastViT-T12 taught by kd_vn | 0.696 |
| head on openpilot hidden-state features, taught by kd_vn | 0.61 |

Validation (150 clips, the set used to pick checkpoints): kd_vn-taught T12 best 0.813 (15 min, then fell to 0.802 while the training loss kept dropping); BADAS-taught T12 best 0.840 at 30 min, then 0.838 and 0.837 [7]. The drop from 0.813 to 0.696 on the 300 split is not explained by a bug found in the code (see below).

Cheaper ViT-S without any retraining, same official test [5]: 8 frames at 224 px 0.9134 / 0.9013 (22.8 GMACs), 160 px 0.8882 / 0.8783 (10.2 GMACs), 128 px 0.8484 / 0.8649 (6.2 GMACs), 16 frames at 224 px 0.9109 / 0.9030 (56.9 GMACs).

Event recall at 0.5 / 1 / 2 false alerts per hour: not measured on the official test. The 300-split evaluation could not resolve those budgets (only 0.26 hours of normal driving) [4].

Footnotes (original paths in the private research repo, copies of the files in `results/`):
1. `eval/results/fcw/students_nexar_2026-12-03/official_test.md` -> `results/official_test_notes.md`
2. `students_nexar_2026-12-03/official_v2/*.json` and `fastvit_v2_2026-12-04/official_movinet/movinet_a2.json` -> `results/official_test_students.json`
3. `fastvit_v2_2026-12-04/coreml/*.report.json` -> `results/coreml_reports/`, and the model-name table in `src/fcw_coreml_manifest.py`
4. `fastvit_v2_2026-12-04/eval_nx_badas/eval.md` -> `results/split300_eval.md`
5. `fastvit_v2_2026-12-04/vits_cheaper_table.txt` -> `results/vits_cheaper_table.md`
6. `docs/GAPCAT_SMALL_VIDEO_FCW_PLAN.md` (the 0.758 official public number for X3D-M v1; the plan text is summarised below)
7. `students_nexar_2026-12-03/drive/out/{nb,nb_badas}/e2e_best.json` and `train_e2e.log`

## What worked / what failed

Worked:
- A working distillation, Core ML export and parity pipeline for five backbones. Every exported package passed a Mac parity gate on 20 real windows on at least one compute-unit setting, and `scripts/smoke_test.py` re-checks one of them.
- A clean official-test scorer (`src/fastvit_official_test.py`) that reproduces the teacher's recorded 0.9111 / 0.9023 to within 0.0007.
- BADAS-Open logits as the only teacher gave a slightly better student than the kd_vn teacher (0.769 against 0.696 on the 300 split; official 0.8016 / 0.8638 against 0.7980 / 0.8561), but both are inside the noise on the official test.

Failed:
- No student reached 0.90. The best (FastViT-SA12 v2) is 0.819 / 0.862, about 0.09 and 0.04 under the A+ teacher, and the gap is largest at the 1.5 s horizon.
- The distillation overfit. Student training loss fell while validation stayed flat or dropped. The teachers had already seen the same 1,050 training videos, so their logits there are close to copies of the labels (little extra information for the student). The "extra unlabelled video" in the first recipes was the same Nexar videos.
- Validation did not predict the test. The validation set has 75 positive clips (AP standard error about 0.04, an estimate), and the checkpoint was the best of about eight. X3D-M: 0.858 on validation, 0.758 on the official public split.
- The small models are not faster in the form that was exported. A per-frame encoder re-run on all 16 frames costs 35 to 48 GFLOPs per window for FastViT, about the same as the ViT-S on 8 frames (45.6). On the Mac GPU the ViT-S 8-frame package took 29.5 ms, the 160 px version 17.6 ms and was more accurate (0.888 / 0.878) than any student. A split encoder/head form that runs the encoder once per new frame was exported for SA12 (`docs/U1_SPLIT_COREML.md`) but its latency was not measured and no app integration was tested.
- Mobile video CNNs (X3D, MoViNet) also did poorly on collisions in published work: the best published small model near 0.9 is itself a small video transformer, not a mobile CNN. The literature check was done by the agents and the claim is not independently verified.
- A head on openpilot hidden-state features scored 0.61 on the 300 split.
- The Float16 input bug (next section).

## The Float16 bug

See `docs/FLOAT16_INPUT_BUG.md`. Summary: the fp16 Core ML packages declare Float16 inputs; the app's loader needed Float32, failed, and silently fell back to another model. Lesson: check the declared dtype of every package, and never fall back silently while comparing models.

## How it works

```mermaid
flowchart LR
  V[Nexar clips, 16 frames at 8 fps, 224 px] --> T[Teacher: ViT-S A+ or BADAS-Open]
  T -->|logit, optional 384-d embedding| L[Loss: BCE on labels + Huber on teacher logit + feature cosine]
  V --> S[Student: FastViT-T12/SA12 per frame + causal temporal head, or X3D-M / MoViNet-A2 on the whole window]
  S --> L
  S --> E[Core ML fp16 export + parity check on real windows]
  E --> O[Official-test scoring, Mac]
```

- v1 (`fastvit_student.py`, `fastvit_train.py`): FastViT-T12 per frame on a 2-frame stack, causal temporal head, two stages (head on frozen features, then end to end), time-budgeted.
- v2 (`fastvit_v2_*.py`): spatial tokens, sequence training (encode a 41-frame clip once, supervise 13 windows), feature distillation from A+ (384-d embedding, 4x4 token map, embedding 1 s and 2 s ahead), EMA weights.
- video students (`vidstudent_train.py`): Kinetics-pretrained X3D-M or MoViNet-A2 on the 16-frame window, BADAS-2.0-style loss (0.3 BCE + 0.6 Huber on logit + 0.1 feature cosine).
- `fcw_coreml_export.py`: per-package Core ML export with parity on real official-test windows and a latency table.

## How to run

Python 3.11, CPU or Apple MPS (about 20 s per 10 s clip on an M-series Mac).

```bash
git clone <this repo> && cd tiny-collision-students
python3.11 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt            # coremltools is only needed for the optional Core ML check below

# 1. weights: download fastvit_t12_badas_taught_best.pt from the GitHub Release of this repo
mkdir -p release/pt && mv ~/Downloads/fastvit_t12_badas_taught_best.pt release/pt/

# 2. smoke test, no data (expected: "params 7.33 M, torch risk 0.11024" with the checkpoint)
python scripts/smoke_test.py --ckpt release/pt/fastvit_t12_badas_taught_best.pt

# 3. the demo: student curve + precomputed teacher curve on the three bundled Nexar clips
python scripts/render_demo.py --ckpt release/pt/fastvit_t12_badas_taught_best.pt \
    --clip media/clips/clip_00132.mp4 media/clips/clip_00546.mp4 media/clips/clip_01969.mp4 \
    --out demo.mp4 --gif demo_preview.gif
# expected output: one line per clip, e.g. "media/clips/clip_00132.mp4 {'FastViT-T12': 0.987, 'BADAS-Open': 0.996}"
# (maximum risk per clip), then "wrote demo.mp4" and "wrote demo_preview.gif"; demo.mp4 is about 2 MB

# optional, macOS only: compare with a Core ML package (needs the .mlpackage from the Release in release/coreml/)
python scripts/smoke_test.py --ckpt release/pt/fastvit_t12_badas_taught_best.pt \
                             --coreml release/coreml/fcw_nb_badas_fp16.mlpackage
python scripts/make_chart.py               # redraws the chart
```

Steps 2 and 3 were run with Python 3.11.15 and the pinned torch / timm versions, in an existing venv (not a fresh `pip install`; unverified for a clean install). The Core ML comparison and `make_chart.py` were not re-run for this update.

Training and scoring need data that is not in this repo: the Nexar videos from Hugging Face (accept their licence), frame caches built with
`src/fcw_student.py`, the teacher checkpoints, and `modeling_finetune.py` from the VideoMAE V2 repository in `src/vendor/`.
Entry points (from `src/`): `fastvit_teacher_scores.py` (teacher logits), `fastvit_train.py head|e2e` (v1), `fastvit_v2_train.py` (v2),
`vidstudent_train.py` (X3D / MoViNet), `fastvit_official_test.py` (official-test scoring), `fcw_coreml_export.py` (Core ML).
Default paths are `data/`, `ckpt/`, `work/`, `results/` relative to the folder you run from; the argparse help shows each flag.
Only the smoke test was re-run when this repo was assembled; the training scripts were copied unchanged apart from paths and were not re-run.

## Checkpoints

See `release/CHECKPOINTS.md` (weights are not in git). Smallest working Core ML student: MoViNet-A2, 6.0 MB (research-only). Publishable with the Nexar citation: FastViT-T12 taught by BADAS-Open, 29.7 MB `.pt` / 14.7 MB Core ML.

## Data and licences

- Nexar Collision Prediction (Nexar Open Data License). Citation below.
- Teachers: BADAS-Open (Apache-2.0 as published), our own ViT-S "A+" (pre-trained on a mix of driving video including research-licensed sets: students taught by it are research-only) and kd_vn (fine-tuned on web dashcam clips: research-only).
- FastViT (Apple Sample Code licence, via timm), X3D (pytorchvideo), MoViNet (port licence not checked). Details in `NOTICE.md`.

## Limitations

- Latency and GFLOPs are Mac / graph numbers; nothing was measured on a phone.
- Thresholds were never calibrated for the small models; event recall at fixed false alerts per hour was not measured.
- The official-test groups are read as 0.5 / 1.0 / 1.5 s by position (unverified).
- Intervals are wide (+-0.03); only the gaps to the teacher (0.04 or more) are clearly outside them.
- Results are one run per recipe; no seeds were repeated.

## Citation

- Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
- BADAS-Open (Nexar), the teacher of the publishable student.
- Apple ml-fastvit: Vasu et al., "FastViT: A Fast Hybrid Vision Transformer using Structural Reparameterization", ICCV 2023.
- X3D: Feichtenhofer, "X3D: Expanding Architectures for Efficient Video Recognition", CVPR 2020. MoViNet: Kondratyuk et al., "MoViNets: Mobile Video Networks for Efficient Video Recognition", CVPR 2021.
- VideoMAE V2: Wang et al., CVPR 2023 (backbone of the teacher).
