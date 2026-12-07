# FastViT eval

Windows scored every 0.125 s (the app rate); 16867 identical windows for all models.
Thresholds are chosen on VN val + Nexar val NORMAL clips only, then applied unchanged to the test sets. The 'oracle' rows pick the threshold on the test normals themselves: ceiling only, never a result.

Calibration normals: 150 clips, 0.130 h. A budget b is only resolvable on a set when b x its normal hours >= 1 alert.
Val-side resolvability (calibration set): 0.5 FA/h: UNRESOLVED on val (threshold sits above nearly every val normal window), 1.0 FA/h: UNRESOLVED on val (threshold sits above nearly every val normal window), 2.0 FA/h: UNRESOLVED on val (threshold sits above nearly every val normal window)
NEXAR-ONLY run on the Linux/GPU path. Selection and thresholds: Nexar val only. Report set: Nexar split.json test (300). No VN data.
- nexar_test: 0.260 normal hours -> 0.5 and 1 FA/h are NOT resolvable here (fewer than 1 allowed alert); only the realised rate at the val-chosen threshold means anything.

## nexar_test

| model | budget FA/h | thr prob (from val) | realised FA/h (test) | recall all | >=0.5s | >=1s | >=2s | median lead s | crash | near-miss |
|---|---|---|---|---|---|---|---|---|---|---|
| kdvn | 0.5 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| kdvn | 1.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| kdvn | 2.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| r3 | 0.5 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| r3 | 1.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| r3 | 2.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| op_head_kdvn_taught | 0.5 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| op_head_kdvn_taught | 1.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| op_head_kdvn_taught | 2.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| badas_open | 0.5 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| badas_open | 1.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| badas_open | 2.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| fastvit_fastvit_kdvn_taught | 0.5 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| fastvit_fastvit_kdvn_taught | 1.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| fastvit_fastvit_kdvn_taught | 2.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| fastvit_fastvit_badas_taught | 0.5 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| fastvit_fastvit_badas_taught | 1.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |
| fastvit_fastvit_badas_taught | 2.0 | None | 0.0 (unresolved) | 0% | 0% | 0% | 0% | None | 0% | - |

AP (mean of the 0.5/1/1.5 s cuts): kdvn 0.836, r3 0.852, op_head_kdvn_taught 0.61, badas_open 0.905, fastvit_fastvit_kdvn_taught 0.696, fastvit_fastvit_badas_taught 0.769

Agreement with kd_vn (identical windows): r3: |dRisk| med 0.013 p95 0.322; op_head_kdvn_taught: |dRisk| med 0.059 p95 0.864; badas_open: |dRisk| med 0.042 p95 0.740; fastvit_fastvit_kdvn_taught: |dRisk| med 0.031 p95 0.720; fastvit_fastvit_badas_taught: |dRisk| med 0.103 p95 0.702

ORACLE (threshold tuned on the test normals): kdvn: recall@0.5/1/2 FA/h = 0%/0%/0%; r3: recall@0.5/1/2 FA/h = 0%/0%/0%; op_head_kdvn_taught: recall@0.5/1/2 FA/h = 0%/0%/0%; badas_open: recall@0.5/1/2 FA/h = 0%/0%/0%; fastvit_fastvit_kdvn_taught: recall@0.5/1/2 FA/h = 0%/0%/0%; fastvit_fastvit_badas_taught: recall@0.5/1/2 FA/h = 0%/0%/0%