# Checkpoints (not in git)

All sizes in bytes. Local source: the research machine's results folder (`students_nexar_2026-12-03/drive/out/nb_badas/best.pt`,
`fastvit_v2_2026-12-04/coreml/`). Core ML packages are fp16 `mlprogram`, input `frames` Float16 [1,16,224,224,3] RGB 0..255,
output `risk` Float16 [1] (probability). Mac parity gate in the reports: max |dLogit| < 0.1 on 20 real official-test windows.

| file | what | size | sha256 | publishable |
|---|---|---|---|---|
| `release/pt/fastvit_t12_badas_taught_best.pt` | FastViT-T12 (per-frame, 2-frame stack) + temporal head, PyTorch state_dict + config, no optimizer, fp32. Taught by BADAS-Open logits, Nexar train data only. Loads with `fastvit_student.load_student`; on one random window it gives the same risk as the Core ML package (0.11024 vs 0.11011). Official test 0.8016 / 0.8638. | 29,707,364 | `f2e8a6d22db633c2b7e7516b918b7be81b326808d3245f058f5a1f6aa75aff2d` | **yes**, with the Nexar citation in NOTICE.md. Caveat: init from Apple FastViT ImageNet weights (licence not fully checked, see NOTICE.md) |
| `release/coreml/fcw_nb_badas_fp16.mlpackage` | the same model, Core ML (encoder run on all 16 frames per call) | 14,686,287 | weight.bin `1c8b9ba9d356f13c06058cd805d57cc12825cc719e30af8a095ee58a6a4af1a3`; model.mlmodel `9f2b8a77ad6d369e1e7c7dc9b7b899b49e9055609c06b22fa34e56eaf04ddc18` | yes, same caveat |
| `release/coreml/fcw_movinet_a2_fp16.mlpackage` | smallest package: MoViNet-A2, taught by the A+ teacher (plus BADAS KL on Nexar windows). Official 0.8043 / 0.8297 | 5,964,159 | weight.bin `8cab2e6b96f16717c4563bad9f7428c07d21d03fa41a069615a401c249b10cab`; model.mlmodel `7902cc04f5534c0282713d9697dca215e2e131533e47d833637784dcdeb21a14` | **research-only** (A+ teacher saw research-licensed driving video; MoViNet port licence not checked) |
| `release/coreml/fcw_x3d_u1_fp16.mlpackage` | X3D-M taught by A+. Official 0.7719 / 0.8356 | 7,179,305 | weight.bin `40a66792a98d8ee863f5833731859ad1ba740a58cb2ecf036eaa55636b820e8e`; model.mlmodel `d541dcaa081dcf2488f60cf380d3287b7ec01b6f22385f1cc8a7543da6e7a81c` | **research-only** (as above) |

Not prepared: the kd_vn-taught FastViT-T12 `.pt` (teacher fine-tuned on web dashcam clips: research-only, and it scored worse),
FastViT-SA12 (22.4 MB Core ML, 0.8192 / 0.8622; teacher A+, research-only: available on request from the same local folder), and the ViT-S teachers.
No Waymo-trained weights are involved.
