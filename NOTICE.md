# Third-party code, models and data

Our own code is MIT (see LICENSE). Everything below keeps its own terms.

## Data
- **Nexar Collision Prediction dataset**, Nexar Open Data License. Required citation: Moura, Daniel C., and Zvitia, Orly. "Nexar Collison Dataset." Hugging Face, 2025, https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction . No Nexar videos are included here.
- The A+ teacher (used for the X3D / MoViNet / FastViT-SA12 students) was pre-trained without labels on a mix of driving video that includes BDD100K, DADA-2000, DrivingDojo, CAP and others, and the kd_vn teacher was fine-tuned on Vietnamese dashcam clips taken from the web. Those licences are mostly research-only or not checked, so every student taught by A+ or kd_vn is marked **research-only** in `release/CHECKPOINTS.md`. No such data is included here.

## Models and code
- **BADAS-Open** (teacher of the FastViT-T12 student, used only through its output logits): Apache-2.0 (as stated by the publisher; not re-checked here).
- **FastViT** (Apple, ml-fastvit) via `timm` (`fastvit_t12.apple_in1k`, `fastvit_sa12.apple_in1k`): timm is Apache-2.0. The FastViT repository licence is Apple's "Sample Code" licence; no separate weights licence was found (unverified that the weights carry no extra restriction). Get a legal read before using the students in a public product.
- **X3D** via `pytorchvideo` (Apache-2.0 code; Kinetics-pretrained weights, licence not checked) and **MoViNet** via `Atze00/MoViNet-pytorch` (licence not checked).
- **VideoMAE V2** (`modeling_finetune.py`, ViT-S backbone of the A+ teacher): NOT copied here because its licence file was not available when this repo was staged. `fcw_student.py`, `fcw_ssl.py` and `vits_cheaper.py` import it; put the file from the VideoMAE V2 repository in `src/vendor/` (see README, "How to run").
- **coremltools** (BSD-3-Clause), **PyTorch**, **scikit-learn**, **pandas**, **NumPy**, **OpenCV**: their own licences.
