"""Synthetic smoke test (no data needed): build the FastViT-T12 student without pretrained weights, run one random 16-frame
window through the per-frame wrapper used for Core ML export, and optionally compare with a Core ML package (macOS only).

  python scripts/smoke_test.py                                   # build + forward
  python scripts/smoke_test.py --ckpt release/pt/fastvit_t12_badas_taught_best.pt --coreml release/coreml/fcw_nb_badas_fp16.mlpackage
"""
import argparse, sys
from pathlib import Path
import numpy as np, torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fastvit_student as FS
import fcw_coreml_export as E

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt")
ap.add_argument("--coreml")
a = ap.parse_args()
if a.ckpt:
    m = FS.load_student(a.ckpt, "cpu")
else:
    m = FS.FastViTStudent(stack=2, pretrained=False).eval()
frames = np.random.default_rng(0).integers(0, 256, (1, 16, 224, 224, 3)).astype(np.float32)
with torch.no_grad():
    risk = E.PerFrameV1(m).eval()(torch.from_numpy(frames)).item()
print(f"params {FS.count_params(m) / 1e6:.2f} M, torch risk {risk:.5f}")
if a.coreml:
    import coremltools as ct
    ml = ct.models.MLModel(a.coreml, compute_units=ct.ComputeUnit.CPU_AND_GPU)
    dtype = ml.get_spec().description.input[0].type.multiArrayType.dataType
    # Float16 input: this is the declared dtype that made the app's float32-only loader reject the model
    arr = frames.astype(np.float16 if dtype == ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT16 else np.float32)
    out = ml.predict({"frames": arr})["risk"]
    print("input dtype", arr.dtype, "| coreml risk", float(np.ravel(out)[0]), "| abs diff", abs(float(np.ravel(out)[0]) - risk))
