"""Build coreml/manifest.json from the per-package *.report.json files (written by fcw_coreml_export.py)."""
import json, sys
from pathlib import Path
D = Path("results/coreml")
META = {  # label, public, private, licence note, thresholds
    "x3d_u1": ("X3D-M", 0.772, 0.836), "x3d_m": ("X3D-M (v1)", 0.758, 0.847), "movinet_a2": ("MoViNet-A2", 0.8043, 0.8297),
    "u1_sa12": ("FastViT-SA12", 0.819, 0.862), "j2_joint_mid_sa12": ("FastViT 16 khung", 0.800, 0.856), "nb_badas": ("FastViT-T12", 0.802, 0.864),
    "aplus8": ("A+ 8 khung", 0.9134, 0.9013), "aplus8_160": ("A+ 8 khung 160", 0.888, 0.878),
}
LIC = {"x3d_u1": "UNVERIFIED: X3D weights via pytorchvideo (Apache-2.0 code; weights licence not checked)", "x3d_m": "UNVERIFIED (as x3d_u1)",
       "movinet_a2": "UNVERIFIED: MoViNet port Atze00/MoViNet-pytorch and weights not checked",
       "u1_sa12": "UNVERIFIED: FastViT weights = Apple sample-code licence", "j2_joint_mid_sa12": "UNVERIFIED: FastViT weights = Apple sample-code licence",
       "nb_badas": "UNVERIFIED: FastViT weights = Apple sample-code licence; BADAS-Open teacher licence not checked",
       "aplus8": "UNVERIFIED: VideoMAE V2 ViT-S (CC-BY-NC-style research licence not checked); BADAS-Open teacher licence not checked", "aplus8_160": "as aplus8"}
THR = {"aplus8": (0.96, 0.98, "UNVERIFIED: copy of the app's A+VN pair (Thresholds.swift 0.96 / 0.98); not calibrated for 8 frames"),
       "aplus8_160": (0.96, 0.98, "UNVERIFIED: copy of the app's A+VN pair (0.96 / 0.98); not calibrated for 8 frames / 160 px")}
items = []
for f in sorted(D.glob("fcw_*_fp16.report.json")):
    r = json.loads(f.read_text()); k = r["model"]; lab, pub, prv = META.get(k, (k, None, None))
    ok = [u for u, v in r["units"].items() if v.get("parity_ok")]
    best = "cpuAndGPU" if "cpuAndGPU" in ok else (min(ok, key=lambda u: r["units"][u]["latency_ms_median"]) if ok else None)
    w, d, note = THR.get(k, (0.90, 0.971, "UNVERIFIED: copy of the kd_vn / v1 pair 0.90 / 0.971 (the pair used in the parity gate); NOT calibrated for this model"))
    items.append(dict(file=r["package"], name_suggestion=lab, official_public=pub, official_private=prv, package_mb=r["package_mb"], params_M=r["params_M"],
                      gflops_per_window=r["gflops_per_window_graph"], precision=r["precision"], input=dict(name="frames", shape=[1, 16, 224, 224, 3], dtype="float32", range="RGB 0..255, oldest first"),
                      output=dict(name="risk", shape=[1], meaning="probability"), compute_units_parity_ok=ok, recommended_compute_units=best,
                      invalid_compute_units=[u for u in r["units"] if u not in ok], units=r["units"],
                      thresholds=dict(warn=w, danger=d, status=note), licence=LIC.get(k, "unverified"), extra={x: r[x] for x in ("note", "cost") if x in r}))
(D / "manifest.json").write_text(json.dumps(dict(contract="same as the app's ViT-S packages: input `frames` [1,16,224,224,3] float32 RGB 0..255, output `risk` [1] probability",
                                               generated="2026-12-04", notes=["compute_units_parity_ok = Mac parity gate: max |dLogit| < 0.1 AND same side of 0.90 and 0.971 on 20 real official-test windows. Logit is computed from the fp16-rounded risk, so it is exaggerated near risk ~1; units failing only marginally (dLogit 0.10-0.12 with the same sides) are listed INVALID by the strict gate (aplus8 cpuOnly 0.1195, nb_badas cpuOnly 0.1039).", "Parity on the Mac says nothing about the iPhone Neural Engine (it gave wrong risks on the phone before): recommended_compute_units is cpuAndGPU wherever it passes. Verify on the phone.", "gflops_per_window = 2 x multiply-adds for the whole 16-frame graph (per-frame models re-run the encoder on all 16 frames). A+ 22.8 / 10.2 GMACs = 45.6 / 21.1 GFLOPs.", "Latency = Mac (this machine), median of 15 predictions, per window; not phone numbers.", "Thresholds are NOT calibrated: the Nexar val clip frame caches are not on this Mac, so the calibration against A+ false-alert rate was not feasible. All thresholds are unverified copies."],  packages=items), indent=1, ensure_ascii=False))
print(len(items), "packages")
