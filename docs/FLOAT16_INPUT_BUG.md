# The Core ML Float16 input bug (found 4 Dec 2026)

Symptom: in the phone app, every one of the new 16-frame Core ML students failed to load and the app silently fell back to
the older 8-frame model, so for a while the "FastViT" and "X3D" rows of a comparison were really running that older model.

Cause: the packages export with `precision=fp16` and declare the `frames` input (and the `risk` output) as
`MultiArray (Float16 1 x 16 x 224 x 224 x 3)`. The app's loader required a Float32 input array. The two ViT-S 8-frame
packages declare Float32 and were not affected. Checked with `xcrun coremlcompiler metadata <package>` for
`fcw_u1_sa12`, `fcw_x3d_u1`, `fcw_j2_joint_mid_sa12`, `fcw_nb_badas`, `fcw_movinet_a2`, `fcw_x3d_m`.

Fix in the app (Swift, not part of this repo): build the input array in the dtype the model declares (Float32 path unchanged,
Float16 path through a vImage float32 scratch buffer and `PlanarFtoPlanar16F`; values 0..255 are exact in half precision),
and do not fall back silently: a failed model stays selected and is shown as failed.

Not verified on a phone: Float16 predictions, self-check tolerance and the real latency of the 16-frame models had not been
run on a device when the fix was written.

What this repo shows: `scripts/smoke_test.py --coreml ...` reads the declared input dtype of a package and feeds the matching
dtype. For `fcw_nb_badas_fp16.mlpackage` the declared dtype is Float16, and with a Float16 array the Mac result matches the
PyTorch model on one random window (risk 0.11024 vs 0.11011, absolute difference 1.3e-4).
