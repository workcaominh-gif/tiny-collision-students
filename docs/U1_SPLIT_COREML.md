# u1_sa12 split form (per-frame encoder + head), for a ring-buffer integration

Packages: `fcw_u1_sa12_encoder_fp16.mlpackage`, `fcw_u1_sa12_head_fp16.mlpackage` (fp16, iOS16 mlprogram). Numbers: `fcw_u1_sa12_split.report.json`.
The simple path (one 16-frame package, `fcw_u1_sa12_fp16.mlpackage`) re-runs the encoder on all 16 frames per window; the split form runs it ONCE per new frame.

## Encoder
- input `frames` float32 [1, 6, 224, 224], raw 0..255, channels = [current RGB (3), previous RGB (3)] (stack order: current first, then the frame 0.125 s earlier). NCHW (not the [1,16,224,224,3] NHWC window layout).
  ImageNet mean/std normalisation is inside the graph. Frames are the app's usual 224x224 squashed RGB at 8 fps.
- First frame of a stream: previous = the same frame (frame 0 duplicated), as in training.
- outputs `glob` float32 [1, 1024] (pooled feature), `tok` float32 [1, 16, 64] (4x4 spatial tokens x 64).

## Ring buffer
Keep the last 16 outputs, oldest first: `glob` ring [1,16,1024], `tok` ring [1,16,16,64] (frame, token, channel).

## Head
- inputs `glob` [1,16,1024], `tok` [1,16,16,64] (rings above, oldest first) -> output `risk` float32 [1] probability for the NEWEST frame (sigmoid inside). Call once per window (every 0.125 s).
- Until 16 frames exist the window is not valid (the app's window contract needs 16); do not feed partially filled rings.

## Compute units
See the report json: units that fail parity are marked INVALID; do not use them (the Neural Engine gave wrong fp16 values for the 16-frame u1 package, risk error up to 0.6).
