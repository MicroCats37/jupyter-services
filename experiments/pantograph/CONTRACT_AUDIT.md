# Pantograph experiment contract audit

This audit records the local contracts used for validation. It does not claim
that V2/V3 is production-ready or physically calibrated.

| Concern | Production V0 adapter | Directional V1 | Multiprofile V2/V3 |
|---|---|---|---|
| Input | Worker `appsink` is packed RGB HWC `uint8`; `buffer_to_tensor` produces RGB CHW `uint8` on CUDA when available. The read-only adapter accepts that tensor unchanged. | RGB CHW or 1CHW, one or three channels; `uint8` is divided by 255 and float is clamped to `[0,1]`. | RGB CHW or 1CHW; `uint8` becomes float `[0,1]`; float outside finite `[0,1]` is rejected rather than silently clamped. |
| Features | Production `KorniaContactStripDetector` converts RGB to gray, applies 5x5 Gaussian blur, then normalized Sobel gradients. | Same broad Kornia sequence, with configurable blur and directional masks; retains only one strip and one profile winner. | One shared signed luminance gradient set. Candidate extraction currently transfers compact/diagnostic NumPy data to CPU; this must be profiled on AGX. |
| Crop | `KorniaPantographProcessor` crops the configured normalized calibration/search ROI and translates detected lines/keypoints/contact back by the integer crop origin. | Configured normalized ROI; detections are translated back to source pixels. V1 rejects a strip whose support reaches the ROI margin because physical A/B are unknown. | Configured normalized ROI; A, B, profile edges, axes, and intersections are published in source-frame pixels. Intermediate feature maps remain ROI-sized and diagnostics record `roi_xyxy`. |
| Coordinates | Source frame `(x,y)`, origin top-left after translation. The Processed JPEG is the source tensor with overlay, not mosaic coordinates. | Source frame `(x,y)`, origin top-left. A/B are image-left/image-right. | Source frame `(x,y)`, origin top-left. A/B stay image-left/image-right; `mirrored=True` reverses only physical offset orientation. A/B are paired-bar support endpoints, never ROI limits. |
| Timing and identity | Worker passes GStreamer `VideoFrame.timestamp_ns` to processing/status, but does not expose a detector frame index or persistent temporal tracker. | `FrameIdentity` carries caller-provided string frame ID and nanosecond timestamp; analysis is stateless. | `FrameMeta` carries source ID, frame ID, PTS nanoseconds, and time-source label. State advances for consecutive frames or explicit causal decimation (`sampled=True`), which records the source-frame gap. Repeated identical metadata returns the cached result. Source changes or unmarked non-sequential jumps reset tracks and increment epoch. |
| Local file source | Not used by the worker adapter. | `LocalVideoSource` returns zero-based frame index and RGB CHW `uint8`. | Same source. Current `timestamp_ns = round(index/fps)` is a constant-rate estimate from ffprobe average FPS, not per-packet PTS. This limitation is explicit in notebook diagnostics. |
| Physical meaning | Production calibration has its own manual axis/span contract. | Experimental 120/80 projection exists but is not proof of contact. | Relative projected `t` is always separate per track. Centimetres remain `null` unless `physical_span_cm` is explicitly configured. No output confirms mechanical or electrical contact. |

## Implemented variants

- **V0**: unchanged read-only production detector adapter.
- **V1**: unchanged stateless directional detector.
- **V2**: multiple horizontal candidates, paired bars, eight-column robust gap
  score/coverage, endpoint validity, causal head state machine, grouped two-edge
  profiles, one-to-one IDs, and independent projected measurements.
- **V3**: V2 plus a Gaussian prior around the last valid head observation.

Kalman prediction, ZNCC/appearance templates, adaptive templates, and YOLO
recovery are not implemented and are not exposed as selectable variants.
