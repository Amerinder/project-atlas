# Level 3 sustained CPU benchmark

Run from the repository root with the Level 3 environment.

```powershell
.\candidate\vision\.venv\Scripts\python.exe -B candidate/vision/benchmark_sustained.py --frames 930
```

Intel Core i5-12500H, Python 3.14.7, OpenCV 4.13.0. Each mode processed 930 synthetic frames at 640×480, supplied at 30 frames per second. The sequence contains motion, five partial occlusions, and five complete disappearances. The asynchronous mock worker used fixture regions and slept 350 ms per request. It started 21 requests in the core run, 21 in video, and 20 in live directory.

| Mode | Active seconds | Wall seconds | Active FPS | Wall FPS | Mean latency (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Core | 12.62 | 30.98 | 73.67 | 30.02 | 13.57 | 20.27 |
| Video | 16.22 | 31.01 | 57.33 | 29.99 | 17.43 | 24.88 |
| Live directory | 19.66 | 31.43 | 47.31 | 29.59 | 21.14 | 37.53 |

Core active timing covers the shared frame processor, including local segmentation and grounding submission/polling. Video and live active timing also includes decoding, mask auditing, annotation, and output writing. Active throughput includes output finalization for the complete pipelines. Wall measurements include pacing, live publication or polling, and runner setup. Input fixture generation and post-run decoding verification are outside these measurements. Both output MP4s were encoded at 30 FPS.

| Mode | LOST / REACQUIRING / TRACKING | Mean visible mask IoU | Mean centroid error (px) | Source frames from return to TRACKING |
|---|---:|---:|---:|---|
| Core | 177 / 6 / 747 | 0.8977 | 0.185 | 14, 14, 14, 15, 14 |
| Video | 181 / 6 / 743 | 0.8846 | 0.237 | 15, 15, 14, 15, 15 |
| Live directory | 204 / 6 / 720 | 0.8660 | 0.176 | 18, 24, 26, 14, 18 |

IoU includes zero scores for visible frames with no mask. Centroid error uses frames with a reported centroid and a visible target. All 100 absent frames per mode had zero area and null geometry. All five returns passed through `REACQUIRING` before `TRACKING`. The initial live benchmark used a 40-frame audit cutoff and stopped at the recovery assertion. The final audit measures each full visible interval and records misses explicitly. No production code changed.

Both sustained pipelines produced 930 schema-valid JSONL records and 930 fully decodable annotated frames. The shorter reproducible input and fixture remain in [samples](samples/), with verified 66-frame outputs for [video](out/) and [live directory](out/live/). These benchmarks validate the synthetic tracking and I/O paths. Live semantic grounding and performance on unseen real footage remain to be demonstrated.

## Full-resolution bottle recording

The 1280×720 recording used three manually supplied boxes across 625 frames. The prerecorded run processed **23.07 FPS** at **43.32 ms mean** and **65.09 ms p95**. The 30 FPS live-directory replay processed **12.81 FPS** at **78.06 ms mean** and **104.75 ms p95**, falling behind publication at full resolution. Both runs produced 625 valid JSONL records and 625 decodable frames and tracked again after the bottle returned. The clip and real-camera outputs stay local for privacy. The user also confirmed working manual ROI webcam tracking.
