# Level 3 Workspace — Live Prompt-Driven Object Segmentation & Localization

This directory is reserved for **Level 3 (Independent Computer Vision Task)** — open [`assessment/level-03/TASK.md`](../../assessment/level-03/TASK.md) for the full problem statement, constraints, and expected outputs.

Level 3 is **independent of the ATLAS-6R simulator** and has **no automated `npm run validate` check** — it is evaluated live with an unseen video or frame stream, a plain-English object description, and an evaluator-supplied VLM/LLM API key.

## Suggested Layout
- `grounder.*` — Pluggable async plain-English VLM/LLM grounding adapter (configured via `VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`) + offline/mock test mode
- `segmenter_tracker.*` — Fast local segmentation, mask propagation, morphological cleaning, and spatial geometry extractor
- `runner.*` — CLI supporting `--prompt "<description>"` with both `--video <file>` and `--live <camera|frame_dir|stream>`
- `test_and_benchmark.*` — Synthetic mask-geometry unit test + sample clip run + CPU FPS benchmark
- `.env.example` — Template of environment variables for evaluator live API drop-in (never commit real API keys)
- `out/` — Sample `tracks.jsonl` and `annotated.mp4` verification artifacts

## Mask geometry

`clean_mask(mask)` converts a two-dimensional mask to `uint8` with background 0 and foreground 255. It uses a 3×3 opening and closing, then keeps the largest 8-connected foreground component. Call `measure_mask(cleaned_mask)` to measure the resulting pixels.

- Pixel coordinates use the top-left pixel center as `[0, 0]`. X increases right and Y increases down. Normalized coordinates divide X by width minus one and Y by height minus one. A size-one axis normalizes to 0. The tight box `[x, y, w, h]` uses integer pixels, with width and height counting the covered columns and rows.
- Orientation is an undirected principal axis in degrees in `[-90, 90)`, with 0 horizontal and positive angles clockwise in image coordinates. The angle is `null` when the two principal variances differ by less than 5% of their sum or the mask has no spatial spread.
- Area is the foreground pixel count and its percentage of all frame pixels. Empty masks report zero area and `null` centroid, box, and angle.
- `measure_motion()` returns `[dx, dy]` in pixels and `[vx, vy]` in pixels per second using consecutive centroids and source timestamps in milliseconds. With either centroid missing, both values are `null`. Missing, non-finite, duplicate, or reversed timestamps leave displacement available but make velocity `null`.

Run the synthetic geometry and motion tests from the repository root.

```powershell
.\candidate\vision\.venv\Scripts\python.exe -B candidate/vision/test_and_benchmark.py
```

## Grounding and tracking core

Install the pinned dependencies into the Level 3 environment. Set `VISION_API_URL` to an OpenAI-compatible Chat Completions URL, `VISION_MODEL` to a vision-capable model available at that endpoint, and `VISION_API_KEY` to the evaluator's credential. Set them in the environment or copy `.env.example` to `candidate/vision/.env` and fill in the values there. The real `.env` is ignored by Git.

Create one `VisionGrounder` and one `SegmenterTracker(grounder)` per sequential stream. Call `tracker.process_frame(frame, timestamp, description)` with a BGR `uint8` frame and source timestamp in milliseconds. Treat the returned mask and geometry as read-only. Call `grounder.close()` when done.

The worker returns a presence flag and normalized box. GrabCut segments the request snapshot, and the tracker checks local foreground appearance on the current frame before accepting a delayed result. During tracking it uses optical flow as a motion estimate and keeps matching foreground pixels within a local neighborhood. It reports `LOST` with an empty mask when evidence is insufficient, `REACQUIRING` when a new mask passes the initial checks, and `TRACKING` when it can propagate that mask. Grounding and retry intervals are configurable in frames. The worker timeout is configurable in seconds.

For offline tests, `VisionGrounder(mock=callback)` uses fixture labels instead of calling a service. The callback receives the frame snapshot, frame index, timestamp, prompt ID, and description. Fixtures test the grounding protocol and tracking behavior without testing natural-language understanding.

Run a preliminary CPU measurement of the synthetic 640×480 tracking loop using the existing environment.

```powershell
.\candidate\vision\.venv\Scripts\python.exe -B candidate/vision/test_and_benchmark.py --benchmark 180
```

This timing starts after initial segmentation and excludes video decoding, network latency, overlays, and file output.

## Run the CLI on Windows

From the repository root, activate the existing environment and install the pins if needed.

```powershell
. .\candidate\vision\.venv\Scripts\Activate.ps1
python -m pip install -r candidate/vision/requirements.txt
```

For semantic grounding, copy `.env.example` to `.env` once, then edit the URL, key, and model. Keep the real key in the ignored `.env` or your environment.

```powershell
Copy-Item candidate/vision/.env.example candidate/vision/.env
notepad candidate/vision/.env
python -B candidate/vision/runner.py --prompt "the red mug beside the notebook" --video "C:\path\clip.mp4"
python -B candidate/vision/runner.py --prompt "the red mug beside the notebook" --live "C:\path\incoming-frames" --out candidate/vision/out/live
```

For offline operation use `--mock` with a JSON object keyed by zero-based processed frame index. Each entry is a fixture response such as `{"present":true,"bbox":[0.2,0.3,0.4,0.5]}`, with normalized corner coordinates. Explicitly absent labels use `{"present":false,"bbox":null}`, which is also the fallback for missing keys. The fixture describes the frame requested by the grounding worker. It supplies labels without interpreting the prompt, and the tracker still builds the mask from the image.

```powershell
python -B candidate/vision/test_runner.py --make-demo candidate/vision/samples
python -B candidate/vision/runner.py --video candidate/vision/samples/synthetic.mp4 --mock candidate/vision/samples/grounding.json --prompt "the textured object"
python -B -m unittest discover -s candidate/vision -p "test*.py" -v
Get-ChildItem candidate/vision/out
```

Each run writes `tracks.jsonl` and `annotated.mp4` under `candidate/vision/out/` unless `--out` specifies another directory. JSONL contains one record per processed frame, with `displacement` and `velocity` in pixels and pixels per second. Empty masks have zero area and null geometry and motion. The MP4 preserves even source dimensions and uses the video file's nominal FPS or `--live-fps` (default 30) for constant-rate playback. Live frames with irregular timestamps still play one encoded frame per input frame. The overlay uses the OpenCV built-in font, which renders ASCII prompts.

Video motion uses decoded source presentation timestamps relative to the first frame, with a nominal frame interval fallback when timestamps are unavailable or fail to advance. The file runner paces frames to source time so the grounding worker can finish asynchronously during playback. If no target reaches tracking, it warns that the clip may have ended too early or grounding may have failed. For offline speed experiments, `--video` with `--mock` also accepts `--unpaced`.

Live mode polls continuously. Publish images with increasing integer millisecond filenames such as `000000.png`, `000033.png`, and `000067.png`, using a single source clock. Relative milliseconds and Unix epoch milliseconds are both supported. Write to a temporary name and rename after the write closes. The reader checks that file size and modification time stabilize, briefly retries unreadable images, and skips duplicate timestamps and late arrivals older than the last processed frame. Stop with Ctrl+C, or use `--idle-timeout` or `--max-frames` for a bounded run. Use an empty input directory at startup for a new stream.

The runner prints mean and p95 active per-frame latency and processing FPS, including decode, tracking, annotation, and output writing. Playback pacing and live input polling are excluded from active timing and included in wall time. Encoding FPS is the MP4 playback rate.

## Webcam preview

If the environment previously used headless OpenCV, remove it before installing the GUI-enabled pin. Follow the API configuration above or use the ignored local `.env`.

```powershell
. .\candidate\vision\.venv\Scripts\Activate.ps1
python -m pip uninstall -y opencv-python-headless
python -m pip install -r candidate/vision/requirements.txt
python -B candidate/vision/runner.py --camera 0 --prompt "the water bottle" --out candidate/vision/out/webcam
```

The camera defaults to a 640×480 working frame and uses elapsed monotonic capture time in milliseconds for motion. Use `--width` and `--height` for another even working size. Focus the preview and press **Q** or **Escape** to stop and finalize `tracks.jsonl` and `annotated.mp4`. On a desktop without a usable preview, add `--no-preview` and stop with Ctrl+C. File and directory modes run without opening a window.

If camera 0 fails, allow desktop apps to access the camera in Windows privacy settings, close other camera apps, and try another index such as `--camera 1`. Fixture-based `--mock` can exercise capture and output with supplied labels. Genuine prompt-based targeting requires authorized vision API credentials.

Use `--camera 0 --manual-roi` for an offline webcam demonstration. Focus the live preview and press **R** to open the frozen selection frame. Draw a box and confirm with **Enter** or **Space** to resume capture. Press **R** to reselect and **Q** or **Escape** in the preview to finish. The box seeds the existing mask tracker on the selected frame, and the prompt labels the display. For the two-terminal 30 FPS bottle replay and manual webcam commands, see [DEMO.md](DEMO.md#offline-evaluator-fallback).

## Verification limits and private media

External Gemini grounding was attempted and returned HTTP 400 and connection errors. The adapter accepts an OpenAI-compatible endpoint or Google's native `:generateContent` endpoint, but live semantic grounding has not been verified. Use `check_grounding.py` for one authorized still-frame request before attempting a live API demo. The offline fixture and manual ROI workflows establish segmentation and tracking from supplied locations.

The bundled demo uses synthetic footage. The real bottle recording and all real-camera outputs are kept local and excluded from submission for privacy. To reproduce the bottle demo on the original recording, place it at `candidate/vision/samples/bottle.mp4` and use the supplied three-box fixture. The fixture is tied to that recording's frame indices. See [BENCHMARK.md](BENCHMARK.md) for the separate synthetic and full-resolution measurements.
