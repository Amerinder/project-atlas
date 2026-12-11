# Level 3 evaluator demo

Run from the repository root in Windows PowerShell.

```powershell
. .\candidate\vision\.venv\Scripts\Activate.ps1
python -m pip install -r candidate/vision/requirements.txt
```

## Record and test unseen footage

Record 20–30 seconds in landscape at 30 FPS with a steady camera and good light. Put a distinctive everyday object, such as a yellow stapler, in front of a nonuniform background. Keep it visible and still for 4–5 seconds, then move and rotate it. Cover part of it briefly, take it completely out of frame for 3–4 seconds, and bring it back in a different position. Keep it visible for the final 5 seconds. Save the recording as an MP4 that OpenCV can decode, preferably 640×480 for a comparison with the synthetic benchmark.

Use the evaluator's authorized vision endpoint and model. PowerShell 7 masks the API key when using `Read-Host -MaskInput`. In Windows PowerShell 5.1, fill in the ignored `candidate/vision/.env` using `.env.example` instead.

```powershell
$env:VISION_API_URL = Read-Host "Evaluator Chat Completions URL"
$env:VISION_MODEL = Read-Host "Evaluator vision model"
$env:VISION_API_KEY = Read-Host -MaskInput "Evaluator API key"
$video = Read-Host "Path to unseen MP4"
$prompt = Read-Host "Describe the target"
python -B candidate/vision/runner.py --video "$video" --prompt "$prompt" --out candidate/vision/out/real-video
Get-Content candidate/vision/out/real-video/tracks.jsonl -TotalCount 3
Start-Process candidate/vision/out/real-video/annotated.mp4
```

Review mask coverage, centroid and box alignment, orientation as the target turns, and area and motion during occlusion. Check for zero-area `LOST` records during complete absence, then `REACQUIRING` and `TRACKING` after return. Use the CLI's processing FPS, mean latency, and p95 rather than the MP4 playback rate.

## Live-directory replay

For a physical webcam demo, activate the environment, configure the evaluator API as above, and run these commands. Remove the headless wheel before installing the GUI-enabled wheel when upgrading an existing environment.

```powershell
python -m pip uninstall -y opencv-python-headless
python -m pip install -r candidate/vision/requirements.txt
$prompt = Read-Host "Describe the webcam target"
python -B candidate/vision/runner.py --camera 0 --prompt "$prompt" --out candidate/vision/out/webcam
```

Keep the preview focused and press **Q** or **Escape** to finalize the JSONL and MP4 in `out/webcam/`. If the camera is unavailable, check Windows camera privacy settings, close other camera apps, and try another index. Use `--no-preview` with Ctrl+C for recording without a graphical desktop.

### Replay a file through the live directory

In terminal A, activate the environment and set the same authorized API settings. Create a new incoming directory and give its printed path to terminal B.

```powershell
$frames = Join-Path $env:TEMP ("atlas-frames-" + [guid]::NewGuid())
New-Item -ItemType Directory $frames | Out-Null
$frames
python -B candidate/vision/runner.py --live "$frames" --prompt "$prompt" --idle-timeout 20 --out candidate/vision/out/real-live
```

In terminal B, activate the environment and start the producer within the idle timeout. It decodes the recording and publishes timestamped PNGs at their nominal source cadence. This exercises live ingestion with replayed footage.

```powershell
$frames = Read-Host "Incoming directory printed by terminal A"
$video = Read-Host "Path to unseen MP4"
python -B candidate/vision/publish_frames.py "$video" "$frames"
```

Press Ctrl+C in terminal A once the producer finishes, or let the idle timeout close the outputs. Inspect `candidate/vision/out/real-live/tracks.jsonl` and `annotated.mp4`. To exercise live ingestion offline, use `candidate/vision/samples/synthetic.mp4` in terminal B and add `--mock candidate/vision/samples/grounding.json` to the terminal A command.

## Offline demo and verification

```powershell
python -B candidate/vision/runner.py --video candidate/vision/samples/synthetic.mp4 --mock candidate/vision/samples/grounding.json --prompt "the textured object" --out candidate/vision/out/offline-demo
python -B -m unittest discover -s candidate/vision -p "test*.py"
python -B candidate/vision/benchmark_sustained.py --frames 930
Get-Content candidate/vision/BENCHMARK.md
Get-Content candidate/vision/out/offline-demo/tracks.jsonl -TotalCount 3
Start-Process candidate/vision/out/annotated.mp4
```

The last command opens the preserved H.264 demo. New runs write MP4V, so use a compatible external player or the preview's **Convert and play** option if needed. Offline fixture boxes demonstrate tracking, output and recovery. The live semantic check requires an authorized API and actual unseen footage.

## Offline evaluator fallback

The real bottle recording and real-camera outputs are local only because they show a person. On the recording machine, keep the original at `candidate/vision/samples/bottle.mp4`. The supplied sparse fixture refers to that exact recording. A fresh checkout includes the synthetic demo and its outputs.

### Prerecorded bottle clip

```powershell
& .\candidate\vision\.venv\Scripts\python.exe -B candidate/vision/runner.py --video candidate/vision/samples/bottle.mp4 --mock candidate/vision/samples/bottle_grounding.json --prompt "the white water bottle" --out candidate/vision/out/bottle
```

### Replay the real bottle recording at 30 FPS

In terminal A, start the consumer with a fresh directory. Copy the path it prints for terminal B.

```powershell
$python = '.\candidate\vision\.venv\Scripts\python.exe'
$frames = Join-Path $env:TEMP ("atlas-bottle-" + [guid]::NewGuid())
New-Item -ItemType Directory $frames | Out-Null
$frames
& $python -B candidate/vision/runner.py --live "$frames" --live-fps 30 --idle-timeout 60 --max-frames 625 --mock candidate/vision/samples/bottle_grounding.json --prompt "the white water bottle" --out candidate/vision/out/bottle-live
```

In terminal B, publish the real recording. The replay uses one published frame per source frame, so the three frame-indexed fixture labels still apply. The 30 FPS replay runs faster than the source recording and uses replay timestamps for velocity.

```powershell
$frames = Read-Host "Paste the incoming directory from terminal A"
& .\candidate\vision\.venv\Scripts\python.exe -B candidate/vision/publish_frames.py candidate/vision/samples/bottle.mp4 "$frames" --fps 30
```

### Track a hand-selected object on the physical webcam

```powershell
& .\candidate\vision\.venv\Scripts\python.exe -B candidate/vision/runner.py --camera 0 --manual-roi --prompt "the water bottle" --out candidate/vision/out/webcam-manual
```

The camera starts with a live preview. Focus it and press **R** to freeze a frame in a separate selection window. Drag a tight rectangle around the bottle and press **Enter** or **Space** to confirm. Capture resumes and the tracker uses the selected frame to initialize its mask. Press **R** to reselect and **Q** or **Escape** in the live preview to finalize the JSONL and MP4. Press **C** in the selection window to cancel and return to live capture.

Both are offline grounding demonstrations. The replay uses manually labeled frames, and webcam mode uses the rectangle drawn by the operator. The tracker computes the mask and geometry from the image. The description labels the target in these demos and no external semantic API is called.

### Single-frame API check

Gemini trials returned HTTP 400 and connection errors, so external semantic grounding remains unverified. With evaluator authorization, use a single non-private sample frame first. The diagnostic reports either a parsed box or redacted error information. The native endpoint below is an alternative to the OpenAI-compatible endpoint.

```powershell
$env:VISION_MODEL = 'gemini-3.1-flash-lite'
$env:VISION_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/$($env:VISION_MODEL):generateContent"
& .\candidate\vision\.venv\Scripts\python.exe -B candidate/vision/check_grounding.py candidate/vision/samples/synthetic.mp4 --prompt "the textured orange object"
```
