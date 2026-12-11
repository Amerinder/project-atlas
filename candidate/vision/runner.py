"""Run the shared vision processor on video or a live frame directory."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import signal
import sys
from time import perf_counter, sleep

import cv2
import numpy as np

from grounder import VisionGrounder, parse_grounding
from segmenter_tracker import SegmenterTracker


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
_POLL_S = 0.05
_UNREADABLE_S = 0.5
_FIELDS = (
    "frame_idx", "timestamp_ms", "status", "centroid_px", "centroid_norm",
    "bbox", "orientation_deg", "area_px", "area_pct", "fps_instant", "vlm_sync_age_ms",
)


@dataclass
class Frame:
    image: np.ndarray
    timestamp_ms: float
    decode_s: float


def _video_frames(capture, fps, paced, stop):
    start = perf_counter()
    origin = previous = None
    while not stop():
        read_start = perf_counter()
        ok, image = capture.read()
        if not ok:
            return
        source_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
        if origin is None:
            origin = source_ms if math.isfinite(source_ms) and source_ms >= 0 else 0
        timestamp_ms = source_ms - origin
        if not math.isfinite(timestamp_ms) or timestamp_ms < 0 or (
            previous is not None and timestamp_ms <= previous
        ):
            timestamp_ms = 0.0 if previous is None else previous + 1000 / fps
        previous = timestamp_ms
        decode_s = perf_counter() - read_start
        if paced:
            deadline = start + timestamp_ms / 1000
            while (remaining := deadline - perf_counter()) > 0 and not stop():
                sleep(min(_POLL_S, remaining))
            if stop():
                return
        yield Frame(image, timestamp_ms, decode_s)


def _camera_frames(capture, index, size, stop):
    origin = perf_counter()
    while not stop():
        started = perf_counter()
        ok, image = capture.read()
        captured = perf_counter()
        if stop():
            return
        if not ok or image is None or not image.size:
            raise ValueError(f"Camera {index} stopped delivering frames. Check the connection and camera permissions.")
        if image.shape[1::-1] != size:
            image = cv2.resize(image, size)
        yield Frame(image, (captured - origin) * 1000, perf_counter() - started)


def _fingerprint(path):
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def _live_frames(directory, idle_timeout, stop):
    """Poll for integer timestamp filenames, consuming each timestamp once."""
    last_timestamp = -1
    last_activity = perf_counter()
    observed = {}
    while not stop():
        candidates = []
        now = perf_counter()
        for path in directory.iterdir():
            if path.suffix.lower() in _IMAGE_SUFFIXES and path.stem.isascii() and path.stem.isdecimal():
                timestamp = int(path.stem)
                if last_timestamp < timestamp <= 2**53 - 1:
                    candidates.append((timestamp, path.name, path))
                    try:
                        fingerprint = _fingerprint(path)
                    except OSError:
                        observed.pop(path, None)
                        continue
                    if path not in observed or observed[path][0] != fingerprint:
                        observed[path] = fingerprint, now
                        last_activity = now
        for timestamp, _, path in sorted(candidates):
            if stop():
                return
            if timestamp <= last_timestamp:
                continue
            now = perf_counter()
            earlier = observed.get(path)
            if earlier is None:
                break
            fingerprint, stable_since = earlier
            if stable_since == -math.inf:
                continue
            if now - stable_since < _POLL_S:
                break
            decode_start = perf_counter()
            try:
                image = cv2.imread(str(path))
                if _fingerprint(path) != fingerprint:
                    observed.pop(path, None)
                    break
            except OSError:
                break
            if image is None:
                if now - stable_since < _UNREADABLE_S:
                    break
                print(f"Skipping unreadable frame {path.name}", file=sys.stderr)
                # A second file at this timestamp may still be readable.
                observed[path] = fingerprint, -math.inf
                continue
            last_timestamp = timestamp
            last_activity = now
            yield Frame(image, float(timestamp), perf_counter() - decode_start)
        observed = {path: observed[path] for timestamp, _, path in candidates
                    if timestamp > last_timestamp and path in observed}
        if idle_timeout is not None and perf_counter() - last_activity >= idle_timeout:
            return
        sleep(_POLL_S)


def _mock_callback(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not all(
        key.isascii() and key.isdecimal() and str(int(key)) == key for key in payload
    ):
        raise ValueError("Mock fixture must map frame indices to grounding responses.")
    for response in payload.values():
        parse_grounding(response, (1000, 1000))

    def lookup(request):
        return payload.get(str(request.frame_idx), {"present": False, "bbox": None})

    return lookup


def _annotate(image, result, prompt):
    output = image.copy()
    mask = result["mask"]
    green = (80, 235, 90)
    if result["area_px"]:
        selected = mask != 0
        pixels = output[selected]
        output[selected] = cv2.addWeighted(pixels, 0.65, np.full_like(pixels, green), 0.35, 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, green, 2)
        x, y, w, h = result["bbox"]
        cv2.rectangle(output, (x, y), (x + w - 1, y + h - 1), (255, 200, 60), 1)
        cx, cy = map(round, result["centroid_px"])
        cv2.drawMarker(output, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 12, 1)
        if result["orientation_deg"] is not None:
            angle = math.radians(result["orientation_deg"])
            length = max(8, min(60, max(w, h) / 2))
            end = (round(cx + length * math.cos(angle)), round(cy + length * math.sin(angle)))
            cv2.arrowedLine(output, (cx, cy), end, (0, 210, 255), 2, tipLength=0.2)
    title = f'{result["status"]}  |  {result["fps_instant"]:.1f} processing FPS'
    # OpenCV's built-in font supports ASCII. Keep the full prompt in the CLI input.
    prompt = prompt.encode("ascii", "replace").decode("ascii")
    lines = [title]
    line = ""
    for word in ("Target: " + prompt).split():
        joined = f"{line} {word}".strip()
        if line and cv2.getTextSize(joined, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] > image.shape[1] - 16:
            lines.append(line)
            line = word
        else:
            line = joined
    lines.append(line)
    cv2.rectangle(output, (0, 0), (image.shape[1] - 1, 8 + 19 * len(lines)), (22, 22, 22), -1)
    for index, text in enumerate(lines):
        cv2.putText(output, text, (8, 18 + 19 * index), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, green if index == 0 else (255, 255, 255), 1, cv2.LINE_AA)
    return output


def _manual_box(image):
    selection_window = "ATLAS Selection | Enter or Space to confirm"
    try:
        x, y, w, h = cv2.selectROI(selection_window, image, showCrosshair=True, fromCenter=False)
    finally:
        try:
            cv2.destroyWindow(selection_window)
        except cv2.error:
            pass
    height, width = image.shape[:2]
    if not (w >= 3 and h >= 3 and 0 <= x < x + w <= width and 0 <= y < y + h <= height):
        return None
    return x, y, w, h


def run(args, *, grounder=None, stop=lambda: False):
    capture = writer = records = None
    window_open = False
    window = "ATLAS Live | R to select, Q to stop" if args.manual_roi else "ATLAS Live | Q or Esc to stop"
    selecting = False
    latencies = []
    acquired = interrupted = False
    last_error = None
    wall_start = perf_counter()
    try:
        if args.video is not None:
            if not args.video.is_file():
                raise ValueError(f"Video file does not exist: {args.video}")
            capture = cv2.VideoCapture(str(args.video))
            if not capture.isOpened():
                raise ValueError(f"Cannot open video: {args.video}")
            playback_fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(playback_fps) or playback_fps <= 0:
                raise ValueError("Video has no usable nominal frame rate.")
            frames = _video_frames(capture, playback_fps, not args.unpaced, stop)
        elif args.camera is not None:
            capture = cv2.VideoCapture(args.camera)
            if not capture.isOpened():
                raise ValueError(f"Cannot open camera {args.camera}. Check Windows camera privacy settings, "
                                 "close other apps using the camera, or try another index.")
            size = (args.width, args.height)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
            playback_fps = capture.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(playback_fps) or playback_fps <= 0:
                playback_fps = 30.0
            frames = _camera_frames(capture, args.camera, size, stop)
        else:
            if not args.live.is_dir():
                raise ValueError(f"Live frame directory does not exist: {args.live}")
            playback_fps = args.live_fps
            frames = _live_frames(args.live, args.idle_timeout, stop)
        if grounder is None and not args.manual_roi:
            mock = _mock_callback(args.mock) if args.mock is not None else None
            grounder = VisionGrounder(mock=mock)
        tracker = SegmenterTracker(None if args.manual_roi else grounder)
        if args.camera is not None and not args.no_preview:
            try:
                cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                window_open = True
            except cv2.error as exc:
                raise ValueError("Camera preview needs a graphical desktop and GUI-enabled opencv-python. "
                                 "Use --no-preview to record without a window.") from exc
        for sample in frames:
            box = _manual_box(sample.image) if selecting else None
            selecting = False
            if stop():
                break
            tick = perf_counter()
            height, width = sample.image.shape[:2]
            if writer is None:
                size = (width, height)
                if width % 2 or height % 2:
                    raise ValueError("MP4 output requires even input dimensions; resize or pad the source first.")
                args.out.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(args.out / "annotated.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), playback_fps, size)
                if not writer.isOpened():
                    raise ValueError("Cannot open annotated MP4 for writing.")
                records = (args.out / "tracks.jsonl").open("w", encoding="utf-8")
            elif size != (width, height):
                raise ValueError("Input frame dimensions changed during the run.")
            if box is not None:
                result = tracker.process_frame(sample.image, sample.timestamp_ms, args.prompt, manual_box=box)
            else:
                result = tracker.process_frame(sample.image, sample.timestamp_ms, args.prompt)
            acquired |= result["status"] == "TRACKING"
            if result["grounding_error"] and result["grounding_error"] != last_error:
                last_error = result["grounding_error"]
                print(last_error, file=sys.stderr)
            row = {key: result[key] for key in _FIELDS}
            row["frame_idx"] = len(latencies)
            row.update(displacement=result["displacement_px"], velocity=result["velocity_px_s"])
            annotated = _annotate(sample.image, result, args.prompt)
            writer.write(annotated)
            records.write(json.dumps(row, allow_nan=False) + "\n")
            quit_preview = False
            if window_open:
                cv2.imshow(window, annotated)
                key = cv2.waitKey(1) & 0xFF
                quit_preview = key in (ord("q"), ord("Q"), 27)
                selecting = args.manual_roi and key in (ord("r"), ord("R"))
            latencies.append(sample.decode_s + perf_counter() - tick)
            if quit_preview or (args.max_frames is not None and len(latencies) >= args.max_frames):
                break
        interrupted |= stop()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        finalize_start = perf_counter()
        if capture is not None:
            capture.release()
        if records is not None:
            records.close()
        if writer is not None:
            writer.release()
        if grounder is not None:
            grounder.close()
        if window_open:
            try:
                cv2.destroyWindow(window)
            except cv2.error:
                pass
    if not latencies:
        if interrupted:
            return None
        raise ValueError("No readable frames processed.")
    active_s = sum(latencies) + perf_counter() - finalize_start
    stats = {
        "frames": len(latencies), "encoding_fps": playback_fps,
        "processing_fps": len(latencies) / active_s,
        "mean_latency_ms": float(1000 * np.mean(latencies)),
        "p95_latency_ms": float(1000 * np.percentile(latencies, 95)),
        "wall_s": perf_counter() - wall_start, "interrupted": interrupted,
    }
    if not acquired:
        print("Warning: no target reached TRACKING. The target may be absent, grounding may have "
              "failed, or the input may have ended before grounding could initialize.", file=sys.stderr)
    return stats


def _positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite number")
    return number


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path, help="input video file (paced to source time by default)")
    source.add_argument("--live", type=Path, help="watch a directory for <timestamp_ms>.png or .jpg files")
    source.add_argument("--camera", type=int, help="webcam index, for example 0")
    parser.add_argument("--width", type=_positive_int, default=640, help="camera working width (default 640)")
    parser.add_argument("--height", type=_positive_int, default=480, help="camera working height (default 480)")
    parser.add_argument("--no-preview", action="store_true", help="record from the camera without a GUI window")
    parser.add_argument("--manual-roi", action="store_true", help="select a webcam target by hand without an API")
    parser.add_argument("--prompt", required=True, help="plain-English target description")
    parser.add_argument("--mock", type=Path, metavar="JSON", help="use offline grounding labels from JSON")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("out"), help="output directory")
    parser.add_argument("--unpaced", action="store_true", help="disable video pacing for offline benchmarking")
    parser.add_argument("--live-fps", type=_positive_float, default=30.0, help="live MP4 playback rate (default 30)")
    parser.add_argument("--idle-timeout", type=_positive_float, help="stop live mode after this many idle seconds")
    parser.add_argument("--max-frames", type=_positive_int, help="stop after processing this many frames")
    args = parser.parse_args(argv)
    if not args.prompt.strip():
        parser.error("--prompt must contain a description")
    if args.unpaced and (args.video is None or args.mock is None):
        parser.error("--unpaced requires --video and --mock")
    if args.idle_timeout is not None and args.live is None:
        parser.error("--idle-timeout requires --live")
    if args.camera is not None and (args.camera < 0 or args.width % 2 or args.height % 2):
        parser.error("--camera requires a nonnegative index and even working dimensions")
    if args.no_preview and args.camera is None:
        parser.error("--no-preview requires --camera")
    if args.manual_roi and (args.camera is None or args.no_preview or args.mock is not None):
        parser.error("--manual-roi requires --camera and preview, without --mock")
    return args


def main():
    args = parse_args()
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    previous_handler = signal.signal(signal.SIGINT, request_stop)
    try:
        stats = run(args, stop=lambda: stopping)
    except (ValueError, OSError, cv2.error) as exc:
        print(f"Vision runner: {exc}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous_handler)
    if stats is not None:
        print(f'{stats["frames"]} frames | {stats["processing_fps"]:.2f} processing FPS | '
              f'mean {stats["mean_latency_ms"]:.2f} ms | p95 {stats["p95_latency_ms"]:.2f} ms | '
              f'{stats["encoding_fps"]:g} MP4 FPS | {stats["wall_s"]:.2f} s wall time')
    return 130 if stats is None or stats["interrupted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
