"""Replay a video as timestamped PNG frames for the live-directory demo."""

import argparse
import math
from pathlib import Path
from time import monotonic, sleep

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fps", type=float, help="override replay cadence and frame timestamps")
    args = parser.parse_args()
    if args.fps is not None and not (math.isfinite(args.fps) and 0 < args.fps <= 1000):
        parser.error("--fps must be finite and in (0, 1000].")
    if not args.video.is_file():
        parser.error(f"Video does not exist: {args.video}")
    args.directory.mkdir(parents=True, exist_ok=True)
    if any(args.directory.iterdir()):
        parser.error("Use an empty frame directory.")
    capture = cv2.VideoCapture(str(args.video))
    pending = args.directory / "pending.png"
    count = 0
    try:
        fps = args.fps if args.fps is not None else capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or not 0 < fps <= 1000:
            parser.error("Cannot read video or determine its frame rate.")
        started = monotonic()
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if not cv2.imwrite(str(pending), frame):
                raise OSError(f"Could not write {pending}")
            sleep(max(0, started + count / fps - monotonic()))
            pending.replace(args.directory / f"{round(count * 1000 / fps):08d}.png")
            count += 1
    finally:
        capture.release()
        pending.unlink(missing_ok=True)
    if count == 0:
        parser.error("No frames decoded.")
    print(f"Published {count} frames at {fps:g} FPS using the replay clock.")


if __name__ == "__main__":
    main()
