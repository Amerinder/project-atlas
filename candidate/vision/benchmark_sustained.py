"""Benchmark all three processing paths with the same synthetic sequence."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from time import perf_counter, sleep
from unittest.mock import patch

import cv2
import numpy as np

from grounder import VisionGrounder
import runner
from segmenter_tracker import SegmenterTracker
from test_runner import _SCHEMA
from test_and_benchmark import fixture_box, scene


FPS = 30
SIZE = (640, 480)
PROMPT = "the textured object"


def sample(index):
    phase = index % 180
    return scene(cx=240 + (60 - abs(60 - index % 120)), cy=200,
                 shape=SIZE[::-1], occluded=70 <= phase < 75, absent=140 <= phase < 160)


class Audit:
    def __init__(self, truth):
        self.truth = truth
        self.states = []
        self.visible_iou = []
        self.centroid_errors = []
        self.empty_frames = 0

    def record(self, result):
        index = result["frame_idx"]
        self.states.append(result["status"])
        foreground, box, center = self.truth[index]
        if box is None:
            assert result["status"] == "LOST" and result["area_px"] == 0
            assert all(result[key] is None for key in ("centroid_px", "bbox", "orientation_deg",
                                                       "displacement_px", "velocity_px_s"))
            self.empty_frames += 1
            return
        x, y, w, h = box
        overlap = np.count_nonzero(foreground & (result["mask"][y:y+h, x:x+w] != 0))
        self.visible_iou.append(overlap / (np.count_nonzero(foreground) + result["area_px"] - overlap))
        if result["centroid_px"] is not None:
            self.centroid_errors.append(float(np.linalg.norm(np.subtract(center, result["centroid_px"]))))

    def summary(self):
        recovery = []
        for returned in range(160, len(self.states), 180):
            # Measure within the visible interval, keeping an explicit miss if
            # the worker never finds the target before the next disappearance.
            window = self.states[returned:returned + 160]
            acquired = window.index("REACQUIRING") if "REACQUIRING" in window else None
            recovery.append(window.index("TRACKING", acquired + 1)
                            if acquired is not None and "TRACKING" in window[acquired+1:] else None)
        return {
            "states": dict(Counter(self.states)),
            "absence_frames_verified": self.empty_frames,
            "mean_visible_iou_including_misses": float(np.mean(self.visible_iou)),
            "mean_centroid_error_when_reported_px": float(np.mean(self.centroid_errors)),
            "frames_from_return_to_tracking": recovery,
        }


def prepare(directory, count):
    source = directory / "input.mp4"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    if not writer.isOpened():
        raise RuntimeError("Cannot create benchmark video")
    truth, boxes = [], []
    try:
        for index in range(count):
            frame, mask = sample(index)
            writer.write(frame)
            boxes.append(fixture_box(mask))
            y, x = np.nonzero(mask)
            if not x.size:
                truth.append((None, None, None))
                continue
            l, t, r, b = int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1
            truth.append((mask[t:b, l:r].copy(), (l, t, r-l, b-t), (x.mean(), y.mean())))
    finally:
        writer.release()
    return source, truth, boxes


def verify_output(directory, count, truth):
    def reject_constant(value):
        raise ValueError(f"Invalid JSON constant {value}")

    rows = [json.loads(line, parse_constant=reject_constant) for line in
            (directory / "tracks.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == count
    capture = cv2.VideoCapture(str(directory / "annotated.mp4"))
    try:
        assert capture.isOpened() and abs(capture.get(cv2.CAP_PROP_FPS) - FPS) < 0.01
        previous = None
        for index, row in enumerate(rows):
            ok, frame = capture.read()
            assert ok and frame.shape[:2] == SIZE[::-1]
            assert set(row) == _SCHEMA and row["frame_idx"] == index
            if previous is not None:
                assert row["timestamp_ms"] > previous["timestamp_ms"]
            if row["area_px"]:
                x, y, w, h = row["bbox"]
                cx, cy = row["centroid_px"]
                assert 0 <= x <= cx < x+w <= SIZE[0] and 0 <= y <= cy < y+h <= SIZE[1]
                np.testing.assert_allclose(row["centroid_norm"], [cx / 639, cy / 479])
                assert 0 < row["area_px"] <= w*h
                np.testing.assert_allclose(row["area_pct"], row["area_px"] / (640*480) * 100)
                if row["velocity"] is not None:
                    assert previous is not None and previous["area_px"] > 0
                    expected = np.subtract(row["centroid_px"], previous["centroid_px"])
                    np.testing.assert_allclose(row["displacement"], expected)
                    np.testing.assert_allclose(row["velocity"], expected * 1000 /
                                               (row["timestamp_ms"] - previous["timestamp_ms"]))
            if truth[index][1] is None:
                assert row["status"] == "LOST" and row["area_px"] == 0
                assert all(row[key] is None for key in ("centroid_px", "centroid_norm", "bbox",
                                                       "orientation_deg", "displacement", "velocity"))
            previous = row
        assert not capture.read()[0]
    finally:
        capture.release()


def wait_until(deadline):
    sleep(max(0, deadline - perf_counter()))


def core_run(grounder, audit, count):
    tracker = SegmenterTracker(grounder)
    durations = []
    start = perf_counter()
    for index in range(count):
        frame, _ = sample(index)
        wait_until(start + index / FPS)
        tick = perf_counter()
        result = tracker.process_frame(frame, index * 1000 / FPS, PROMPT)
        durations.append(perf_counter() - tick)
        audit.record(result)
    return {"frames": count, "processing_fps": count / sum(durations),
            "wall_s": perf_counter() - start, "mean_latency_ms": float(np.mean(durations) * 1000),
            "p95_latency_ms": float(np.percentile(durations, 95) * 1000)}


def pipeline_run(mode, directory, source, grounder, audit, count):
    class AuditedTracker(SegmenterTracker):
        def process_frame(self, *args):
            result = super().process_frame(*args)
            audit.record(result)
            return result

    output = directory / mode
    options = ["--prompt", PROMPT, "--out", str(output)]
    producer = None
    if mode == "video":
        options += ["--video", str(source)]
    else:
        incoming = directory / "incoming"
        incoming.mkdir()
        options += ["--live", str(incoming), "--max-frames", str(count), "--idle-timeout", "3"]
        # Encode the publication payloads before timing, as a separate live producer would.
        encoded = [cv2.imencode(".png", sample(index)[0])[1].tobytes() for index in range(count)]

        def publish():
            start = perf_counter() + 0.15
            for index, content in enumerate(encoded):
                wait_until(start + index / FPS)
                temporary = incoming / "upload.tmp"
                temporary.write_bytes(content)
                temporary.replace(incoming / f"{round(index * 1000 / FPS)}.png")

        producer = Thread(target=publish)
        producer.start()
    try:
        with patch("runner.SegmenterTracker", AuditedTracker):
            stats = runner.run(runner.parse_args(options), grounder=grounder)
    finally:
        if producer is not None:
            producer.join()
    assert stats["frames"] == count
    verify_output(output, count, audit.truth)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=930)
    parser.add_argument("--mode", choices=["core", "video", "live", "all"], default="all")
    args = parser.parse_args()
    if args.frames < 180:
        parser.error("Use at least 180 frames to include disappearance and recovery.")
    with TemporaryDirectory(prefix="atlas-sustained-") as temporary:
        directory = Path(temporary)
        source, truth, boxes = prepare(directory, args.frames)
        modes = ["core", "video", "live"] if args.mode == "all" else [args.mode]
        for mode in modes:
            audit = Audit(truth)
            requests = []

            def mock(request):
                requests.append(request.frame_idx)
                sleep(0.35)
                return boxes[request.frame_idx]

            grounder = VisionGrounder(mock=mock)
            try:
                stats = (core_run(grounder, audit, args.frames) if mode == "core" else
                         pipeline_run(mode, directory, source, grounder, audit, args.frames))
            finally:
                grounder.close()
            stats["mock_requests_started"] = len(requests)
            stats["active_s"] = stats["frames"] / stats["processing_fps"]
            stats["wall_fps"] = stats["frames"] / stats["wall_s"]
            print(json.dumps({"mode": mode, **stats, **audit.summary()}), flush=True)


if __name__ == "__main__":
    main()
