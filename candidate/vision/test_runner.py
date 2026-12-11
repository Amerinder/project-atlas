"""Offline integration tests and a reproducible synthetic runner demo."""

import argparse
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import sleep
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

import runner
from grounder import VisionGrounder
from segmenter_tracker import measure_mask
from test_and_benchmark import fixture_box, scene


_SCHEMA = {
    "frame_idx", "timestamp_ms", "status", "centroid_px", "centroid_norm", "bbox",
    "orientation_deg", "area_px", "area_pct", "fps_instant", "vlm_sync_age_ms",
    "displacement", "velocity",
}


def create_demo(directory, count=66):
    directory.mkdir(parents=True, exist_ok=True)
    movie, fixture = directory / "synthetic.mp4", directory / "grounding.json"
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    if not writer.isOpened():
        raise RuntimeError("Cannot write synthetic MP4")
    responses = {}
    try:
        for index in range(count):
            frame, truth = scene(cx=240 + index, cy=200, shape=(480, 640), absent=24 <= index < 38)
            writer.write(frame)
            responses[str(index)] = fixture_box(truth)
    finally:
        writer.release()
    fixture.write_text(json.dumps(responses, indent=2) + "\n", encoding="utf-8")
    return movie, fixture


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.output = self.base / "out"

    def args(self, *options):
        return runner.parse_args(["--prompt", "the textured object", "--out", str(self.output), *options])

    def read_outputs(self, count, size):
        def reject_constant(value):
            raise AssertionError(f"Invalid JSON constant {value}")

        rows = [json.loads(line, parse_constant=reject_constant) for line in
                (self.output / "tracks.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), count)
        for index, row in enumerate(rows):
            self.assertEqual(set(row), _SCHEMA)
            self.assertEqual(row["frame_idx"], index)
        capture = cv2.VideoCapture(str(self.output / "annotated.mp4"))
        try:
            self.assertTrue(capture.isOpened())
            decoded = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                self.assertEqual(frame.shape[:2][::-1], size)
                decoded += 1
            self.assertEqual(decoded, count)
        finally:
            capture.release()
        return rows

    def test_complete_video_schema_decoding_and_disappearance(self):
        movie, fixture = create_demo(self.base)
        stats = runner.run(self.args("--video", str(movie), "--mock", str(fixture)))
        self.assertEqual(stats["frames"], 66)
        self.assertAlmostEqual(stats["encoding_fps"], 30)
        rows = self.read_outputs(66, (640, 480))
        self.assertTrue(all(b["timestamp_ms"] > a["timestamp_ms"] for a, b in zip(rows, rows[1:])))
        self.assertIn("TRACKING", [row["status"] for row in rows[:24]])
        for row in rows[24:38]:
            self.assertEqual((row["status"], row["area_px"], row["area_pct"]), ("LOST", 0, 0))
            for field in ("centroid_px", "centroid_norm", "bbox", "orientation_deg", "displacement", "velocity"):
                self.assertIsNone(row[field])
        states = [row["status"] for row in rows[38:]]
        self.assertIn("REACQUIRING", states)
        self.assertIn("TRACKING", states[states.index("REACQUIRING") + 1:])

    def test_live_frames_arrive_after_startup_in_timestamp_order(self):
        directory = self.base / "live"
        directory.mkdir()
        frame, truth = scene()
        grounder = VisionGrounder(mock=lambda req: fixture_box(truth), retry_interval_frames=1)
        self.addCleanup(grounder.close)

        def publish():
            sleep(0.15)
            (directory / "100.png").write_bytes(b"incomplete")
            cv2.imwrite(str(directory / "300.png"), frame)
            cv2.imwrite(str(directory / "200.png"), frame)
            (directory / "150.png").write_bytes(b"corrupt")
            sleep(0.13)
            cv2.imwrite(str(directory / "100.png"), frame)
            cv2.imwrite(str(directory / "0200.jpg"), frame)
            cv2.imwrite(str(directory / "400.png"), frame)

        producer = Thread(target=publish)
        producer.start()
        self.addCleanup(producer.join)
        stats = runner.run(self.args("--live", str(directory), "--max-frames", "4",
                                     "--idle-timeout", "3"), grounder=grounder)
        self.assertEqual(stats["frames"], 4)
        rows = self.read_outputs(4, (320, 240))
        self.assertEqual([row["timestamp_ms"] for row in rows], [100, 200, 300, 400])
        self.assertIn("TRACKING", [row["status"] for row in rows])

    def test_missing_and_invalid_video_fail_with_clear_errors(self):
        missing = self.base / "missing.mp4"
        invalid = self.base / "invalid.mp4"
        invalid.write_bytes(b"not a video")
        for path, error in [(missing, "does not exist"), (invalid, "Cannot open video")]:
            with self.subTest(path=path):
                command = [sys.executable, "-B", runner.__file__, "--video", str(path),
                           "--prompt", "target", "--out", str(self.output)]
                result = subprocess.run(command, capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 1)
                self.assertIn(error, result.stderr)
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "directory does not exist"):
            runner.run(self.args("--live", str(self.base / "missing")))

    def test_interrupt_flushes_outputs_and_closes_worker(self):
        directory = self.base / "live"
        directory.mkdir()
        frame, truth = scene()
        grounder = VisionGrounder(mock=lambda req: fixture_box(truth))
        self.addCleanup(grounder.close)

        stop = Event()

        def interrupted_source(*_):
            yield runner.Frame(frame, 0.0, 0.0)
            stop.set()

        with patch("runner._live_frames", interrupted_source):
            stats = runner.run(self.args("--live", str(directory)), grounder=grounder, stop=stop.is_set)
        self.assertTrue(stats["interrupted"])
        self.assertFalse(grounder.submit(frame, 1, 30, 1, "target"))
        self.read_outputs(1, (320, 240))

    def test_delayed_grounding_during_paced_video(self):
        movie, fixture = create_demo(self.base, count=18)
        lookup = runner._mock_callback(fixture)

        def delayed(request):
            sleep(0.16)
            return lookup(request)

        grounder = VisionGrounder(mock=delayed)
        self.addCleanup(grounder.close)
        stats = runner.run(self.args("--video", str(movie), "--mock", str(fixture)), grounder=grounder)
        rows = self.read_outputs(18, (640, 480))
        self.assertEqual(stats["frames"], 18)
        self.assertEqual([row["status"] for row in rows[:3]], ["LOST"] * 3)
        self.assertIn("REACQUIRING", [row["status"] for row in rows[3:]])
        self.assertEqual(rows[-1]["status"], "TRACKING")

    def test_short_clip_warns_if_grounding_cannot_initialize(self):
        movie, fixture = create_demo(self.base, count=1)
        warnings = StringIO()
        with redirect_stderr(warnings):
            runner.run(self.args("--video", str(movie), "--mock", str(fixture)))
        self.assertIn("ended before grounding could initialize", warnings.getvalue())
        self.read_outputs(1, (640, 480))

    def test_overlay_uses_mask_pixels_and_skips_absent_geometry(self):
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        _, truth = scene(cx=150, cy=150)
        mask = truth.astype(np.uint8) * 255
        common = {"fps_instant": 30.0}
        tracked = {**common, **measure_mask(mask), "status": "TRACKING", "mask": mask}
        with patch("runner.cv2.arrowedLine", wraps=cv2.arrowedLine) as arrow:
            annotated = runner._annotate(image, tracked, "the textured object")
            arrow.assert_called_once()
        # Both points are inside the box and away from the contour, crosshair and arrow.
        self.assertTrue(truth[145, 143])
        self.assertGreater(int(annotated[145, 143, 1]), 0)
        self.assertFalse(truth[136, 129])
        np.testing.assert_array_equal(annotated[136, 129], image[136, 129])
        empty = np.zeros_like(mask)
        lost = {**common, **measure_mask(empty), "status": "LOST", "mask": empty}
        with patch("runner.cv2.arrowedLine", wraps=cv2.arrowedLine) as arrow:
            lost_image = runner._annotate(image, lost, "the textured object")
            arrow.assert_not_called()
        np.testing.assert_array_equal(lost_image[60:], image[60:])

    def test_camera_preview_quits_and_flushes_resized_frames(self):
        frame, truth = scene()
        camera = Mock()
        camera.isOpened.return_value = True
        camera.get.return_value = 0
        camera.read.return_value = (True, frame)
        for key in (ord("q"), 27):
            with self.subTest(key=key), patch("runner.cv2.VideoCapture", return_value=camera) as open_camera, \
                    patch("runner.cv2.namedWindow"), patch("runner.cv2.imshow") as show, \
                    patch("runner.cv2.waitKey", side_effect=[-1, key]), patch("runner.cv2.destroyWindow") as close:
                grounder = VisionGrounder(mock=lambda _: fixture_box(truth))
                stats = runner.run(self.args("--camera", "2"), grounder=grounder)
                open_camera.assert_called_once_with(2)
                close.assert_called_once()
                self.assertEqual(show.call_count, 2)
                self.assertEqual(show.call_args.args[1].shape, (480, 640, 3))
                self.assertEqual(stats["encoding_fps"], 30)
                self.assertFalse(stats["interrupted"])
            rows = self.read_outputs(2, (640, 480))
            self.assertGreater(rows[1]["timestamp_ms"], rows[0]["timestamp_ms"])
        self.assertEqual(camera.release.call_count, 2)

    def test_unavailable_camera_reports_error_and_releases(self):
        camera = Mock()
        camera.isOpened.return_value = False
        with patch("runner.cv2.VideoCapture", return_value=camera):
            with self.assertRaisesRegex(ValueError, "Cannot open camera 0"):
                runner.run(self.args("--camera", "0"))
        camera.release.assert_called_once()

    def test_manual_roi_reselection_uses_local_grounding_and_preserves_output_index(self):
        left, _ = scene(cx=100)
        right, _ = scene(cx=220)
        camera = Mock()
        camera.isOpened.return_value = True
        camera.get.return_value = 30
        camera.read.side_effect = [(True, left)] * 4 + [(True, right)] * 2
        keys = iter([-1, ord("r"), -1, ord("r"), -1, ord("q")])

        def keypress(_):
            sleep(0.02)
            return next(keys)

        args = self.args("--camera", "0", "--manual-roi", "--width", "320", "--height", "240")
        with patch("runner.cv2.VideoCapture", return_value=camera), patch("runner.cv2.namedWindow"), \
                patch("runner.cv2.imshow") as show, patch("runner.cv2.destroyWindow"), \
                patch("runner.cv2.waitKey", side_effect=keypress), \
                patch("runner.cv2.selectROI", side_effect=[(73, 80, 55, 41), (193, 80, 55, 41)]) as select, \
                patch("runner.VisionGrounder") as network:
            stats = runner.run(args)
            self.assertEqual(select.call_count, 2)
            network.assert_not_called()
            self.assertEqual(show.call_count, 6)
            self.assertNotEqual(select.call_args.args[0], show.call_args.args[0])
        rows = self.read_outputs(6, (320, 240))
        self.assertEqual(stats["frames"], 6)
        self.assertEqual([row["status"] for row in rows],
                         ["LOST", "LOST", "REACQUIRING", "TRACKING", "REACQUIRING", "TRACKING"])
        self.assertAlmostEqual(rows[2]["centroid_px"][0], 100, delta=2)
        self.assertAlmostEqual(rows[5]["centroid_px"][0], 220, delta=2)
        self.assertIsNone(rows[5]["velocity"])
        camera.release.assert_called_once()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--make-demo", type=Path, metavar="DIRECTORY")
    options, remaining = cli.parse_known_args()
    if options.make_demo is not None:
        for artifact in create_demo(options.make_demo):
            print(artifact)
    else:
        unittest.main(argv=[__file__, *remaining], verbosity=2)
