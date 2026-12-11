"""Synthetic verification for the Level 3 mask measurements."""

import argparse
import json
import math
from threading import Event
from time import perf_counter, sleep
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import cv2
import numpy as np

from grounder import VisionGrounder, parse_grounding
from segmenter_tracker import SegmenterTracker, clean_mask, measure_mask, measure_motion


class MaskGeometryTests(unittest.TestCase):
    def test_rectangle_geometry(self):
        mask = np.zeros((61, 101), dtype=np.uint8)
        mask[20:30, 10:40] = 255
        expected = {
            "centroid_px": [24.5, 24.5],
            "centroid_norm": [24.5 / 100, 24.5 / 60],
            "bbox": [10, 20, 30, 10],
            "area_px": 300,
            "area_pct": 100 * 300 / (61 * 101),
            "orientation_deg": 0.0,
        }
        measured = measure_mask(mask)
        print(f"Rectangle expected {expected}; measured {measured}")
        self.assertEqual(measured, expected)

    def test_rotated_rectangle_geometry(self):
        y, x = np.ogrid[-60:61, -70:71]
        # An analytic 100-by-30 rectangle rotated by atan2(3, 4).
        # Its integer vertices give boundary count 2 * (20 + 6) = 52.
        # Pick's theorem gives 3000 + 52/2 + 1 = 3027 foreground pixel centers.
        mask = (np.abs(4 * x + 3 * y) <= 250) & (np.abs(-3 * x + 4 * y) <= 75)
        expected_angle = math.degrees(math.atan2(3, 4))
        measured = measure_mask(mask)
        print(
            "Rotated rectangle expected center [70, 60], area 3027, "
            f"bbox [21, 18, 99, 85], angle {expected_angle:.4f} deg; "
            f"measured {measured}"
        )
        self.assertEqual(measured["centroid_px"], [70.0, 60.0])
        self.assertEqual(measured["centroid_norm"], [0.5, 0.5])
        self.assertEqual(measured["area_px"], 3027)
        self.assertEqual(measured["bbox"], [21, 18, 99, 85])
        # Rasterized border pixels can shift the continuous axis. A half-pixel
        # lateral error over the 100-pixel long axis is about 0.29 degrees.
        self.assertAlmostEqual(measured["orientation_deg"], expected_angle, delta=0.3)

    def test_opening_closing_and_largest_component(self):
        mask = np.zeros((80, 100), dtype=bool)
        mask[20:40, 15:45] = True
        mask[26, 25] = False
        mask[50:60, 60:72] = True
        mask[5, 5] = True
        cleaned = clean_mask(mask)
        expected = np.zeros(mask.shape, dtype=np.uint8)
        expected[20:40, 15:45] = 255
        np.testing.assert_array_equal(cleaned, expected)
        print(f"Cleanup expected 600 retained pixels; measured {measure_mask(cleaned)['area_px']}")

    def test_near_circular_orientation_is_unavailable(self):
        y, x = np.ogrid[-20:21, -20:21]
        mask = (x / 16) ** 2 + (y / 15.8) ** 2 <= 1
        self.assertIsNone(measure_mask(mask)["orientation_deg"])

    def test_empty_mask(self):
        expected = {
            "centroid_px": None,
            "centroid_norm": None,
            "bbox": None,
            "orientation_deg": None,
            "area_px": 0,
            "area_pct": 0.0,
        }
        for shape in [(32, 40), (0, 0)]:
            with self.subTest(shape=shape):
                cleaned = clean_mask(np.zeros(shape, dtype=np.uint8))
                self.assertEqual(cleaned.shape, shape)
                self.assertEqual(measure_mask(cleaned), expected)


class MotionTests(unittest.TestCase):
    def test_motion_from_known_translation(self):
        previous = np.zeros((80, 100), dtype=np.uint8)
        previous[20:40, 15:45] = 1
        current = np.zeros_like(previous)
        current[16:36, 21:51] = 1
        measured = measure_motion(
            measure_mask(current)["centroid_px"],
            450,
            measure_mask(previous)["centroid_px"],
            200,
        )
        expected = {"displacement_px": [6.0, -4.0], "velocity_px_s": [24.0, -16.0]}
        print(f"Motion expected {expected}; measured {measured}")
        self.assertEqual(measured, expected)

    def test_motion_without_two_centroids(self):
        expected = {"displacement_px": None, "velocity_px_s": None}
        self.assertEqual(measure_motion([30, 20], 100), expected)
        self.assertEqual(measure_motion(None, 200, [30, 20], 100), expected)

    def test_invalid_time_delta_leaves_velocity_unavailable(self):
        expected = {"displacement_px": [5, -3], "velocity_px_s": None}
        for time in [100, 50, None, math.nan, math.inf, "invalid"]:
            with self.subTest(time=time):
                self.assertEqual(measure_motion([35, 17], time, [30, 20], 100), expected)


def scene(cx=100, cy=100, *, shape=(240, 320), absent=False, occluded=False, spike=False):
    """Return a synthetic textured ellipse and its exact visible pixel mask."""
    y, x = np.ogrid[:shape[0], :shape[1]]
    a, b = (50, 40) if spike else (24, 17)
    mask = ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 <= 1
    if absent:
        mask[:] = False
    if occluded:
        mask &= ~((x >= cx + 5) & (x < cx + 15))
    frame = np.full((*shape, 3), 32, dtype=np.uint8)
    frame[mask] = (40, 160, 230)
    texture = (((x - cx) // 5 + (y - cy) // 5) % 2 == 0)
    frame[mask & texture] = (65, 205, 250)
    return frame, mask


def fixture_box(mask):
    """Supply precomputed labels to the mock, without interpreting any prompt."""
    y, x = np.nonzero(mask)
    if not len(x):
        return {"present": False, "bbox": None}
    h, w = mask.shape
    return {"present": True, "bbox": [(int(x.min()) - 2) / w, (int(y.min()) - 2) / h,
                                      (int(x.max()) + 3) / w, (int(y.max()) + 3) / h]}


def wait_for_request(grounder, timeout=3):
    # The tests synchronize the worker outside process_frame to make fixtures repeatable.
    deadline = perf_counter() + timeout
    while grounder._pending is not None and not grounder._pending.done():
        if perf_counter() >= deadline:
            raise AssertionError("Fixture worker timed out")
        sleep(0.001)


def fit(result, truth):
    binary = result["mask"] != 0
    iou = np.count_nonzero(binary & truth) / np.count_nonzero(binary | truth)
    y, x = np.nonzero(truth)
    error = math.dist(result["centroid_px"], [x.mean(), y.mean()])
    return iou, error


class PipelineTests(unittest.TestCase):
    prompt = "the textured object on the left"

    def test_manual_target_returns_on_opposite_side_without_reselection(self):
        tracker = SegmenterTracker(None)
        left, left_mask = scene(cx=75)
        right, right_mask = scene(cx=230)
        empty, _ = scene(absent=True)
        ambiguous = left.copy()
        ambiguous[right_mask] = right[right_mask]
        self.assertEqual(tracker.process_frame(left, 0, self.prompt,
                                               manual_box=(48, 80, 55, 41))["status"], "REACQUIRING")
        self.assertEqual(tracker.process_frame(left, 33, self.prompt)["status"], "TRACKING")
        for index, frame in enumerate((empty, ambiguous), 2):
            lost = tracker.process_frame(frame, index * 33, self.prompt)
            self.assertEqual((lost["status"], lost["area_px"]), ("LOST", 0))
        reacquired = tracker.process_frame(right, 132, self.prompt)
        self.assertEqual(reacquired["status"], "REACQUIRING")
        self.assertIsNone(reacquired["displacement_px"])
        self.assert_fit("Manual re-entry", reacquired, right_mask, 0.95, 1)
        recovered = tracker.process_frame(right, 165, self.prompt)
        self.assertEqual(recovered["status"], "TRACKING")
        self.assertIsNone(recovered["velocity_px_s"])

    def tracker(self, mock, **kwargs):
        grounder = VisionGrounder(mock=mock, retry_interval_frames=1)
        self.addCleanup(grounder.close)
        return grounder, SegmenterTracker(grounder, **kwargs)

    def acquire(self, grounder, tracker, frame):
        self.assertEqual(tracker.process_frame(frame, 0, self.prompt)["status"], "LOST")
        wait_for_request(grounder)
        result = tracker.process_frame(frame, 33, self.prompt)
        self.assertEqual(result["status"], "REACQUIRING")
        self.assertEqual(tracker.process_frame(frame, 66, self.prompt)["status"], "TRACKING")
        return result

    def assert_fit(self, label, result, truth, min_iou, max_error):
        iou, error = fit(result, truth)
        print(f"{label}: mask IoU={iou:.4f}, centroid error={error:.3f} px")
        self.assertGreaterEqual(iou, min_iou)
        self.assertLessEqual(error, max_error)

    def test_initial_grounding_yields_a_real_mask(self):
        frame, truth = scene()
        grounder, tracker = self.tracker(lambda _: fixture_box(truth))
        result = self.acquire(grounder, tracker, frame)
        self.assert_fit("Initial", result, truth, 0.95, 1)
        self.assertLess(result["area_px"], result["bbox"][2] * result["bbox"][3])

    def test_moving_object_propagates_without_new_grounding(self):
        frame, truth = scene()
        grounder, tracker = self.tracker(lambda _: fixture_box(truth))
        self.acquire(grounder, tracker, frame)
        if grounder._pending is not None:
            wait_for_request(grounder)
            grounder.poll()
        for step in range(1, 6):
            frame, moved = scene(cx=100 + 4 * step, cy=100 + 2 * step)
            result = tracker.process_frame(frame, 66 + 33 * step, self.prompt)
            self.assertEqual(result["status"], "TRACKING")
            self.assertIsNotNone(result["velocity_px_s"])
            self.assertIsNone(grounder._pending)
            self.assert_fit(f"Motion frame {step}", result, moved, 0.92, 2)

    def test_brief_partial_occlusion(self):
        frame, truth = scene()
        grounder, tracker = self.tracker(lambda _: fixture_box(truth))
        self.acquire(grounder, tracker, frame)
        covered, visible = scene(cx=104, occluded=True)
        result = tracker.process_frame(covered, 99, self.prompt)
        self.assertEqual(result["status"], "TRACKING")
        self.assert_fit("Partial occlusion", result, visible, 0.70, 7)
        returned, visible = scene(cx=108)
        result = tracker.process_frame(returned, 132, self.prompt)
        self.assertEqual(result["status"], "TRACKING")
        self.assert_fit("After partial occlusion", result, visible, 0.90, 2)

    def test_complete_disappearance_has_no_geometry_or_motion(self):
        frame, truth = scene()
        grounder, tracker = self.tracker(lambda _: fixture_box(truth))
        self.acquire(grounder, tracker, frame)
        absent, _ = scene(absent=True)
        for time in [99, 132, 165]:
            result = tracker.process_frame(absent, time, self.prompt)
            self.assertEqual(result["status"], "LOST")
            self.assertEqual(result["area_px"], 0)
            self.assertFalse(result["mask"].any())
            for key in ("centroid_px", "bbox", "orientation_deg", "velocity_px_s"):
                self.assertIsNone(result[key])
            wait_for_request(grounder)

    def test_loss_reacquisition_and_recovery(self):
        start, truth = scene()
        returned, return_mask = scene(cx=210)
        absent, empty = scene(absent=True)
        labels = {0: truth, 1: truth, 3: empty, 4: return_mask, 5: return_mask}
        grounder, tracker = self.tracker(lambda req: fixture_box(labels.get(req.frame_idx, empty)))
        self.acquire(grounder, tracker, start)
        wait_for_request(grounder)
        lost = tracker.process_frame(absent, 99, self.prompt)
        wait_for_request(grounder)
        waiting = tracker.process_frame(returned, 132, self.prompt)
        wait_for_request(grounder)
        reacquired = tracker.process_frame(returned, 165, self.prompt)
        recovered = tracker.process_frame(returned, 198, self.prompt)
        states = [entry["status"] for entry in (lost, waiting, reacquired, recovered)]
        print("Recovery states:", " -> ".join(states))
        self.assertEqual(states, ["LOST", "LOST", "REACQUIRING", "TRACKING"])
        self.assertIsNone(recovered["velocity_px_s"])
        self.assert_fit("Reacquired", recovered, return_mask, 0.95, 1)

    def test_delayed_worker_does_not_block_frames_and_realigns_result(self):
        frame, truth = scene()
        started, release = Event(), Event()

        def mock(_):
            started.set()
            if not release.wait(3):
                raise TimeoutError()
            return fixture_box(truth)

        grounder, tracker = self.tracker(mock)
        self.addCleanup(release.set)
        tracker.process_frame(frame, 0, self.prompt)
        self.assertTrue(started.wait(1))
        for n in range(1, 5):
            result = tracker.process_frame(scene(cx=100 + n)[0], 33 * n, self.prompt)
            self.assertEqual(result["frame_idx"], n)
            self.assertEqual(result["status"], "LOST")
            self.assertFalse(release.is_set())
        release.set()
        wait_for_request(grounder)
        frame, moved = scene(cx=105)
        result = tracker.process_frame(frame, 165, self.prompt)
        self.assertEqual(result["status"], "REACQUIRING")
        self.assert_fit("Delayed grounding aligned to current frame", result, moved, 0.92, 2)

    def test_stale_grounding_is_rejected_by_age_and_location(self):
        for age_limit, next_x in [(10, 100), (2500, 220)]:
            with self.subTest(age_limit=age_limit, next_x=next_x):
                frame, truth = scene()
                grounder, tracker = self.tracker(lambda _: fixture_box(truth),
                                                 max_grounding_age_ms=age_limit)
                tracker.process_frame(frame, 0, self.prompt)
                wait_for_request(grounder)
                result = tracker.process_frame(scene(cx=next_x)[0], 33, self.prompt)
                self.assertEqual(result["status"], "LOST")
                self.assertEqual(result["area_px"], 0)

    def test_rejects_implausible_jump_and_area_spike(self):
        for change in [{"cx": 210}, {"spike": True}]:
            with self.subTest(change=change):
                frame, truth = scene()
                grounder, tracker = self.tracker(lambda _: fixture_box(truth))
                self.acquire(grounder, tracker, frame)
                if grounder._pending is not None:
                    wait_for_request(grounder)
                    grounder.poll()
                result = tracker.process_frame(scene(**change)[0], 99, self.prompt)
                self.assertEqual((result["status"], result["area_px"]), ("LOST", 0))

    def test_description_change_discards_old_reply_and_motion(self):
        first, first_mask = scene()
        second, second_mask = scene(cx=218)
        grounder, tracker = self.tracker(
            lambda req: fixture_box(first_mask if req.description == self.prompt else second_mask)
        )
        self.acquire(grounder, tracker, first)
        self.assertTrue(grounder.submit(first, 2, 66, 1, self.prompt))
        wait_for_request(grounder)
        new_prompt = "the object near the right edge"
        result = tracker.process_frame(second, 99, new_prompt)
        self.assertEqual(result["status"], "LOST")
        self.assertIsNone(result["displacement_px"])
        wait_for_request(grounder)
        result = tracker.process_frame(second, 132, new_prompt)
        self.assertEqual(result["status"], "REACQUIRING")
        self.assertIsNone(result["velocity_px_s"])
        self.assert_fit("New description", result, second_mask, 0.95, 1)


class GroundingTests(unittest.TestCase):
    def test_malformed_and_out_of_bounds_responses(self):
        failures = [
            "not JSON", {"present": "yes"}, {"present": True, "bbox": [0, 0, 1.1, 0.8]},
            {"present": True, "bbox": [0.5, 0, 0.5, 1]},
            {"present": True, "bbox": [0, 0, math.nan, 1]},
        ]
        for payload in failures:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    parse_grounding(payload, (80, 100))
        self.assertEqual(parse_grounding({"present": True, "bbox": [0, 0, 1, 1]}, (80, 100)),
                         (True, (0, 0, 100, 80)))

    def test_openai_compatible_payload_timeout_and_worker_errors(self):
        frame, truth = scene()
        config = {"VISION_API_URL": "https://example.invalid/v1",
                  "VISION_API_KEY": "fixture-key", "VISION_MODEL": "fixture-model"}
        with patch.dict("os.environ", config):
            grounder = VisionGrounder(timeout_s=0.5)
        self.addCleanup(grounder.close)
        responses = [
            HTTPError("https://example.invalid", 429, "rate limited", None, None),
            TimeoutError(),
            {"choices": [{"message": {"content": "invalid JSON"}}]},
            {"choices": [{"message": {"content": json.dumps(fixture_box(truth))}}]},
        ]
        for index, response in enumerate(responses):
            with self.subTest(index=index), patch("grounder.urlopen") as send:
                if isinstance(response, Exception):
                    send.side_effect = response
                else:
                    send.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
                self.assertTrue(grounder.submit(frame, index, index * 33, 1, "a textured object"))
                self.assertFalse(grounder.submit(frame, index, index * 33, 1, "a textured object"))
                wait_for_request(grounder)
                result = grounder.poll()
                self.assertEqual(result.request.frame_idx, index)
                self.assertEqual(send.call_args.kwargs["timeout"], 0.5)
                request = send.call_args.args[0]
                self.assertTrue(request.full_url.endswith("/v1/chat/completions"))
                content = json.loads(request.data)["messages"][0]["content"]
                self.assertIn("a textured object", content[0]["text"])
                self.assertTrue(content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))
                if index < 3:
                    self.assertIsNone(result.present)
                    self.assertIsNotNone(result.error)
                else:
                    self.assertTrue(result.present)


def benchmark(frames):
    frame, truth = scene(shape=(480, 640), cx=240, cy=200)
    inputs = [scene(shape=(480, 640), cx=240 + i, cy=200)[0] for i in range(12)]
    grounder = VisionGrounder(mock=lambda _: fixture_box(truth), interval_frames=frames + 10)
    tracker = SegmenterTracker(grounder)
    try:
        tracker.process_frame(frame, 0, "a textured object")
        wait_for_request(grounder)
        tracker.process_frame(frame, 33, "a textured object")
        latencies = []
        for i in range(frames):
            started = perf_counter()
            result = tracker.process_frame(inputs[i % len(inputs)], (i + 2) * 33, "a textured object")
            latencies.append(perf_counter() - started)
            if result["status"] != "TRACKING":
                raise AssertionError(f"Benchmark lost target at frame {i}")
        print(f"Preliminary 640x480 CPU mask-tracking loop ({frames} frames): "
              f"{frames / sum(latencies):.2f} FPS, mean {1000 * np.mean(latencies):.2f} ms, "
              f"p95 {1000 * np.percentile(latencies, 95):.2f} ms")
    finally:
        grounder.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--benchmark", type=int, metavar="FRAMES", help="time the local tracking loop")
    args, remaining = cli.parse_known_args()
    if args.benchmark is not None:
        if args.benchmark < 1:
            cli.error("--benchmark requires at least one frame")
        benchmark(args.benchmark)
    else:
        unittest.main(argv=[__file__, *remaining], verbosity=2)
