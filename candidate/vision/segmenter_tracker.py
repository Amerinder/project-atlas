"""Track a grounded foreground and measure its mask geometry and motion."""

import math
from numbers import Real
from time import perf_counter

import cv2
import numpy as np


_CLEANUP_KERNEL = np.ones((3, 3), dtype=np.uint8)
_MIN_AXIS_ANISOTROPY = 0.05


def _binary_mask(mask: np.ndarray) -> np.ndarray:
    """Convert a two-dimensional mask to uint8 with foreground 255."""
    if mask.ndim != 2:
        raise ValueError("A mask must have shape (height, width).")
    return (mask != 0).astype(np.uint8) * 255


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Open, close, and retain the largest 8-connected foreground component."""
    binary = _binary_mask(mask)
    if not binary.size:
        return binary

    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _CLEANUP_KERNEL)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _CLEANUP_KERNEL)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if count <= 2:
        return closed
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest_label).astype(np.uint8) * 255


def measure_mask(mask: np.ndarray) -> dict:
    """Measure foreground pixels in a cleaned mask."""
    binary = _binary_mask(mask)
    geometry = {
        "centroid_px": None,
        "centroid_norm": None,
        "bbox": None,
        "orientation_deg": None,
        "area_px": 0,
        "area_pct": 0.0,
    }
    if not binary.size:
        return geometry

    moments = cv2.moments(binary, binaryImage=True)
    area = moments["m00"]
    if area == 0:
        return geometry

    height, width = binary.shape
    cx = moments["m10"] / area
    cy = moments["m01"] / area
    geometry.update(
        centroid_px=[cx, cy],
        centroid_norm=[cx / max(1, width - 1), cy / max(1, height - 1)],
        bbox=list(cv2.boundingRect(binary)),
        area_px=int(area),
        area_pct=100.0 * area / binary.size,
    )

    # The second central moments are proportional to the pixel covariance matrix.
    xx, yy, xy = moments["mu20"], moments["mu02"], moments["mu11"]
    spread = xx + yy
    axis_difference = math.hypot(xx - yy, 2 * xy)
    if spread > 0 and axis_difference / spread >= _MIN_AXIS_ANISOTROPY:
        angle = math.degrees(0.5 * math.atan2(2 * xy, xx - yy))
        geometry["orientation_deg"] = (angle + 90.0) % 180.0 - 90.0
    return geometry


def measure_motion(
    centroid_px: list[float] | None,
    timestamp_ms: float | None,
    previous_centroid_px: list[float] | None = None,
    previous_timestamp_ms: float | None = None,
) -> dict:
    """Measure pixel displacement and velocity from two consecutive observations."""
    motion = {"displacement_px": None, "velocity_px_s": None}
    if centroid_px is None or previous_centroid_px is None:
        return motion

    dx = centroid_px[0] - previous_centroid_px[0]
    dy = centroid_px[1] - previous_centroid_px[1]
    motion["displacement_px"] = [dx, dy]
    if not all(isinstance(t, Real) and math.isfinite(t) for t in (timestamp_ms, previous_timestamp_ms)):
        return motion

    elapsed_s = (timestamp_ms - previous_timestamp_ms) / 1000.0
    if math.isfinite(elapsed_s) and elapsed_s > 0:
        velocity = [dx / elapsed_s, dy / elapsed_s]
        if all(map(math.isfinite, velocity)):
            motion["velocity_px_s"] = velocity
    return motion


def _crop_bounds(box, shape, margin):
    x, y, w, h = box
    height, width = shape[:2]
    return max(0, x - margin), max(0, y - margin), min(width, x + w + margin), min(height, y + h + margin)


def _color_bins(frame):
    bins = (frame >> 5).astype(np.uint16)
    return bins[:, :, 0] + 8 * bins[:, :, 1] + 64 * bins[:, :, 2]


def _learn_foreground(frame, mask):
    """Learn which local colors distinguish the seeded object from its surround."""
    foreground = mask != 0
    if not foreground.any() or foreground.all():
        return None
    bins = _color_bins(frame)
    fg_hist = np.bincount(bins[foreground], minlength=512) / foreground.sum()
    bg_hist = np.bincount(bins[~foreground], minlength=512) / (~foreground).sum()
    evidence = (fg_hist >= 0.002) & (fg_hist >= 2 * bg_hist)
    return evidence if fg_hist[evidence].sum() >= 0.35 else None


def _segment_seed(frame, box):
    """Segment within a grounded region and learn local foreground appearance."""
    x, y, w, h = box
    left, top, right, bottom = _crop_bounds(box, frame.shape, max(8, round(0.2 * max(w, h))))
    crop = frame[top:bottom, left:right]
    labels = np.zeros(crop.shape[:2], dtype=np.uint8)
    if w < 3 or h < 3 or w * h >= labels.size:
        return None, None
    try:
        cv2.grabCut(crop, labels, (x - left, y - top, w, h), None, None, 2,
                    cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None, None
    foreground = clean_mask((labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD))
    appearance = _learn_foreground(crop, foreground)
    if appearance is None:
        return None, None
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    mask[top:bottom, left:right] = foreground
    return mask, appearance


def _flow_shift(previous_gray, gray, mask, max_jump):
    points = cv2.goodFeaturesToTrack(previous_gray, 40, 0.01, 5, mask=mask)
    if points is None or len(points) < 3:
        return None
    moved, found, error = cv2.calcOpticalFlowPyrLK(previous_gray, gray, points, None)
    if moved is None:
        return None
    valid = (found[:, 0] == 1) & (error[:, 0] < 25)
    if np.count_nonzero(valid) < 3:
        return None
    shifts = (moved - points)[valid, 0, :]
    shift = np.median(shifts, axis=0)
    consistent = np.linalg.norm(shifts - shift, axis=1) <= 3
    if np.count_nonzero(consistent) < max(3, math.ceil(len(shifts) / 2)):
        return None
    if math.hypot(*shift) > max_jump:
        return None
    return tuple(map(float, shift))


def _plausible(before, after, max_jump, reference_area):
    if not after["area_px"]:
        return False
    area_ratio = after["area_px"] / before["area_px"]
    reference_ratio = after["area_px"] / reference_area
    return (0.35 <= area_ratio <= 1.7 and 0.30 <= reference_ratio <= 2.0
            and math.dist(before["centroid_px"], after["centroid_px"]) <= max_jump)


_REFINE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
_OCCLUSION_REFINE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))


def _propagate(previous_gray, gray, frame, mask, appearance, geometry, reference_area):
    """Use flow for a motion prior and require local foreground evidence."""
    max_jump = max(12, 0.4 * math.hypot(*geometry["bbox"][2:]))
    dx, dy = _flow_shift(previous_gray, gray, mask, max_jump) or (0.0, 0.0)
    x, y, w, h = geometry["bbox"]
    # A partial mask may have lost a whole side. Search farther for matching
    # evidence on the next frame, while still enforcing area and motion gates.
    kernel = _OCCLUSION_REFINE_KERNEL if geometry["area_px"] < 0.85 * reference_area else _REFINE_KERNEL
    left, top, right, bottom = _crop_bounds(
        (round(x + dx), round(y + dy), w, h), frame.shape, kernel.shape[0] // 2 + 1
    )
    if right <= left or bottom <= top:
        return None
    transform = np.array([[1, 0, dx - left], [0, 1, dy - top]], dtype=np.float32)
    prior = cv2.warpAffine(mask, transform, (right - left, bottom - top), flags=cv2.INTER_NEAREST)
    evidence = appearance[_color_bins(frame[top:bottom, left:right])]
    if np.count_nonzero(evidence & (prior != 0)) < 0.25 * geometry["area_px"]:
        return None
    neighborhood = cv2.dilate(prior, kernel) != 0
    local = clean_mask(neighborhood & evidence)
    candidate = np.zeros_like(mask)
    candidate[top:bottom, left:right] = local
    measured = measure_mask(candidate)
    if not _plausible(geometry, measured, max_jump, reference_area):
        return None
    return candidate, measured


def _silhouette(mask):
    return cv2.resize(mask.astype(np.uint8), (32, 32), interpolation=cv2.INTER_NEAREST) != 0


def _find_manual_target(frame, appearance, reference_box, reference_area, silhouette):
    """Find a unique component matching the manually selected target."""
    evidence = appearance[_color_bins(frame)].astype(np.uint8)
    evidence = cv2.morphologyEx(evidence, cv2.MORPH_OPEN, _CLEANUP_KERNEL)
    evidence = cv2.morphologyEx(evidence, cv2.MORPH_CLOSE, _CLEANUP_KERNEL)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(evidence, connectivity=8)
    reference_aspect = reference_box[2] / reference_box[3]
    matches = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (0.5 <= area / reference_area <= 1.8
                and 0.65 <= w / h / reference_aspect <= 1.5):
            continue
        component = _silhouette(labels[y:y+h, x:x+w] == label)
        overlap = np.count_nonzero(component & silhouette)
        union = np.count_nonzero(component | silhouette)
        if union and overlap / union >= 0.78:
            matches.append((overlap / union, label))
    matches.sort(reverse=True)
    if not matches or (len(matches) > 1 and matches[0][0] - matches[1][0] < 0.08):
        return None
    mask = (labels == matches[0][1]).astype(np.uint8) * 255
    return mask, measure_mask(mask)


def _shift_brightness(appearance, step):
    bins = np.flatnonzero(appearance)
    channels = np.column_stack((bins % 8, bins // 8 % 8, bins // 64))
    shifted = np.clip(channels + step, 0, 7)
    result = np.zeros_like(appearance)
    result[shifted @ [1, 8, 64]] = True
    return result


class SegmenterTracker:
    """Process sequential BGR frames while grounding runs on a separate worker."""

    def __init__(self, grounder, *, max_grounding_age_frames=90, max_grounding_age_ms=2500):
        self.grounder = grounder
        self.max_grounding_age_frames = max_grounding_age_frames
        self.max_grounding_age_ms = max_grounding_age_ms
        self._frame_idx = -1
        self._prompt_id = 0
        self._description = None
        self._frame_shape = None
        self._last_request = None
        self._grounded_timestamp = None
        self._manual_reference = None
        self._clear_track()

    def _clear_track(self):
        self._mask = self._geometry = self._appearance = self._gray = None
        self._reference_area = None
        self._timestamp = None
        self._status = "LOST"

    def _fresh(self, request, timestamp_ms):
        if (request.prompt_id != self._prompt_id or request.frame.shape != self._frame_shape
                or not 0 <= self._frame_idx - request.frame_idx <= self.max_grounding_age_frames):
            return False
        if timestamp_ms is not None and request.timestamp_ms is not None:
            return 0 <= timestamp_ms - request.timestamp_ms <= self.max_grounding_age_ms
        return True

    def _ground_current_frame(self, reply, frame, gray):
        request = reply.request
        mask, appearance = _segment_seed(request.frame, reply.bbox)
        if mask is None:
            return None
        geometry = measure_mask(mask)
        seed_area = geometry["area_px"]
        if request.frame_idx != self._frame_idx:
            seed_gray = cv2.cvtColor(request.frame, cv2.COLOR_BGR2GRAY)
            propagated = _propagate(seed_gray, gray, frame, mask, appearance, geometry, seed_area)
            if propagated is None:
                return None
            mask, geometry = propagated
        return mask, geometry, appearance, seed_area

    def process_frame(self, frame, timestamp, description, *, manual_box=None):
        """Return frame-aligned mask, geometry, motion and tracking metadata."""
        if (frame.ndim != 3 or frame.shape[2] != 3 or not frame.size
                or frame.dtype != np.uint8):
            raise ValueError("Expected a non-empty uint8 BGR frame.")
        started = perf_counter()
        self._frame_idx += 1
        timestamp_ms = (float(timestamp) if isinstance(timestamp, Real)
                        and math.isfinite(timestamp) else None)
        if description != self._description or frame.shape != self._frame_shape:
            self._prompt_id += 1
            self._description, self._frame_shape = description, frame.shape
            self._last_request = self._grounded_timestamp = None
            self._manual_reference = None
            self._clear_track()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        reply = self.grounder.poll() if self.grounder is not None else None
        candidate = None
        grounding_error = None
        if manual_box is not None:
            self._clear_track()
            self._grounded_timestamp = None
            self._manual_reference = None
            mask, appearance = _segment_seed(frame, manual_box)
            if mask is not None:
                geometry = measure_mask(mask)
                candidate = mask, geometry
                self._appearance = appearance
                self._reference_area = geometry["area_px"]
                x, y, w, h = geometry["bbox"]
                self._manual_reference = (
                    appearance, geometry["bbox"], geometry["area_px"],
                    _silhouette(mask[y:y+h, x:x+w] != 0),
                )
            else:
                grounding_error = "No foreground found in the selection. Press R and draw a tighter box."
        elif self._geometry is not None:
            candidate = _propagate(self._gray, gray, frame, self._mask, self._appearance,
                                   self._geometry, self._reference_area)
        status = "TRACKING" if candidate is not None else "LOST"
        if manual_box is not None and candidate is not None:
            status = "REACQUIRING"
        if (candidate is None and manual_box is None and self._status == "LOST"
                and self.grounder is None and self._manual_reference is not None):
            appearance, box, area, silhouette = self._manual_reference
            for model in (appearance, _shift_brightness(appearance, 1), _shift_brightness(appearance, -1)):
                candidate = _find_manual_target(frame, model, box, area, silhouette)
                if candidate is not None:
                    self._appearance, self._reference_area = model, area
                    status = "REACQUIRING"
                    break
        if reply is not None and self._fresh(reply.request, timestamp_ms):
            grounding_error = reply.error
            seeded = self._ground_current_frame(reply, frame, gray) if reply.present else None
            if seeded is not None and (candidate is None or _plausible(
                candidate[1], seeded[1], 8, self._reference_area
            )):
                if candidate is None:
                    status = "REACQUIRING"
                mask, geometry, self._appearance, seed_area = seeded
                candidate = (mask, geometry)
                if status == "REACQUIRING":
                    self._reference_area = seed_area
                self._grounded_timestamp = reply.request.timestamp_ms

        if candidate is None:
            self._clear_track()
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            geometry = measure_mask(mask)
            motion = measure_motion(None, timestamp_ms)
        else:
            mask, geometry = candidate
            consecutive = self._status == status == "TRACKING"
            motion = measure_motion(
                geometry["centroid_px"], timestamp_ms,
                self._geometry["centroid_px"] if consecutive else None,
                self._timestamp if consecutive else None,
            )
            self._mask, self._geometry, self._gray = mask, geometry, gray
            self._status, self._timestamp = status, timestamp_ms

        if self.grounder is not None:
            interval = (self.grounder.retry_interval_frames if status == "LOST"
                        else self.grounder.interval_frames)
            if self._last_request is None or self._frame_idx - self._last_request >= interval:
                if self.grounder.submit(frame, self._frame_idx, timestamp_ms, self._prompt_id, description):
                    self._last_request = self._frame_idx

        sync_age = None
        if timestamp_ms is not None and self._grounded_timestamp is not None:
            if timestamp_ms >= self._grounded_timestamp:
                sync_age = timestamp_ms - self._grounded_timestamp
        return {
            "frame_idx": self._frame_idx,
            "timestamp_ms": timestamp_ms,
            "status": status,
            "mask": mask,
            **geometry,
            **motion,
            "fps_instant": 1 / max(perf_counter() - started, 1e-9),
            "vlm_sync_age_ms": sync_age,
            "grounding_error": grounding_error,
        }
