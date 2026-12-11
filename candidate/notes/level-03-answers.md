# Level 3 Engineering Questionnaire

## 1. Hybrid Architecture & Sampling Rate

One background worker sends a snapshot and the description to the vision endpoint while the frame loop segments and tracks locally. In the final sustained 640×480 CPU benchmark with delayed offline grounding, the core processed 73.67 FPS at 20.27 ms p95, the video pipeline processed 57.33 FPS at 24.88 ms p95, and the live-directory pipeline processed 47.31 FPS at 37.53 ms p95.

## 2. Mask Image Processing

I open and close the binary mask with a 3×3 kernel and keep the largest connected component. I use mask moments for the centroid and principal-axis angle, count foreground pixels for area, and reject large jumps and area spikes before reporting motion. A synthetic rotated rectangle matched the known centroid, box, and 3,027-pixel area, and its measured angle matched the expected 36.8699° within the 0.3° test tolerance.

## 3. Failure & Re-Acquisition Handling

The tracker checks local foreground evidence in addition to optical flow and reports `LOST` with zero area and no geometry when the evidence fails. The API or fixture path can request a new region in the background, while manual webcam mode searches the frame for a sufficiently distinctive match to the selected object's appearance and shape. The synthetic benchmark recovered after all five disappearances in each mode, and the manual path recovered on the recorded bottle clip without a second selection.

## 4. Live API Readiness

The evaluator can set `VISION_API_URL`, `VISION_API_KEY`, and `VISION_MODEL` in the environment or ignored `.env`, then pass `--prompt` and an unseen `--video`, `--live` directory, or `--camera` input. The Gemini trials encountered HTTP 400 and connection failures, so automatic semantic grounding remains unverified. The working offline demos start from fixture labels or a manual ROI, and similar-looking objects or large lighting changes can still interfere with reacquisition.
