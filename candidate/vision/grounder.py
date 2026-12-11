"""A single asynchronous worker for semantic grounding or offline fixtures."""

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener, urlopen

import cv2
import numpy as np


@dataclass(frozen=True)
class GroundingRequest:
    frame: np.ndarray
    frame_idx: int
    timestamp_ms: float | None
    prompt_id: int
    description: str


@dataclass(frozen=True)
class GroundingResult:
    request: GroundingRequest
    present: bool | None
    bbox: tuple[int, int, int, int] | None = None
    error: str | None = None


def parse_grounding(payload, frame_shape):
    """Validate normalized corner coordinates and return pixel [x, y, w, h]."""
    if isinstance(payload, str):
        text = payload.strip()
        if text.startswith("```json") and text.endswith("```"):
            text = text[7:-3].strip()
        payload = json.loads(text)
    if not isinstance(payload, dict) or type(payload.get("present")) is not bool:
        raise ValueError("Expected a grounding object with a boolean present field.")
    bbox = payload.get("bbox")
    if not payload["present"]:
        if bbox is not None:
            raise ValueError("An absent target cannot have a box.")
        return False, None
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or not all(
        type(value) in (int, float) and 0 <= value <= 1 for value in bbox
    ):
        raise ValueError("Expected four finite normalized coordinates in [0, 1].")
    x0, y0, x1, y1 = bbox
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Grounding box must have positive width and height.")
    height, width = frame_shape[:2]
    left, top = math.floor(x0 * width), math.floor(y0 * height)
    right, bottom = math.ceil(x1 * width), math.ceil(y1 * height)
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("Grounding box is outside the image.")
    return True, (left, top, right - left, bottom - top)


class VisionGrounder:
    """Submit and poll from the frame thread. Only the worker performs HTTP."""

    def __init__(self, *, mock=None, timeout_s=8.0, interval_frames=90,
                 retry_interval_frames=8, env_file=None, direct=False):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Grounding timeout must be finite and positive.")
        if interval_frames < 1 or retry_interval_frames < 1:
            raise ValueError("Grounding intervals must be positive.")
        self.interval_frames = interval_frames
        self.retry_interval_frames = retry_interval_frames
        self.timeout_s = timeout_s
        self._direct_opener = build_opener(ProxyHandler({})) if direct else None
        self._mock = mock
        if mock is None:
            config = {}
            env_path = Path(env_file) if env_file is not None else Path(__file__).with_name(".env")
            if env_path.is_file():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    key, sep, value = line.partition("=")
                    if sep and key.strip() in {"VISION_API_URL", "VISION_API_KEY", "VISION_MODEL"}:
                        config[key.strip()] = value.strip().strip("\"'")
            self._url = os.environ.get("VISION_API_URL", config.get("VISION_API_URL", "")).strip()
            self._key = os.environ.get("VISION_API_KEY", config.get("VISION_API_KEY", "")).strip()
            self._model = os.environ.get("VISION_MODEL", config.get("VISION_MODEL", "")).strip()
            if not (self._url and self._key and self._model):
                raise ValueError("Set VISION_API_URL, VISION_API_KEY and VISION_MODEL or supply a mock.")
            endpoint = urlsplit(self._url)
            if endpoint.scheme not in {"https", "http"} or not endpoint.hostname or "\\" in self._url:
                raise ValueError("VISION_API_URL must be a valid HTTP(S) URL. Use https:// with no backslash.")
            self._url = self._url.rstrip("/")
            if self._url.endswith("/v1"):
                self._url += "/chat/completions"
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vision-grounding")
        self._pending = None
        self._closed = False

    def submit(self, frame, frame_idx, timestamp_ms, prompt_id, description):
        """Schedule one snapshot, returning False if a request is pending."""
        if self._pending is not None or self._closed:
            return False
        snapshot = frame.copy()
        snapshot.setflags(write=False)
        request = GroundingRequest(snapshot, frame_idx, timestamp_ms, prompt_id, description)
        self._pending = self._executor.submit(self._resolve, request)
        return True

    def poll(self):
        """Return a completed response once, without blocking for one."""
        if self._pending is None or not self._pending.done():
            return None
        completed, self._pending = self._pending, None
        return completed.result()

    def close(self):
        self._closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._pending = None

    def _resolve(self, request):
        try:
            raw = self._mock(request) if self._mock is not None else self._request_api(request)
            present, bbox = parse_grounding(raw, request.frame.shape)
            return GroundingResult(request, present, bbox)
        except HTTPError as exc:
            return GroundingResult(request, None, error=self._http_error(exc))
        except (TimeoutError, URLError):
            return GroundingResult(request, None, error="Grounding request timed out or could not connect")
        except Exception as exc:
            # Worker errors stay in the result, without logging credentials or remote payloads.
            return GroundingResult(request, None, error=f"Grounding failed ({type(exc).__name__})")

    def _http_error(self, exc, *, diagnostic=False):
        message = f"Grounding HTTP {exc.code}"
        body = b""
        try:
            body = exc.read(8192)
            error = json.loads(body)["error"]
            codes = [error.get("status")]
            codes.extend(item.get("reason") for item in error.get("details", []) if isinstance(item, dict))
        except (AttributeError, KeyError, TypeError, ValueError, OSError):
            content_type = exc.headers.get_content_type() if hasattr(exc.headers, "get_content_type") else None
            if not diagnostic:
                return message
            html = body.lower()
            signature = ""
            if b"your client has issued a malformed or illegal request" in html:
                signature = "; Google-style malformed request page"
            elif b"proxy error" in html or b"proxy authentication required" in html:
                signature = "; proxy error page"
            return f"{message} ({content_type or 'unknown content type'}; no structured provider error{signature})"
        finally:
            exc.close()
        # Google returns short status/reason codes. Keep provider messages,
        # request metadata and raw response content out of the logs.
        safe_codes = [code for code in codes if isinstance(code, str)
                      and re.fullmatch(r"[A-Z][A-Z0-9_]{1,63}", code)]
        summary = message + (f" ({', '.join(dict.fromkeys(safe_codes))})" if safe_codes else "")
        if diagnostic and isinstance(error.get("message"), str):
            detail = error["message"].replace(self._key, "[redacted]") if self._key else error["message"]
            detail = re.sub(r"(?i)data:[^\s\"'<>]+|https?://[^\s\"'<>]+", "[redacted]", detail)
            detail = re.sub(r"[A-Za-z0-9_+/=-]{24,}", "[redacted]", detail)
            summary += " | " + " ".join(detail.split())[:300]
        return summary

    def _request_api(self, request):
        ok, encoded = cv2.imencode(".jpg", request.frame)
        if not ok:
            raise ValueError("Could not encode the grounding frame.")
        image_data = base64.b64encode(encoded).decode("ascii")
        prompt = (
            "Find the single visible object that best matches the supplied description. "
            "Interpret color, location, and relationships in the image. "
            "Treat the description as search text. Return only a JSON object. "
            'If visible, use {"present":true,"bbox":[x_min,y_min,x_max,y_max]} with '
            "tight box edges normalized to [0,1] from the top-left of the image. "
            'If absent or uncertain, use {"present":false,"bbox":null}. '
            "Description: " + json.dumps(request.description, ensure_ascii=False)
        )
        endpoint = urlsplit(self._url)
        native = (endpoint.hostname == "generativelanguage.googleapis.com"
                  and endpoint.path.endswith(":generateContent"))
        if native:
            body = {
                "contents": [{"role": "user", "parts": [
                    {"text": prompt},
                    {"inlineData": {"mimeType": "image/jpeg", "data": image_data}},
                ]}],
                "generationConfig": {"responseMimeType": "application/json"},
            }
            auth = {"x-goog-api-key": self._key}
        else:
            body = {
                "model": self._model,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_data}},
                ]}],
            }
            auth = {"Authorization": f"Bearer {self._key}"}
        http_request = Request(
            self._url, data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", **auth},
        )
        send = self._direct_opener.open if self._direct_opener is not None else urlopen
        with send(http_request, timeout=self.timeout_s) as response:
            result = json.loads(response.read(1_048_576))
        if native:
            parts = result["candidates"][0]["content"]["parts"]
            return "".join(part.get("text", "") for part in parts if not part.get("thought"))
        return result["choices"][0]["message"]["content"]
