"""Send exactly one still frame through the configured grounding adapter."""

import argparse
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import getproxies, proxy_bypass

import cv2

from grounder import GroundingRequest, VisionGrounder, parse_grounding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="image or MP4 (only its first frame is sent)")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--direct", action="store_true", help="ignore system proxy settings for this diagnostic request")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error("Input file does not exist.")
    if args.input.suffix.lower() == ".mp4":
        capture = cv2.VideoCapture(str(args.input))
        try:
            _, frame = capture.read()
        finally:
            capture.release()
    else:
        frame = cv2.imread(str(args.input))
    if frame is None:
        parser.error("Cannot decode input frame.")

    try:
        grounder = VisionGrounder(timeout_s=15, direct=args.direct)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        from urllib.parse import urlsplit
        host = urlsplit(grounder._url).hostname
        proxy = not args.direct and bool(getproxies().get("https")) and not proxy_bypass(host)
        print(f"HTTPS forward proxy configured for destination: {'yes' if proxy else 'no'}")
        raw = grounder._request_api(GroundingRequest(frame, 0, 0, 1, args.prompt))
        present, bbox = parse_grounding(raw, frame.shape)
        print(f"Valid grounding response: present={present}, pixel_bbox={bbox}, "
              f"frame={frame.shape[1]}x{frame.shape[0]}")
        return 0
    except HTTPError as exc:
        print(grounder._http_error(exc, diagnostic=True))
    except (TimeoutError, URLError, OSError) as exc:
        print(f"Transport failed ({type(exc).__name__}); no usable HTTP response.")
    except (ValueError, KeyError, IndexError, TypeError):
        print("HTTP response received, but its content did not match the grounding contract.")
    finally:
        grounder.close()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
