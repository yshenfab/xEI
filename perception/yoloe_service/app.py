from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..foundationpose_service.image_codec import decode_array, encode_array

from .detector import YoloePromptDetector, YoloeUnavailable


def make_handler(detector: YoloePromptDetector):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._write_json(200, {"ok": True, "models": detector.models()})
                return
            self._write_json(404, {"ok": False, "error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/detect":
                self._write_json(404, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
                rgbd = payload["rgbd"]
                detections = detector.detect(
                    rgb=decode_array(rgbd["rgb"]),
                    depth=decode_array(rgbd["depth"]),
                    camera_info=dict(rgbd["camera_info"]),
                    target_queries=[str(item) for item in payload.get("target_queries", [])],
                )
                response = {}
                for name, result in detections.items():
                    item = dict(result)
                    mask = item.pop("mask", None)
                    if mask is not None:
                        item["mask"] = encode_array(mask.astype("uint8"))
                    response[name] = item
                self._write_json(200, {"detections": response})
            except YoloeUnavailable as exc:
                self._write_json(503, {"ok": False, "error": str(exc)})
            except Exception as exc:
                self._write_json(500, {"ok": False, "error": str(exc)})

        def _write_json(self, status: int, payload: dict) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):  # noqa: A002
            return

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Run YOLOE prompt grounding service")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    detector = YoloePromptDetector(config)
    server = ThreadingHTTPServer(
        (str(config.get("host", "0.0.0.0")), int(config.get("port", 8089))),
        make_handler(detector),
    )
    print(f"YOLOE service listening on http://{config.get('host', '0.0.0.0')}:{config.get('port', 8089)}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
