from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .runner import FoundationPoseRunner, FoundationPoseUnavailable, MockFoundationPoseRunner
from .schemas import EstimateRequest


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "service.example.json"


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def make_handler(runner):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - stdlib handler API
            if self.path == "/health":
                self._write_json(200, {"ok": True, "models": runner.models()})
                return
            if self.path == "/models":
                self._write_json(200, {"ok": True, "models": runner.models()})
                return
            if self.path == "/objects":
                self._write_json(200, {"ok": True, "objects": runner.objects()})
                return
            self._write_json(404, {"ok": False, "error": "not found"})

        def do_POST(self):  # noqa: N802 - stdlib handler API
            if self.path != "/estimate":
                self._write_json(404, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode("utf-8")
                payload = json.loads(body or "{}")
                estimate_request = EstimateRequest.from_dict(payload)
                objects = runner.estimate(estimate_request)
                self._write_json(
                    200, {"ok": True, "objects": [item.to_dict() for item in objects]}
                )
            except FoundationPoseUnavailable as exc:
                self._write_json(503, {"ok": False, "error": str(exc)})
            except Exception as exc:  # pragma: no cover - defensive HTTP boundary
                self._write_json(500, {"ok": False, "error": str(exc)})

        def _write_json(self, status: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):  # noqa: A002 - stdlib handler API
            return

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the GPU-side FoundationPose service.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    config = load_config(Path(args.config).expanduser())
    runner = MockFoundationPoseRunner(config) if args.mock else FoundationPoseRunner(config)
    server = ReusableThreadingHTTPServer(
        (config.get("host", "0.0.0.0"), int(config.get("port", 8088))),
        make_handler(runner),
    )
    print(f"FoundationPose service listening on http://{config.get('host', '0.0.0.0')}:{config.get('port', 8088)}")
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
