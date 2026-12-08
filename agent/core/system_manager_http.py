from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import isfinite
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8770


class UnknownRouteError(KeyError):
    pass


class SystemManagerProtocol(Protocol):
    def status(self) -> dict[str, Any]: ...

    def ensure_drivers_ready(self) -> dict[str, Any]: ...

    def enable(
        self, mode: str, *, confirmed: bool, operator_ready: bool
    ) -> dict[str, Any]: ...

    def disable(
        self,
        *,
        confirmed: bool,
        operator_ready: bool,
        include_external: bool,
    ) -> dict[str, Any]: ...

    def switch_mode(
        self, mode: str, *, confirmed: bool, operator_ready: bool
    ) -> dict[str, Any]: ...

    def initialize_navigation(
        self,
        *,
        x: float,
        y: float,
        yaw: float,
        confirmed: bool,
        operator_ready: bool,
    ) -> dict[str, Any]: ...


def payload_bool(
    payload: dict[str, Any], key: str, *, default: bool = False
) -> bool:
    value = payload.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"request field {key} must be a JSON boolean")
    return value


def payload_float(payload: dict[str, Any], key: str) -> float:
    value = payload.get(key)
    if isinstance(value, bool):
        raise ValueError(f"request field {key} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"request field {key} must be a finite number") from None
    if not isfinite(result):
        raise ValueError(f"request field {key} must be a finite number")
    return result


def dispatch_request(
    manager: SystemManagerProtocol,
    path: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    if path == "/drivers-start":
        return manager.ensure_drivers_ready()
    if path in {"/enable", "/start"}:
        return manager.enable(
            str(payload.get("mode") or ""),
            confirmed=payload_bool(payload, "confirmed"),
            operator_ready=payload_bool(payload, "operator_ready"),
        )
    if path in {"/disable", "/stop"}:
        return manager.disable(
            confirmed=payload_bool(payload, "confirmed"),
            operator_ready=payload_bool(payload, "operator_ready"),
            include_external=payload_bool(
                payload, "include_external", default=True
            ),
        )
    if path == "/switch":
        return manager.switch_mode(
            str(payload.get("mode") or ""),
            confirmed=payload_bool(payload, "confirmed"),
            operator_ready=payload_bool(payload, "operator_ready"),
        )
    if path == "/nav-initialize":
        return manager.initialize_navigation(
            x=payload_float(payload, "x"),
            y=payload_float(payload, "y"),
            yaw=payload_float(payload, "yaw"),
            confirmed=payload_bool(payload, "confirmed"),
            operator_ready=payload_bool(payload, "operator_ready"),
        )
    raise UnknownRouteError(path)


class SystemManagerRequestHandler(BaseHTTPRequestHandler):
    manager: SystemManagerProtocol

    def do_GET(self) -> None:
        if self.path != "/status":
            self._json({"ok": False, "message": "not found"}, HTTPStatus.NOT_FOUND)
            return
        self._json(self.manager.status())

    def do_POST(self) -> None:
        try:
            result = dispatch_request(self.manager, self.path, self._payload())
            self._json(result)
        except UnknownRouteError:
            self._json({"ok": False, "message": "not found"}, HTTPStatus.NOT_FOUND)
        except (ValueError, RuntimeError) as exc:
            self._json({"ok": False, "message": str(exc)}, HTTPStatus.CONFLICT)
        except Exception as exc:
            self._json(
                {"ok": False, "message": f"system manager failed: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )

    def log_message(self, fmt: str, *args: Any) -> None:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] {self.address_string()} {fmt % args}")

    def _payload(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError("request JSON must be an object")
        return value

    def _json(
        self,
        payload: dict[str, Any],
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def handler_factory(
    manager: SystemManagerProtocol,
) -> type[SystemManagerRequestHandler]:
    return type(
        "BoundSystemManagerRequestHandler",
        (SystemManagerRequestHandler,),
        {"manager": manager},
    )


def create_server(
    host: str,
    port: int,
    manager: SystemManagerProtocol,
) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), handler_factory(manager))


def request_manager(
    action: str,
    payload: dict[str, Any] | None = None,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    path = "/status" if action == "status" else f"/{action}"
    data = None if action == "status" else json.dumps(payload or {}).encode("utf-8")
    request = Request(
        f"http://{host}:{port}{path}",
        data=data,
        method="GET" if action == "status" else "POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        # nosec B310 - this client intentionally targets the configured local manager.
        with urlopen(request, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        try:
            return json.loads(exc.read().decode("utf-8"))
        except Exception:
            raise RuntimeError(f"机器人管理器返回 HTTP {exc.code}") from exc
    except URLError as exc:
        raise RuntimeError(
            f"无法连接本机机器人管理器 {host}:{port}：{exc.reason}"
        ) from exc
