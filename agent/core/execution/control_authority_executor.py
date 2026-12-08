from __future__ import annotations

import json
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from core.execution.execution_feedback import failed
from core.execution.moveit_executor import MoveItExecutor
from core.runtime.skills import MotionGoal


class AuthorityTransportError(RuntimeError):
    """The request may have reached the authority but no reply was received."""


LEASE_RENEW_INTERVAL_SECONDS = 10.0


def _loopback_authority_endpoint(value: str) -> str | None:
    """Return one canonical private endpoint, rejecting URL prefix tricks."""
    endpoint = str(value).rstrip("/")
    try:
        parsed = urlsplit(endpoint)
        port = parsed.port
    except ValueError:
        return None
    if not (
        parsed.scheme == "http"
        and parsed.hostname == "127.0.0.1"
        and port is not None
        and parsed.username is None
        and parsed.password is None
        and parsed.path == "/api/v1"
        and not parsed.query
        and not parsed.fragment
    ):
        return None
    return f"http://127.0.0.1:{port}/api/v1"


def authority_intent_capability_ready(
    *, base_url: str, token_file: str | Path, timeout_s: float = 0.5
) -> bool:
    """Read the loopback authority capability without changing robot state."""
    endpoint = _loopback_authority_endpoint(base_url)
    if endpoint is None:
        return False
    try:
        token = Path(token_file).expanduser().read_text(encoding="utf-8").strip()
        if not token:
            return False
        request = Request(
            endpoint + "/system/capabilities",
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
                "X-Request-ID": uuid.uuid4().hex,
            },
            method="GET",
        )
        with urlopen(request, timeout=timeout_s) as response:
            document = json.loads(response.read().decode("utf-8"))
    except (
        OSError,
        HTTPError,
        URLError,
        TimeoutError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ):
        return False
    data = document.get("data") if isinstance(document, dict) else None
    agent = data.get("agent") if isinstance(data, dict) else None
    return (
        isinstance(agent, dict)
        and agent.get("intentExecution") is True
        and agent.get("defaultAgentProfileReady") is True
    )


class ControlAuthorityExecutor:
    """Submit arm goals to the sole OpenArm authority; never touch ROS control."""

    def __init__(
        self,
        *,
        base_url: str,
        token_file: str | Path,
        workspace_limits: dict[str, tuple[float, float]],
        gripper_position_range: tuple[float, float],
        submit: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        endpoint = _loopback_authority_endpoint(base_url)
        if endpoint is None:
            raise ValueError(
                "Robot Agent authority endpoint must use the local loopback transport"
            )
        self.base_url = endpoint
        self.token_file = Path(token_file).expanduser()
        self._validator = MoveItExecutor(
            dry_run=True,
            workspace_limits=workspace_limits,
            gripper_position_range=gripper_position_range,
        )
        self._submit = submit or self._submit_http

    def validate_goal(self, goal: MotionGoal) -> None:
        self._validator.validate_goal(goal)

    def execute(self, goal: MotionGoal) -> dict[str, Any]:
        try:
            self.validate_goal(goal)
            result = self._submit(goal.to_dict())
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            return failed(
                str(error),
                action=goal.action,
                backend="openarm_control_authority",
                status="failed",
            )
        if not isinstance(result, dict):
            return failed(
                "OpenArm control authority returned an invalid result",
                action=goal.action,
                backend="openarm_control_authority",
                status="failed",
            )
        return result

    def _submit_http(self, goal: dict[str, Any]) -> dict[str, Any]:
        capabilities = self._request("GET", "/system/capabilities")
        agent = capabilities.get("agent") if isinstance(capabilities, dict) else None
        if not isinstance(agent, dict) or agent.get("intentExecution") is not True:
            raise RuntimeError(
                "OpenArm control authority has not enabled the reviewed Robot Agent intent contract"
            )
        supported = agent.get("supportedActions")
        if (
            not isinstance(supported, list)
            or goal.get("action") not in supported
        ):
            raise RuntimeError(
                f"OpenArm control authority does not support Agent action {goal.get('action')}"
            )
        lease = self._mutate(
            "POST",
            "/control-leases",
            {"owner": "Robot Agent controlled-intent adapter"},
        )
        lease_id = str(lease.get("id") or "")
        if not lease_id:
            raise RuntimeError("OpenArm control authority did not grant a control lease")
        keepalive_stop = threading.Event()
        keepalive_errors: list[str] = []
        keepalive = threading.Thread(
            target=self._renew_lease_until_stopped,
            args=(lease_id, keepalive_stop, keepalive_errors),
            name="openarm-agent-lease-keepalive",
            daemon=True,
        )
        keepalive.start()
        try:
            try:
                result = self._mutate(
                    "POST",
                    "/agent-intents",
                    {"goal": goal},
                    lease_id=lease_id,
                    timeout_s=45.0,
                )
            finally:
                # Stop renewal before release so an in-flight keepalive can
                # never recreate or extend a lease after cleanup begins.
                keepalive_stop.set()
                keepalive.join()
        except (OSError, RuntimeError, TypeError, ValueError):
            try:
                self._mutate("DELETE", f"/control-leases/{lease_id}")
            except (OSError, RuntimeError, TypeError, ValueError):
                # Do not replace the primary intent error. The lease expires
                # after the authority's bounded TTL if release was uncertain.
                return {
                    "ok": False,
                    "status": "failed",
                    "backend": "openarm_control_authority",
                    "message": (
                        "intent failed and control lease release was not confirmed; "
                        "wait for authority lease expiry before retrying"
                    ),
                }
            raise
        if keepalive_errors:
            result = {
                **result,
                "warnings": [
                    *result.get("warnings", []),
                    "control lease keepalive failed: " + keepalive_errors[-1],
                ],
            }
        try:
            self._mutate("DELETE", f"/control-leases/{lease_id}")
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            # A release transport failure must not cause the motion intent to
            # be submitted again; the authority's short lease TTL remains the
            # final fail-safe and the warning remains visible to the caller.
            result = {
                **result,
                "warnings": [
                    *result.get("warnings", []),
                    f"control lease release was not confirmed: {error}",
                ],
            }
        return result

    def _renew_lease_until_stopped(
        self,
        lease_id: str,
        stop: threading.Event,
        errors: list[str],
    ) -> None:
        while not stop.wait(LEASE_RENEW_INTERVAL_SECONDS):
            try:
                self._mutate(
                    "POST",
                    f"/control-leases/{lease_id}/renew",
                    timeout_s=2.0,
                )
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                errors.append(str(error))
                return

    def _mutate(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        lease_id: str | None = None,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        """Issue one write and reconcile an uncertain transport outcome.

        A write is never replayed after a timeout or broken connection.  The
        stable command ID is queried through the authority journal instead.
        """
        command_id = uuid.uuid4().hex
        try:
            return self._request(
                method,
                path,
                payload,
                lease_id=lease_id,
                command_id=command_id,
                timeout_s=timeout_s,
            )
        except AuthorityTransportError as error:
            try:
                outcome = self._request(
                    "GET", f"/commands/{command_id}", timeout_s=timeout_s
                )
            except (OSError, RuntimeError, TypeError, ValueError) as query_error:
                raise RuntimeError(
                    "OpenArm authority command outcome is unknown; "
                    f"do not retry command {command_id}: {query_error}"
                ) from error
            state = outcome.get("state")
            if state == "succeeded" and isinstance(outcome.get("result"), dict):
                return outcome["result"]
            if state == "failed":
                failure = outcome.get("error")
                message = failure.get("message") if isinstance(failure, dict) else None
                raise RuntimeError(message or "OpenArm authority command failed") from error
            raise RuntimeError(
                "OpenArm authority command outcome is unknown; "
                f"do not retry command {command_id}"
            ) from error

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        *,
        lease_id: str | None = None,
        command_id: str | None = None,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        try:
            token = self.token_file.read_text(encoding="utf-8").strip()
        except OSError as error:
            raise RuntimeError(f"cannot read OpenArm authority credential: {error}") from error
        if not token:
            raise RuntimeError("OpenArm authority credential is empty")
        body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
            "X-Request-ID": uuid.uuid4().hex,
        }
        if body is not None:
            headers["Content-Type"] = "application/json"
        if method in {"POST", "PUT", "DELETE"}:
            headers["X-Command-ID"] = command_id or uuid.uuid4().hex
        if lease_id:
            headers["X-Control-Lease-ID"] = lease_id
        request = Request(
            self.base_url + path,
            data=body,
            headers=headers,
            method=method,
        )
        try:
            with urlopen(request, timeout=timeout_s) as response:
                document = json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            try:
                document = json.loads(error.read().decode("utf-8"))
                message = document.get("error", {}).get("message")
            except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
                message = None
            raise RuntimeError(message or f"OpenArm authority HTTP {error.code}") from error
        except (URLError, TimeoutError, json.JSONDecodeError) as error:
            raise AuthorityTransportError(
                f"OpenArm authority request failed: {error}"
            ) from error
        data = document.get("data") if isinstance(document, dict) else None
        if not isinstance(data, dict):
            raise TypeError("OpenArm authority returned an invalid response envelope")
        return data
