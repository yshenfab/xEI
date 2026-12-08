from __future__ import annotations

import unittest
import time
from unittest.mock import patch

from core.execution.control_authority_executor import (
    AuthorityTransportError,
    ControlAuthorityExecutor,
    authority_intent_capability_ready,
)
from core.runtime.skills import MotionGoal


class ControlAuthorityExecutorTest(unittest.TestCase):
    def _executor(self, submit):
        return ControlAuthorityExecutor(
            base_url="http://127.0.0.1:8766/api/v1",
            token_file="/unused/injected-submit.token",
            workspace_limits={
                "x": (-1.0, 1.0),
                "y": (-1.0, 1.0),
                "z": (0.0, 1.5),
            },
            gripper_position_range=(0.0, 0.044),
            submit=submit,
        )

    def test_submits_validated_goal_to_authority_transport(self):
        submitted = []
        executor = self._executor(
            lambda goal: submitted.append(goal)
            or {"ok": True, "status": "succeeded", "backend": "authority"}
        )
        goal = MotionGoal(
            "move_joints",
            joint_positions=[0.0] * 7,
            metadata={"arm_side": "left"},
        )

        result = executor.execute(goal)

        self.assertTrue(result["ok"])
        self.assertEqual(submitted, [goal.to_dict()])

    def test_invalid_goal_never_reaches_transport(self):
        submitted = []
        executor = self._executor(lambda goal: submitted.append(goal) or {})

        result = executor.execute(
            MotionGoal("move_joints", joint_positions=[0.0] * 6)
        )

        self.assertFalse(result["ok"])
        self.assertEqual(submitted, [])

    def test_remote_or_plain_lan_authority_endpoint_is_rejected(self):
        invalid_endpoints = (
            "http://192.168.1.20:8766/api/v1",
            "https://127.0.0.1:8766/api/v1",
            "http://127.0.0.1:8766@external.invalid/api/v1",
            "http://user@127.0.0.1:8766/api/v1",
            "http://127.0.0.1:8766/api/v1?next=http://external.invalid",
            "http://127.0.0.1:8766/not-the-authority",
            "http://127.0.0.1/api/v1",
        )
        for endpoint in invalid_endpoints:
            with self.subTest(endpoint=endpoint), self.assertRaisesRegex(
                ValueError, "local loopback"
            ):
                ControlAuthorityExecutor(
                    base_url=endpoint,
                    token_file="/tmp/token",
                    workspace_limits={},
                    gripper_position_range=(0.0, 0.044),
                )

    def test_capability_probe_is_loopback_read_only_and_fail_closed(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            @staticmethod
            def read():
                return b'{"data":{"agent":{"intentExecution":true,"defaultAgentProfileReady":true}}}'

        with patch("pathlib.Path.read_text", return_value="secret"), patch(
            "core.execution.control_authority_executor.urlopen",
            return_value=Response(),
        ) as request:
            ready = authority_intent_capability_ready(
                base_url="http://127.0.0.1:8766/api/v1",
                token_file="/token",
            )

        self.assertTrue(ready)
        sent = request.call_args.args[0]
        self.assertEqual(sent.method, "GET")
        self.assertEqual(sent.full_url, "http://127.0.0.1:8766/api/v1/system/capabilities")
        self.assertEqual(sent.headers["Authorization"], "Bearer secret")
        self.assertFalse(
            authority_intent_capability_ready(
                base_url="http://192.168.1.20:8766/api/v1",
                token_file="/token",
            )
        )
        self.assertFalse(
            authority_intent_capability_ready(
                base_url="http://127.0.0.1:8766@external.invalid/api/v1",
                token_file="/token",
            )
        )

    def test_partial_intent_contract_does_not_mark_default_agent_ready(self):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            @staticmethod
            def read():
                return b'{"data":{"agent":{"intentExecution":true,"defaultAgentProfileReady":false}}}'

        with patch("pathlib.Path.read_text", return_value="secret"), patch(
            "core.execution.control_authority_executor.urlopen",
            return_value=Response(),
        ):
            ready = authority_intent_capability_ready(
                base_url="http://127.0.0.1:8766/api/v1",
                token_file="/token",
            )

        self.assertFalse(ready)

    def test_capability_off_fails_before_acquiring_a_lease(self):
        executor = self._executor(lambda _goal: {})
        requests = []

        def request(method, path, payload=None, **kwargs):
            requests.append((method, path, payload, kwargs))
            return {"agent": {"intentExecution": False}}

        executor._submit = executor._submit_http
        with patch.object(executor, "_request", side_effect=request):
            result = executor.execute(
                MotionGoal(
                    "move_joints",
                    joint_positions=[0.0] * 7,
                    metadata={"arm_side": "left"},
                )
            )

        self.assertFalse(result["ok"])
        self.assertEqual(
            [(method, path) for method, path, *_ in requests],
            [("GET", "/system/capabilities")],
        )

    def test_successful_intent_uses_one_lease_and_releases_it(self):
        executor = self._executor(lambda _goal: {})
        requests = []

        def request(method, path, payload=None, **kwargs):
            requests.append((method, path, payload, kwargs))
            if path == "/system/capabilities":
                return {
                    "agent": {
                        "intentExecution": True,
                        "supportedActions": ["move_joints"],
                    }
                }
            if path == "/control-leases":
                return {"id": "lease-1"}
            if path == "/agent-intents":
                return {"ok": True, "status": "succeeded"}
            if path == "/control-leases/lease-1":
                return {"released": True}
            self.fail(f"unexpected request {method} {path}")

        executor._submit = executor._submit_http
        with patch.object(executor, "_request", side_effect=request):
            result = executor.execute(
                MotionGoal(
                    "move_joints",
                    joint_positions=[0.0] * 7,
                    metadata={"arm_side": "left"},
                )
            )

        self.assertTrue(result["ok"])
        self.assertEqual(
            [(method, path) for method, path, *_ in requests],
            [
                ("GET", "/system/capabilities"),
                ("POST", "/control-leases"),
                ("POST", "/agent-intents"),
                ("DELETE", "/control-leases/lease-1"),
            ],
        )
        mutation_requests = [item for item in requests if item[0] != "GET"]
        self.assertTrue(
            all(item[3].get("command_id") for item in mutation_requests)
        )
        self.assertEqual(mutation_requests[1][3]["lease_id"], "lease-1")
        self.assertEqual(mutation_requests[1][3]["timeout_s"], 45.0)

    def test_slow_intent_renews_lease_until_terminal_result(self):
        executor = self._executor(lambda _goal: {})
        requests = []

        def request(method, path, payload=None, **kwargs):
            requests.append((method, path, payload, kwargs))
            if path == "/system/capabilities":
                return {
                    "agent": {
                        "intentExecution": True,
                        "supportedActions": ["move_joints"],
                    }
                }
            if path == "/control-leases":
                return {"id": "lease-slow"}
            if path == "/agent-intents":
                time.sleep(0.05)
                return {"ok": True, "status": "succeeded"}
            if path == "/control-leases/lease-slow/renew":
                return {"id": "lease-slow"}
            if path == "/control-leases/lease-slow":
                return {"released": True}
            self.fail(f"unexpected request {method} {path}")

        executor._submit = executor._submit_http
        with patch.object(executor, "_request", side_effect=request), patch(
            "core.execution.control_authority_executor.LEASE_RENEW_INTERVAL_SECONDS",
            0.01,
        ):
            result = executor.execute(
                MotionGoal(
                    "move_joints",
                    joint_positions=[0.0] * 7,
                    metadata={"arm_side": "left"},
                )
            )

        self.assertTrue(result["ok"])
        self.assertGreaterEqual(
            sum(path.endswith("/renew") for _, path, *_ in requests), 1
        )
        self.assertEqual(
            [(method, path) for method, path, *_ in requests][-1],
            ("DELETE", "/control-leases/lease-slow"),
        )

    def test_unsupported_action_fails_before_acquiring_a_lease(self):
        executor = self._executor(lambda _goal: {})
        requests = []

        def request(method, path, payload=None, **kwargs):
            requests.append((method, path, payload, kwargs))
            return {
                "agent": {
                    "intentExecution": True,
                    "supportedActions": ["move_joints"],
                }
            }

        executor._submit = executor._submit_http
        with patch.object(executor, "_request", side_effect=request):
            result = executor.execute(
                MotionGoal(
                    "move_to",
                    pose={"x": 0.3, "y": 0.0, "z": 0.3},
                    metadata={"arm_side": "left"},
                )
            )

        self.assertFalse(result["ok"])
        self.assertIn("does not support", result["message"])
        self.assertEqual(
            [(method, path) for method, path, *_ in requests],
            [("GET", "/system/capabilities")],
        )

    def test_uncertain_write_queries_journal_and_never_replays(self):
        executor = self._executor(lambda _goal: {})
        requests = []

        def request(method, path, payload=None, **kwargs):
            requests.append((method, path, payload, kwargs))
            if method == "POST":
                raise AuthorityTransportError("connection dropped")
            command_id = path.rsplit("/", 1)[-1]
            self.assertEqual(command_id, requests[0][3]["command_id"])
            return {
                "commandId": command_id,
                "state": "succeeded",
                "result": {"id": "lease-after-reconcile"},
            }

        with patch.object(executor, "_request", side_effect=request):
            result = executor._mutate("POST", "/control-leases", {"owner": "test"})

        self.assertEqual(result["id"], "lease-after-reconcile")
        self.assertEqual(
            [(method, path) for method, path, *_ in requests],
            [
                ("POST", "/control-leases"),
                ("GET", f"/commands/{requests[0][3]['command_id']}"),
            ],
        )

    def test_unknown_write_outcome_is_not_retried(self):
        executor = self._executor(lambda _goal: {})
        calls = []

        def request(method, path, payload=None, **kwargs):
            calls.append((method, path))
            if method == "POST":
                raise AuthorityTransportError("timeout")
            return {"state": "unknown"}

        with patch.object(executor, "_request", side_effect=request):
            with self.assertRaisesRegex(RuntimeError, "do not retry"):
                executor._mutate("POST", "/agent-intents", {"goal": {}})

        self.assertEqual(sum(method == "POST" for method, _ in calls), 1)


if __name__ == "__main__":
    unittest.main()
