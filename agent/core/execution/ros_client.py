from __future__ import annotations

from typing import Any


class RosExecutorBase:
    """Shared ROS2 node/client lifecycle for motion executors."""

    def __init__(self, *, node_name: str):
        self._node_name = node_name
        self._node = None
        self._owns_rclpy = False

    @staticmethod
    def _import_rclpy() -> Any:
        import rclpy

        return rclpy

    def _ensure_node(self, rclpy: Any | None = None) -> Any:
        rclpy = rclpy or self._import_rclpy()
        if self._node is not None:
            return self._node
        if not rclpy.ok():
            rclpy.init()
            self._owns_rclpy = True
        self._node = rclpy.create_node(self._node_name)
        return self._node

    def _spin_until_future_complete(self, future: Any, *, timeout_s: float) -> Any:
        rclpy = self._import_rclpy()
        node = self._ensure_node(rclpy)
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout_s)
        return future.result()

    def _action_client(self, *, action_type: Any, action_name: str, cache_attr: str) -> Any:
        client = getattr(self, cache_attr, None)
        if client is not None:
            return client
        from rclpy.action import ActionClient

        client = ActionClient(self._ensure_node(), action_type, action_name)
        setattr(self, cache_attr, client)
        return client

    def _service_client(self, *, service_type: Any, service_name: str, cache_attr: str) -> Any:
        client = getattr(self, cache_attr, None)
        if client is not None:
            return client
        client = self._ensure_node().create_client(service_type, service_name)
        setattr(self, cache_attr, client)
        return client

    def close(self) -> None:
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._owns_rclpy:
            try:
                rclpy = self._import_rclpy()
                if rclpy.ok():
                    rclpy.shutdown()
            finally:
                self._owns_rclpy = False
