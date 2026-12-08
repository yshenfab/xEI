from __future__ import annotations

from typing import Any, Iterable, Protocol, runtime_checkable

from open.interfaces.types import (
    InterfaceValidationError,
    WorldObjectDict,
    WorldStateDict,
    normalize_world_state,
    require_mapping,
    world_state,
)


@runtime_checkable
class PerceptionProviderProtocol(Protocol):
    """Minimum public contract for custom world-grounding providers."""

    def ground(self, payload: dict[str, Any]) -> WorldStateDict:
        """Return a world-state dictionary containing normalized world objects."""
        raise NotImplementedError


class BasePerceptionProvider:
    """Base class for camera, detector, simulator, or remote perception adapters."""

    name = "base_perception_provider"

    def ground(self, payload: dict[str, Any]) -> WorldStateDict:
        payload = dict(require_mapping(payload, "payload"))
        return normalize_world_state(self.detect(payload))

    def detect(self, payload: dict[str, Any]) -> WorldStateDict:
        raise NotImplementedError("override detect() or ground() in your perception provider")

    def health(self) -> dict[str, Any]:
        return {"ok": True, "status": "ready", "message": f"{self.name} is ready"}


class StaticPerceptionProvider(BasePerceptionProvider):
    """Perception provider that returns a fixed world state.

    This is useful for tests, tutorials, and dry-run deployments where users
    want the rest of the stack to run without a camera.
    """

    name = "static_perception_provider"

    def __init__(
        self,
        objects: Iterable[WorldObjectDict],
        *,
        frame_id: str = "robot_base",
        metadata: dict[str, Any] | None = None,
    ):
        self._world_state = world_state(objects, frame_id=frame_id, metadata=metadata or {})

    def detect(self, payload: dict[str, Any]) -> WorldStateDict:
        state = dict(self._world_state)
        state["metadata"] = dict(state.get("metadata", {}))
        state["metadata"]["request"] = payload
        return normalize_world_state(state)


def ensure_perception_provider(provider: Any) -> PerceptionProviderProtocol:
    ground = getattr(provider, "ground", None)
    if not callable(ground):
        raise InterfaceValidationError("perception provider must provide ground(payload)")
    return provider


def ground_world(provider: PerceptionProviderProtocol, payload: dict[str, Any] | None = None) -> WorldStateDict:
    ensure_perception_provider(provider)
    payload = dict(payload or {})
    return normalize_world_state(provider.ground(payload))
