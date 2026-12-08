from __future__ import annotations

from typing import Any, Callable, Iterable, Protocol, runtime_checkable

from open.interfaces.types import InterfaceValidationError, require_mapping


ProviderHandler = Callable[[dict[str, Any]], dict[str, Any]]


@runtime_checkable
class ProviderProtocol(Protocol):
    """Minimum public contract for external capability providers."""

    def call(self, capability: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run one external capability and return a JSON-serializable dictionary."""
        raise NotImplementedError


class BaseProvider:
    """Dispatch-based provider base class for lab devices or external services."""

    name = "base_provider"

    def __init__(self) -> None:
        self._handlers: dict[str, ProviderHandler] = {}

    def register(self, capability: str, handler: ProviderHandler) -> None:
        capability = capability.strip()
        if not capability:
            raise InterfaceValidationError("capability name cannot be empty")
        if not callable(handler):
            raise InterfaceValidationError(f"handler for {capability!r} must be callable")
        self._handlers[capability] = handler

    def capabilities(self) -> list[str]:
        return sorted(self._handlers)

    def call(self, capability: str, payload: dict[str, Any]) -> dict[str, Any]:
        capability = capability.strip()
        payload = dict(require_mapping(payload, "payload"))
        handler = self._handlers.get(capability)
        if handler is None:
            return {
                "ok": False,
                "status": "unsupported",
                "message": f"{self.name} does not support capability {capability!r}",
                "capability": capability,
            }
        try:
            result = handler(payload)
        except Exception as exc:  # pragma: no cover - defensive boundary for user plugins
            return {"ok": False, "status": "exception", "message": str(exc), "capability": capability}
        return normalize_provider_response(result, capability=capability)

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "status": "ready",
            "message": f"{self.name} is ready",
            "capabilities": self.capabilities(),
        }


class FunctionProvider(BaseProvider):
    """Provider backed by a dictionary of Python functions."""

    name = "function_provider"

    def __init__(self, handlers: dict[str, ProviderHandler]):
        super().__init__()
        for capability, handler in handlers.items():
            self.register(capability, handler)


class ProviderRegistry:
    """Small in-process router for multiple providers."""

    def __init__(self) -> None:
        self._providers: dict[str, ProviderProtocol] = {}

    def register(self, provider: ProviderProtocol, capabilities: Iterable[str]) -> None:
        ensure_provider(provider)
        for capability in capabilities:
            capability = capability.strip()
            if not capability:
                raise InterfaceValidationError("capability name cannot be empty")
            self._providers[capability] = provider

    def call(self, capability: str, payload: dict[str, Any]) -> dict[str, Any]:
        provider = self._providers.get(capability)
        if provider is None:
            return {
                "ok": False,
                "status": "unsupported",
                "message": f"no provider registered for capability {capability!r}",
                "capability": capability,
            }
        return call_provider(provider, capability, payload)

    def capabilities(self) -> list[str]:
        return sorted(self._providers)


def ensure_provider(provider: Any) -> ProviderProtocol:
    call = getattr(provider, "call", None)
    if not callable(call):
        raise InterfaceValidationError("provider must provide call(capability, payload)")
    return provider


def call_provider(provider: ProviderProtocol, capability: str, payload: dict[str, Any]) -> dict[str, Any]:
    ensure_provider(provider)
    payload = dict(require_mapping(payload, "payload"))
    return normalize_provider_response(provider.call(capability, payload), capability=capability)


def normalize_provider_response(response: Any, *, capability: str) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise InterfaceValidationError(f"provider response for {capability!r} must be a dict")
    normalized = dict(response)
    normalized.setdefault("ok", True)
    normalized.setdefault("status", "succeeded" if normalized["ok"] else "failed")
    normalized.setdefault("capability", capability)
    normalized.setdefault("message", "ok" if normalized["ok"] else "failed")
    return normalized
