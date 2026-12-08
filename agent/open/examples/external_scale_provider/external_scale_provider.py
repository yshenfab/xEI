from __future__ import annotations

from typing import Any

from open.interfaces.provider_protocol import BaseProvider, call_provider


class ExternalScaleProvider(BaseProvider):
    """Example provider for a lab scale or balance."""

    name = "external_scale_provider"

    def __init__(self):
        super().__init__()
        self.register("weigh", self.weigh)

    def weigh(self, payload: dict[str, Any]) -> dict[str, Any]:
        sample_name = str(payload.get("sample", "unknown"))
        return {"ok": True, "mass_g": 0.0, "sample": sample_name, "raw": payload}


if __name__ == "__main__":
    provider = ExternalScaleProvider()
    print(call_provider(provider, "weigh", {"sample": "tube_a"}))
