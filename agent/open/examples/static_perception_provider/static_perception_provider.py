from __future__ import annotations

from open.interfaces.perception_provider_protocol import StaticPerceptionProvider, ground_world
from open.interfaces.types import world_object


def build_provider() -> StaticPerceptionProvider:
    return StaticPerceptionProvider(
        [
            world_object(
                "demo_tube",
                {"x": 0.35, "y": 0.05, "z": 0.08, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                roles=["movable", "sample_container"],
                skills=["pick_up_object", "move_object"],
                confidence=1.0,
            )
        ],
        frame_id="robot_base",
    )


if __name__ == "__main__":
    provider = build_provider()
    print(ground_world(provider, {"source": "static_example"}))
