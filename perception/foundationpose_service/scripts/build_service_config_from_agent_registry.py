#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Copy agent object names into the FoundationPose service config.")
    parser.add_argument("--agent-registry", required=True)
    parser.add_argument("--service-config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    agent_registry = json.loads(Path(args.agent_registry).read_text(encoding="utf-8"))
    service_config = json.loads(Path(args.service_config).read_text(encoding="utf-8"))
    registry = agent_registry.get("object_registry", agent_registry)
    objects = []
    for item in registry.get("objects", []):
        metadata = dict(item.get("metadata", {}))
        if metadata.get("model_status") not in (None, "installed"):
            continue
        mesh_path = item.get("mesh_path") or item.get("metadata", {}).get("mesh_path")
        if not mesh_path and item.get("point_cloud_path"):
            mesh_path = Path(item["point_cloud_path"]).with_suffix(".obj").name
        objects.append(
            {
                "name": item["name"],
                "mesh_path": mesh_path,
                "reference_manifest_path": item.get("metadata", {}).get(
                    "reference_manifest_path"
                ),
                "skills": item.get("skills", []),
                "roles": item.get("roles", []),
                "metadata": metadata,
            }
        )
    service_config["objects"] = objects
    Path(args.output).write_text(json.dumps(service_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
