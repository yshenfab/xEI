# FoundationPose Service

This folder is the GPU-side perception service for the OpenEI robot stack.
It is intentionally outside `agent/` because the agent can run on the robot
industrial PC, while FoundationPose should run on a machine with NVIDIA GPU,
CUDA, and the model weights.

The deployed service boundary is:

```text
Planner target object -> FoundationPose service -> YOLOE text + visual prompts
YOLOE -> RGB-D/mesh size gate -> object mask -> FoundationPose
FoundationPose service -> object 6D poses in robot_base or camera frame
```

Before planning, the agent supplies only the registered semantic object catalog.
Camera grounding starts after a skill call exists, and an empty `target_queries`
request is rejected when YOLOE is responsible for the mask. This guarantees
that YOLOE's text prompt comes from Planner output.

The repository stores only integration code, configuration templates, and
setup scripts. Do not commit FoundationPose weights, CAD meshes, RGB-D logs, or
third-party cloned source into Git.

## License Boundary

This directory contains OpenEI service and protocol integration code for an
external FoundationPose runtime. FoundationPose itself, its model weights, demo
data, cloned source tree, and runtime containers are not OpenEI-authored assets
and should not be redistributed from this repository without separate license
review.

The public FoundationPose license contains a non-commercial use limitation for
the NVIDIA-authored work and derivative works. Treat FoundationPose as an
optional external research/evaluation backend unless OpenEI has obtained
separate commercial rights. See [../../agent/open/THIRD_PARTY_NOTICES.md](../../agent/open/THIRD_PARTY_NOTICES.md).

YOLOE and the Ultralytics runtime are also external dependencies. Their public
release is AGPL-3.0; proprietary deployment requires a separately reviewed
Ultralytics commercial license.

## Expected Inputs

- RGB image from the robot RGB-D camera, encoded as `npy.zlib.base64`.
- Depth image from the same timestamp, encoded as `npy.zlib.base64`.
- Camera intrinsics and frame id.
- Planner-selected target object names. The canonical name is the YOLOE text
  prompt and also selects the registered mesh/modeling-frame manifest.
- Object CAD mesh files.
- Optional caller-provided masks. When `grounding.enabled=true` and masks are
  absent, the service obtains masks from the separate YOLOE service. It fuses
  Planner text prompts with modeling keyframes and requires RGB-D/mesh-size
  consistency before FoundationPose runs.
- Optional `detection_metadata` keyed by object name. A detector should provide
  its calibrated or explicitly heuristic `confidence`, `geometry_valid`, and
  `source` so the service can combine recognition and pose-fit quality.

For the OpenEI Intel RealSense D435 setup, keep the hardware driver and
calibrated camera TF in ROS2 bringup. This service remains camera-agnostic and
only requires already aligned RGB-D arrays, camera intrinsics, `frame_id`, and
the correct `depth_scale` from the agent payload.

The FoundationPose runtime uses metres internally. Deployed modeling assets may
remain in millimetres; the service reads `mesh_units` (or an explicit
`mesh_scale_to_foundationpose`) from `object_frame.json` and scales the mesh to
metres while loading it. Incoming depth is converted to metres using the
request's metres-per-unit `depth_scale`. Returned translations therefore remain
in metres and are compatible with ROS/robot conventions.

An object entry may set `mesh_transform_path` to an `object_frame.json` sidecar.
If omitted, the runner automatically uses an adjacent `object_frame.json` when
present. Its `T_foundationpose_from_mesh` rigid transform is applied when the
mesh is loaded; scale is rejected so mesh units remain unchanged.

When `foundationpose.enable_tracking` is enabled, the first request for an
object and `scene_id` uses `register()`. Later requests with the same `scene_id`
use `track_one()`. Changing `scene_id` forces re-registration, so callers must
keep the scene identifier stable for one continuous camera sequence.

## Expected Output

The `/estimate` endpoint returns objects in the same shape consumed by
`agent/core/perception/world_grounding/foundationpose_client.py`:

```json
{
  "objects": [
    {
      "name": "mug",
      "frame_id": "robot_base",
      "confidence": 0.92,
      "skills": ["grasp_handle", "place"],
      "roles": ["movable", "liquid_container"],
      "pose": {
        "x": 0.42,
        "y": 0.08,
        "z": 0.16,
        "roll": 0.0,
        "pitch": 0.0,
        "yaw": 1.57
      },
      "metadata": {
        "source": "foundationpose",
        "mesh_path": "mug/mug.obj",
        "confidence_kind": "heuristic_not_calibrated",
        "detection_confidence": 0.88,
        "pose_fit_confidence": 0.91,
        "translation_confidence": 0.93,
        "orientation_confidence": 0.84,
        "pose_silhouette_iou": 0.90,
        "depth_consistency": 0.87,
        "quality_threshold": 0.70,
        "quality_accepted": true
      }
    }
  ]
}
```

## Setup Outline

1. Use a Linux PC or Jetson Orin with NVIDIA GPU and CUDA.
2. Clone NVlabs/FoundationPose into `third_party/FoundationPose`.
3. Download scorer/refiner weights to `/data/models/foundationpose/weights`.
4. Put object CAD meshes under `/data/models/foundationpose/object_meshes`.
5. Fill `config/service.example.json` and copy it to `config/service.local.json`.
6. Start the service on the GPU machine.
7. Set `agent/open/profiles/foundationpose.yaml` to `enabled: true` and
   point `service.base_url` to the GPU machine.

The `object_mesh_root` path is resolved on the GPU machine running this
service. If offline modeling runs on a different machine and there is no shared
filesystem, first install the verified mesh into `agent/assets/object_models`
on the modeling machine, then copy the final `object_mesh.ply` to the GPU
machine under `object_mesh_root/<object_name>/object_mesh.ply` and use
`<object_name>/object_mesh.ply` as the service `mesh_path`.

For the current lab 3090 server, `config/service.lab3090.json` already points
to the deployed FoundationPose source and weight paths. Copy it to the server
as `config/service.local.json`, then edit the object list and mesh paths.

## Bootstrap

```bash
cd perception/foundationpose_service
bash scripts/bootstrap_foundationpose.sh
```

The bootstrap script clones the official FoundationPose repository but does not
commit it or download private/local model assets into this repo.

## Run Mock Service

The mock mode is useful before the GPU stack and camera are connected:

```bash
cd perception
python3 -m foundationpose_service.app \
  --config foundationpose_service/config/service.example.json \
  --mock
```

Useful endpoints:

```text
GET  /health   service and model asset status
GET  /models   FoundationPose repo, weights, and mesh-root readiness
GET  /objects  registered object names, skills, roles, mesh paths, and mesh readiness
POST /estimate RGB-D grounding request
```

## RGB-D Request Format

The agent sends this shape to `POST /estimate`:

```json
{
  "target_queries": ["mug"],
  "output_frame": "robot_base",
  "scene_id": "scene_001",
  "rgbd": {
    "timestamp": 1710000000.0,
    "camera_info": {
      "frame_id": "camera_color_optical_frame",
      "width": 1280,
      "height": 720,
      "fx": 910.0,
      "fy": 910.0,
      "cx": 640.0,
      "cy": 360.0,
      "depth_scale": 0.001
    },
    "rgb": {
      "encoding": "npy.zlib.base64",
      "dtype": "uint8",
      "shape": [720, 1280, 3],
      "data": "..."
    },
    "depth": {
      "encoding": "npy.zlib.base64",
      "dtype": "uint16",
      "shape": [720, 1280],
      "data": "..."
    },
    "masks": {
      "mug": {
        "encoding": "npy.zlib.base64",
        "dtype": "uint8",
        "shape": [720, 1280],
        "data": "..."
      }
    },
    "detection_metadata": {
      "mug": {
        "confidence": 0.88,
        "confidence_kind": "detector_specific",
        "geometry_valid": true,
        "source": "yoloe_text_visual_rgbd"
      }
    }
  }
}
```

`confidence` is deliberately not FoundationPose's internal scorer value: that
value only ranks pose hypotheses and is not probability-calibrated. The service
computes `detection confidence × pose-fit confidence`; pose fit combines the
projected mesh/mask IoU, RGB-D depth agreement, and consecutive-frame stability.
`quality_accepted` applies `foundationpose.quality.accept_threshold` (0.7 by
default). The pose is still returned below threshold for logging and recovery,
but the physical executor should not act on it. Configure `depth_reliability`
and `orientation_reliability` in an object's metadata for transparent or
rotationally symmetric objects whose depth/direction is intrinsically weak.

## Align Object Registry

To copy object names, skills, roles, and candidate mesh paths from the agent registry
into a service config:

```bash
python3 scripts/build_service_config_from_agent_registry.py \
  --agent-registry ../../agent/open/profiles/usage_profile.yaml \
  --service-config config/service.example.json \
  --output config/service.local.json
```

Then edit `config/service.local.json` so every `mesh_path` matches an actual
mesh file under the GPU machine's configured `object_mesh_root`, for example
`/data/models/foundationpose/object_meshes/cup_001/object_mesh.ply` with
`mesh_path: "cup_001/object_mesh.ply"`.

The generator exports only objects whose usage metadata is already installed;
entries marked `path_reserved` or otherwise unfinished stay out of the GPU
registry.

For meshes generated on the AprilTag modeling mat, also deploy
`cup_001/object_frame.json` and set
`mesh_transform_path: "cup_001/object_frame.json"`. The transform defines the
canonical object origin and right-handed axes used by the returned pose.

## Run Real Service

The real runner imports the official NVlabs/FoundationPose package from
`foundationpose.repo_path`, loads the scorer/refiner weights through the
FoundationPose `weights` path, and runs `FoundationPose.register()` for each
selected object mesh.

```bash
cd perception
python3 -m foundationpose_service.app --config foundationpose_service/config/service.local.json
```

In the deployed pipeline, callers normally omit masks. The service requires a
Planner-provided `target_queries` name, calls the YOLOE service, and forwards
the accepted mask to FoundationPose. Caller-provided masks remain available
only for protocol tests and controlled diagnostics.
