# FoundationPose Service

This folder is the GPU-side perception service for the OpenEI robot stack.
It is intentionally outside `agent/` because the agent can run on the robot
industrial PC, while FoundationPose should run on a machine with NVIDIA GPU,
CUDA, and the model weights.

The service boundary is:

```text
agent/world_grounding client -> HTTP or ROS2 request -> FoundationPose service
FoundationPose service -> object 6D poses in robot_base or camera frame
```

The repository stores only integration code, configuration templates, and
setup scripts. Do not commit FoundationPose weights, CAD meshes, RGB-D logs, or
third-party cloned source into Git.

## Expected Inputs

- RGB image from the robot RGB-D camera, encoded as `npy.zlib.base64`.
- Depth image from the same timestamp, encoded as `npy.zlib.base64`.
- Camera intrinsics and frame id.
- Target object names or object registry.
- Object CAD mesh files.
- Optional per-object masks from a detector. If masks are absent, the real
  runner can use `mask_strategy: depth_foreground` for isolated-object
  debugging, but cluttered real scenes should provide masks.

For the OpenEI Intel RealSense D435 setup, keep the hardware driver and
calibrated camera TF in ROS2 bringup. This service remains camera-agnostic and
only requires already aligned RGB-D arrays, camera intrinsics, `frame_id`, and
the correct `depth_scale` from the agent payload.

## Expected Output

The `/estimate` endpoint returns objects in the same shape consumed by
`agent/robot_agent/perception/world_grounding/foundationpose_client.py`:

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
        "mesh_path": "mug/mug.obj"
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
7. Set `agent/robot_agent/configs/foundationpose.yaml` to `enabled: true` and
   point `service.base_url` to the GPU machine.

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
    }
  }
}
```

## Align Object Registry

To copy object names, skills, roles, and candidate mesh paths from the agent registry
into a service config:

```bash
python3 scripts/build_service_config_from_agent_registry.py \
  --agent-registry ../../agent/robot_agent/perception/world_grounding/object_registry.json \
  --service-config config/service.example.json \
  --output config/service.local.json
```

Then edit `config/service.local.json` so every `mesh_path` matches the actual
CAD files under `/data/models/foundationpose/object_meshes`.

## Run Real Service

The real runner imports the official NVlabs/FoundationPose package from
`foundationpose.repo_path`, loads the scorer/refiner weights through the
FoundationPose `weights` path, and runs `FoundationPose.register()` for each
selected object mesh.

```bash
cd perception
python3 -m foundationpose_service.app --config foundationpose_service/config/service.local.json
```

For robust real-scene grounding, provide one mask per target object in the
RGB-D request or place a detector/segmenter in front of this service. The
depth-foreground fallback is meant for first light-up tests with one isolated
object in view.
