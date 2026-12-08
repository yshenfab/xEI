# YOLOE Prompt Grounding Service

The Planner's canonical object name is sent in `target_queries`. YOLOE uses
that string as its text prompt, then also evaluates the modeling keyframes
registered beside the object's mesh. RGB-D/mesh size checks reject impossible
masks before the selected mask is passed to FoundationPose.

The agent does not call this service during the pre-planning catalog step.
Detection begins only after the Planner has selected a canonical object name.

Production flow:

```text
Planner target object -> YOLOE text + modeling-frame prompts
-> RGB-D/mesh geometry gate -> object mask -> FoundationPose -> 6D pose
```

The service is intentionally separate from the FoundationPose process because
the two upstream projects have different Python dependency stacks.

SAM, SAM2, CNOS and DINOv2 are not part of this runtime pipeline. Their former
service and calibration artifacts have been removed from the repository and
deployment hosts.

## Inputs and output

`POST /detect` accepts one aligned RGB-D frame, camera intrinsics and one or
more canonical `target_queries`. Each registered object must have:

- a mesh and `object_frame.json`;
- a `reference_frames/manifest.json` generated while installing its model;
- the same canonical name in the Planner, usage profile and GPU registry.

For each target, YOLOE runs the Planner text prompt and registered visual
prompts. The service accepts a mask only after RGB-D/mesh size checks; agreement
between text and visual prompts raises the detector quality score. It returns
the mask plus diagnostic metadata to FoundationPose.

Useful endpoints:

```text
GET  /health   model path, load state and registered-object count
POST /detect   task-conditioned object mask detection
```

Run on the GPU host:

```bash
cd /home/openei/robot_pipeline
python3 -m perception.yoloe_service.app \
  --config perception/yoloe_service/config/service.lab3090.json
```

The FoundationPose service config points `grounding.base_url` at this service.
Do not call `/detect` without Planner targets and do not use raw YOLOE scores as
calibrated probabilities.

## Tests

```bash
PYTHONPATH=.:perception python3 -m unittest \
  perception.yoloe_service.tests.test_geometry
```

## License

Ultralytics code and official YOLOE weights are AGPL-3.0 by default. Closed
source commercial robot deployment requires an Ultralytics Enterprise License
or replacement with a dependency whose license permits the intended use.
