# Profile Command-Line Guide

This directory contains the three user-editable profiles that change how the
agent is used day to day:

- `usage_profile.yaml`: scene objects for the current lab setup.
- `calibration_profile.yaml`: measured calibration values after assembly.
- `development_profile.yaml`: open development extension surface for skills,
  runtime bindings, preview templates, external capabilities, and backend
  switches.

From the repository root, run commands with `PYTHONPATH=agent`. If you first
`cd agent`, you can omit `PYTHONPATH=agent`.

## Usage Profile

`usage_profile.yaml` is the only place for day-to-day object information. Put
object names, roles, mesh paths, point-cloud paths, aliases, metadata, and
optional affordance hints here. Do not put object roles or metadata into
`object_registry.json` or planner files; downstream code reads them from usage.

List the current objects:

```bash
PYTHONPATH=agent python3 -m robot_agent usage-edit list --json
```

Show one object:

```bash
PYTHONPATH=agent python3 -m robot_agent usage-edit show amber_sample_vial_50ml --json
```

Add or update an object:

```bash
PYTHONPATH=agent python3 -m robot_agent usage-edit upsert amber_sample_vial_50ml \
  --role movable \
  --role liquid_container \
  --role liquid_source \
  --skill pick_up_object \
  --skill move_object \
  --mesh-path robot_assets/object_models/amber_sample_vial_50ml.obj \
  --point-cloud-path robot_assets/object_models/amber_sample_vial_50ml.ply \
  --label "50 mL amber glass screw-cap sample vial" \
  --alias "amber vial" \
  --alias "棕色样品瓶" \
  --metadata capacity_ml=50 \
  --metadata material='"glass"' \
  --json
```

Delete an object:

```bash
PYTHONPATH=agent python3 -m robot_agent usage-edit delete old_object_name --yes --json
```

Preview without writing:

```bash
PYTHONPATH=agent python3 -m robot_agent usage-edit upsert preview_object \
  --role movable \
  --skill move_object \
  --dry-run \
  --json
```

Use a temporary usage profile:

```bash
PYTHONPATH=agent python3 -m robot_agent usage-edit --profile /tmp/usage_profile.yaml list --json
```

Validate and summarize usage:

```bash
PYTHONPATH=agent python3 -m robot_agent --usage-summary --json
PYTHONPATH=agent python3 -m robot_agent --usage-check --json
PYTHONPATH=agent python3 -m robot_agent --profile-check usage --json
```

Notes:

- New objects require at least one `--role`. `--skill` is kept as an optional
  affordance hint for compatibility; planner skill ownership comes from
  `development_profile.yaml.skill_bank`.
- `--metadata KEY=VALUE` parses `VALUE` as JSON when possible, so numbers,
  booleans, arrays, and objects can be entered directly.
- `--metadata-json '{"capacity_ml":50,"material":"glass"}'` merges a JSON object
  into metadata.
- After every real `upsert` or `delete`, the command runs usage validation.
- Missing mesh or point-cloud files are warnings. They matter for strict real
  perception, but they do not block dry-run command testing.
- Object poses do not belong in usage metadata by default. FoundationPose should
  provide real object pose at runtime.

## Calibration Profile

`calibration_profile.yaml` stores measured geometry for the installation:
static transforms, camera or lidar mounting, table tag and table height,
workspace bounds, linear-slide calibration, and scene origin. It is for the
robot and workspace, not for day-to-day object definitions.

Run the interactive wizard:

```bash
PYTHONPATH=agent python3 -m robot_agent --calibration-wizard
```

The wizard records values only. It does not move the robot. Use `--json` when an
automation needs machine-readable output:

```bash
printf 'no\n' | PYTHONPATH=agent python3 -m robot_agent --calibration-wizard --json
```

Check calibration:

```bash
PYTHONPATH=agent python3 -m robot_agent --calibration-check --json
PYTHONPATH=agent python3 -m robot_agent --profile-check calibration --json
```

Expected first-time failures are useful, not surprising:

- `metadata.calibrated_at` is missing until first-time calibration is recorded.
- Placeholder zero static transforms must be replaced with measured values.
- Table height must be measured before real table-aware execution.

When the check runs outside a live ROS probe, topic and TF availability may be
reported as skipped. Use the startup check inside the ROS environment to catch
runtime topic, action, service, and TF naming problems.

Use another calibration file for testing:

```bash
ROBOT_AGENT_CALIBRATION_PROFILE=/tmp/calibration_profile.yaml \
PYTHONPATH=agent python3 -m robot_agent --calibration-check --json
```

## Development Profile

`development_profile.yaml` is the open development extension surface. It keeps
planner-facing `skill_bank` entries, runtime bindings, Chinese preview
templates, optional external capability providers, software backends, generated
operation-parameter skills, and safety/development overrides. It should not
contain scene objects or calibration geometry.

Validate development settings:

```bash
PYTHONPATH=agent python3 -m robot_agent --development-check --json
PYTHONPATH=agent python3 -m robot_agent --profile-check development --json
```

Run all profile checks together:

```bash
PYTHONPATH=agent python3 -m robot_agent --profile-check all --json
```

Use another development profile for testing:

```bash
ROBOT_AGENT_DEVELOPMENT_PROFILE=/tmp/development_profile.yaml \
PYTHONPATH=agent python3 -m robot_agent --development-check --json
```

## Startup Checks

Before real execution, run:

```bash
PYTHONPATH=agent python3 -m robot_agent --startup-check --json
PYTHONPATH=agent python3 -m robot_agent --preflight --json
```

`--startup-check` summarizes usage, calibration, development, runtime endpoint,
and preflight readiness. `--preflight` is lower-level and is mainly for ROS,
MoveIt, FoundationPose, topic, and frame debugging.
