# Third-Party Notices

This notice is shipped with `agent/open`, the customer-facing open layer of the
Robot repository. It documents OpenEI original components, selected third-party
components, and redistribution boundaries that matter when `agent/open` is
published or delivered with robot deployment assets.

This file is a practical notice for maintainers and users. It is not a
replacement for the full license text included with each third-party component.

## OpenEI Original Components

The following areas are intended to be OpenEI-authored project code, unless a
file states otherwise:

- `agent/core/`: proprietary Robot Agent core implementation.
- `agent/open/`: Robot Agent open extension layer, licensed under Apache-2.0.
- `agent/assets/`: deployment assets delivered with OpenEI robot systems;
  OpenEI-authored files here are source-available deployment assets unless a
  subdirectory states a different license.
- `perception/offline_object_modeling/`: OpenEI offline modeling wrapper and
  tooling around external reconstruction utilities.
- `perception/foundationpose_service/`: OpenEI integration service and protocol
  wrapper for an external FoundationPose runtime.

OpenEI, Robot Agent, and associated product names or logos are not licensed for
trademark use by the open-source software licenses in this repository.

## OpenArm / Enactic Components

This repository includes OpenArm-related third-party components from Enactic.
They are Apache-2.0 licensed and keep their original notices:

- OpenARM control, description, CAN and drag-teach sources are maintained in the
  separate Creo OpenARM Edition repository and are not distributed from Eureka.

Upstream references:

- https://github.com/enactic/openarm
- https://github.com/enactic/openarm_can
- https://github.com/enactic/openarm_ros2
- https://github.com/enactic/openarm_description

When redistributing these components, retain their Apache-2.0 license files,
copyright notices, and attribution notices.

## OpenEI Deployment Assets

`agent/assets/` is delivered so users can run, maintain, debug, and adapt
OpenEI robot systems. It is not a blanket open-source grant. OpenEI-authored
deployment assets in this directory are governed by `agent/assets/LICENSE.md`
unless a file or subdirectory states otherwise.

Robot Agent no longer ships a direct MoveIt/gripper compatibility client;
mechanical-arm intents pass through the sole OpenArm control authority. The OpenEI SV630N
slide node implementation lives in closed core under
`core.execution.sv630n_slide_node`; the `openei_slide_driver` package in assets
contains the ROS2 action/interface/configuration and a launch shim.

## Offline object modeling dependencies

`perception/offline_object_modeling/` uses OpenCV as an external dependency for
image processing and AprilTag calibration. OpenCV is licensed under Apache
License 2.0.

Redistribution still requires retaining upstream notices and reviewing
transitive packages. Apple RealityKit and Xcode are supplied separately under
Apple's terms and are not redistributed by this repository.

References:

- https://github.com/opencv/opencv

## FoundationPose

`perception/foundationpose_service/` contains OpenEI integration code for an
external FoundationPose runtime. FoundationPose itself, its model weights, demo
data, cloned source tree, and runtime containers are not OpenEI-authored assets
and should not be committed or redistributed as part of this repository unless
a separate license review and authorization allows it.

The public FoundationPose license contains a non-commercial use limitation for
the NVIDIA-authored work and derivative works. Treat FoundationPose as an
optional external research/evaluation backend unless OpenEI has obtained
separate commercial rights from the relevant rights holder.

The external FoundationPose runtime also depends on nvdiffrast, distributed
under NVIDIA's Source Code License. It is not redistributed by this repository.

Reference:

- https://github.com/NVlabs/FoundationPose/blob/main/LICENSE
- https://github.com/NVlabs/nvdiffrast/blob/main/LICENSE.txt

## Release Checklist

Before publishing a source archive, open-source repository, Docker image, or
customer SDK that includes code from this repository:

- Keep `agent/open/LICENSE` and `agent/open/NOTICE` with `agent/open`.
- Keep `agent/assets/LICENSE.md` with `agent/assets` when delivering assets.
- Keep Apache-2.0 license files and notices with OpenArm / Enactic components.
- Do not describe OpenArm / Enactic components as OpenEI original code.
- Do not move closed-core implementation modules into `agent/assets`.
- Do not bundle FoundationPose source, weights, demo data, or containers unless
  the target use is covered by its license or by separate permission.
