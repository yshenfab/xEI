#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_DIR="${ROOT_DIR}/third_party"
FOUNDATIONPOSE_DIR="${THIRD_PARTY_DIR}/FoundationPose"

mkdir -p "${THIRD_PARTY_DIR}"

if [ ! -d "${FOUNDATIONPOSE_DIR}/.git" ]; then
  git clone https://github.com/NVlabs/FoundationPose.git "${FOUNDATIONPOSE_DIR}"
else
  git -C "${FOUNDATIONPOSE_DIR}" pull --ff-only
fi

cat <<'MSG'

FoundationPose source is ready under third_party/FoundationPose.

Next steps on the GPU machine:
1. Follow NVlabs/FoundationPose installation instructions for CUDA, PyTorch,
   PyTorch3D, nvdiffrast, and its compiled extensions.
2. Download scorer/refiner weights outside this Git repository, for example:
   /data/models/foundationpose/weights
3. Put object CAD meshes outside this Git repository, for example:
   /data/models/foundationpose/object_meshes
4. Copy config/service.example.json to config/service.local.json and edit paths.

MSG
