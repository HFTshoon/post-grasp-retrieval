#!/usr/bin/env bash
# Build the base image: Isaac Sim 5.1.0 + CUDA 12.8 compiler + curobo's python
# dependencies (docker/Dockerfile.base). docker/build.sh builds on top of it.
#
#   docker/build_base.sh                          # -> isaac-sim-curobo:latest
#   docker/build_base.sh my-isaac-base:latest     # custom tag; then: BASE_IMAGE=my-isaac-base:latest docker/build.sh
#   ISAAC_SIM_IMAGE=nvcr.io/nvidia/isaac-sim:5.1.0 docker/build_base.sh
#
# Pulls nvcr.io/nvidia/isaac-sim:5.1.0 (about 23 GB) if it is not present.
# Needs network access to NVIDIA's apt repository and PyPI, and about 20 GB of
# free disk space (see docker/README.md).
set -euo pipefail

DOCKER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${1:-isaac-sim-curobo:latest}"
ISAAC_SIM_IMAGE="${ISAAC_SIM_IMAGE:-nvcr.io/nvidia/isaac-sim:5.1.0}"

DOCKER_BUILDKIT=1 docker build \
    -f "${DOCKER_DIR}/Dockerfile.base" \
    --build-arg ISAAC_SIM_IMAGE="${ISAAC_SIM_IMAGE}" \
    -t "${IMAGE}" \
    "${DOCKER_DIR}"

echo "built ${IMAGE}"
