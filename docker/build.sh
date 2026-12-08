#!/usr/bin/env bash
# Build the Isaac Sim + curobo image.
#
#   docker/build.sh                      # -> isaac-curobo:latest
#   docker/build.sh isaac-curobo:v2      # custom tag
#   TORCH_CUDA_ARCH_LIST="8.6;8.9" docker/build.sh
#   BASE_IMAGE=my-isaac-base:latest docker/build.sh
#
# Needs a curobo checkout at <repo>/curobo and the base image built by
# docker/build_base.sh. The repository is mounted at run time by docker/run.sh.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${1:-isaac-curobo:latest}"
BASE_IMAGE="${BASE_IMAGE:-isaac-sim-curobo:latest}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}"

if [ ! -f "${REPO_ROOT}/curobo/setup.py" ]; then
    echo "curobo source not found at ${REPO_ROOT}/curobo" >&2
    exit 1
fi

DOCKER_BUILDKIT=1 docker build \
    -f "${REPO_ROOT}/docker/Dockerfile" \
    --build-arg BASE_IMAGE="${BASE_IMAGE}" \
    --build-arg TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    -t "${IMAGE}" \
    "${REPO_ROOT}"

echo "built ${IMAGE}"
