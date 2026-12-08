# syntax=docker/dockerfile:1
#
# Isaac Sim + curobo image used for all experiments.
#
#   base (BASE_IMAGE, default isaac-sim-curobo:latest)
#     = nvcr.io/nvidia/isaac-sim:5.1.0 + CUDA 12.8 compiler + curobo runtime deps
#       (docker/Dockerfile.base, built by docker/build_base.sh)
#   + docker/requirements.txt          (extra pip packages into kit python)
#   + curobo editable install          (source baked into the image at /isaac-sim/curobo)
#
# Build from the repo root (needs a curobo checkout at <repo>/curobo):
#   docker build -f docker/Dockerfile -t isaac-curobo:latest .
# or run docker/build.sh.
#
# The repository itself is not baked in. It is mounted at run time
# (docker/run.sh) under /isaac-sim/<directory name>.
#
# curobo is copied from <repo>/curobo into the image and installed in
# editable mode from /isaac-sim/curobo. It does NOT depend on any runtime
# mount: the image works standalone, and `import curobo` always resolves to
# /isaac-sim/curobo/src regardless of what project is mounted.

ARG BASE_IMAGE=isaac-sim-curobo:latest
FROM ${BASE_IMAGE}

# Where curobo lives inside the image.
ARG CUROBO_DIR=/isaac-sim/curobo
# Compute capability of the GPU(s) that will run this image (RTX 4090 = 8.9).
# There is no GPU at build time, so curobo's CUDA kernels are built for this
# list explicitly. Use e.g. "8.6;8.9" for a mixed lab.
ARG TORCH_CUDA_ARCH_LIST="8.9"
# curobo/.git is excluded from the build context, so give setuptools_scm
# the version instead of letting it read git.
ARG CUROBO_VERSION=0.7.8

ENV CUDA_HOME=/usr/local/cuda
ENV PATH=/usr/local/cuda/bin:${PATH}
ENV CUROBO_DIR=${CUROBO_DIR}

# ---- system packages -------------------------------------------------------
USER root
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        sudo \
        openssh-client \
        pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && echo 'isaac-sim ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/isaac-sim \
    && chmod 0440 /etc/sudoers.d/isaac-sim
# docker/Dockerfile.base installs its python packages as the isaac-sim user. A
# base image that was set up by hand may hold packages installed as root, which
# the isaac-sim user could not replace below. Hand those over (no-op otherwise).
RUN find /isaac-sim/kit/python/lib/python3.11/site-packages -mindepth 1 -maxdepth 1 ! -user isaac-sim \
        -exec chown -R isaac-sim:isaac-sim {} +
# docker/run.sh mounts host folders at these directories. Create them here,
# owned by the isaac-sim user: docker creates a missing mount point (and its
# parents) as root, and Isaac Sim could then not write next to it.
RUN mkdir -p \
        /isaac-sim/.cache \
        /isaac-sim/.nv/ComputeCache \
        /isaac-sim/.nvidia-omniverse/logs \
        /isaac-sim/.nvidia-omniverse/config \
        /isaac-sim/.local/share/ov/data \
        /isaac-sim/.local/share/ov/pkg \
    && chown isaac-sim:isaac-sim \
        /isaac-sim/.cache \
        /isaac-sim/.nv /isaac-sim/.nv/ComputeCache \
        /isaac-sim/.nvidia-omniverse /isaac-sim/.nvidia-omniverse/logs /isaac-sim/.nvidia-omniverse/config \
        /isaac-sim/.local /isaac-sim/.local/share /isaac-sim/.local/share/ov \
        /isaac-sim/.local/share/ov/data /isaac-sim/.local/share/ov/pkg

USER isaac-sim
WORKDIR /isaac-sim

# ---- extra python packages (kit python 3.11) -------------------------------
# requirements.txt is a closed, fully pinned set frozen from the environment the
# experiments ran in, so it is installed with --no-deps:
#   * transitive deps that are not listed (torch, torchvision, imageio,
#     networkx, ...) come from Isaac Sim's pip_prebundle dirs at runtime;
#     letting pip resolve them would download a second torch from PyPI and
#     replace pinned packages of the base image (triton, setuptools).
#   * opencv-python-headless 4.13 declares numpy>=2 but the tested setup runs
#     it on numpy 1.26.4; --no-deps is what allows that combination.
# Use the bare kit interpreter, NOT python.sh: python.sh adds the read-only
# pip_prebundle dirs to PYTHONPATH and pip then tries (and fails) to uninstall
# the copies there. The bare interpreter only touches kit/python site-packages.
ENV KIT_PYTHON=/isaac-sim/kit/python/bin/python3
COPY --chown=isaac-sim:isaac-sim docker/requirements.txt /isaac-sim/docker-requirements.txt
RUN ${KIT_PYTHON} -m pip install --no-cache-dir --no-deps -r /isaac-sim/docker-requirements.txt

# ---- curobo (editable, source baked in at $CUROBO_DIR) ---------------------
# --no-deps: the base image already pins curobo's runtime deps
#            (warp-lang 1.13, yourdfpy, trimesh, ...). Keep them as they are.
# An editable curobo install already present in the base image is replaced by
# this one.
COPY --chown=isaac-sim:isaac-sim curobo ${CUROBO_DIR}
RUN cd ${CUROBO_DIR} \
    && SETUPTOOLS_SCM_PRETEND_VERSION=${CUROBO_VERSION} \
       TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
       /isaac-sim/python.sh -m pip install --no-cache-dir --no-build-isolation --no-deps -e . \
    && (/isaac-sim/python.sh -m pip cache purge || true)

# ---- sanity check ----------------------------------------------------------
RUN /isaac-sim/python.sh - <<'PY'
import os, curobo, numpy, scipy, torch, warp, open3d, torch_scatter
assert curobo.__file__.startswith(os.environ["CUROBO_DIR"] + "/"), curobo.__file__
print("curobo", curobo.__version__, curobo.__file__)
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("numpy", numpy.__version__, "scipy", scipy.__version__)
print("warp", warp.__version__, "open3d", open3d.__version__)
PY

WORKDIR /isaac-sim
ENTRYPOINT ["bash"]
