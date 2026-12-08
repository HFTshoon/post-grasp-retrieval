# Isaac Sim + cuRobo image

```
nvcr.io/nvidia/isaac-sim:5.1.0
  └─ isaac-sim-curobo:latest      (docker/Dockerfile.base: build tools, CUDA 12.8 compiler, cuRobo's Python dependencies)
       └─ isaac-curobo:latest     (docker/Dockerfile: extra pip packages + cuRobo at /isaac-sim/curobo)
```

The repository is not baked into the image. It is mounted at run time under
`/isaac-sim/<directory name>`.

Isaac Sim is distributed under NVIDIA's license terms. `docker/run.sh` starts
the container with `ACCEPT_EULA=Y`, so using it means that you accept them.

## 1. Build

From the repository root, with cuRobo v0.7.8 checked out at `curobo/`:

```bash
git clone --branch v0.7.8 https://github.com/NVlabs/curobo.git curobo
docker/build_base.sh                     # -> isaac-sim-curobo:latest
docker/build.sh                          # -> isaac-curobo:latest
```

`docker/build_base.sh` pulls `nvcr.io/nvidia/isaac-sim:5.1.0` (about 23 GB, no
NGC login needed) and adds the CUDA 12.8 compiler packages from NVIDIA's apt
repository and the pinned packages of `docker/requirements-base.txt`. It has to
run only once.

Disk space: on our machine the base build used about 20 GB and `docker/build.sh`
about 6 GB, on top of the Isaac Sim image. `docker images` then lists 35 GB for
the base and 39 GB for the final image; most of it is shared between them.

`docker/build.sh` compiles the cuRobo CUDA kernels for `TORCH_CUDA_ARCH_LIST`
(default `8.9`, RTX 4090). Set it to the compute capability of your GPU:

```bash
TORCH_CUDA_ARCH_LIST="8.6;8.9" docker/build.sh
```

Other tags: `docker/build_base.sh my-base:latest`, then
`BASE_IMAGE=my-base:latest docker/build.sh my-image:latest` and
`docker/run.sh --image my-image:latest <name>`.

## 2. Run

```bash
chmod -R a+rwX .                 # the container user (uid 1234) must be able to write here
docker/run.sh pgr                # container "pgr", project = current directory
docker/run.sh --rm-old pgr       # recreate the container (needed to change mounts)
```

The repository is mounted at `/isaac-sim/<directory name>`, the shell starts
there, and Isaac Sim's python is `/isaac-sim/python.sh`. Running `run.sh` again
with an existing name attaches to that container. Set `DATA_ROOT=/some/dir` to
mount an extra host directory at the same path.

Isaac Sim's caches and logs are kept on the host in `~/docker/isaac-sim`
(`ISAAC_CACHE=...` to change), so they survive recreating the container.

## GUI

The container talks to the host X server through `/tmp/.X11-unix` (all of `/tmp`
is mounted). Once per login on the host, allow local docker clients:

```bash
xhost +local:docker
```

Without it Isaac Sim logs `Authorization required, but no authorization protocol
specified` and `GLFW initialization failed`, and runs without a window. The
experiment scripts run headless by default and do not need this.

## 3. Verify

```bash
docker exec -it <container> /isaac-sim/python.sh -c "import curobo; print(curobo.__file__)"
# -> /isaac-sim/curobo/src/curobo/__init__.py
```

## cuRobo

cuRobo is baked into the image at `/isaac-sim/curobo` (copied from `<repo>/curobo`
at build time, installed with `pip install -e`). The `curobo/` directory of the
mounted repository is ignored by `import curobo`.

- To change the cuRobo source: edit `<repo>/curobo` and run `docker/build.sh` again.
- CUDA kernels under `curobolib/cpp` are compiled at build time; after editing
  them inside a container run `pip install -e /isaac-sim/curobo` again.

## Changing the environment

- Python packages: edit `docker/requirements.txt`, run `docker/build.sh` again.
  Both requirements files are closed, fully pinned sets installed with `--no-deps`;
  a new package needs its dependencies listed too.
- System packages: edit the `apt-get install` block in `docker/Dockerfile`, run
  `docker/build.sh` again.
