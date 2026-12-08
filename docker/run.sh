#!/usr/bin/env bash
# Start (or attach to) the Isaac Sim + cuRobo container.
#
#   docker/run.sh [--rm-old] [--image IMAGE] [NAME] [PROJECT_DIR ...]
#
#   docker/run.sh                                   # name = basename of the current directory
#   docker/run.sh pgr                               # container "pgr", project = current directory
#   docker/run.sh pgr ~/work/post-grasp-retrieval   # explicit project directory
#   docker/run.sh --image isaac-curobo:v2 pgr
#   docker/run.sh --rm-old pgr                      # remove an existing "pgr" container first
#
# Every PROJECT_DIR is mounted at /isaac-sim/<basename of that dir>; the shell
# starts in the first one. If a container with that name already exists it is
# started / attached instead of recreated (its mounts stay as they were created;
# use --rm-old to change them).
#
# The container runs as uid 1234 (the isaac-sim user of the image), so the
# project directory must be writable by that user:
#   chmod -R a+rwX <PROJECT_DIR>
#
# GUI: the container connects to the host X server through /tmp/.X11-unix
# (all of /tmp is mounted). Allow local docker clients once per login:
#   xhost +local:docker
#
# Optional env:
#   IMAGE        default image when --image is omitted (default isaac-curobo:latest)
#   DATA_ROOT    extra host directory to mount at the same path (default: none)
#   ISAAC_CACHE  host dir for Isaac Sim caches/logs (default ~/docker/isaac-sim)
set -euo pipefail

RM_OLD=0
IMAGE="${IMAGE:-isaac-curobo:latest}"
POSITIONAL=()
while [ $# -gt 0 ]; do
    case "$1" in
        --rm-old) RM_OLD=1; shift ;;
        --image)  IMAGE="$2"; shift 2 ;;
        --image=*) IMAGE="${1#--image=}"; shift ;;
        -h|--help) sed -n '2,28p' "${BASH_SOURCE[0]}"; exit 0 ;;
        --*) echo "unknown option: $1" >&2; exit 1 ;;
        *) POSITIONAL+=("$1"); shift ;;
    esac
done

# Projects: everything after NAME; default = current directory.
PROJECT_SRCS=()
if [ "${#POSITIONAL[@]}" -gt 1 ]; then
    for p in "${POSITIONAL[@]:1}"; do
        PROJECT_SRCS+=("$(cd "$p" && pwd)")
    done
else
    PROJECT_SRCS+=("$(pwd)")
fi
FIRST_PROJECT_DIR="/isaac-sim/$(basename "${PROJECT_SRCS[0]}")"
NAME="${POSITIONAL[0]:-$(basename "${PROJECT_SRCS[0]}")}"
ISAAC_CACHE="${ISAAC_CACHE:-$HOME/docker/isaac-sim}"
DATA_ROOT="${DATA_ROOT:-}"

mkdir -p "${ISAAC_CACHE}"/{cache/main,cache/computecache,logs,config,data,pkg}
# The container user (uid 1234) writes these caches. Open the folders for it;
# this is a no-op when they already belong to that user.
chmod a+rwx "${ISAAC_CACHE}" "${ISAAC_CACHE}"/{cache,cache/main,cache/computecache,logs,config,data,pkg} 2>/dev/null || true

if docker ps -a --format '{{.Names}}' | grep -qx "${NAME}"; then
    if [ "${RM_OLD}" = 1 ]; then
        docker rm -f "${NAME}"
    else
        # Attach with the working dir the container was created with, so this
        # works from any host directory.
        WORKDIR="$(docker inspect -f '{{.Config.WorkingDir}}' "${NAME}")"
        if [ "$(docker inspect -f '{{.State.Running}}' "${NAME}")" = "true" ]; then
            echo "container ${NAME} already running, attaching"
        else
            echo "container ${NAME} exists but is stopped, starting"
            docker start "${NAME}" >/dev/null
        fi
        exec docker exec -it -w "${WORKDIR:-/isaac-sim}" "${NAME}" bash
    fi
fi

PROJECT_MOUNTS=()
for src in "${PROJECT_SRCS[@]}"; do
    PROJECT_MOUNTS+=(-v "${src}:/isaac-sim/$(basename "${src}")")
done
if [ -n "${DATA_ROOT}" ] && [ -d "${DATA_ROOT}" ]; then
    PROJECT_MOUNTS+=(-v "${DATA_ROOT}:${DATA_ROOT}")
fi

# Mount ~/.Xauthority only when it is a file. If it is missing, docker would
# create a root-owned directory with that name in the home directory.
XAUTH_MOUNT=()
if [ -f "$HOME/.Xauthority" ]; then
    XAUTH_MOUNT=(-v "$HOME/.Xauthority:/isaac-sim/.Xauthority")
fi

docker create --name "${NAME}" -it \
    --entrypoint bash \
    --gpus all \
    --network=host \
    -u 1234:1234 \
    -e ACCEPT_EULA=Y \
    -e PRIVACY_CONSENT=Y \
    -e DISPLAY \
    ${XAUTH_MOUNT[@]+"${XAUTH_MOUNT[@]}"} \
    -v "${ISAAC_CACHE}/cache/main:/isaac-sim/.cache:rw" \
    -v "${ISAAC_CACHE}/cache/computecache:/isaac-sim/.nv/ComputeCache:rw" \
    -v "${ISAAC_CACHE}/logs:/isaac-sim/.nvidia-omniverse/logs:rw" \
    -v "${ISAAC_CACHE}/config:/isaac-sim/.nvidia-omniverse/config:rw" \
    -v "${ISAAC_CACHE}/data:/isaac-sim/.local/share/ov/data:rw" \
    -v "${ISAAC_CACHE}/pkg:/isaac-sim/.local/share/ov/pkg:rw" \
    "${PROJECT_MOUNTS[@]}" \
    -v /tmp:/tmp \
    -w "${FIRST_PROJECT_DIR}" \
    "${IMAGE}" >/dev/null

docker start "${NAME}" >/dev/null
echo "started ${NAME} from ${IMAGE}"
for src in "${PROJECT_SRCS[@]}"; do
    echo "  ${src} -> /isaac-sim/$(basename "${src}")"
done
exec docker exec -it -w "${FIRST_PROJECT_DIR}" "${NAME}" bash
