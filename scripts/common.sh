#!/usr/bin/env bash
# Shared helpers for the pipeline scripts. Source this file; do not run it.

REPO_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
# Isaac Sim's python launcher. Everything that opens the simulator must go through it.
ISAAC_PYTHON=${ISAAC_PYTHON:-/isaac-sim/python.sh}
SCENE=${SCENE:-01}
DEFAULT_SCENE_ARGS=(${DEFAULT_SCENE_ARGS:-0-29})

usage_scene_list() {
	local script_name
	script_name=$(basename "$0")
	cat <<EOF
Usage:
  scripts/$script_name                 # default: ${DEFAULT_SCENE_ARGS[*]}
  scripts/$script_name 6 10 14         # only scenes 006, 010, 014
  scripts/$script_name 6,10,14         # comma-separated also works
  scripts/$script_name 6 10-14 20      # ranges also work

Optional env vars:
  SCENE=01          Dataset scene group, default 01
  SCENE_IDXS=...    Scene list if no CLI args are given, e.g. "6 10-14 20"
  ISAAC_PYTHON=...  Isaac Sim python launcher, default /isaac-sim/python.sh
EOF
}

# run_py <script path relative to the repository> [args...]
run_py() {
	local script=$1
	shift
	"$ISAAC_PYTHON" "$REPO_DIR/$script" "$@"
}

expand_scene_args() {
	local raw token start end start10 end10 i
	for raw in "$@"; do
		IFS=',' read -ra tokens <<< "$raw"
		for token in "${tokens[@]}"; do
			token=${token//[[:space:]]/}
			[[ -z "$token" ]] && continue
			if [[ "$token" =~ ^[0-9]+-[0-9]+$ ]]; then
				start=${token%-*}
				end=${token#*-}
				start10=$((10#$start))
				end10=$((10#$end))
				if (( start10 <= end10 )); then
					for ((i = start10; i <= end10; i++)); do
						echo "$i"
					done
				else
					for ((i = start10; i >= end10; i--)); do
						echo "$i"
					done
				fi
			elif [[ "$token" =~ ^[0-9]+$ ]]; then
				echo "$((10#$token))"
			else
				echo "Invalid scene index token: $token" >&2
				exit 2
			fi
		done
	done
}

load_scene_indices() {
	local scene_args
	if (( $# == 1 )) && [[ "$1" == "-h" || "$1" == "--help" ]]; then
		usage_scene_list
		exit 0
	fi

	if (( $# > 0 )); then
		scene_args=("$@")
	elif [[ -n "${SCENE_IDXS:-}" ]]; then
		read -ra scene_args <<< "$SCENE_IDXS"
	else
		scene_args=("${DEFAULT_SCENE_ARGS[@]}")
	fi

	mapfile -t IDX_LIST < <(expand_scene_args "${scene_args[@]}")
	if (( ${#IDX_LIST[@]} == 0 )); then
		echo "No scene indices selected." >&2
		exit 2
	fi
}

scene_num_for_idx() {
	printf "%03d" "$1"
}

scene_dir_for_num() {
	echo "$REPO_DIR/dataset/${SCENE}_robot/scene_$1"
}

json_file_valid() {
	local path=$1
	[[ -s "$path" ]] || return 1
	python3 - "$path" <<'PY' >/dev/null 2>&1
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as f:
    json.load(f)
PY
}

# Target object of each scene group in the released dataset:
# scenes 0-9 gelatin box (009), 10-19 mustard bottle (006), 20-29 pudding box (008).
obj_num_for_idx() {
	local idx=$1
	if [[ -n "${OBJ_NUM:-}" ]]; then
		echo "$OBJ_NUM"
		return
	fi
	if (( idx >= 0 && idx <= 9 )); then
		echo "009"
	elif (( idx >= 10 && idx <= 19 )); then
		echo "006"
	elif (( idx >= 20 && idx <= 29 )); then
		echo "008"
	else
		echo "No default OBJ_NUM for scene index $idx. Set OBJ_NUM=... explicitly." >&2
		exit 2
	fi
}
