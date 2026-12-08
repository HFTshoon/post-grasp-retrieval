#!/usr/bin/env bash
# Ablation on the number of per-image candidate directions q^k.
#
#   12 directions, 30 deg spacing  ->  ours_ap          (main result, scripts/add_experiment.sh)
#    6 directions, 60 deg spacing  ->  ours_ap_dir6
#    8 directions, 45 deg spacing  ->  ours_ap_dir8
#   18 directions, 20 deg spacing  ->  ours_ap_dir18
#
# Active perception is NOT re-run: the AP-selected subset is copied from
# active_perception/ into active_perception_dir<N>/, so every setting sees the
# same views and the same geometry. Only the prompt's direction count and the
# interpolation resolution change.
#
# N must be an even divisor of 360 and at least 4 (6, 8, 12, 18, 24, ...).
#
# Outputs per N:
#   dataset/<SCENE>_robot/scene_XXX/active_perception_dir<N>/vlm_ours/
#   experiment/ours_ap_dir<N>/01_robot/scene_XXX.json
#   experiment/ours_jit_ap_dir<N>/01_robot/scene_XXX.json

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

DIR_COUNTS=${DIR_COUNTS:-"6 8 18"}
NUM_VIEWS=${NUM_VIEWS:-4}
SRC_AP_DIR_NAME=${SRC_AP_DIR_NAME:-active_perception}
RUN_PRECOMPUTE=${RUN_PRECOMPUTE:-1}
RUN_EXPERIMENT=${RUN_EXPERIMENT:-1}
RUN_JITTER=${RUN_JITTER:-1}
HEADLESS=${HEADLESS:-1}
FORCE_VLM=${FORCE_VLM:-0}

for N in $DIR_COUNTS; do
	if (( N < 4 || 360 % N != 0 || N % 2 != 0 )); then
		echo "[ERROR] invalid direction count: $N (must be an even divisor of 360, >= 4)" >&2
		exit 2
	fi
done

load_scene_indices "$@"

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")
	SCENE_DIR="$REPO_DIR/dataset/${SCENE}_robot/scene_${SCENE_NUM}"
	SRC_AP_DIR="$SCENE_DIR/$SRC_AP_DIR_NAME"

	headless_args=()
	if [[ "$HEADLESS" == "1" ]]; then
		headless_args+=(--headless)
	fi

	src_subset="$SRC_AP_DIR/subset/best_subset_${NUM_VIEWS}.json"
	if ! json_file_valid "$src_subset"; then
		echo "[ERROR] missing source AP subset: $src_subset" >&2
		echo "        run the main ours_ap pipeline for this scene first." >&2
		exit 1
	fi

	for N in $DIR_COUNTS; do
		AP_DIR_NAME="active_perception_dir${N}"
		AP_DIR="$SCENE_DIR/$AP_DIR_NAME"
		echo "=== ours q^k=${N}: scene $SCENE / scene_num $SCENE_NUM ==="

		if [[ "$RUN_PRECOMPUTE" == "1" ]]; then
			# Mirror the AP selection so every direction count uses identical views.
			mkdir -p "$AP_DIR/subset"
			cp -f "$src_subset" "$AP_DIR/subset/best_subset_${NUM_VIEWS}.json"
			if [[ -f "$SRC_AP_DIR/summary.json" ]]; then
				cp -f "$SRC_AP_DIR/summary.json" "$AP_DIR/summary.json"
			fi

			vlm_json="$AP_DIR/vlm_ours/final_3d_direction.json"
			if [[ "$FORCE_VLM" == "1" ]] || ! json_file_valid "$vlm_json"; then
				run_py ours/vlm_aggregate.py \
					--scene "$SCENE" \
					--scene-num "$SCENE_NUM" \
					--num-views "$NUM_VIEWS" \
					--ap-only \
					--ap-dir-name "$AP_DIR_NAME" \
					--num-clock-dirs "$N"
			else
				echo "[skip] valid q^k=${N} VLM aggregate exists: $vlm_json"
			fi
		fi

		if [[ "$RUN_EXPERIMENT" == "1" ]]; then
			run_py scenes/experiment_ours.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				"${headless_args[@]}" \
				--include-target \
				--ap-only \
				--ap-dir-name "$AP_DIR_NAME" \
				--ap-output-suffix "dir${N}"

			if [[ "$RUN_JITTER" == "1" ]]; then
				run_py scenes/experiment_ours.py \
					--scene "$SCENE" \
					--scene-num "$SCENE_NUM" \
					"${headless_args[@]}" \
					--include-target \
					--jitter \
					--ap-only \
					--ap-dir-name "$AP_DIR_NAME" \
					--ap-output-suffix "dir${N}"
			fi
		fi
	done
done
