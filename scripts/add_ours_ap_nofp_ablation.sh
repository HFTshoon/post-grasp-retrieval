#!/usr/bin/env bash
# Run no-observation-failure-penalty active-perception ablation for ours:
#   active_perception_nofp: AP uses voxel scores but does not penalize unresolved targeted voxels.
#   ours_ap_nofp / ours_jit_ap_nofp: downstream ours experiments using those AP views.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

AP_DIR_NAME=${AP_DIR_NAME:-active_perception_nofp}
RUN_ACTIVE_PERCEPTION=${RUN_ACTIVE_PERCEPTION:-1}
RUN_PRECOMPUTE=${RUN_PRECOMPUTE:-1}
RUN_EXPERIMENT=${RUN_EXPERIMENT:-1}
RUN_JITTER=${RUN_JITTER:-1}
HEADLESS=${HEADLESS:-1}
FORCE_AP=${FORCE_AP:-0}
FORCE_SUBSET=${FORCE_SUBSET:-0}
FORCE_VLM=${FORCE_VLM:-0}

load_scene_indices "$@"

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")
	SCENE_DIR="$REPO_DIR/dataset/${SCENE}_robot/scene_${SCENE_NUM}"
	AP_DIR="$SCENE_DIR/$AP_DIR_NAME"
	echo "=== ours AP no-failure-penalty ablation: scene $SCENE / scene_num $SCENE_NUM ==="

	headless_args=()
	if [[ "$HEADLESS" == "1" ]]; then
		headless_args+=(--headless)
	fi

	if [[ "$RUN_ACTIVE_PERCEPTION" == "1" ]]; then
		if [[ "$FORCE_AP" == "1" ]] || ! json_file_valid "$AP_DIR/summary.json"; then
			run_py scenes/experiment_active_perception.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				"${headless_args[@]}" \
				--ig-with-raycast \
				--min-output \
				--no-observation-failure-penalty
		else
			echo "[skip] valid AP no-failure-penalty summary exists: $AP_DIR/summary.json"
		fi
	fi

	if [[ "$RUN_PRECOMPUTE" == "1" ]]; then
		subset_json="$AP_DIR/subset/best_subset_4.json"
		if [[ "$FORCE_SUBSET" == "1" ]] || ! json_file_valid "$subset_json"; then
			rm -f "$subset_json"
			run_py scenes/get_best_subset.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views 4 \
				--ap-only \
				--ap-dir-name "$AP_DIR_NAME"
		else
			echo "[skip] valid no-failure-penalty AP subset exists: $subset_json"
		fi

		vlm_json="$AP_DIR/vlm_ours/final_3d_direction.json"
		if [[ "$FORCE_VLM" == "1" ]] || ! json_file_valid "$vlm_json"; then
			run_py ours/vlm_aggregate.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views 4 \
				--ap-only \
				--ap-dir-name "$AP_DIR_NAME"
		else
			echo "[skip] valid no-failure-penalty AP VLM aggregate exists: $vlm_json"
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
			--ap-output-suffix nofp

		if [[ "$RUN_JITTER" == "1" ]]; then
			run_py scenes/experiment_ours.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				"${headless_args[@]}" \
				--include-target \
				--jitter \
				--ap-only \
				--ap-dir-name "$AP_DIR_NAME" \
				--ap-output-suffix nofp
		fi
	fi
done
