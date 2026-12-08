#!/usr/bin/env bash
# Run VLM input view-count ablations for ours:
#   ours_vlm2 / ours_vlm3 / ours_vlm5 and jitter variants.
#
# This intentionally re-runs Gemini per K because each K is a different
# VLM-input condition. Outputs are isolated in vlm_ours_vlmK, so main
# vlm_ours / ours results are not overwritten.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

VIEW_COUNTS=${VIEW_COUNTS:-"2 3 5"}
RUN_PRECOMPUTE=${RUN_PRECOMPUTE:-1}
RUN_EXPERIMENT=${RUN_EXPERIMENT:-1}
RUN_JITTER=${RUN_JITTER:-1}
HEADLESS=${HEADLESS:-1}

load_scene_indices "$@"

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")
	SCENE_DIR="$REPO_DIR/dataset/${SCENE}_robot/scene_${SCENE_NUM}"
	echo "=== ours VLM view-count ablation: scene $SCENE / scene_num $SCENE_NUM ==="

	if [[ "$RUN_PRECOMPUTE" == "1" ]]; then
		for K in $VIEW_COUNTS; do
			if ! json_file_valid "$SCENE_DIR/subset/best_subset_${K}.json"; then
				rm -f "$SCENE_DIR/subset/best_subset_${K}.json"
				run_py scenes/get_best_subset.py \
					--scene "$SCENE" \
					--scene-num "$SCENE_NUM" \
					--num-views "$K"
			fi

			run_py ours/vlm_aggregate.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views "$K" \
				--view-count-ablation
		done
	fi

	if [[ "$RUN_EXPERIMENT" == "1" ]]; then
		headless_args=()
		if [[ "$HEADLESS" == "1" ]]; then
			headless_args+=(--headless)
		fi

		for K in $VIEW_COUNTS; do
			run_py scenes/experiment_ours.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				"${headless_args[@]}" \
				--include-target \
				--num-views "$K"

			if [[ "$RUN_JITTER" == "1" ]]; then
				run_py scenes/experiment_ours.py \
					--scene "$SCENE" \
					--scene-num "$SCENE_NUM" \
					"${headless_args[@]}" \
					--include-target \
					--jitter \
					--num-views "$K"
			fi
		done
	fi
done
