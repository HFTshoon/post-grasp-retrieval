#!/usr/bin/env bash
# Run AP geometry-view-count ablation for ours:
#   ours_ap_geoK: 4-view VLM + K-view AP geometry, default K = 1 and 15.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

GEOMETRY_VIEW_COUNTS=${GEOMETRY_VIEW_COUNTS:-"1 15"}
RUN_PRECOMPUTE=${RUN_PRECOMPUTE:-1}
RUN_EXPERIMENT=${RUN_EXPERIMENT:-1}
RUN_JITTER=${RUN_JITTER:-1}
HEADLESS=${HEADLESS:-1}

load_scene_indices "$@"

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")
	SCENE_DIR="$REPO_DIR/dataset/${SCENE}_robot/scene_${SCENE_NUM}"
	echo "=== ours_ap_geo ablation: scene $SCENE / scene_num $SCENE_NUM ==="

	if [[ "$RUN_PRECOMPUTE" == "1" ]]; then
		if ! json_file_valid "$SCENE_DIR/active_perception/subset/best_subset_4.json"; then
			rm -f "$SCENE_DIR/active_perception/subset/best_subset_4.json"
			run_py scenes/get_best_subset.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views 4 \
				--ap-only
		fi

		for G in $GEOMETRY_VIEW_COUNTS; do
			run_py ours/vlm_aggregate.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views 4 \
				--ap-only \
				--ap-geometry-all \
				--ap-geometry-num-views "$G" \
				--add-ablation
		done
	fi

	if [[ "$RUN_EXPERIMENT" == "1" ]]; then
		headless_args=()
		if [[ "$HEADLESS" == "1" ]]; then
			headless_args+=(--headless)
		fi

		for G in $GEOMETRY_VIEW_COUNTS; do
			run_py scenes/experiment_ours.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				"${headless_args[@]}" \
				--include-target \
				--ap-only \
				--ap-geometry-all \
				--ap-geometry-num-views "$G"

			if [[ "$RUN_JITTER" == "1" ]]; then
				run_py scenes/experiment_ours.py \
					--scene "$SCENE" \
					--scene-num "$SCENE_NUM" \
					"${headless_args[@]}" \
					--include-target \
					--jitter \
					--ap-only \
					--ap-geometry-all \
					--ap-geometry-num-views "$G"
			fi
		done
	fi
done
