#!/usr/bin/env bash
# Run AP perfect-geometry ablation for ours:
#   ours_ap_geoperfect: 4-view VLM + complete object mesh geometry.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

RUN_PRECOMPUTE=${RUN_PRECOMPUTE:-1}
RUN_EXPERIMENT=${RUN_EXPERIMENT:-1}
RUN_JITTER=${RUN_JITTER:-1}
HEADLESS=${HEADLESS:-1}

load_scene_indices "$@"

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")
	SCENE_DIR="$REPO_DIR/dataset/${SCENE}_robot/scene_${SCENE_NUM}"
	echo "=== ours_ap_geoperfect: scene $SCENE / scene_num $SCENE_NUM ==="

	if [[ "$RUN_PRECOMPUTE" == "1" ]]; then
		if ! json_file_valid "$SCENE_DIR/active_perception/subset/best_subset_4.json"; then
			rm -f "$SCENE_DIR/active_perception/subset/best_subset_4.json"
			run_py scenes/get_best_subset.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views 4 \
				--ap-only
		fi

		run_py ours/vlm_aggregate.py \
			--scene "$SCENE" \
			--scene-num "$SCENE_NUM" \
			--num-views 4 \
			--ap-only \
			--perfect-geometry \
			--add-ablation
	fi

	if [[ "$RUN_EXPERIMENT" == "1" ]]; then
		headless_args=()
		if [[ "$HEADLESS" == "1" ]]; then
			headless_args+=(--headless)
		fi

		run_py scenes/experiment_ours.py \
			--scene "$SCENE" \
			--scene-num "$SCENE_NUM" \
			"${headless_args[@]}" \
			--include-target \
			--ap-only \
			--perfect-geometry

		if [[ "$RUN_JITTER" == "1" ]]; then
			run_py scenes/experiment_ours.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				"${headless_args[@]}" \
				--include-target \
				--jitter \
				--ap-only \
				--perfect-geometry
		fi
	fi
done
