#!/usr/bin/env bash
# Perception and direction selection of the proposed method, for the selected scenes.
#
#   1. active perception        acquire the views                   RUN_ACTIVE_PERCEPTION=1
#   2. view subset selection    K informative views for the VLM     RUN_SUBSET=1
#   3. VLM + geometry scoring   3D retrieval direction              RUN_VLM=1   (needs GEMINI_API_KEY)
#
# Outputs, read by `METHODS=ours_ap scripts/add_experiment.sh`:
#   dataset/<SCENE>_robot/scene_XXX/active_perception/{summary.json, subset/, vlm_ours/}
#
# Optional step (off by default):
#   RUN_PRERENDERED=1  same subset + VLM steps on the pre-rendered views of the dataset instead of
#                      active perception (-> scene_XXX/{subset, vlm_ours}, methods ours / ours_vlm)
#
# A step is skipped when its output already exists; FORCE_AP / FORCE_SUBSET / FORCE_VLM=1
# recompute it. A failing scene does not stop the remaining scenes.

set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

NUM_VIEWS=${NUM_VIEWS:-4}
RUN_ACTIVE_PERCEPTION=${RUN_ACTIVE_PERCEPTION:-1}
RUN_SUBSET=${RUN_SUBSET:-1}
RUN_VLM=${RUN_VLM:-1}
RUN_PRERENDERED=${RUN_PRERENDERED:-0}
HEADLESS=${HEADLESS:-1}
FORCE_AP=${FORCE_AP:-0}
FORCE_SUBSET=${FORCE_SUBSET:-0}
FORCE_VLM=${FORCE_VLM:-0}

load_scene_indices "$@"

headless_args=()
if [[ "$HEADLESS" == "1" ]]; then
	headless_args+=(--headless)
fi

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")
	SCENE_DIR=$(scene_dir_for_num "$SCENE_NUM")
	AP_DIR="$SCENE_DIR/active_perception"
	echo "=== add_precompute: scene $SCENE / scene_num $SCENE_NUM ==="

	if [[ "$RUN_ACTIVE_PERCEPTION" == "1" ]]; then
		if [[ "$FORCE_AP" == "1" ]] || ! json_file_valid "$AP_DIR/summary.json"; then
			run_py scenes/experiment_active_perception.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				"${headless_args[@]}" \
				--ig-with-raycast \
				--min-output
		else
			echo "[skip] valid active perception summary exists: $AP_DIR/summary.json"
		fi
	fi

	if [[ "$RUN_SUBSET" == "1" ]]; then
		subset_json="$AP_DIR/subset/best_subset_${NUM_VIEWS}.json"
		if [[ "$FORCE_SUBSET" == "1" ]] || ! json_file_valid "$subset_json"; then
			rm -f "$subset_json"
			run_py scenes/get_best_subset.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views "$NUM_VIEWS" \
				--ap-only
		else
			echo "[skip] valid view subset exists: $subset_json"
		fi
	fi

	if [[ "$RUN_VLM" == "1" ]]; then
		vlm_json="$AP_DIR/vlm_ours/final_3d_direction.json"
		if [[ "$FORCE_VLM" == "1" ]] || ! json_file_valid "$vlm_json"; then
			run_py ours/vlm_aggregate.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views "$NUM_VIEWS" \
				--ap-only
		else
			echo "[skip] valid 3D direction exists: $vlm_json"
		fi
	fi

	if [[ "$RUN_PRERENDERED" == "1" ]]; then
		subset_json="$SCENE_DIR/subset/best_subset_${NUM_VIEWS}.json"
		if [[ "$FORCE_SUBSET" == "1" ]] || ! json_file_valid "$subset_json"; then
			rm -f "$subset_json"
			run_py scenes/get_best_subset.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views "$NUM_VIEWS"
		else
			echo "[skip] valid pre-rendered view subset exists: $subset_json"
		fi

		vlm_json="$SCENE_DIR/vlm_ours/final_3d_direction.json"
		if [[ "$FORCE_VLM" == "1" ]] || ! json_file_valid "$vlm_json"; then
			run_py ours/vlm_aggregate.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views "$NUM_VIEWS"
		else
			echo "[skip] valid pre-rendered 3D direction exists: $vlm_json"
		fi
	fi
done
