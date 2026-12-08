#!/usr/bin/env bash
# Latency profile of the full pipeline.
#
# Runs the pipeline end to end with per-stage wall-clock instrumentation,
# writing into isolated directories so the main results are untouched:
#
#   active perception -> view subset selection -> VLM inference
#   -> TSDF geometry -> 3D aggregation -> retrieval -> transport
#
# Timing needs only a handful of scenes, so the default is 3 (one per target
# object group). VLM latency is additionally summarised over all 30 original
# runs by collect_timings.py, which reads the inference_sec recorded there.
#
# Set PROFILE_VLM=0 to reuse cached Gemini responses instead of issuing new calls;
# in that mode the VLM inference stage is reported from the original runs only.
#
# Outputs:
#   dataset/<SCENE>_robot/scene_XXX/active_perception_profile/
#   experiment/ours_ap_profile/<SCENE>_robot/scene_XXX.json

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
DEFAULT_SCENE_ARGS=${DEFAULT_SCENE_ARGS:-"0 10 20"}
source "$SCRIPT_DIR/common.sh"

NUM_VIEWS=${NUM_VIEWS:-4}
AP_DIR_NAME=${AP_DIR_NAME:-active_perception_profile}
AP_OUTPUT_SUFFIX=${AP_OUTPUT_SUFFIX:-profile}
PROFILE_VLM=${PROFILE_VLM:-1}
HEADLESS=${HEADLESS:-1}

load_scene_indices "$@"

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")
	SCENE_DIR="$REPO_DIR/dataset/${SCENE}_robot/scene_${SCENE_NUM}"
	AP_DIR="$SCENE_DIR/$AP_DIR_NAME"
	echo "=== latency profile: scene $SCENE / scene_num $SCENE_NUM ==="

	headless_args=()
	if [[ "$HEADLESS" == "1" ]]; then
		headless_args+=(--headless)
	fi

	echo "--- stage 1/4: active perception ---"
	run_py scenes/experiment_active_perception.py \
		--scene "$SCENE" --scene-num "$SCENE_NUM" \
		"${headless_args[@]}" \
		--ig-with-raycast --min-output --output-dir "$AP_DIR"

	echo "--- stage 2/4: view subset selection ---"
	rm -f "$AP_DIR/subset/best_subset_${NUM_VIEWS}.json"
	run_py scenes/get_best_subset.py \
		--scene "$SCENE" --scene-num "$SCENE_NUM" \
		--num-views "$NUM_VIEWS" --ap-only --ap-dir-name "$AP_DIR_NAME"

	echo "--- stage 3/4: VLM inference + geometry + aggregation ---"
	agg_args=()
	if [[ "$PROFILE_VLM" != "1" ]]; then
		src_idx_dir="$SCENE_DIR/active_perception/vlm_ours/idx_outputs"
		if [[ ! -d "$src_idx_dir" ]]; then
			echo "[ERROR] PROFILE_VLM=0 but no cached responses at $src_idx_dir" >&2
			exit 1
		fi
		mkdir -p "$AP_DIR/vlm_ours/idx_outputs"
		cp -f "$src_idx_dir"/*_gemini_response.json "$AP_DIR/vlm_ours/idx_outputs/" 2>/dev/null || true
		agg_args+=(--skip-gemini)
		echo "[info] PROFILE_VLM=0: reusing cached Gemini responses"
	fi
	run_py ours/vlm_aggregate.py \
		--scene "$SCENE" --scene-num "$SCENE_NUM" \
		--num-views "$NUM_VIEWS" --ap-only --ap-dir-name "$AP_DIR_NAME" \
		"${agg_args[@]}"

	echo "--- stage 4/4: retrieval + transport execution ---"
	run_py scenes/experiment_ours.py \
		--scene "$SCENE" --scene-num "$SCENE_NUM" \
		"${headless_args[@]}" --include-target \
		--ap-only --ap-dir-name "$AP_DIR_NAME" --ap-output-suffix "$AP_OUTPUT_SUFFIX"
done

echo
echo "=============================================================================="
echo " per-stage latency summary"
echo "=============================================================================="
python3 "$REPO_DIR/collect_timings.py" \
	--scene "$SCENE" \
	--num-views "$NUM_VIEWS" \
	--ap-dir-name "$AP_DIR_NAME" \
	--experiment-group "ours_ap_$AP_OUTPUT_SUFFIX"
