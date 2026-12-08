#!/usr/bin/env bash
# Run 4-view selection ablations for ours:
#   fixed: deterministic fixed views -> vlm_ours_fixed / ours_fixed
#   random: random views with seed -> vlm_ours_random_seedS / ours_random_seedS
#
# Gemini is intentionally run separately for each selection mode because the
# VLM input images differ from the best-subset baseline.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

VIEW_SELECTION_ABLATIONS=${VIEW_SELECTION_ABLATIONS:-"fixed random"}
FIXED_VIEW_INDICES=${FIXED_VIEW_INDICES:-}
RANDOM_SEED=${RANDOM_SEED:-0}
RUN_PRECOMPUTE=${RUN_PRECOMPUTE:-1}
RUN_EXPERIMENT=${RUN_EXPERIMENT:-1}
RUN_JITTER=${RUN_JITTER:-1}
HEADLESS=${HEADLESS:-1}
FORCE_SUBSET=${FORCE_SUBSET:-0}

load_scene_indices "$@"

has_view_selection_ablation() {
	local wanted=$1 token
	for token in $VIEW_SELECTION_ABLATIONS; do
		if [[ "$token" == "all" || "$token" == "$wanted" ]]; then
			return 0
		fi
	done
	return 1
}

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")
	SCENE_DIR="$REPO_DIR/dataset/${SCENE}_robot/scene_${SCENE_NUM}"
	echo "=== ours view-selection ablation: scene $SCENE / scene_num $SCENE_NUM ==="

	if [[ "$RUN_PRECOMPUTE" == "1" ]] && has_view_selection_ablation fixed; then
		fixed_subset="$SCENE_DIR/subset/fixed_subset_4.json"
		if [[ "$FORCE_SUBSET" == "1" ]] || ! json_file_valid "$fixed_subset"; then
			rm -f "$fixed_subset"
			fixed_args=(
				--scene "$SCENE"
				--scene-num "$SCENE_NUM"
				--num-views 4
				--selection-mode fixed
			)
			if [[ -n "$FIXED_VIEW_INDICES" ]]; then
				fixed_args+=(--fixed-indices "$FIXED_VIEW_INDICES")
			fi
			run_py scenes/get_best_subset.py "${fixed_args[@]}"
		fi

		run_py ours/vlm_aggregate.py \
			--scene "$SCENE" \
			--scene-num "$SCENE_NUM" \
			--num-views 4 \
			--subset-mode fixed
	fi

	if [[ "$RUN_PRECOMPUTE" == "1" ]] && has_view_selection_ablation random; then
		random_subset="$SCENE_DIR/subset/random_subset_4_seed${RANDOM_SEED}.json"
		if [[ "$FORCE_SUBSET" == "1" ]] || ! json_file_valid "$random_subset"; then
			rm -f "$random_subset"
			run_py scenes/get_best_subset.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views 4 \
				--selection-mode random \
				--random-seed "$RANDOM_SEED"
		fi

		run_py ours/vlm_aggregate.py \
			--scene "$SCENE" \
			--scene-num "$SCENE_NUM" \
			--num-views 4 \
			--subset-mode random \
			--random-seed "$RANDOM_SEED"
	fi

	if [[ "$RUN_EXPERIMENT" == "1" ]]; then
		headless_args=()
		if [[ "$HEADLESS" == "1" ]]; then
			headless_args+=(--headless)
		fi

		if has_view_selection_ablation fixed; then
			run_py scenes/experiment_ours.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				"${headless_args[@]}" \
				--include-target \
				--subset-mode fixed

			if [[ "$RUN_JITTER" == "1" ]]; then
				run_py scenes/experiment_ours.py \
					--scene "$SCENE" \
					--scene-num "$SCENE_NUM" \
					"${headless_args[@]}" \
					--include-target \
					--jitter \
					--subset-mode fixed
			fi
		fi

		if has_view_selection_ablation random; then
			run_py scenes/experiment_ours.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				"${headless_args[@]}" \
				--include-target \
				--subset-mode random \
				--random-seed "$RANDOM_SEED"

			if [[ "$RUN_JITTER" == "1" ]]; then
				run_py scenes/experiment_ours.py \
					--scene "$SCENE" \
					--scene-num "$SCENE_NUM" \
					"${headless_args[@]}" \
					--include-target \
					--jitter \
					--subset-mode random \
					--random-seed "$RANDOM_SEED"
			fi
		fi
	fi
done
