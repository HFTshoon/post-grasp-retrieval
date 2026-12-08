#!/usr/bin/env bash
# Ablation: separate "multi-view information" from "the proposed scoring and selection".
#
# Every condition below is given the SAME active-perception view subset and the
# SAME cached Gemini responses as the main ours_ap result, so the only thing that
# varies is how per-image direction scores become a 3D retrieval direction.
#
#   Baseline A  ours_ap_mvmax      argmax over the K x N (view, direction) scores,
#                                  no aggregation, no geometry.
#   Baseline B  ours_vlm_ap_uniw   uniform multi-view average (projection weighting
#                                  off), no geometry.
#               ours_ap_uniw       uniform multi-view average + TSDF geometry,
#                                  i.e. ours_ap with only the weighting removed.
#
# Reference points that already exist:
#   ours_vlm_ap  4-view weighted aggregation, no geometry
#   ours_ap      4-view weighted aggregation + geometry  (full method)
#
# No Gemini calls are made: Baseline A reads the cache directly and Baseline B
# runs the aggregation with --skip-gemini against a copy of that cache.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

NUM_VIEWS=${NUM_VIEWS:-4}
NUM_CLOCK_DIRS=${NUM_CLOCK_DIRS:-12}
SRC_AP_DIR_NAME=${SRC_AP_DIR_NAME:-active_perception}
A_AP_DIR_NAME=${A_AP_DIR_NAME:-active_perception_mvmax}
B_AP_DIR_NAME=${B_AP_DIR_NAME:-active_perception_uniw}
A_SUFFIX=${A_SUFFIX:-mvmax}
B_SUFFIX=${B_SUFFIX:-uniw}

RUN_A=${RUN_A:-1}                   # baseline A: multi-view argmax
RUN_B=${RUN_B:-1}                   # baseline B: uniform-weight aggregation (+ geometry)
RUN_B_VLMONLY=${RUN_B_VLMONLY:-1}   # baseline B without geometry
RUN_PRECOMPUTE=${RUN_PRECOMPUTE:-1}
RUN_EXPERIMENT=${RUN_EXPERIMENT:-1}
RUN_JITTER=${RUN_JITTER:-1}
HEADLESS=${HEADLESS:-1}
FORCE_PRECOMPUTE=${FORCE_PRECOMPUTE:-0}

load_scene_indices "$@"

run_experiment() {
	# $1 = ap dir name, $2 = output suffix, $3... = extra flags
	local ap_dir=$1 suffix=$2
	shift 2
	run_py scenes/experiment_ours.py \
		--scene "$SCENE" \
		--scene-num "$SCENE_NUM" \
		"${headless_args[@]}" \
		--include-target \
		--ap-only \
		--ap-dir-name "$ap_dir" \
		--ap-output-suffix "$suffix" \
		"$@"

	if [[ "$RUN_JITTER" == "1" ]]; then
		run_py scenes/experiment_ours.py \
			--scene "$SCENE" \
			--scene-num "$SCENE_NUM" \
			"${headless_args[@]}" \
			--include-target \
			--jitter \
			--ap-only \
			--ap-dir-name "$ap_dir" \
			--ap-output-suffix "$suffix" \
			"$@"
	fi
}

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")
	SCENE_DIR="$REPO_DIR/dataset/${SCENE}_robot/scene_${SCENE_NUM}"
	SRC_AP_DIR="$SCENE_DIR/$SRC_AP_DIR_NAME"
	echo "=== multi-view selection baselines: scene $SCENE / scene_num $SCENE_NUM ==="

	headless_args=()
	if [[ "$HEADLESS" == "1" ]]; then
		headless_args+=(--headless)
	fi

	src_subset="$SRC_AP_DIR/subset/best_subset_${NUM_VIEWS}.json"
	src_idx_dir="$SRC_AP_DIR/vlm_ours/idx_outputs"
	if ! json_file_valid "$src_subset"; then
		echo "[ERROR] missing source AP subset: $src_subset" >&2
		echo "        run the main ours_ap pipeline for this scene first." >&2
		exit 1
	fi

	# ---------------- Baseline A: multi-view argmax ----------------
	if [[ "$RUN_A" == "1" && "$RUN_PRECOMPUTE" == "1" ]]; then
		a_json="$SCENE_DIR/$A_AP_DIR_NAME/vlm_ours/final_3d_direction.json"
		if [[ "$FORCE_PRECOMPUTE" == "1" ]] || ! json_file_valid "$a_json"; then
			run_py ours/mv_argmax_direction.py \
				--scene "$SCENE" \
				--scene-num "$SCENE_NUM" \
				--num-views "$NUM_VIEWS" \
				--num-clock-dirs "$NUM_CLOCK_DIRS" \
				--ap-dir-name "$A_AP_DIR_NAME" \
				--response-ap-dir-name "$SRC_AP_DIR_NAME"
		else
			echo "[skip] valid baseline-A direction exists: $a_json"
		fi
	fi

	# ---------------- Baseline B: uniform-weight aggregation ----------------
	if [[ "$RUN_B" == "1" || "$RUN_B_VLMONLY" == "1" ]]; then
		if [[ "$RUN_PRECOMPUTE" == "1" ]]; then
			b_json="$SCENE_DIR/$B_AP_DIR_NAME/vlm_ours/final_3d_direction.json"
			if [[ "$FORCE_PRECOMPUTE" == "1" ]] || ! json_file_valid "$b_json"; then
				# Mirror the AP subset and the cached VLM responses so the aggregation
				# reuses them instead of re-querying Gemini.
				mkdir -p "$SCENE_DIR/$B_AP_DIR_NAME/subset" "$SCENE_DIR/$B_AP_DIR_NAME/vlm_ours/idx_outputs"
				cp -f "$src_subset" "$SCENE_DIR/$B_AP_DIR_NAME/subset/best_subset_${NUM_VIEWS}.json"
				if [[ -f "$SRC_AP_DIR/summary.json" ]]; then
					cp -f "$SRC_AP_DIR/summary.json" "$SCENE_DIR/$B_AP_DIR_NAME/summary.json"
				fi
				if [[ ! -d "$src_idx_dir" ]]; then
					echo "[ERROR] missing cached Gemini responses: $src_idx_dir" >&2
					exit 1
				fi
				cp -f "$src_idx_dir"/*_gemini_response.json "$SCENE_DIR/$B_AP_DIR_NAME/vlm_ours/idx_outputs/"
				cp -f "$src_idx_dir"/*_gemini_response_raw.txt "$SCENE_DIR/$B_AP_DIR_NAME/vlm_ours/idx_outputs/" 2>/dev/null || true

				run_py ours/vlm_aggregate.py \
					--scene "$SCENE" \
					--scene-num "$SCENE_NUM" \
					--num-views "$NUM_VIEWS" \
					--ap-only \
					--ap-dir-name "$B_AP_DIR_NAME" \
					--num-clock-dirs "$NUM_CLOCK_DIRS" \
					--view-weight-power 0 \
					--view-weight-min-ratio 0 \
					--skip-gemini
			else
				echo "[skip] valid baseline-B aggregation exists: $b_json"
			fi
		fi
	fi

	# ---------------- experiments ----------------
	if [[ "$RUN_EXPERIMENT" == "1" ]]; then
		if [[ "$RUN_A" == "1" ]]; then
			echo "--- baseline A -> ours_ap_${A_SUFFIX} ---"
			run_experiment "$A_AP_DIR_NAME" "$A_SUFFIX"
		fi
		if [[ "$RUN_B" == "1" ]]; then
			echo "--- baseline B (with geometry) -> ours_ap_${B_SUFFIX} ---"
			run_experiment "$B_AP_DIR_NAME" "$B_SUFFIX"
		fi
		if [[ "$RUN_B_VLMONLY" == "1" ]]; then
			echo "--- baseline B (VLM only) -> ours_vlm_ap_${B_SUFFIX} ---"
			run_experiment "$B_AP_DIR_NAME" "$B_SUFFIX" --vlm-only
		fi
	fi
done
