#!/usr/bin/env bash
# Run post-grasp retrieval with the proposed method in Isaac Sim for the selected scenes.
#
#   scripts/add_experiment.sh 0-29                                  # full method
#   METHODS="ours_ap ours_vlm_ap" scripts/add_experiment.sh 0 10 20
#
# Needs the retrieval direction selected by scripts/add_precompute.sh.
#
# Every method runs twice per scene: once with the nominal grasp and once with the jittered
# grasp orientations (--jitter). RUN_JITTER=0 skips the second run.
# Results are written to experiment/<group>/<SCENE>_robot/scene_XXX.json.
#
# METHODS value    variant                                   output groups (nominal, jittered)
#   ours_ap        full method (default)                     ours_ap, ours_jit_ap
#   ours_vlm_ap    VLM score only                            ours_vlm_ap, ours_vlm_jit_ap
#   ours           full method on the pre-rendered views     ours, ours_jit
#   ours_vlm       VLM score only, pre-rendered views        ours_vlm, ours_vlm_jit
#
# The pre-rendered variants use the views stored in the dataset instead of active perception
# and need `RUN_PRERENDERED=1 scripts/add_precompute.sh`.
#
# A failing scene does not stop the remaining scenes.

set -uo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

METHODS=${METHODS:-ours_ap}
RUN_JITTER=${RUN_JITTER:-1}
HEADLESS=${HEADLESS:-1}

load_scene_indices "$@"

headless_args=()
if [[ "$HEADLESS" == "1" ]]; then
	headless_args+=(--headless)
fi

# run_ours [args...]: nominal grasp, then jittered grasps.
run_ours() {
	run_py scenes/experiment_ours.py --scene "$SCENE" --scene-num "$SCENE_NUM" "${headless_args[@]}" --include-target "$@"
	if [[ "$RUN_JITTER" == "1" ]]; then
		run_py scenes/experiment_ours.py --scene "$SCENE" --scene-num "$SCENE_NUM" "${headless_args[@]}" --include-target "$@" --jitter
	fi
}

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")

	for METHOD in $METHODS; do
		echo "=== add_experiment: $METHOD / scene $SCENE / scene_num $SCENE_NUM ==="
		case "$METHOD" in
			ours_ap)      run_ours --ap-only ;;
			ours_vlm_ap)  run_ours --vlm-only --ap-only ;;
			ours)         run_ours ;;
			ours_vlm)     run_ours --vlm-only ;;
			*)
				echo "Unknown method: $METHOD (see the header of $0)" >&2
				exit 2
				;;
		esac
	done
done
