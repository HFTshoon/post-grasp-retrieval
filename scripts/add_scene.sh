#!/usr/bin/env bash
# Generate (or regenerate) dataset scenes.
#
#   1. robot_scene_curobo.py      spawn the clutter around the grasped target, validate the grasp
#   2. robot_get_bev_view.py      bird's-eye-view RGB-D + class map, target point (bev/target_point.json)
#   3. robot_get_views.py         RGB-D + class map at every predefined view candidate
#   4. robot_scene_grasp_aug.py   feasible jittered grasp orientations (possible_jitter.json)
#
# Not needed when using the released dataset. This is the only script that uses OBJ_NUM.
#
# Scene generation is random. A clutter that makes the predefined grasp infeasible is rejected by
# the validation in step 1 and nothing is written; the step is then repeated, up to MAX_TRIES times
# (default 10). A scene that never passes is skipped.
#
# Steps 1-3 open the Isaac Sim window by default: the scene preview (sceneCamera.png) is captured
# from the viewport, and a failed generation keeps the window open for inspection. This needs
# access to the X server (see docker/README.md). HEADLESS=1 runs them without a window and skips
# the preview, which no other script reads.

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

HEADLESS=${HEADLESS:-0}
MAX_TRIES=${MAX_TRIES:-10}

load_scene_indices "$@"

headless_args=()
if [[ "$HEADLESS" == "1" ]]; then
	headless_args+=(--headless)
fi

for IDX in "${IDX_LIST[@]}"; do
	SCENE_NUM=$(scene_num_for_idx "$IDX")
	OBJ_NUM_FOR_SCENE=$(obj_num_for_idx "$IDX")
	echo "=== add_scene: scene $SCENE / scene_num $SCENE_NUM / obj $OBJ_NUM_FOR_SCENE ==="

	# The scene files are replaced only when the validation passes, so a scene JSON newer than
	# the marker means that this attempt produced a valid scene.
	scene_json="$(scene_dir_for_num "$SCENE_NUM")/isaac_objects_for_moveit.json"
	marker=$(mktemp)
	generated=0
	for ((try = 1; try <= MAX_TRIES; try++)); do
		run_py scenes/robot_scene_curobo.py --scene "$SCENE" --obj "$OBJ_NUM_FOR_SCENE" --scene-num "$SCENE_NUM" "${headless_args[@]}"
		if [[ "$scene_json" -nt "$marker" ]]; then
			generated=1
			break
		fi
		echo "[add_scene] scene $SCENE_NUM: attempt $try/$MAX_TRIES produced no valid scene"
	done
	rm -f "$marker"
	if [[ "$generated" != "1" ]]; then
		echo "[add_scene] scene $SCENE_NUM: no valid scene after $MAX_TRIES attempts, skipping it" >&2
		continue
	fi

	run_py scenes/robot_get_bev_view.py --scene "$SCENE" --scene-num "$SCENE_NUM" "${headless_args[@]}"
	run_py scenes/robot_get_views.py --scene "$SCENE" --scene-num "$SCENE_NUM" "${headless_args[@]}"
	run_py scenes/robot_scene_grasp_aug.py --scene "$SCENE" --scene-num "$SCENE_NUM" --headless
done
