"""Shared parameters of the simulation scripts.

Keep experiment-wide constants here so that the scripts share the same values
without drifting.
"""

from __future__ import annotations

OBJECT_ROOT = "/objects"

# Gripper and grasp validation.
GRIPPER_CLOSE_VALUE = 0.005
GRIPPER_CLOSE_FRAMES = 40
GRIPPER_EMPTY_GRASP_WIDTH_M = 2.0 * GRIPPER_CLOSE_VALUE + 0.003
GRASP_PRE_ATTACH_MAX_TARGET_MOVE_M = 0.03
GRASP_PRE_ATTACH_MAX_TARGET_ROT_DEG = 20.0

# Shared success/failure thresholds.
MOVE_SUCCESS_POS_TOL_M = 0.02
RESET_FRAMES = 120

# Open-space destinations are world coordinates.
OPEN_SPACE_DESTINATION_X_CANDIDATES = (-0.1, -0.2)
OPEN_SPACE_DESTINATION_Y_CANDIDATES = (-0.4, -0.3, 0.3, 0.4)
OPEN_SPACE_DESTINATION_Z_CANDIDATES = (0.4,)

# Straight-line retrieval and contact-escape behavior.
STRAIGHT_WAYPOINT_EE_TOL_M = 0.008
STRAIGHT_WAYPOINT_MAX_SETTLE_STEPS = 120
STRAIGHT_JOINT_INTERP_STEPS = 8
STRAIGHT_TRANSITION_WAYPOINTS = 80
CONTACT_ESCAPE_INITIAL_M = 0.01
CONTACT_ESCAPE_STEP_M = 0.01
CONTACT_ESCAPE_MAX_M = 0.12
CONTACT_ESCAPE_WAYPOINTS = 20

# Failure reason strings, parsed by eval_experiment_final.py.
FAILURE_TYPE_1_GRASP_IK = "failure type 1: grasp ik failure"
FAILURE_TYPE_1_TARGET_ATTACH = "failure type 1: target attach failure"
FAILURE_TYPE_1_EMPTY_GRASP = "failure type 1: gripper didn't actually grasp"
FAILURE_TYPE_2_POST_GRASP_PLANNING = "failure type 2: post grasp planning failure"
FAILURE_TYPE_2_POST_GRASP_MOVE = "failure type 2: post grasp move failure"
FAILURE_TYPE_3_NEED_CHECK = "failure type 3: need to check"
