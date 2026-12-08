#!/isaac-sim/kit/python/bin/python3
"""
Post-grasp retrieval with the proposed method.
Reads the 3D retrieval direction selected by ours/vlm_aggregate.py
(final_3d_direction.json), extracts the grasped target along it, and then
transports it to an open-space destination with cuRobo.

Usage:
    /isaac-sim/python.sh scenes/experiment_ours.py --scene 01 --scene-num 000 --headless --ap-only
"""

import argparse
import json
import math
import pathlib
import random
import re
import sys
from pathlib import Path

import carb
import numpy as np
import omni
from isaacsim import SimulationApp


SCENE_INFO_PATH = Path(__file__).with_name("scene_info.json")
REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE_ROOT))
from stage_timer import StageTimer  # noqa: E402

TIMER = StageTimer("ours_execution")
JSON_FILENAME = "isaac_objects_for_moveit.json"
POSSIBLE_JITTER_FILENAME = "possible_jitter.json"

PREDEFINED_GRASP_POSE_JSON = pathlib.Path(__file__).with_name("predefined_grasp_pose.json")
from experiment_utils import (
	capture_experiment_bev as _capture_experiment_bev,
	experiment_capture_dir as _experiment_capture_dir,
	experiment_capture_label as _experiment_capture_label,
	experiment_capture_method_from_output_path as _experiment_capture_method_from_output_path,
	gripper_empty_grasp_detail as _gripper_empty_grasp_detail,
	make_experiment_capture_context as _make_experiment_capture_context,
	open_space_destinations as _open_space_destinations,
	target_pre_attach_disturbance_detail as _target_pre_attach_disturbance_detail,
)
from experiment_params import (
	CONTACT_ESCAPE_INITIAL_M,
	CONTACT_ESCAPE_MAX_M,
	CONTACT_ESCAPE_STEP_M,
	CONTACT_ESCAPE_WAYPOINTS,
	FAILURE_TYPE_1_EMPTY_GRASP,
	FAILURE_TYPE_1_GRASP_IK,
	FAILURE_TYPE_1_TARGET_ATTACH,
	FAILURE_TYPE_2_POST_GRASP_MOVE,
	FAILURE_TYPE_2_POST_GRASP_PLANNING,
	FAILURE_TYPE_3_NEED_CHECK,
	GRASP_PRE_ATTACH_MAX_TARGET_MOVE_M,
	GRASP_PRE_ATTACH_MAX_TARGET_ROT_DEG,
	GRIPPER_CLOSE_FRAMES,
	GRIPPER_CLOSE_VALUE,
	GRIPPER_EMPTY_GRASP_WIDTH_M,
	MOVE_SUCCESS_POS_TOL_M,
	OBJECT_ROOT,
	OPEN_SPACE_DESTINATION_X_CANDIDATES,
	OPEN_SPACE_DESTINATION_Y_CANDIDATES,
	OPEN_SPACE_DESTINATION_Z_CANDIDATES,
	RESET_FRAMES,
	STRAIGHT_JOINT_INTERP_STEPS,
	STRAIGHT_TRANSITION_WAYPOINTS,
	STRAIGHT_WAYPOINT_EE_TOL_M,
	STRAIGHT_WAYPOINT_MAX_SETTLE_STEPS,
)


def _resolve_repo_path(path_str: str) -> Path:
	path = Path(path_str)
	if path.is_absolute():
		return path.resolve()
	return (REPO_ROOT / path).resolve()


def _load_scene_info(scene_key: str) -> dict:
	with SCENE_INFO_PATH.open(encoding="utf-8") as f:
		scene_info_all = json.load(f)
	if scene_key not in scene_info_all:
		available = ", ".join(sorted(scene_info_all.get("keys", [])))
		raise KeyError(f"Unknown scene '{scene_key}'. Available scenes: {available}")
	return scene_info_all[scene_key]


def _default_output_path(args: argparse.Namespace, vlm_key: str) -> Path:
	idx = 0
	if args.scene_num is not None:
		idx = int(args.scene_num)
	dataset_name = "dataset"
	output_group = f"vlm_{vlm_key}"
	if args.jitter:
		output_group += "_jit"
	if scene_info is not None:
		dataset_name = Path(str(scene_info.get("dataset_root", "dataset"))).name
	elif scene_json_path is not None:
		# scene_json_path: <dataset_root>/scene_XXX/isaac_objects_for_moveit.json
		dataset_name = scene_json_path.parent.parent.name
	return WORKSPACE_ROOT / "experiment" / output_group / dataset_name / f"scene_{idx:03d}.json"


def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Run VLM-based fetch direction experiment."
	)
	parser.add_argument("--scene", type=str, required=True, help="Scene key from scene_info.json.")
	parser.add_argument("--scene-num", type=str, required=True, help="Scene index in dataset root.")
	parser.add_argument("--scene-json", type=str, default=None, help="Explicit path to isaac_objects_for_moveit.json.")
	parser.add_argument("--base-usd", type=str, default=None, help="Explicit base USD path.")
	parser.add_argument("--robot-prim-path", type=str, default="/Franka")
	parser.add_argument("--ee-frame", type=str, default="right_gripper")
	parser.add_argument("--headless", action="store_true")
	parser.add_argument("--capture", action="store_true", help="Save BEV debug images before grasp and before reset for each trial.")
	parser.add_argument("--steps-per-waypoint", type=int, default=10)
	parser.add_argument(
		"--include-target",
		action=argparse.BooleanOptionalAction,
		default=True,
		help="Include grasped target as attached collision geometry during destination planning.",
	)
	parser.add_argument("--jitter", action="store_true", help="Use jittered grasp orientation from possible_jitter.json.")
	parser.add_argument(
		"--ap-only",
		action="store_true",
		help="Use active_perception/vlm_ours results and save to ours_ap or ours_jit_ap.",
	)
	parser.add_argument(
		"--ap-dir-name",
		default="active_perception",
		help="AP result directory under the scene dir for --ap-only. Use active_perception_count for count-only AP ablation.",
	)
	parser.add_argument(
		"--ap-output-suffix",
		default=None,
		help="Optional suffix appended after ap in the experiment group, e.g. count -> ours_ap_count.",
	)
	parser.add_argument(
		"--ap-geometry-all",
		action="store_true",
		help="With --ap-only, use active_perception/vlm_ours_geoK results and save separately.",
	)
	parser.add_argument(
		"--ap-geometry-num-views",
		type=int,
		default=15,
		help="Geometry view count K for --ap-geometry-all; output uses geoK.",
	)
	parser.add_argument(
		"--perfect-geometry",
		action="store_true",
		help="Read vlm_ours_geoperfect outputs and save to a separate geoperfect experiment group.",
	)
	parser.add_argument(
		"--vlm-only",
		action="store_true",
		help="Use vlm_best_direction from final_3d_direction.json and save to ours_vlm variants.",
	)
	parser.add_argument(
		"--num-views",
		type=int,
		default=None,
		help="Use K-view VLM aggregation output vlm_ours_vlmK and save as ours_vlmK.",
	)
	parser.add_argument(
		"--subset-mode",
		choices=("best", "fixed", "random"),
		default="best",
		help="Use fixed/random subset VLM outputs for view-selection ablations.",
	)
	parser.add_argument(
		"--random-seed",
		type=int,
		default=0,
		help="Seed suffix for --subset-mode random.",
	)
	parser.add_argument("--output-json", type=str, default=None)
	parser.add_argument("--viewport1-camera", type=str, default="/cameras/sceneCamera")
	return parser.parse_args()


def _direction_mode_from_args(args: argparse.Namespace) -> str:
	if getattr(args, "vlm_only", False):
		return "vlm"
	return "final"


def _direction_source_key(direction_mode: str) -> str:
	if direction_mode == "vlm":
		return "vlm_best_direction"
	return "best_direction"


def _output_group_from_args(args: argparse.Namespace) -> str:
	parts = ["ours"]
	direction_mode = _direction_mode_from_args(args)
	if direction_mode == "vlm":
		parts.append(direction_mode)
	if getattr(args, "num_views", None) is not None:
		parts.append(f"vlm{int(args.num_views)}")
	if getattr(args, "jitter", False):
		parts.append("jit")
	subset_mode = getattr(args, "subset_mode", "best")
	if subset_mode == "fixed":
		parts.append("fixed")
	elif subset_mode == "random":
		parts.append(f"random_seed{int(args.random_seed)}")
	if getattr(args, "ap_only", False):
		parts.append("ap")
		ap_suffix = getattr(args, "ap_output_suffix", None)
		if ap_suffix:
			parts.append(str(ap_suffix).strip("_"))
	if getattr(args, "perfect_geometry", False):
		parts.append("geoperfect")
	if getattr(args, "ap_geometry_all", False):
		parts.append(f"geo{int(args.ap_geometry_num_views)}")
	return "_".join(parts)


ARGS = _parse_args()
if ARGS.num_views is not None and int(ARGS.num_views) <= 0:
	raise ValueError("--num-views must be positive.")
if ARGS.ap_geometry_all and not ARGS.ap_only:
	raise ValueError("--ap-geometry-all requires --ap-only.")
if ARGS.perfect_geometry and ARGS.ap_geometry_all:
	raise ValueError("--perfect-geometry and --ap-geometry-all are mutually exclusive.")
if ARGS.ap_geometry_num_views <= 0:
	raise ValueError("--ap-geometry-num-views must be positive.")
if ARGS.subset_mode != "best" and ARGS.ap_only:
	raise ValueError("--subset-mode fixed/random is currently for regular views, not --ap-only.")
scene_info = _load_scene_info(ARGS.scene) if ARGS.scene else None

if ARGS.scene_json:
	scene_json_path = _resolve_repo_path(ARGS.scene_json)
elif scene_info is not None and ARGS.scene_num is not None:
	try:
		scene_num = int(ARGS.scene_num)
	except ValueError as exc:
		raise ValueError(f"Invalid --scene-num value: {ARGS.scene_num}") from exc
	dataset_root = _resolve_repo_path(str(scene_info.get("dataset_root")))
	scene_json_path = dataset_root / f"scene_{scene_num:03d}" / JSON_FILENAME
else:
	scene_json_path = None

if scene_info is not None and ARGS.base_usd is None:
	ARGS.base_usd = str(_resolve_repo_path(str(scene_info.get("scene_usd"))))

simulation_app = SimulationApp({"headless": ARGS.headless})

import omni.usd
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.examples.franka import KinematicsSolver
from curobo.geom.sdf.world import CollisionCheckerType
from curobo.geom.types import Cuboid, WorldConfig
from curobo.types.base import TensorDeviceType
from curobo.types.state import JointState as CuroboJointState
from curobo.util.logger import setup_curobo_logger
from curobo.util.usd_helper import (
	UsdHelper,
	get_capsule_attrs,
	get_cube_attrs,
	get_cylinder_attrs,
	get_mesh_attrs,
	get_prim_world_pose,
	get_sphere_attrs,
)
from curobo.util_file import get_robot_configs_path, join_path, load_yaml
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
	w1, x1, y1, z1 = q1
	w2, x2, y2, z2 = q2
	return np.array([
		w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
		w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
		w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
		w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
	], dtype=np.float64)


def _quat_to_rotmat_wxyz(q: np.ndarray) -> np.ndarray:
	w, x, y, z = q
	return np.array([
		[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
		[2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
		[2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
	], dtype=np.float64)


def _rotmat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
	trace = R[0, 0] + R[1, 1] + R[2, 2]
	if trace > 0:
		s = 0.5 / math.sqrt(trace + 1.0)
		return np.array([0.25 / s, (R[2, 1] - R[1, 2]) * s, (R[0, 2] - R[2, 0]) * s, (R[1, 0] - R[0, 1]) * s], dtype=np.float64)
	if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
		s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
		return np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s], dtype=np.float64)
	if R[1, 1] > R[2, 2]:
		s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
		return np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s], dtype=np.float64)
	s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
	return np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s], dtype=np.float64)


def _quaternion_xyzw_to_euler_deg(quat_xyzw: np.ndarray) -> tuple[float, float, float]:
	"""Convert quaternion [x, y, z, w] to roll/pitch/yaw in degrees."""
	q = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1)
	if q.shape[0] != 4:
		raise ValueError(f"Expected quaternion with 4 elements, got shape={q.shape}")
	x, y, z, w = q
	norm = math.sqrt(x * x + y * y + z * z + w * w)
	if norm < 1e-12:
		raise ValueError("Invalid zero-norm quaternion")
	x /= norm
	y /= norm
	z /= norm
	w /= norm

	# roll (x-axis rotation)
	sinr_cosp = 2.0 * (w * x + y * z)
	cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
	roll = math.atan2(sinr_cosp, cosr_cosp)

	# pitch (y-axis rotation)
	sinp = 2.0 * (w * y - z * x)
	if abs(sinp) >= 1.0:
		pitch = math.copysign(math.pi / 2.0, sinp)
	else:
		pitch = math.asin(sinp)

	# yaw (z-axis rotation)
	siny_cosp = 2.0 * (w * z + x * y)
	cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
	yaw = math.atan2(siny_cosp, cosy_cosp)

	return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


def _pose_to_matrix44(pos: np.ndarray, quat_wxyz: np.ndarray) -> np.ndarray:
	R = _quat_to_rotmat_wxyz(quat_wxyz)
	T = np.eye(4, dtype=np.float64)
	T[:3, :3] = R
	T[:3, 3] = pos
	return T


def _fmt_xyz(values: np.ndarray | list[float] | tuple[float, ...]) -> list[float]:
	return [round(float(v), 3) for v in values]


def _matrix_translation(m: Gf.Matrix4d) -> list[float]:
	t = m.ExtractTranslation()
	return [float(t[0]), float(t[1]), float(t[2])]


def _matrix_quat_wxyz(m: Gf.Matrix4d) -> list[float]:
	q = m.ExtractRotation().GetQuat()
	im = q.GetImaginary()
	return [float(q.GetReal()), float(im[0]), float(im[1]), float(im[2])]


def _matrix_quat_xyzw(m: Gf.Matrix4d) -> list[float]:
	q = m.ExtractRotation().GetQuat()
	im = q.GetImaginary()
	return [float(im[0]), float(im[1]), float(im[2]), float(q.GetReal())]


def _get_prim_pose_wxyz(stage: Usd.Stage, prim_path: str) -> tuple[np.ndarray, np.ndarray]:
	prim = stage.GetPrimAtPath(prim_path)
	if not prim.IsValid():
		raise RuntimeError(f"Prim not found: {prim_path}")
	m = omni.usd.get_world_transform_matrix(prim)
	return np.array(_matrix_translation(m), dtype=np.float64), np.array(_matrix_quat_wxyz(m), dtype=np.float64)


def _set_prim_pose_wxyz(stage: Usd.Stage, prim_path: str, pos: np.ndarray, quat_wxyz: np.ndarray) -> None:
	prim = stage.GetPrimAtPath(prim_path)
	if not prim.IsValid():
		return
	xform = UsdGeom.Xformable(prim)
	t_op = None
	q_op = None
	for op in xform.GetOrderedXformOps():
		if op.GetOpType() == UsdGeom.XformOp.TypeTranslate and t_op is None:
			t_op = op
		elif op.GetOpType() == UsdGeom.XformOp.TypeOrient and q_op is None:
			q_op = op
	if t_op is None:
		t_op = xform.AddTranslateOp()
	if q_op is None:
		q_op = xform.AddOrientOp()
	t_op.Set(Gf.Vec3f(float(pos[0]), float(pos[1]), float(pos[2])))
	w, x, y, z = quat_wxyz
	q_op.Set(Gf.Quatf(float(w), float(x), float(y), float(z)))


def _set_rigidbody_kinematic(prim: Usd.Prim, enabled: bool) -> None:
	if not prim.IsValid():
		return
	rb = UsdPhysics.RigidBodyAPI.Apply(prim)
	rb.CreateRigidBodyEnabledAttr(True)
	rb.CreateKinematicEnabledAttr(bool(enabled))


def _set_ccd_for_prim(prim: Usd.Prim, enabled: bool) -> None:
	if not prim.IsValid():
		return
	try:
		physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
		physx_rb.CreateEnableCCDAttr(bool(enabled))
	except Exception:
		attr = prim.GetAttribute("physxRigidBody:enableCCD")
		if not attr or not attr.IsValid():
			return
		if attr and attr.IsValid():
			attr.Set(bool(enabled))


def _zero_velocity(prim: Usd.Prim) -> None:
	for attr_name in ("physics:velocity", "physics:angularVelocity"):
		attr = prim.GetAttribute(attr_name)
		if attr and attr.IsValid():
			attr.Set(Gf.Vec3f(0, 0, 0))


def _clear_children(stage: Usd.Stage, root_path: str) -> None:
	root = stage.GetPrimAtPath(root_path)
	if not root.IsValid():
		return
	for child in list(root.GetChildren()):
		stage.RemovePrim(child.GetPath())


def _ensure_xform(stage: Usd.Stage, path: str) -> None:
	prim = stage.GetPrimAtPath(path)
	if not prim.IsValid():
		UsdGeom.Xform.Define(stage, path)


def _load_json_loose(path: pathlib.Path) -> dict:
	text = path.read_text(encoding="utf-8")
	text = re.sub(r",\s*([}\]])", r"\1", text)
	return json.loads(text)


def _load_jitter_poses_from_scene(scene_json: Path) -> list[dict]:
	jitter_path = scene_json.with_name(POSSIBLE_JITTER_FILENAME)
	if not jitter_path.is_file():
		raise FileNotFoundError(f"Jitter requested but file not found: {jitter_path}")
	data = _load_json_loose(jitter_path)
	successful = data.get("successful_angles", [])
	if not isinstance(successful, list) or not successful:
		raise ValueError(f"Jitter requested but no successful_angles in {jitter_path}")
	jitter_poses = []
	for idx, entry in enumerate(successful):
		rpy = entry.get("jittered_local_rpy_deg")
		if not isinstance(rpy, list) or len(rpy) != 3:
			raise ValueError(f"Invalid jittered_local_rpy_deg in {jitter_path}: {entry}")
		jitter_deg = entry.get("jitter_deg")
		jitter_poses.append({
			"index": int(idx),
			"local_rpy_deg": np.asarray(rpy, dtype=np.float64),
			"jitter_deg": float(jitter_deg) if jitter_deg is not None else None,
		})
	return jitter_poses


def _extract_object_key(value: str) -> str:
	m = re.search(r"(\d{3})", value or "")
	if m:
		return m.group(1)
	return (value or "").strip()


def _select_predefined_grasp_pose(object_key: str) -> tuple[np.ndarray, np.ndarray]:
	default_offset = np.asarray((0.0, -0.095, 0.0), dtype=np.float64)
	default_rpy = np.asarray((-90.0, 0.0, 0.0), dtype=np.float64)
	if not PREDEFINED_GRASP_POSE_JSON.is_file():
		carb.log_warn(f"Predefined grasp file not found: {PREDEFINED_GRASP_POSE_JSON}. Using defaults.")
		return default_offset, default_rpy
	try:
		data = _load_json_loose(PREDEFINED_GRASP_POSE_JSON)
	except Exception as exc:
		carb.log_warn(f"Failed to parse predefined grasp file: {exc}. Using defaults.")
		return default_offset, default_rpy
	keys = data.get("keys", data.get("key", []))
	keys = [str(k) for k in keys] if isinstance(keys, list) else []
	poses = data.get(object_key, [])
	if not poses and keys and object_key not in keys:
		carb.log_warn(f"object_key '{object_key}' not in predefined key list {keys}. Using defaults.")
		return default_offset, default_rpy
	if not isinstance(poses, list) or not poses:
		carb.log_warn(f"No predefined grasp poses for key '{object_key}'. Using defaults.")
		return default_offset, default_rpy
	selected = random.choice(poses)
	local_offset = selected.get("local_offset_m", [0.0, -0.095, 0.0])
	local_rpy = selected.get("local_rpy_deg", [-90.0, 0.0, 0.0])
	if len(local_offset) != 3 or len(local_rpy) != 3:
		carb.log_warn(f"Invalid predefined grasp pose format for key '{object_key}'. Using defaults.")
		return default_offset, default_rpy
	return np.asarray(local_offset, dtype=np.float64), np.asarray(local_rpy, dtype=np.float64)


def _compute_grasp_pose_from_object(
	stage: Usd.Stage,
	object_prim_path: str,
	object_key: str,
	local_rpy_override_deg: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
	obj_prim = stage.GetPrimAtPath(object_prim_path)
	if not obj_prim.IsValid():
		raise RuntimeError(f"Invalid object prim: {object_prim_path}")
	obj_m = omni.usd.get_world_transform_matrix(obj_prim)
	obj_q = np.array(_matrix_quat_wxyz(obj_m), dtype=np.float64)
	obj_q /= np.linalg.norm(obj_q)
	grasp_local_offset_m, grasp_local_rpy_deg = _select_predefined_grasp_pose(object_key)
	if local_rpy_override_deg is not None:
		grasp_local_rpy_deg = np.asarray(local_rpy_override_deg, dtype=np.float64)
	local_offset = Gf.Vec3d(*grasp_local_offset_m)
	grasp_world_pos = np.array(obj_m.Transform(local_offset), dtype=np.float64)
	grasp_local_q = np.array(euler_angles_to_quat(np.deg2rad(grasp_local_rpy_deg)), dtype=np.float64)
	grasp_local_q /= np.linalg.norm(grasp_local_q)
	grasp_world_q = _quat_mul_wxyz(obj_q, grasp_local_q)
	grasp_world_q /= np.linalg.norm(grasp_world_q)
	return grasp_world_pos, grasp_world_q


def _open_gripper(robot: SingleArticulation, controller, frames: int | None = None) -> None:
	if frames is None:
		frames = GRIPPER_CLOSE_FRAMES
	q_start = robot.get_joint_positions()
	if q_start is None:
		return
	q_start = np.array(q_start, dtype=np.float64, copy=True)
	finger_indices = [i for i, name in enumerate(robot.dof_names) if "finger" in name.lower()]
	if not finger_indices:
		return
	current_values = [q_start[i] for i in finger_indices]
	for step in range(frames + 1):
		alpha = step / max(frames, 1)
		q = q_start.copy()
		for local_i, dof_i in enumerate(finger_indices):
			q[dof_i] = current_values[local_i] * (1.0 - alpha) + 0.04 * alpha
		controller.apply_action(ArticulationAction(joint_positions=q))


def _close_gripper(robot: SingleArticulation, controller, grip_value: float | None = None, frames: int | None = None) -> None:
	if grip_value is None:
		grip_value = GRIPPER_CLOSE_VALUE
	if frames is None:
		frames = GRIPPER_CLOSE_FRAMES
	q_start = robot.get_joint_positions()
	if q_start is None:
		return
	q_start = np.array(q_start, dtype=np.float64, copy=True)
	finger_indices = [i for i, name in enumerate(robot.dof_names) if "finger" in name.lower()]
	if not finger_indices:
		return
	current_values = [q_start[i] for i in finger_indices]
	for step in range(frames + 1):
		alpha = step / max(frames, 1)
		q = q_start.copy()
		for local_i, dof_i in enumerate(finger_indices):
			q[dof_i] = current_values[local_i] * (1.0 - alpha) + grip_value * alpha
		controller.apply_action(ArticulationAction(joint_positions=q))


def _step(world: World, n: int) -> None:
	for _ in range(n):
		world.step(render=not ARGS.headless)


def _apply_viewport_camera(usd_context) -> None:
	if ARGS.headless:
		return
	try:
		from omni.kit.viewport.utility import get_active_viewport_window
		vp = get_active_viewport_window(window_name="Viewport")
		if vp is None:
			return
		stage = usd_context.get_stage()
		if stage and stage.GetPrimAtPath(ARGS.viewport1_camera).IsValid():
			vp.set_active_camera(ARGS.viewport1_camera)
	except Exception as exc:
		carb.log_warn(f"Viewport camera set failed: {exc}")


def _snapshot_objects(stage: Usd.Stage, prim_paths: list[str]) -> list[dict]:
	result = []
	for path in prim_paths:
		prim = stage.GetPrimAtPath(path)
		if not prim.IsValid():
			continue
		m = omni.usd.get_world_transform_matrix(prim)
		result.append({
			"id": prim.GetName(),
			"prim_path": path,
			"translation_xyz": _matrix_translation(m),
			"rotation_xyzw": _matrix_quat_xyzw(m),
		})
	return result


def _reload_objects_from_usda(
	stage: Usd.Stage,
	objects_usda: Path,
	object_root: str,
	all_objects_data: list[dict],
) -> None:
	_clear_children(stage, object_root)
	_ensure_xform(stage, object_root)
	obj_stage = Usd.Stage.Open(str(objects_usda))
	if obj_stage is None:
		raise RuntimeError(f"Failed to open objects USDA: {objects_usda}")
	src_layer = obj_stage.GetRootLayer()
	dst_layer = stage.GetRootLayer()
	for obj_data in all_objects_data:
		src_path = obj_data.get("prim_path")
		if not src_path:
			continue
		Sdf.CopySpec(src_layer, src_path, dst_layer, src_path)
	del obj_stage
	for _ in range(30):
		simulation_app.update()


def _reset_robot_without_objects_then_reload(
	world: World,
	robot: SingleArticulation,
	controller,
	stage: Usd.Stage,
	objects_usda: Path,
	object_root: str,
	all_objects_data: list[dict],
	initial_joint_positions: np.ndarray,
) -> None:
	_clear_children(stage, object_root)
	for _ in range(10):
		simulation_app.update()
	teleport_ok = True
	try:
		robot.set_joint_positions(initial_joint_positions)
	except Exception as exc:
		teleport_ok = False
		carb.log_warn(f"Robot teleport reset failed; falling back to controller reset: {exc}")
	try:
		robot.set_joint_velocities(np.zeros_like(initial_joint_positions))
	except Exception:
		pass
	controller.apply_action(ArticulationAction(joint_positions=initial_joint_positions))
	_step(world, 5 if teleport_ok else RESET_FRAMES)
	_reload_objects_from_usda(stage, objects_usda, object_root, all_objects_data)
	_step(world, 30)


def _vlm_direction_to_xy_offset(clock_direction: int, distance_m: float = 0.05) -> tuple[float, float]:
	"""
	Convert VLM clock direction (1-12) to world xy offset.

	BEV coordinate convention (Isaac Sim):
	  12 o'clock → +x (forward)
	   3 o'clock → -y (right)
	   6 o'clock → -x (backward)
	   9 o'clock → +y (left)
	"""
	if not (1 <= clock_direction <= 12):
		raise ValueError(f"Invalid clock direction: {clock_direction}")

	# Clockwise from 12: each hour = -30° in standard math angles
	angle_deg = -(clock_direction % 12) * 30
	angle_rad = math.radians(angle_deg)
	dx = distance_m * math.cos(angle_rad)
	dy = distance_m * math.sin(angle_rad)
	return dx, dy

def _ee_target_for_object_destination(
	ee_position: np.ndarray,
	object_position: np.ndarray,
	object_destination: np.ndarray,
) -> np.ndarray:
	return np.asarray(ee_position, dtype=np.float64) + (
		np.asarray(object_destination, dtype=np.float64) - np.asarray(object_position, dtype=np.float64)
	)


def _check_joint_state_validity(
	motion_gen: MotionGen,
	joint_state: CuroboJointState,
) -> tuple[bool, str | None]:
	"""Check validity of a joint state using MotionGen constraint checks."""
	try:
		valid, status = motion_gen.check_start_state(joint_state)
		status_str = str(status) if status is not None else None
		return bool(valid), status_str
	except Exception as e:
		carb.log_warn(f"Error checking joint state validity: {e}")
		return True, None


def _get_current_curobo_joint_state(
	motion_gen: MotionGen,
	robot: SingleArticulation,
) -> tuple[CuroboJointState | None, str | None]:
	sim_js = robot.get_joints_state()
	if sim_js is None:
		return None, "Could not get robot joint state"
	if np.any(np.isnan(sim_js.positions)):
		return None, "Robot joint positions contain NaN"
	tensor_args = motion_gen.tensor_args
	cu_js = CuroboJointState(
		position=tensor_args.to_device(sim_js.positions),
		velocity=tensor_args.to_device(sim_js.velocities) * 0.0,
		acceleration=tensor_args.to_device(sim_js.velocities) * 0.0,
		jerk=tensor_args.to_device(sim_js.velocities) * 0.0,
		joint_names=robot.dof_names,
	)
	return cu_js.get_ordered_joint_state(motion_gen.kinematics.joint_names), None


def _set_planning_world_for_grasp(
	motion_gen: MotionGen,
	stage: Usd.Stage,
	robot_prim_path: str,
	ignore_paths_grasp: list[str],
) -> None:
	motion_gen.detach_object_from_robot()
	world_cfg = _build_curobo_world(stage, robot_prim_path, ignore_paths_grasp)
	motion_gen.update_world(world_cfg)


def _resolve_world_object_name(motion_gen: MotionGen, target_prim_path: str) -> str | None:
	world_model = getattr(motion_gen, "world_model", None)
	if world_model is None:
		return None
	obstacles = getattr(world_model, "objects", []) or []
	for obstacle in obstacles:
		name = getattr(obstacle, "name", None)
		if not name:
			continue
		if name == target_prim_path:
			return name
		if name.startswith(target_prim_path + "/"):
			return name
		if target_prim_path in name:
			return name
	return None


def _attach_target_for_planning(
	motion_gen: MotionGen,
	stage: Usd.Stage,
	robot: SingleArticulation,
	robot_prim_path: str,
	ignore_paths_with_target: list[str],
	target_prim_path: str,
) -> tuple[bool, str | None]:
	world_cfg = _build_curobo_world(stage, robot_prim_path, ignore_paths_with_target)
	motion_gen.update_world(world_cfg)
	cu_js, state_err = _get_current_curobo_joint_state(motion_gen, robot)
	if cu_js is None:
		return False, f"failed to read current state for target attachment: {state_err}"
	resolved_name = _resolve_world_object_name(motion_gen, target_prim_path)
	if resolved_name is None:
		world_model = getattr(motion_gen, "world_model", None)
		available_names = []
		if world_model is not None:
			available_names = [getattr(obj, "name", "") for obj in (getattr(world_model, "objects", []) or [])]
		return False, (
			f"failed to resolve CuRobo world object name for {target_prim_path}; "
			f"available names: {' '.join([name for name in available_names if name])}"
		)
	try:
		attached = motion_gen.attach_objects_to_robot(
			cu_js.unsqueeze(0),
			[resolved_name],
			surface_sphere_radius=0.005,
		)
	except Exception as exc:
		return False, f"failed to attach target collision object '{resolved_name}': {exc}"
	if not attached:
		return False, f"failed to attach target collision object: {resolved_name}"
	return True, None


def _build_curobo_world(stage: Usd.Stage, robot_prim_path: str, ignore_paths: list[str]) -> WorldConfig:
	usd_help = UsdHelper()
	usd_help.load_stage(stage)
	stage_obstacles = usd_help.get_obstacles_from_stage(
		only_paths=["/"],
		reference_prim_path=robot_prim_path,
		ignore_substring=ignore_paths + ["/env/env"],
	).get_collision_check_world()
	return stage_obstacles


def _create_motion_gen(stage: Usd.Stage, robot_prim_path: str, ignore_paths: list[str]) -> MotionGen:
	setup_curobo_logger("error")
	tensor_args = TensorDeviceType()
	robot_cfg = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))["robot_cfg"]
	world_cfg = _build_curobo_world(stage, robot_prim_path, ignore_paths)
	cache = world_cfg.get_cache_dict()
	cache["obb"] = max(cache.get("obb", 0) + 8, 32)
	cache["mesh"] = max(cache.get("mesh", 0) + 16, 64)
	motion_gen_config = MotionGenConfig.load_from_robot_config(
		robot_cfg,
		world_cfg,
		tensor_args,
		collision_checker_type=CollisionCheckerType.MESH,
		num_trajopt_seeds=24,
		num_graph_seeds=24,
		interpolation_dt=0.05,
		collision_cache=cache,
		collision_activation_distance=0.02,
		collision_max_outside_distance=0.05,
		optimize_dt=True,
		trajopt_tsteps=120,
	)
	motion_gen = MotionGen(motion_gen_config)
	motion_gen.warmup(enable_graph=True, warmup_js_trajopt=True)
	motion_gen.update_world(world_cfg)
	return motion_gen


def _plan_pose_with_curobo(
	motion_gen: MotionGen,
	robot: SingleArticulation,
	ik_solver: KinematicsSolver,
	target_position: np.ndarray,
	target_orientation_wxyz: np.ndarray,
) -> tuple[bool, list[int] | None, object | None, str | None]:
	sim_js = robot.get_joints_state()
	if sim_js is None:
		return False, None, None, "robot joint state is None"
	if np.any(np.isnan(sim_js.positions)):
		return False, None, None, "NaN in robot joint positions"
	tensor_args = motion_gen.tensor_args
	cu_js = CuroboJointState(
		position=tensor_args.to_device(sim_js.positions),
		velocity=tensor_args.to_device(sim_js.velocities) * 0.0,
		acceleration=tensor_args.to_device(sim_js.velocities) * 0.0,
		jerk=tensor_args.to_device(sim_js.velocities) * 0.0,
		joint_names=robot.dof_names,
	)
	cu_js = cu_js.get_ordered_joint_state(motion_gen.kinematics.joint_names)
	ik_action, ik_ok = ik_solver.compute_inverse_kinematics(
		target_position=np.asarray(target_position, dtype=np.float64),
		target_orientation=np.asarray(target_orientation_wxyz, dtype=np.float64),
	)
	if not ik_ok or ik_action is None or ik_action.joint_positions is None:
		return False, None, None, "IK failed for target pose"
	current_q = robot.get_joint_positions()
	if current_q is None:
		return False, None, None, "Failed to read current robot joint positions"
	goal_joint_positions_robot_order = np.asarray(current_q, dtype=np.float64).copy()
	ik_q = np.asarray(ik_action.joint_positions, dtype=np.float64)
	ik_indices = None
	if getattr(ik_action, "joint_indices", None) is not None:
		ik_indices = np.asarray(ik_action.joint_indices, dtype=np.int64)
	if ik_indices is not None and ik_indices.shape[0] == ik_q.shape[0]:
		for local_i, joint_i in enumerate(ik_indices):
			if 0 <= int(joint_i) < goal_joint_positions_robot_order.shape[0]:
				goal_joint_positions_robot_order[int(joint_i)] = ik_q[local_i]
	else:
		arm_joint_ids = [i for i, name in enumerate(robot.dof_names) if ("finger" not in name.lower()) and ("gripper" not in name.lower())]
		if ik_q.shape[0] == goal_joint_positions_robot_order.shape[0]:
			goal_joint_positions_robot_order[:] = ik_q
		elif ik_q.shape[0] == len(arm_joint_ids):
			for local_i, joint_i in enumerate(arm_joint_ids):
				goal_joint_positions_robot_order[joint_i] = ik_q[local_i]
		else:
			return False, None, None, f"IK goal dof mismatch: got {ik_q.shape[0]}"
	name_to_idx = {name: i for i, name in enumerate(robot.dof_names)}
	goal_joint_positions_curobo = []
	for name in motion_gen.kinematics.joint_names:
		if name not in name_to_idx:
			return False, None, None, f"Missing joint mapping for {name}"
		goal_joint_positions_curobo.append(goal_joint_positions_robot_order[name_to_idx[name]])
	q_goal = tensor_args.to_device(np.asarray(goal_joint_positions_curobo, dtype=np.float32)).view(1, -1)
	goal_state = CuroboJointState.from_position(q_goal, joint_names=motion_gen.kinematics.joint_names)

	start_valid, start_status = _check_joint_state_validity(motion_gen, cu_js)
	goal_valid, goal_status = _check_joint_state_validity(motion_gen, goal_state)
	start_state_invalid = not start_valid
	goal_state_invalid = not goal_valid
	start_state_in_collision = start_state_invalid and (start_status is not None) and ("colliding with world" in start_status.lower())
	goal_state_in_collision = goal_state_invalid and (goal_status is not None) and ("colliding with world" in goal_status.lower())

	if start_state_in_collision:
		carb.log_warn(f"[StartStateCollision] Current robot state is in collision: {start_status}")
	if goal_state_in_collision:
		carb.log_warn(f"[EndStateCollision] Goal state is in collision: {goal_status}")

	if start_state_invalid or goal_state_invalid:
		invalid_reason_parts = []
		if start_state_invalid:
			invalid_reason_parts.append(f"start={start_status}")
		if goal_state_invalid:
			invalid_reason_parts.append(f"goal={goal_status}")
		return False, None, None, "; ".join(invalid_reason_parts)

	plan_attempts = [
		("graph+trajopt", MotionGenPlanConfig(enable_graph=True, enable_graph_attempt=4, max_attempts=8, enable_finetune_trajopt=True, time_dilation_factor=0.6)),
		("trajopt-only", MotionGenPlanConfig(enable_graph=False, enable_graph_attempt=None, max_attempts=10, enable_finetune_trajopt=True, time_dilation_factor=0.8)),
		("wide graph+trajopt", MotionGenPlanConfig(enable_graph=True, enable_graph_attempt=8, max_attempts=16, enable_finetune_trajopt=True, time_dilation_factor=1.0)),
	]
	result = None
	last_status = None
	for attempt_name, plan_config in plan_attempts:
		carb.log_info(f"CuRobo planning attempt: {attempt_name}")
		result = motion_gen.plan_single_js(cu_js.unsqueeze(0), goal_state, plan_config)
		last_status = result.status
		if result.success.item():
			break
		carb.log_warn(f"CuRobo {attempt_name} failed: {result.status}")
	if result is None or not result.success.item():
		collision_info = ""
		if start_state_in_collision or goal_state_in_collision:
			if start_state_in_collision and goal_state_in_collision:
				collision_info = "[StartAndEndStateCollision]"
			elif start_state_in_collision:
				collision_info = "[StartStateCollision]"
			else:
				collision_info = "[EndStateCollision]"
		return False, None, None, f"CuRobo joint-space planning failed: {last_status} {collision_info}".strip()
	cmd_plan = result.get_interpolated_plan()
	cmd_plan = motion_gen.get_full_js(cmd_plan)
	idx_list = []
	common_js_names = []
	for name in robot.dof_names:
		if name in cmd_plan.joint_names:
			idx_list.append(robot.get_dof_index(name))
			common_js_names.append(name)
	cmd_plan = cmd_plan.get_ordered_joint_state(common_js_names)
	return True, idx_list, cmd_plan, None


def _execute_curobo_plan(
	world: World,
	ik_solver: KinematicsSolver,
	controller,
	idx_list: list[int],
	cmd_plan,
	stage: Usd.Stage | None = None,
	target_prim_path: str | None = None,
	obj_in_ee: np.ndarray | None = None,
) -> np.ndarray:
	for cmd_idx in range(len(cmd_plan.position)):
		cmd_state = cmd_plan[cmd_idx]
		action = ArticulationAction(
			cmd_state.position.cpu().numpy(),
			cmd_state.velocity.cpu().numpy(),
			joint_indices=idx_list,
		)
		controller.apply_action(action)
		for _ in range(max(1, ARGS.steps_per_waypoint)):
			world.step(render=not ARGS.headless)
			if stage is not None and target_prim_path is not None and obj_in_ee is not None:
				ee_pos_step, ee_quat_step = _get_end_effector_pose_wxyz(ik_solver)
				_update_target_transform(stage, target_prim_path, ee_pos_step, ee_quat_step, obj_in_ee)
	ee_pos_final, _ = ik_solver.compute_end_effector_pose(position_only=True)
	return np.array(ee_pos_final, dtype=np.float64)


def _move_pose_with_curobo(
	world: World,
	motion_gen: MotionGen,
	robot: SingleArticulation,
	ik_solver: KinematicsSolver,
	controller,
	target_position: np.ndarray,
	target_orientation_wxyz: np.ndarray,
	stage: Usd.Stage | None = None,
	target_prim_path: str | None = None,
	obj_in_ee: np.ndarray | None = None,
) -> tuple[bool, np.ndarray, str | None]:
	with TIMER.stage("transport_planning"):
		success, idx_list, cmd_plan, failure_reason = _plan_pose_with_curobo(
			motion_gen,
			robot,
			ik_solver,
			target_position,
			target_orientation_wxyz,
		)
	if not success or idx_list is None or cmd_plan is None:
		return False, np.zeros(3, dtype=np.float64), failure_reason

	with TIMER.stage("transport_execution"):
		final_ee_pos = _execute_curobo_plan(
			world,
			ik_solver,
			controller,
			idx_list,
			cmd_plan,
			stage=stage,
			target_prim_path=target_prim_path,
			obj_in_ee=obj_in_ee,
		)
	return True, final_ee_pos, None


@TIMER.timed("retrieval_straight_line")
def _move_pose_straight_line_ik(
	world: World,
	robot: SingleArticulation,
	ik_solver: KinematicsSolver,
	controller,
	start_position: np.ndarray,
	start_orientation_wxyz: np.ndarray,
	target_position: np.ndarray,
	target_orientation_wxyz: np.ndarray,
	num_waypoints: int = 20,
	stage: Usd.Stage | None = None,
	target_prim_path: str | None = None,
	obj_in_ee: np.ndarray | None = None,
) -> tuple[bool, np.ndarray, str | None, float]:
	# Covers the retrieval motion along the selected direction and the contact-escape retries.
	if num_waypoints < 2:
		num_waypoints = 2
	max_waypoint_ee_error_m = 0.0
	for step in range(1, num_waypoints + 1):
		alpha = step / float(num_waypoints)
		waypoint = (1.0 - alpha) * np.asarray(start_position, dtype=np.float64) + alpha * np.asarray(target_position, dtype=np.float64)
		ik_action, ik_ok = ik_solver.compute_inverse_kinematics(
			target_position=waypoint,
			target_orientation=np.asarray(target_orientation_wxyz, dtype=np.float64),
		)
		if not ik_ok or ik_action is None or ik_action.joint_positions is None:
			return False, np.zeros(3, dtype=np.float64), f"Straight-line IK failed at step {step}/{num_waypoints}", max_waypoint_ee_error_m

		cmd_q = np.asarray(ik_action.joint_positions, dtype=np.float64)
		joint_indices = getattr(ik_action, "joint_indices", None)
		current_q = np.asarray(robot.get_joint_positions(), dtype=np.float64)
		cmd_full_q = current_q.copy()
		if joint_indices is not None:
			joint_indices = np.asarray(joint_indices, dtype=np.int64)
			if len(cmd_q) != len(joint_indices) or np.any(joint_indices < 0) or np.any(joint_indices >= len(cmd_full_q)):
				reason = (
					f"Straight-line IK joint size/index mismatch at step {step}/{num_waypoints}: "
					f"cmd_q={len(cmd_q)}, joint_indices={joint_indices.tolist()}, robot_dof={len(cmd_full_q)}"
				)
				return False, np.zeros(3, dtype=np.float64), reason, max_waypoint_ee_error_m
			cmd_full_q[joint_indices] = cmd_q
		elif len(cmd_q) == len(cmd_full_q):
			cmd_full_q = cmd_q.copy()
		else:
			reason = (
				f"Straight-line IK joint size mismatch at step {step}/{num_waypoints}: "
				f"cmd_q={len(cmd_q)}, robot_dof={len(cmd_full_q)}"
			)
			return False, np.zeros(3, dtype=np.float64), reason, max_waypoint_ee_error_m

		# This straight extraction is a kinematic transition, not a CuRobo trajectory.
		# Use small joint-space teleports so it looks smooth without controller lag
		# turning sub-millimeter tracking noise into experiment failures.
		interp_start_q = np.asarray(robot.get_joint_positions(), dtype=np.float64)
		interp_steps = max(1, STRAIGHT_JOINT_INTERP_STEPS)
		ee_pos_step = np.zeros(3, dtype=np.float64)
		for interp_idx in range(1, interp_steps + 1):
			interp_alpha = interp_idx / float(interp_steps)
			interp_q = (1.0 - interp_alpha) * interp_start_q + interp_alpha * cmd_full_q
			try:
				robot.set_joint_positions(interp_q)
				robot.set_joint_velocities(np.zeros_like(interp_q))
			except Exception as exc:
				carb.log_warn(f"Straight-line kinematic substep failed at step {step}/{num_waypoints}: {exc}")
			controller.apply_action(ArticulationAction(joint_positions=interp_q))
			world.step(render=not ARGS.headless)
			if stage is not None and target_prim_path is not None and obj_in_ee is not None:
				ee_pos_step, ee_quat_step = _get_end_effector_pose_wxyz(ik_solver)
				_update_target_transform(stage, target_prim_path, ee_pos_step, ee_quat_step, obj_in_ee)
			else:
				ee_pos_step, _ = ik_solver.compute_end_effector_pose(position_only=True)

		waypoint_ee_error_m = float("inf")
		settle_steps = max(1, ARGS.steps_per_waypoint, STRAIGHT_WAYPOINT_MAX_SETTLE_STEPS)
		for _ in range(settle_steps):
			world.step(render=not ARGS.headless)
			if stage is not None and target_prim_path is not None and obj_in_ee is not None:
				ee_pos_step, ee_quat_step = _get_end_effector_pose_wxyz(ik_solver)
				_update_target_transform(stage, target_prim_path, ee_pos_step, ee_quat_step, obj_in_ee)
			else:
				ee_pos_step, _ = ik_solver.compute_end_effector_pose(position_only=True)
			waypoint_ee_error_m = float(np.linalg.norm(np.asarray(ee_pos_step, dtype=np.float64) - waypoint))
			if waypoint_ee_error_m <= STRAIGHT_WAYPOINT_EE_TOL_M:
				break
		actual_ee_pos = np.asarray(ee_pos_step, dtype=np.float64)
		max_waypoint_ee_error_m = max(max_waypoint_ee_error_m, waypoint_ee_error_m)
		if waypoint_ee_error_m > STRAIGHT_WAYPOINT_EE_TOL_M:
			reason = (
				f"Straight-line waypoint tracking error at step {step}/{num_waypoints}: "
				f"err={waypoint_ee_error_m:.6f}m, tol={STRAIGHT_WAYPOINT_EE_TOL_M:.6f}m, "
				f"target={waypoint.tolist()}, actual={actual_ee_pos.tolist()}"
			)
			return False, actual_ee_pos, reason, max_waypoint_ee_error_m

	final_ee_pos, _ = ik_solver.compute_end_effector_pose(position_only=True)
	return True, np.array(final_ee_pos, dtype=np.float64), None, max_waypoint_ee_error_m


def _get_end_effector_pose_wxyz(ik_solver: KinematicsSolver) -> tuple[np.ndarray, np.ndarray]:
	ee_pos, ee_rot = ik_solver.compute_end_effector_pose()
	ee_pos = np.array(ee_pos, dtype=np.float64)
	if isinstance(ee_rot, np.ndarray) and ee_rot.ndim == 2:
		ee_quat = _rotmat_to_quat_wxyz(ee_rot)
	else:
		ee_quat = np.array(ee_rot, dtype=np.float64)
	norm = np.linalg.norm(ee_quat)
	if norm > 1e-12:
		ee_quat /= norm
	return ee_pos, ee_quat


def _update_target_transform(stage: Usd.Stage, target_prim_path: str, ee_pos: np.ndarray, ee_quat_wxyz: np.ndarray, obj_in_ee: np.ndarray) -> None:
	T_ee = _pose_to_matrix44(ee_pos, ee_quat_wxyz)
	T_obj_world = T_ee @ obj_in_ee
	new_pos = T_obj_world[:3, 3]
	new_quat = _rotmat_to_quat_wxyz(T_obj_world[:3, :3])
	_set_prim_pose_wxyz(stage, target_prim_path, new_pos, new_quat)


def _is_direction_unrelated_failure(reason: str | None) -> bool:
	if not reason:
		return False
	r = reason.upper()
	keywords = (
		"INVALID_START_STATE_SELF_COLLISION",
		"INVALID_START_STATE",
		"SELF_COLLISION",
		"IK FAILED",
		"IK GOAL DOF MISMATCH",
		"MISSING JOINT MAPPING",
		"NAN IN ROBOT JOINT POSITIONS",
		"ROBOT JOINT STATE IS NONE",
	)
	return any(k in r for k in keywords)


def _is_start_world_collision_failure(reason: str | None) -> bool:
	if not reason:
		return False
	r = reason.upper()
	return (
		"INVALID_START_STATE_WORLD_COLLISION" in r
		or "INVALID_START_STATE_SELF_COLLISION" in r
		or "START STATE IS COLLIDING WITH WORLD" in r
		or "START STATE IS IN SELF COLLISION" in r
		or "START STATE IS SELF COLLIDING" in r
		or "[STARTSTATECOLLISION]" in r
		or ("START=" in r and "COLLIDING WITH WORLD" in r)
		or ("START=" in r and "WORLD_COLLISION" in r)
		or ("START=" in r and "SELF_COLLISION" in r)
	)


def _normalized_or_fallback(vec: np.ndarray, fallback: tuple[float, float, float] = (0.0, 0.0, 1.0)) -> np.ndarray:
	arr = np.asarray(vec, dtype=np.float64).reshape(3)
	norm = float(np.linalg.norm(arr))
	if norm > 1e-9:
		return arr / norm
	fallback_arr = np.asarray(fallback, dtype=np.float64).reshape(3)
	fallback_norm = float(np.linalg.norm(fallback_arr))
	if fallback_norm > 1e-9:
		return fallback_arr / fallback_norm
	return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def main() -> None:
	if scene_json_path is None:
		raise RuntimeError("Scene JSON path could not be determined")
	if not scene_json_path.is_file():
		raise RuntimeError(f"Scene JSON not found: {scene_json_path}")
	if ARGS.base_usd is None:
		raise RuntimeError("Base USD not specified")
	
	with scene_json_path.open(encoding="utf-8") as f:
		scene_data = _load_json_loose(scene_json_path)
	
	target_object = scene_data.get("target_object", "")
	target_prim_path = scene_data.get("target_object_prim_path", f"{OBJECT_ROOT}/{target_object}")
	grasp_object_key = _extract_object_key(target_object)
	object_root = scene_data.get("object_root", OBJECT_ROOT)
	all_objects_data = scene_data.get("objects", [])
	objects_usda = scene_json_path.with_name("isaac_objects.usda")
	if not objects_usda.is_file():
		raise RuntimeError(f"Objects USDA not found: {objects_usda}")
	
	base_usd = Path(ARGS.base_usd).resolve()
	if not base_usd.is_file():
		raise RuntimeError(f"Base USD not found: {base_usd}")
	
	usd_context = omni.usd.get_context()
	if not usd_context.open_stage(str(base_usd)):
		raise RuntimeError("Failed to open stage")
	
	while usd_context.get_stage_loading_status()[2] > 0:
		simulation_app.update()
	
	_apply_viewport_camera(usd_context)
	stage = usd_context.get_stage()
	if stage is None:
		raise RuntimeError("Failed to get stage")
	
	_reload_objects_from_usda(stage, objects_usda, object_root, all_objects_data)
	
	target_prim = stage.GetPrimAtPath(target_prim_path)
	if not target_prim.IsValid():
		raise RuntimeError(f"Target object prim not found: {target_prim_path}")
	
	world = World(stage_units_in_meters=1.0)
	robot = world.scene.add(SingleArticulation(prim_path=ARGS.robot_prim_path, name="franka"))
	world.reset()
	world.play()
	_step(world, 30)
	
	ik_solver = KinematicsSolver(robot, end_effector_frame_name=ARGS.ee_frame)
	controller = robot.get_articulation_controller()
	initial_joint_positions = np.array(robot.get_joint_positions(), dtype=np.float64, copy=True)
	
	ignore_paths_common = [
		ARGS.robot_prim_path,
		ARGS.viewport1_camera,
		"/background",
		"/env/small_KLT",
		"/World/defaultGroundPlane",
		"/physicsScene",
		"/cameras",
	]
	ignore_paths_grasp = ignore_paths_common + [target_prim_path]
	ignore_paths_with_target = ignore_paths_common
	motion_gen = _create_motion_gen(stage, ARGS.robot_prim_path, ignore_paths_grasp)
	
	all_prim_paths = [obj["prim_path"] for obj in all_objects_data]
	initial_objects_snapshot = _snapshot_objects(stage, all_prim_paths)

	jitter_poses = []
	if ARGS.jitter:
		jitter_poses = _load_jitter_poses_from_scene(scene_json_path)
	
	metadata_jitter_local_rpy_deg = jitter_poses[0]["local_rpy_deg"] if jitter_poses else None
	# Get initial grasp pose metadata. Actual grasp execution happens inside each trial.
	grasp_pos, grasp_quat = _compute_grasp_pose_from_object(
		stage,
		target_prim_path,
		grasp_object_key,
		local_rpy_override_deg=metadata_jitter_local_rpy_deg,
	)
	
	# Load best_direction from the requested VLM aggregation output.
	vlm_ours_subdir = "vlm_ours"
	if ARGS.subset_mode == "fixed":
		vlm_ours_subdir = f"{vlm_ours_subdir}_fixed"
	elif ARGS.subset_mode == "random":
		vlm_ours_subdir = f"{vlm_ours_subdir}_random_seed{int(ARGS.random_seed)}"
	if ARGS.num_views is not None:
		vlm_ours_subdir = f"{vlm_ours_subdir}_vlm{int(ARGS.num_views)}"
	if ARGS.perfect_geometry:
		vlm_ours_subdir = f"{vlm_ours_subdir}_geoperfect"
	elif ARGS.ap_geometry_all:
		geo_suffix = f"geo{int(ARGS.ap_geometry_num_views)}"
		vlm_ours_subdir = f"{vlm_ours_subdir}_{geo_suffix}" if ARGS.num_views is not None else f"vlm_ours_{geo_suffix}"
	if ARGS.ap_only:
		vlm_ours_root = scene_json_path.parent / str(ARGS.ap_dir_name) / vlm_ours_subdir
	else:
		vlm_ours_root = scene_json_path.parent / vlm_ours_subdir
	vlm_ours_json = vlm_ours_root / "final_3d_direction.json"
	if not vlm_ours_json.is_file():
		print(f"[ERROR] vlm_ours result not found: {vlm_ours_json}", flush=True)
		simulation_app.close()
		return
	with vlm_ours_json.open(encoding="utf-8") as f:
		vlm_ours_data = json.load(f)
	direction_mode = _direction_mode_from_args(ARGS)
	direction_key = _direction_source_key(direction_mode)
	if direction_key not in vlm_ours_data:
		print(
			f"[ERROR] {direction_key} not found in {vlm_ours_json}. "
			"Run vlm_aggregate.py normally or with --add-ablation first.",
			flush=True,
		)
		simulation_app.close()
		return
	best_direction = np.array(vlm_ours_data[direction_key], dtype=np.float64)
	best_dir_norm = np.linalg.norm(best_direction)
	if best_dir_norm > 1e-6:
		best_direction = best_direction / best_dir_norm
	move_offset = best_direction * 0.15  # 15cm in best_direction
	print(f"[INFO] {direction_key} from {vlm_ours_json}: {best_direction.tolist()}", flush=True)
	print(f"[INFO] move_offset (15cm): {move_offset.tolist()}", flush=True)

	# Get current target pose
	target_pos, target_quat = _get_prim_pose_wxyz(stage, target_prim_path)
	print(f"[INFO] Target initial position: {target_pos}", flush=True)

	scene_num_int = int(ARGS.scene_num)
	dataset_name = Path(str(scene_info.get("dataset_root", "dataset"))).name if scene_info else scene_json_path.parent.parent.name
	output_group = _output_group_from_args(ARGS)
	output_path = WORKSPACE_ROOT / "experiment" / output_group / dataset_name / f"scene_{scene_num_int:03d}.json"
	output_path.parent.mkdir(parents=True, exist_ok=True)
	capture_method = _experiment_capture_method_from_output_path(output_path)
	capture_root = _experiment_capture_dir(WORKSPACE_ROOT, scene_json_path, output_path)
	capture_records = []
	capture_context = (
		_make_experiment_capture_context(
			stage,
			world,
			all_objects_data,
			target_prim_path,
			robot=robot,
			controller=controller,
			home_joint_positions=initial_joint_positions,
			fixed_bev_pose_json=scene_json_path.parent / "bev" / "pose.json",
			hide_prim_paths=[ARGS.robot_prim_path],
		)
		if ARGS.capture
		else None
	)

	vlm_sim_result = []
	open_space_destinations = _open_space_destinations()
	for dest_idx, dest in enumerate(open_space_destinations):
		if ARGS.capture and dest_idx > 0:
			capture_records.append({
				"destination_index": int(dest_idx - 1),
				"phase": "pre_reset",
				**_capture_experiment_bev(
					capture_context,
					capture_root,
					_experiment_capture_label("pre_reset", dest_idx - 1, capture_method),
					target_prim_path,
				),
			})
		trial_jitter_entry = jitter_poses[dest_idx % len(jitter_poses)] if jitter_poses else None
		trial_jitter_local_rpy_deg = trial_jitter_entry["local_rpy_deg"] if trial_jitter_entry else None
		trial_jitter_deg_used = trial_jitter_entry["jitter_deg"] if trial_jitter_entry else None
		trial_jitter_angle_index = trial_jitter_entry["index"] if trial_jitter_entry else None
		trial_jitter_payload = {
			"jitter_angle_index": int(trial_jitter_angle_index) if trial_jitter_angle_index is not None else None,
			"jitter_deg_used": trial_jitter_deg_used,
			"jitter_local_rpy_deg": trial_jitter_local_rpy_deg.tolist() if trial_jitter_local_rpy_deg is not None else None,
		}
		jitter_msg = f" jitter_index={trial_jitter_angle_index} jitter_deg={trial_jitter_deg_used}" if trial_jitter_entry is not None else ""
		print(f"  [Step {dest_idx+1}/{len(open_space_destinations)}] Destination: {dest}{jitter_msg}", flush=True)

		# Reset robot before objects are restored so the return motion cannot disturb the scene.
		_reset_robot_without_objects_then_reload(
			world=world,
			robot=robot,
			controller=controller,
			stage=stage,
			objects_usda=objects_usda,
			object_root=object_root,
			all_objects_data=all_objects_data,
			initial_joint_positions=initial_joint_positions,
		)
		# Plan directly to the grasp pose while keeping the target object in the collision world.
		_set_planning_world_for_grasp(motion_gen, stage, ARGS.robot_prim_path, ignore_paths_with_target)
		if ARGS.capture:
			capture_records.append({
				"destination_index": int(dest_idx),
				"phase": "pre_grasp",
				**_capture_experiment_bev(
					capture_context,
					capture_root,
					_experiment_capture_label("pre_grasp", dest_idx, capture_method),
					target_prim_path,
				),
			})

		target_prim_obj = stage.GetPrimAtPath(target_prim_path)
		if not target_prim_obj.IsValid():
			raise RuntimeError(f"Target prim not found for destination {dest_idx + 1}: {target_prim_path}")
		_set_rigidbody_kinematic(target_prim_obj, False)

		# --- 1. Move to grasp pose with target collision enabled. ---
		target_pos_before_grasp, target_quat_before_grasp = _get_prim_pose_wxyz(stage, target_prim_path)
		grasp_pos, grasp_quat = _compute_grasp_pose_from_object(
			stage,
			target_prim_path,
			grasp_object_key,
			local_rpy_override_deg=trial_jitter_local_rpy_deg,
		)
		_open_gripper(robot, controller)
		_step(world, GRIPPER_CLOSE_FRAMES + 1)
		grasp_ok, _, grasp_err = _move_pose_with_curobo(
			world=world,
			motion_gen=motion_gen,
			robot=robot,
			ik_solver=ik_solver,
			controller=controller,
			target_position=grasp_pos,
			target_orientation_wxyz=grasp_quat,
		)
		if not grasp_ok:
			print(f"    [FAIL] Grasp move failed: {grasp_err}", flush=True)
			vlm_sim_result.append({
				"dest_idx": dest_idx,
				"destination_index": int(dest_idx),
				"destination_xyz": dest.tolist(),
				**trial_jitter_payload,
				"ik_success": False,
				"move_success": False,
				"failure_reason": FAILURE_TYPE_1_GRASP_IK,
				"failure_detail": grasp_err,
				"objects_after": _snapshot_objects(stage, all_prim_paths),
			})
			continue

		# --- 2. Close gripper & make object kinematic ---
		_close_gripper(robot, controller)
		_step(world, GRIPPER_CLOSE_FRAMES + 1)
		empty_grasp, empty_grasp_detail = _gripper_empty_grasp_detail(robot)
		if empty_grasp:
			print(f"    [FAIL] Gripper did not actually grasp: {empty_grasp_detail}", flush=True)
			vlm_sim_result.append({
				"dest_idx": dest_idx,
				"destination_index": int(dest_idx),
				"destination_xyz": dest.tolist(),
				**trial_jitter_payload,
				"ik_success": False,
				"move_success": False,
				"failure_reason": FAILURE_TYPE_1_EMPTY_GRASP,
				"failure_detail": empty_grasp_detail,
				"objects_after": _snapshot_objects(stage, all_prim_paths),
			})
			continue
		target_pos_after_close, target_quat_after_close = _get_prim_pose_wxyz(stage, target_prim_path)
		target_disturbed, target_disturbance_detail = _target_pre_attach_disturbance_detail(
			target_pos_before_grasp,
			target_quat_before_grasp,
			target_pos_after_close,
			target_quat_after_close,
		)
		if target_disturbed:
			failure_detail = {
				"reason": "target moved or rotated before grasp attach",
				"gripper": empty_grasp_detail,
				"target": target_disturbance_detail,
			}
			print(f"    [FAIL] Target disturbed before grasp attach: {failure_detail}", flush=True)
			vlm_sim_result.append({
				"dest_idx": dest_idx,
				"destination_index": int(dest_idx),
				"destination_xyz": dest.tolist(),
				**trial_jitter_payload,
				"ik_success": False,
				"move_success": False,
				"failure_reason": FAILURE_TYPE_1_EMPTY_GRASP,
				"failure_detail": failure_detail,
				"objects_after": _snapshot_objects(stage, all_prim_paths),
			})
			continue

		if target_prim_obj.IsValid():
			_set_ccd_for_prim(target_prim_obj, False)
			_set_rigidbody_kinematic(target_prim_obj, True)

		# Compute object pose in EE frame
		ee_pos_init, ee_quat_init = _get_end_effector_pose_wxyz(ik_solver)
		obj_pos_init, obj_quat_init = _get_prim_pose_wxyz(stage, target_prim_path)
		obj_in_ee = np.linalg.inv(_pose_to_matrix44(ee_pos_init, ee_quat_init)) @ _pose_to_matrix44(obj_pos_init, obj_quat_init)

		# --- 3. Straight-line transition: move in best_direction ---
		contact_escape_direction = _normalized_or_fallback(move_offset)
		transition_target = ee_pos_init + move_offset
		print(
			f"    Straight transition start={_fmt_xyz(ee_pos_init)} offset={_fmt_xyz(move_offset)} target={_fmt_xyz(transition_target)}",
			flush=True,
		)
		straight_ok, straight_ee_pos, straight_err, straight_waypoint_max_ee_error_m = _move_pose_straight_line_ik(
			world=world,
			robot=robot,
			ik_solver=ik_solver,
			controller=controller,
			start_position=ee_pos_init,
			start_orientation_wxyz=ee_quat_init,
			target_position=transition_target,
			target_orientation_wxyz=ee_quat_init,
			num_waypoints=STRAIGHT_TRANSITION_WAYPOINTS,
			stage=stage,
			target_prim_path=target_prim_path,
			obj_in_ee=obj_in_ee,
		)
		if not straight_ok:
			print(f"    [FAIL] Straight transition failed: {straight_err}", flush=True)
			vlm_sim_result.append({
				"dest_idx": dest_idx,
				"destination_index": int(dest_idx),
				"destination_xyz": dest.tolist(),
				**trial_jitter_payload,
				"ik_success": True,
				"move_success": False,
				"failure_reason": FAILURE_TYPE_2_POST_GRASP_PLANNING,
				"failure_detail": straight_err,
				"straight_waypoint_max_ee_error_m": straight_waypoint_max_ee_error_m,
				"objects_after": _snapshot_objects(stage, all_prim_paths),
			})
			continue

		# Refresh ee pose after straight segment
		ee_pos_after_straight, ee_quat_after_straight = _get_end_effector_pose_wxyz(ik_solver)
		obj_pos_after_straight, obj_quat_after_straight = _get_prim_pose_wxyz(stage, target_prim_path)
		obj_in_ee = np.linalg.inv(_pose_to_matrix44(ee_pos_after_straight, ee_quat_after_straight)) @ _pose_to_matrix44(obj_pos_after_straight, obj_quat_after_straight)

		if ARGS.include_target:
			attach_ok, attach_reason = _attach_target_for_planning(
				motion_gen=motion_gen,
				stage=stage,
				robot=robot,
				robot_prim_path=ARGS.robot_prim_path,
				ignore_paths_with_target=ignore_paths_with_target,
				target_prim_path=target_prim_path,
			)
			if not attach_ok:
				print(f"    [FAIL] Attach target collision failed: {attach_reason}", flush=True)
				vlm_sim_result.append({
					"dest_idx": dest_idx,
					"destination_index": int(dest_idx),
					"destination_xyz": dest.tolist(),
					**trial_jitter_payload,
					"ik_success": False,
					"move_success": False,
					"failure_reason": FAILURE_TYPE_1_TARGET_ATTACH,
					"failure_detail": attach_reason,
					"objects_after": _snapshot_objects(stage, all_prim_paths),
				})
				continue

		# --- 4. Carry object to destination with curobo ---
		fetch_target = _ee_target_for_object_destination(
			ee_pos_after_straight,
			obj_pos_after_straight,
			dest,
		)
		print(
			f"    Fetch target for object destination={_fmt_xyz(dest)} ee_target={_fmt_xyz(fetch_target)}",
			flush=True,
		)
		open_ok, final_ee_pos, open_err = _move_pose_with_curobo(
			world, motion_gen, robot, ik_solver, controller,
			fetch_target, ee_quat_after_straight,
			stage=stage, target_prim_path=target_prim_path, obj_in_ee=obj_in_ee,
		)

		contact_escape_total_m = 0.0
		contact_escape_attempts = 0
		contact_escape_last_error = open_err
		next_contact_escape_m = CONTACT_ESCAPE_INITIAL_M
		contact_escape_retry_active = _is_start_world_collision_failure(open_err)
		contact_escape_aborted = False
		while (
			not open_ok
			and contact_escape_retry_active
			and contact_escape_total_m + next_contact_escape_m <= CONTACT_ESCAPE_MAX_M + 1e-9
		):
			contact_escape_attempts += 1
			contact_escape_total_m += next_contact_escape_m
			retry_reason = "Start collision" if contact_escape_attempts == 1 else "Post-escape planning failed"
			print(
				f"    [Retry] {retry_reason}; contact escape {next_contact_escape_m:.2f}m "
				f"(total={contact_escape_total_m:.2f}m)",
				flush=True,
			)
			try:
				motion_gen.detach_object_from_robot()
			except Exception as exc:
				carb.log_warn(f"Failed to detach target before contact escape retry: {exc}")

			current_ee_pos, current_ee_quat = _get_end_effector_pose_wxyz(ik_solver)
			current_obj_pos, current_obj_quat = _get_prim_pose_wxyz(stage, target_prim_path)
			current_obj_in_ee = np.linalg.inv(_pose_to_matrix44(current_ee_pos, current_ee_quat)) @ _pose_to_matrix44(current_obj_pos, current_obj_quat)
			escape_target = current_ee_pos + contact_escape_direction * next_contact_escape_m
			print(f"    Contact escape target={_fmt_xyz(escape_target)}", flush=True)
			escape_ok, _, escape_err, escape_max_ee_error_m = _move_pose_straight_line_ik(
				world=world,
				robot=robot,
				ik_solver=ik_solver,
				controller=controller,
				start_position=current_ee_pos,
				start_orientation_wxyz=current_ee_quat,
				target_position=escape_target,
				target_orientation_wxyz=current_ee_quat,
				num_waypoints=CONTACT_ESCAPE_WAYPOINTS,
				stage=stage,
				target_prim_path=target_prim_path,
				obj_in_ee=current_obj_in_ee,
			)
			straight_waypoint_max_ee_error_m = max(straight_waypoint_max_ee_error_m, escape_max_ee_error_m)
			if not escape_ok:
				contact_escape_last_error = f"contact escape failed after {contact_escape_total_m:.3f}m: {escape_err}"
				open_err = contact_escape_last_error
				contact_escape_aborted = True
				break

			ee_pos_after_straight, ee_quat_after_straight = _get_end_effector_pose_wxyz(ik_solver)
			obj_pos_after_straight, obj_quat_after_straight = _get_prim_pose_wxyz(stage, target_prim_path)
			obj_in_ee = np.linalg.inv(_pose_to_matrix44(ee_pos_after_straight, ee_quat_after_straight)) @ _pose_to_matrix44(obj_pos_after_straight, obj_quat_after_straight)
			if ARGS.include_target:
				attach_ok, attach_reason = _attach_target_for_planning(
					motion_gen=motion_gen,
					stage=stage,
					robot=robot,
					robot_prim_path=ARGS.robot_prim_path,
					ignore_paths_with_target=ignore_paths_with_target,
					target_prim_path=target_prim_path,
				)
				if not attach_ok:
					contact_escape_last_error = f"contact escape attach retry failed after {contact_escape_total_m:.3f}m: {attach_reason}"
					open_err = contact_escape_last_error
					contact_escape_aborted = True
					break

			fetch_target = _ee_target_for_object_destination(
				ee_pos_after_straight,
				obj_pos_after_straight,
				dest,
			)
			print(
				f"    Retry fetch target for object destination={_fmt_xyz(dest)} ee_target={_fmt_xyz(fetch_target)}",
				flush=True,
			)
			open_ok, final_ee_pos, open_err = _move_pose_with_curobo(
				world, motion_gen, robot, ik_solver, controller,
				fetch_target, ee_quat_after_straight,
				stage=stage, target_prim_path=target_prim_path, obj_in_ee=obj_in_ee,
			)
			contact_escape_last_error = open_err
			if not open_ok:
				print(f"    [Retry] Post-escape planning still failed: {contact_escape_last_error}", flush=True)
			next_contact_escape_m = CONTACT_ESCAPE_STEP_M
		if not open_ok and contact_escape_attempts > 0 and not contact_escape_aborted:
			open_err = (
				f"{contact_escape_last_error}; contact escape exhausted after "
				f"{contact_escape_total_m:.3f}m (max={CONTACT_ESCAPE_MAX_M:.3f}m)"
			)

		objects_after = _snapshot_objects(stage, all_prim_paths)
		if not open_ok:
			print(f"    [FAIL] Fetch move failed: {open_err}", flush=True)
			vlm_sim_result.append({
				"dest_idx": dest_idx,
				"destination_index": int(dest_idx),
				"destination_xyz": dest.tolist(),
				**trial_jitter_payload,
				"ik_success": True,
				"move_success": False,
				"failure_reason": FAILURE_TYPE_2_POST_GRASP_PLANNING,
				"failure_detail": open_err,
				"straight_waypoint_max_ee_error_m": straight_waypoint_max_ee_error_m,
				"contact_escape_attempts": contact_escape_attempts,
				"contact_escape_total_m": contact_escape_total_m,
				"contact_escape_max_m": CONTACT_ESCAPE_MAX_M,
				"objects_after": objects_after,
			})
		else:
			final_obj_pos, _ = _get_prim_pose_wxyz(stage, target_prim_path)
			ee_dist = float(np.linalg.norm(final_ee_pos - fetch_target))
			obj_dist = float(np.linalg.norm(final_obj_pos - dest))
			move_success = obj_dist <= MOVE_SUCCESS_POS_TOL_M
			print(
				f"    [{'OK' if move_success else 'PARTIAL'}] Fetch done, obj dist={obj_dist:.4f}m, "
				f"ee dist={ee_dist:.4f}m, ee={_fmt_xyz(final_ee_pos)}, obj={_fmt_xyz(final_obj_pos)}",
				flush=True,
			)
			print(f"    Straight waypoint max EE error={straight_waypoint_max_ee_error_m:.4f}m", flush=True)
			vlm_sim_result.append({
				"dest_idx": dest_idx,
				"destination_index": int(dest_idx),
				"destination_xyz": dest.tolist(),
				**trial_jitter_payload,
				"ik_success": True,
				"move_success": move_success,
				"failure_reason": None if move_success else FAILURE_TYPE_2_POST_GRASP_MOVE,
				"failure_detail": None if move_success else f"object_pos_error_m={obj_dist:.6f}, ee_pos_error_m={ee_dist:.6f}, tolerance_m={MOVE_SUCCESS_POS_TOL_M:.6f}",
				"ee_pos_error_m": ee_dist,
				"object_pos_error_m": obj_dist,
				"straight_waypoint_max_ee_error_m": straight_waypoint_max_ee_error_m,
				"contact_escape_attempts": contact_escape_attempts,
				"contact_escape_total_m": contact_escape_total_m,
				"contact_escape_max_m": CONTACT_ESCAPE_MAX_M,
				"fetch_target_xyz": fetch_target.tolist(),
				"final_object_xyz": final_obj_pos.tolist(),
				"final_ee_xyz": final_ee_pos.tolist(),
				"objects_after": objects_after,
			})
	
	if ARGS.capture and open_space_destinations:
		last_idx = len(open_space_destinations) - 1
		capture_records.append({
			"destination_index": int(last_idx),
			"phase": "pre_reset",
			**_capture_experiment_bev(
				capture_context,
				capture_root,
				_experiment_capture_label("pre_reset", last_idx, capture_method),
				target_prim_path,
			),
		})

	# Save result
	output_data = {
		"scene_json": str(scene_json_path),
		"target_object": target_object,
		"target_object_prim_path": target_prim_path,
		"include_target": bool(ARGS.include_target),
		"ap_only": bool(ARGS.ap_only),
		"ap_geometry_all": bool(ARGS.ap_geometry_all),
		"ap_geometry_num_views": int(ARGS.ap_geometry_num_views),
		"perfect_geometry": bool(ARGS.perfect_geometry),
		"num_views": int(ARGS.num_views) if ARGS.num_views is not None else None,
		"subset_mode": str(ARGS.subset_mode),
		"subset_random_seed": int(ARGS.random_seed) if ARGS.subset_mode == "random" else None,
		"vlm_only": bool(ARGS.vlm_only),
		"vlm_ours_result_dir": str(vlm_ours_root),
		"active_perception_dir_name": str(ARGS.ap_dir_name) if ARGS.ap_only else None,
		"ap_output_suffix": str(ARGS.ap_output_suffix) if ARGS.ap_only and ARGS.ap_output_suffix else None,
		"vlm_ours_direction_json": str(vlm_ours_json),
		"vlm_ours_geometry_source": vlm_ours_data.get("geometry_source"),
		"vlm_ours_geometry_indices": vlm_ours_data.get("geometry_indices"),
		"vlm_ours_geometry_num_views": vlm_ours_data.get("geometry_num_views"),
		"vlm_ours_geometry_missing_indices": vlm_ours_data.get("geometry_missing_indices"),
		"vlm_ours_perfect_geometry": vlm_ours_data.get("perfect_geometry"),
		"vlm_ours_perfect_geometry_metadata": vlm_ours_data.get("perfect_geometry_metadata"),
		"direction_mode": direction_mode,
		"direction_source_key": direction_key,
		"jitter_enabled": bool(ARGS.jitter),
		"jitter_selection_rule": "successful_angles[dest_idx % len(successful_angles)]" if ARGS.jitter else None,
		"jitter_angles_loaded": len(jitter_poses),
		"jitter_deg_used": [entry["jitter_deg"] for entry in jitter_poses] if ARGS.jitter else None,
		"jitter_local_rpy_deg": [entry["local_rpy_deg"].tolist() for entry in jitter_poses] if ARGS.jitter else None,
		"best_direction": best_direction.tolist(),
		"move_offset_m": move_offset.tolist(),
		"initial_grasp_position": grasp_pos.tolist(),
		"initial_grasp_orientation_wxyz": grasp_quat.tolist(),
		"target_initial_position": target_pos.tolist(),
		"initial_objects": initial_objects_snapshot,
		"capture_enabled": bool(ARGS.capture),
		"capture_dir": str(capture_root) if ARGS.capture else None,
		"capture_records": capture_records if ARGS.capture else [],
		"timings": TIMER.as_dict(),
		"sim_result": vlm_sim_result,
	}

	output_path.write_text(json.dumps(output_data, indent=2), encoding="utf-8")
	print(TIMER.report(), flush=True)
	print(f"[DONE] Saved ours result: {output_path}", flush=True)

	simulation_app.close()
	print(f"\n[DONE] Ours experiment completed", flush=True)


if __name__ == "__main__":
	try:
		main()
	except Exception as exc:
		carb.log_error(f"Experiment failed: {exc}")
		import traceback
		traceback.print_exc()
	finally:
		simulation_app.close()
