import argparse
import json
import math
import os
import pathlib
import random
import re
import shutil
import traceback
from pathlib import Path

import numpy as np
from isaacsim import SimulationApp


BASE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = BASE_DIR.parent
OBJ_DIR = str(BASE_DIR / "obj")
SCENE_INFO_PATH = BASE_DIR / "scenes/scene_info.json"
PREDEFINED_GRASP_POSE_PATH = BASE_DIR / "scenes/predefined_grasp_pose.json"

ROBOT_PRIM_PATH = "/Franka"
SCENE_CAMERA_PRIM_PATH = "/cameras/sceneCamera"
OBJECT_ROOT = "/objects"
YCB_SUBDIR_CANDIDATES = ["/Isaac/Props/YCB/Axis_Aligned"]

JSON_FILENAME = "isaac_objects_for_moveit.json"
USDA_FILENAME = "isaac_objects.usda"
SCENE_IMAGE_FILENAME = "sceneCamera.png"

SETTLE_POS_EPS = 0.0008
SETTLE_ROT_EPS_RAD = 0.004
SETTLE_STABLE_WINDOW_FRAMES = 90
SETTLE_MAX_SECONDS = 25.0
PER_OBJECT_SETTLE_MAX_SECONDS = 5.0
ROBOT_REMOVAL_CHECK_FRAMES = 240
ROBOT_REMOVAL_POS_EPS = 0.003
ROBOT_REMOVAL_ROT_EPS_RAD = math.radians(1.0)

def read_scene_info(scene_json_path: str | Path) -> dict:
    scene_json = Path(scene_json_path)
    if not scene_json.is_file():
        raise FileNotFoundError(f"Scene JSON not found: {scene_json}")
    text = scene_json.read_text(encoding="utf-8")
    text = re.sub(r",\s*([}\]])", r"\1", text)
    data = json.loads(text)
    return data


def _resolve_scene_entry(scene_data: dict, scene_key: str) -> dict:
	if scene_key in scene_data:
		return scene_data[scene_key]
	if scene_key.isdigit():
		normalized = f"{int(scene_key):02d}"
		if normalized in scene_data:
			return scene_data[normalized]
	available = [k for k in scene_data.keys() if k != "key"]
	raise KeyError(f"Scene '{scene_key}' not found in {SCENE_INFO_PATH}. Available: {available}")


def _resolve_repo_relative_path(path_value: str) -> Path:
	p = Path(path_value)
	if p.is_absolute():
		return p.resolve()
	if p.parts and p.parts[0] == BASE_DIR.name:
		return (WORKSPACE_ROOT / p).resolve()
	return (BASE_DIR / p).resolve()

def _parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Build robot-centric YCB clutter scene and save dataset files.")
	parser.add_argument(
		"--scene",
		type=str,
		default="01",
        help="Scene type identifier used to determine which USD to load and dataset subfolder to save under.",
    )
	parser.add_argument(
		"--obj",
		type=str,
		default="009",
		help="Object key (e.g. '009') to identify the YCB object to spawn as the target. Should be a substring of the object name in the YCB dataset.",
    )
	parser.add_argument(
		"--scene-num",
		type=str,
		default=None,
		help="Optional explicit dataset scene index to write, e.g. 000. Existing scene_NNN is replaced only after validation passes.",
	)
	parser.add_argument("--headless", action="store_true", help="Run without viewport.")
	parser.add_argument("--debug", action="store_true", help="Enable debug visualizations like guard cuboids.")
	parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility.")
	parser.add_argument(
		"--unsafe-direct-ik-fallback",
		action="store_true",
		help="Allow direct IK fallback without collision checking when CuRobo planning fails.",
	)
	return parser.parse_args()

ARGS = _parse_args()
scene_info_all = read_scene_info(SCENE_INFO_PATH)
scene_info = _resolve_scene_entry(scene_info_all, ARGS.scene)
OBJECT_KEY = ARGS.obj
SCENE_USD = scene_info.get("scene_usd")
DATASET_ROOT = scene_info.get("dataset_root")

TOTAL_OBJECTS = int(scene_info.get("total_objects", 15))
ADDITIONAL_OBJECTS = int(scene_info.get("additional_objects", TOTAL_OBJECTS - 1))
OBJECT_X_MIN = scene_info.get("object_x_min")
OBJECT_X_MAX = scene_info.get("object_x_max")
OBJECT_Y_MIN = scene_info.get("object_y_min")
OBJECT_Y_MAX = scene_info.get("object_y_max")
OBJECT_RZ_JITTER_DEG = scene_info.get("object_rz_jitter_deg")
Z_MIN = scene_info.get("z_min")
Z_MAX = scene_info.get("z_max")

ADDITIONAL_SPAWN_XY_MIN_RADIUS = scene_info.get("additional_spawn_xy_min_radius")
ADDITIONAL_SPAWN_XY_MAX_RADIUS = scene_info.get("additional_spawn_xy_max_radius")
ADDITIONAL_SPAWN_Z_MIN = scene_info.get("additional_spawn_z_min")
ADDITIONAL_SPAWN_Z_MAX = scene_info.get("additional_spawn_z_max")
OBJECT_LAYOUT = str(scene_info.get("object_layout", "random"))
RING_RADIUS_M = float(scene_info.get("ring_radius_m", 0.24))
RING_RADIUS_JITTER_M = float(scene_info.get("ring_radius_jitter_m", 0.0))
RING_ANGLE_OFFSET_DEG = float(scene_info.get("ring_angle_offset_deg", 0.0))
RING_ANGLE_JITTER_DEG = float(scene_info.get("ring_angle_jitter_deg", 0.0))
RING_SPAWN_Z_LIFT_M = float(scene_info.get("ring_spawn_z_lift_m", 0.03))
RING_ALIGN_YAW_TO_CENTER = bool(scene_info.get("ring_align_yaw_to_center", True))
RING_RANDOM_YAW_DEG = float(scene_info.get("ring_random_yaw_deg", 0.0))
RING_PREFERRED_OBJECT_KEYS = [str(k) for k in scene_info.get("ring_preferred_object_keys", [])]
RING_LAYDOWN_OBJECT_KEYS = {str(k) for k in scene_info.get("ring_laydown_object_keys", [])}
RING_LAYDOWN_RPY_OFFSET_DEG = np.asarray(
	scene_info.get("ring_laydown_rpy_offset_deg", [0.0, 90.0, 0.0]),
	dtype=np.float64,
)
RING_LAYDOWN_SPAWN_Z_LIFT_M = float(scene_info.get("ring_laydown_spawn_z_lift_m", RING_SPAWN_Z_LIFT_M))
GLASS_RANDOM_COUNT = int(scene_info.get("glass_random_count", 0))
GLASS_MATERIAL_COLOR = np.asarray(scene_info.get("glass_material_color", [0.55, 0.85, 1.0]), dtype=np.float64)
GLASS_MATERIAL_IOR = float(scene_info.get("glass_material_ior", 1.45))
GLASS_MATERIAL_DEPTH = float(scene_info.get("glass_material_depth", 0.35))
GLASS_MATERIAL_THIN_WALLED = bool(scene_info.get("glass_material_thin_walled", True))

simulation_app = SimulationApp({"headless": ARGS.headless})

import carb
import omni.client
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.examples.franka import KinematicsSolver

from curobo.geom.sdf.world import CollisionCheckerType
from curobo.geom.types import Cuboid, WorldConfig
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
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
	set_prim_transform,
)
from curobo.util_file import get_robot_configs_path, get_world_configs_path, join_path, load_yaml
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig

def _update_frames(count: int) -> None:
	for _ in range(count):
		simulation_app.update()

def _set_viewport_scene_camera(usd_context) -> None:
	if ARGS.headless:
		return
	try:
		from omni.kit.viewport.utility import get_active_viewport_window

		viewport_window = get_active_viewport_window(window_name="Viewport")
		if viewport_window is None:
			carb.log_warn("Viewport window named 'Viewport' was not found.")
			return

		stage = usd_context.get_stage()
		camera_prim = stage.GetPrimAtPath(SCENE_CAMERA_PRIM_PATH) if stage is not None else None
		if camera_prim is None or not camera_prim.IsValid():
			carb.log_warn(f"Scene camera prim not found: {SCENE_CAMERA_PRIM_PATH}")
			return

		viewport_window.viewport_api.camera_path = SCENE_CAMERA_PRIM_PATH
		carb.log_info(f"Viewport 1 camera set to: {SCENE_CAMERA_PRIM_PATH}")
	except Exception as exc:
		carb.log_warn(f"Failed to switch viewport camera: {exc}")


def _capture_scene_camera_image(usd_context, image_path: Path) -> bool:
	if ARGS.headless:
		carb.log_warn("Headless mode is enabled; skipping scene camera capture.")
		return False

	try:
		from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport_window

		viewport_window = get_active_viewport_window(window_name="Viewport")
		if viewport_window is None:
			carb.log_warn("Viewport window named 'Viewport' was not found; skipping scene camera capture.")
			return False

		stage = usd_context.get_stage()
		camera_prim = stage.GetPrimAtPath(SCENE_CAMERA_PRIM_PATH) if stage is not None else None
		if camera_prim is None or not camera_prim.IsValid():
			carb.log_warn(f"Scene camera prim not found: {SCENE_CAMERA_PRIM_PATH}; skipping capture.")
			return False

		viewport_window.viewport_api.camera_path = SCENE_CAMERA_PRIM_PATH
		_update_frames(2)

		capture_viewport_to_file(viewport_window.viewport_api, str(image_path))
		for _ in range(120):
			if image_path.exists():
				break
			_update_frames(1)

		if image_path.exists():
			carb.log_info(f"Saved scene camera image: {image_path}")
			return True

		carb.log_warn(f"Scene camera capture did not produce file in time: {image_path}")
		return False
	except Exception as exc:
		carb.log_warn(f"Failed to capture scene camera image: {exc}")
		return False


def _join_url(a: str, b: str) -> str:
	return a.rstrip("/") + "/" + b.lstrip("/")


def _list_usd_files(folder_url: str) -> list[str]:
	result, entries = omni.client.list(folder_url)
	if result != omni.client.Result.OK:
		return []
	usd_files = []
	for e in entries:
		name = e.relative_path
		if name.startswith("."):
			continue
		if name.lower().endswith((".usd", ".usda", ".usdc")):
			usd_files.append(_join_url(folder_url, name))
	return sorted(usd_files)


def _get_isaac_assets_root() -> str:
	try:
		from isaacsim.storage.native import get_assets_root_path

		root = get_assets_root_path()
	except Exception:
		from omni.isaac.core.utils.nucleus import get_assets_root_path

		root = get_assets_root_path()
	if not root:
		raise RuntimeError("Failed to resolve Isaac Sim assets root.")
	return root


def _find_ycb_assets() -> tuple[list[str], str]:
	root = _get_isaac_assets_root()
	tried = []
	for subdir in YCB_SUBDIR_CANDIDATES:
		folder = _join_url(root, subdir)
		tried.append(folder)
		files = _list_usd_files(folder)
		if files:
			return files, folder
	raise RuntimeError("YCB assets not found. Checked: " + " | ".join(tried))


def _find_object_asset(asset_paths: list[str]) -> str:
	for p in asset_paths:
		name = Path(p).stem.lower()
		if OBJECT_KEY in name:
			return p
	for p in asset_paths:
		name = Path(p).stem.lower()
		if "mustard" in name:
			return p
	raise RuntimeError("Could not find target object asset in YCB folder.")


def _sanitize_name(path_or_name: str) -> str:
	base = Path(path_or_name).stem
	clean = re.sub(r"[^A-Za-z0-9_]+", "_", base)
	if not clean:
		clean = "object"
	if clean[0].isdigit():
		clean = "obj_" + clean
	return clean


def _ensure_xform(stage: Usd.Stage, path: str) -> None:
	prim = stage.GetPrimAtPath(path)
	if not prim.IsValid():
		UsdGeom.Xform.Define(stage, path)


def _clear_children(stage: Usd.Stage, root_path: str) -> None:
	root = stage.GetPrimAtPath(root_path)
	if not root.IsValid():
		return
	for child in list(root.GetChildren()):
		stage.RemovePrim(child.GetPath())


def _ensure_physics_scene(stage: Usd.Stage) -> None:
	for prim in stage.Traverse():
		if prim.IsA(UsdPhysics.Scene):
			return
	UsdPhysics.Scene.Define(stage, "/physicsScene")


def _set_prim_transform(prim: Usd.Prim, translate_xyz: tuple[float, float, float], rotate_xyz_deg: tuple[float, float, float]) -> None:
	xform = UsdGeom.Xformable(prim)
	xform.ClearXformOpOrder()
	t_op = xform.AddTranslateOp()
	r_op = xform.AddRotateXYZOp()
	t_op.Set(Gf.Vec3d(*translate_xyz))
	r_op.Set(Gf.Vec3f(*rotate_xyz_deg))


def _apply_physics_to_object(object_prim: Usd.Prim) -> None:
	if not object_prim.IsValid():
		return
	if not object_prim.HasAPI(UsdPhysics.RigidBodyAPI):
		UsdPhysics.RigidBodyAPI.Apply(object_prim)
	rb_api = UsdPhysics.RigidBodyAPI(object_prim)
	rb_api.CreateRigidBodyEnabledAttr(True)

	for prim in Usd.PrimRange(object_prim):
		if not prim.IsA(UsdGeom.Mesh):
			continue
		if not prim.HasAPI(UsdPhysics.CollisionAPI):
			UsdPhysics.CollisionAPI.Apply(prim)
		UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(True)
		if not prim.HasAPI(UsdPhysics.MeshCollisionAPI):
			UsdPhysics.MeshCollisionAPI.Apply(prim)
		UsdPhysics.MeshCollisionAPI(prim).CreateApproximationAttr("convexHull")


def _set_collision_enabled_recursive(prim: Usd.Prim, enabled: bool) -> int:
	if not prim.IsValid():
		return 0
	changed = 0
	for child in Usd.PrimRange(prim):
		if not child.HasAPI(UsdPhysics.CollisionAPI):
			continue
		collision_api = UsdPhysics.CollisionAPI(child)
		attr = collision_api.GetCollisionEnabledAttr()
		if not attr or not attr.IsValid():
			attr = collision_api.CreateCollisionEnabledAttr()
		attr.Set(bool(enabled))
		changed += 1
	return changed


def _set_prim_pose_wxyz(stage: Usd.Stage, prim_path: str, pos: list[float], quat_wxyz: list[float]) -> None:
	prim = stage.GetPrimAtPath(prim_path)
	if not prim.IsValid():
		return
	xform = UsdGeom.Xformable(prim)
	xform.ClearXformOpOrder()
	t_op = xform.AddTranslateOp()
	q_op = xform.AddOrientOp()
	t_op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
	q_attr_type = q_op.GetAttr().GetTypeName()
	if q_attr_type == Sdf.ValueTypeNames.Quatd:
		quat_value = Gf.Quatd(float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
	else:
		quat_value = Gf.Quatf(float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
	q_op.Set(quat_value)


def _zero_rigidbody_velocity(prim: Usd.Prim) -> None:
	if not prim.IsValid():
		return
	for attr_name in ("physics:velocity", "physics:angularVelocity"):
		attr = prim.GetAttribute(attr_name)
		if attr and attr.IsValid():
			attr.Set(Gf.Vec3f(0.0, 0.0, 0.0))


def _matrix_translation(m: Gf.Matrix4d) -> list[float]:
	t = m.ExtractTranslation()
	return [float(t[0]), float(t[1]), float(t[2])]


def _matrix_quat_xyzw(m: Gf.Matrix4d) -> list[float]:
	q = m.ExtractRotation().GetQuat()
	imag = q.GetImaginary()
	return [float(imag[0]), float(imag[1]), float(imag[2]), float(q.GetReal())]


def _matrix_quat_wxyz(m: Gf.Matrix4d) -> list[float]:
	q = m.ExtractRotation().GetQuat()
	imag = q.GetImaginary()
	return [float(q.GetReal()), float(imag[0]), float(imag[1]), float(imag[2])]


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
	w1, x1, y1, z1 = q1
	w2, x2, y2, z2 = q2
	return np.array(
		[
			w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
			w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
			w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
			w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
		],
		dtype=np.float64,
	)


def _quat_to_rotmat_wxyz(q: np.ndarray) -> np.ndarray:
	w, x, y, z = q
	return np.array(
		[
			[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
			[2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
			[2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
		],
		dtype=np.float64,
	)


def _load_json_loose(path: pathlib.Path) -> dict:
	text = path.read_text(encoding="utf-8")
	# Allow trailing commas in hand-edited json files.
	text = re.sub(r",\s*([}\]])", r"\1", text)
	return json.loads(text)


def _extract_object_key(value: str) -> str:
	m = re.search(r"(\d{3})", value or "")
	if m:
		return m.group(1)
	return (value or "").strip()


def _asset_object_key(asset_path: str) -> str:
	return _extract_object_key(Path(asset_path).stem)


def _select_preferred_ring_assets(
	all_assets: list[str],
	target_asset: str,
	count: int,
	preferred_keys: list[str],
) -> list[str]:
	"""Select ring objects, prioritizing semantically risky YCB keys when available."""
	selected: list[str] = []
	used = {target_asset}
	assets_by_key: dict[str, list[str]] = {}
	for asset in all_assets:
		if asset == target_asset:
			continue
		assets_by_key.setdefault(_asset_object_key(asset), []).append(asset)

	for key in preferred_keys:
		if len(selected) >= count:
			break
		for asset in assets_by_key.get(str(key), []):
			if asset in used:
				continue
			selected.append(asset)
			used.add(asset)
			break

	remaining = [asset for asset in all_assets if asset not in used]
	random.shuffle(remaining)
	selected.extend(remaining[: max(0, count - len(selected))])
	return selected[:count]


def _select_quiet_spawn_pose_for_ring(object_key: str) -> tuple[float, np.ndarray]:
	# Only target objects have curated spawn poses in this project. Use them when
	# available, otherwise fall back quietly to a stable tabletop pose.
	if object_key in {"006", "008", "009", "010"}:
		return _select_predefined_spawn_pose(object_key)
	default_entry = _default_predefined_pose_entry()
	return float(default_entry["location_z"]), np.asarray(default_entry["rotation_deg"], dtype=np.float64)


def _ring_laydown_offset_deg(object_key: str) -> np.ndarray | None:
	if object_key not in RING_LAYDOWN_OBJECT_KEYS:
		return None
	offset = np.asarray(RING_LAYDOWN_RPY_OFFSET_DEG, dtype=np.float64).reshape(-1)
	if offset.shape[0] != 3:
		carb.log_warn(
			f"Invalid ring_laydown_rpy_offset_deg={RING_LAYDOWN_RPY_OFFSET_DEG}; "
			"using [0, 90, 0]."
		)
		offset = np.asarray([0.0, 90.0, 0.0], dtype=np.float64)
	return offset


def _compute_circular_ring_spawn_pose(
	asset_path: str,
	slot_index: int,
	slot_count: int,
	center_x: float,
	center_y: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
	if slot_count <= 0:
		raise ValueError("slot_count must be positive")
	theta = math.radians(RING_ANGLE_OFFSET_DEG) + 2.0 * math.pi * (slot_index / float(slot_count))
	if RING_ANGLE_JITTER_DEG > 0.0:
		theta += math.radians(random.uniform(-RING_ANGLE_JITTER_DEG, RING_ANGLE_JITTER_DEG))
	radius = RING_RADIUS_M
	if RING_RADIUS_JITTER_M > 0.0:
		radius += random.uniform(-RING_RADIUS_JITTER_M, RING_RADIUS_JITTER_M)

	ox = center_x + radius * math.cos(theta)
	oy = center_y + radius * math.sin(theta)
	object_key = _asset_object_key(asset_path)
	base_z, base_rot_deg = _select_quiet_spawn_pose_for_ring(object_key)
	laydown_offset_deg = _ring_laydown_offset_deg(object_key)
	oz = base_z + (RING_LAYDOWN_SPAWN_Z_LIFT_M if laydown_offset_deg is not None else RING_SPAWN_Z_LIFT_M)

	rx = float(base_rot_deg[0])
	ry = float(base_rot_deg[1])
	if RING_ALIGN_YAW_TO_CENTER:
		# Face each object roughly toward the target so the circle is visually regular.
		rz = math.degrees(math.atan2(center_y - oy, center_x - ox))
	elif RING_RANDOM_YAW_DEG > 0.0:
		rz = random.uniform(-RING_RANDOM_YAW_DEG, RING_RANDOM_YAW_DEG)
	else:
		rz = float(base_rot_deg[2])
	if laydown_offset_deg is not None:
		rx += float(laydown_offset_deg[0])
		ry += float(laydown_offset_deg[1])
		rz += float(laydown_offset_deg[2])
	return (float(ox), float(oy), float(oz)), (float(rx), float(ry), float(rz))


def _default_predefined_pose_entry() -> dict:
	return {
		"local_offset_m": [0.0, -0.095, 0.0],
		"local_rpy_deg": [-90.0, 0.0, 0.0],
		"location_z": 0.11,
		"rotation_deg": [-90.0, 0.0, 180.0],
	}


def _select_predefined_pose_entry(object_key: str) -> dict:
	default_pose = _default_predefined_pose_entry()
	if not PREDEFINED_GRASP_POSE_PATH.is_file():
		carb.log_warn(f"Predefined grasp file not found: {PREDEFINED_GRASP_POSE_PATH}. Using defaults.")
		return default_pose

	try:
		data = _load_json_loose(PREDEFINED_GRASP_POSE_PATH)
	except Exception as exc:
		carb.log_warn(f"Failed to parse predefined grasp file: {exc}. Using defaults.")
		return default_pose

	keys = [str(k) for k in data.get("key", [])]
	if object_key not in keys:
		carb.log_warn(f"object_key '{object_key}' not in predefined key list {keys}. Using defaults.")
		return default_pose

	poses = data.get(object_key, [])
	if not isinstance(poses, list) or not poses:
		carb.log_warn(f"No predefined grasp poses for key '{object_key}'. Using defaults.")
		return default_pose

	selected = random.choice(poses)
	if not isinstance(selected, dict):
		carb.log_warn(f"Invalid predefined pose type for key '{object_key}'. Using defaults.")
		return default_pose
	return selected


def _select_predefined_grasp_pose(object_key: str, selected_pose: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
	default_offset = np.asarray((0.0, -0.095, 0.0), dtype=np.float64)
	default_rpy = np.asarray((-90.0, 0.0, 0.0), dtype=np.float64)
	selected = selected_pose if selected_pose is not None else _select_predefined_pose_entry(object_key)
	local_offset = selected.get("local_offset_m", [0.0, -0.095, 0.0])
	local_rpy = selected.get("local_rpy_deg", [-90.0, 0.0, 0.0])
	if len(local_offset) != 3 or len(local_rpy) != 3:
		carb.log_warn(f"Invalid predefined grasp pose format for key '{object_key}'. Using defaults.")
		return default_offset, default_rpy

	carb.log_info(
		f"Using predefined grasp pose for key '{object_key}': offset={local_offset}, rpy_deg={local_rpy}"
	)
	return np.asarray(local_offset, dtype=np.float64), np.asarray(local_rpy, dtype=np.float64)


def _select_predefined_spawn_pose(object_key: str, selected_pose: dict | None = None) -> tuple[float, np.ndarray]:
	default_z = 0.11
	default_rotation = np.asarray((-90.0, 0.0, 180.0), dtype=np.float64)
	selected = selected_pose if selected_pose is not None else _select_predefined_pose_entry(object_key)

	location_z = selected.get("location_z", default_z)
	rotation_deg = selected.get("rotation_deg", list(default_rotation))

	try:
		location_z = float(location_z)
	except Exception:
		carb.log_warn(f"Invalid location_z for key '{object_key}'. Using default {default_z}.")
		location_z = default_z

	if not isinstance(rotation_deg, (list, tuple)) or len(rotation_deg) != 3:
		carb.log_warn(f"Invalid rotation_deg for key '{object_key}'. Using defaults.")
		return location_z, default_rotation

	return location_z, np.asarray(rotation_deg, dtype=np.float64)


def _compute_grasp_pose_from_object(
	stage: Usd.Stage, object_prim_path: str, object_key: str, selected_pose: dict | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	obj_prim = stage.GetPrimAtPath(object_prim_path)
	if not obj_prim.IsValid():
		raise RuntimeError(f"Invalid object prim path: {object_prim_path}")

	obj_m = omni.usd.get_world_transform_matrix(obj_prim)
	obj_q = np.asarray(_matrix_quat_wxyz(obj_m), dtype=np.float64)
	obj_q = obj_q / np.linalg.norm(obj_q)

	grasp_local_offset_m, grasp_local_rpy_deg = _select_predefined_grasp_pose(object_key, selected_pose=selected_pose)
	local_offset = Gf.Vec3d(*grasp_local_offset_m)
	grasp_world = np.asarray(obj_m.Transform(local_offset), dtype=np.float64)

	grasp_local_q = np.asarray(
		euler_angles_to_quat(np.deg2rad(grasp_local_rpy_deg)),
		dtype=np.float64,
	)
	grasp_local_q = grasp_local_q / np.linalg.norm(grasp_local_q)

	grasp_world_q = _quat_mul_wxyz(obj_q, grasp_local_q)
	grasp_world_q = grasp_world_q / np.linalg.norm(grasp_world_q)

	rot = _quat_to_rotmat_wxyz(grasp_world_q)
	approach_world = rot @ np.array([0.0, 1.0, 0.0], dtype=np.float64)
	return grasp_world, grasp_world_q, approach_world


def _quat_angle_rad(q1: list[float], q2: list[float]) -> float:
	n1 = math.sqrt(sum(v * v for v in q1))
	n2 = math.sqrt(sum(v * v for v in q2))
	if n1 < 1e-12 or n2 < 1e-12:
		return 0.0
	q1n = [v / n1 for v in q1]
	q2n = [v / n2 for v in q2]
	dot = abs(sum(a * b for a, b in zip(q1n, q2n)))
	dot = max(-1.0, min(1.0, dot))
	return 2.0 * math.acos(dot)


def _pose_snapshot(stage: Usd.Stage, prim_paths: list[str]) -> dict[str, dict[str, list[float]]]:
	snap = {}
	for path in prim_paths:
		prim = stage.GetPrimAtPath(path)
		if not prim.IsValid():
			continue
		m = omni.usd.get_world_transform_matrix(prim)
		snap[path] = {"t": _matrix_translation(m), "q": _matrix_quat_wxyz(m)}
	return snap


def _pose_delta(prev: dict[str, dict[str, list[float]]], curr: dict[str, dict[str, list[float]]]) -> tuple[float, float]:
	max_pos = 0.0
	max_rot = 0.0
	for path, c in curr.items():
		if path not in prev:
			continue
		p = prev[path]
		dt = math.sqrt(sum((c["t"][i] - p["t"][i]) ** 2 for i in range(3)))
		dr = _quat_angle_rad(p["q"], c["q"])
		max_pos = max(max_pos, dt)
		max_rot = max(max_rot, dr)
	return max_pos, max_rot


def _pose_delta_details(
	prev: dict[str, dict[str, list[float]]],
	curr: dict[str, dict[str, list[float]]],
) -> list[tuple[str, float, float]]:
	details = []
	for path, p in prev.items():
		if path not in curr:
			details.append((path, float("inf"), float("inf")))
			continue
		c = curr[path]
		dt = math.sqrt(sum((c["t"][i] - p["t"][i]) ** 2 for i in range(3)))
		dr = _quat_angle_rad(p["q"], c["q"])
		details.append((path, dt, dr))
	return details


def _restore_pose_snapshot(stage: Usd.Stage, snapshot: dict[str, dict[str, list[float]]]) -> None:
	for prim_path, pose in snapshot.items():
		_set_prim_pose_wxyz(stage, prim_path, pose["t"], pose["q"])


def _restore_circular_ring_xy_slots(stage: Usd.Stage, ring_slot_xy: dict[str, tuple[float, float]]) -> None:
	for prim_path, xy in ring_slot_xy.items():
		prim = stage.GetPrimAtPath(prim_path)
		if not prim.IsValid():
			continue
		m = omni.usd.get_world_transform_matrix(prim)
		pos = _matrix_translation(m)
		quat_wxyz = _matrix_quat_wxyz(m)
		pos[0] = float(xy[0])
		pos[1] = float(xy[1])
		_set_prim_pose_wxyz(stage, prim_path, pos, quat_wxyz)
		_zero_rigidbody_velocity(prim)


def _validate_objects_stable_after_robot_removal(world: World, stage: Usd.Stage, object_paths: list[str]) -> bool:
	before = _pose_snapshot(stage, object_paths)
	if len(before) != len(object_paths):
		missing = sorted(set(object_paths) - set(before.keys()))
		carb.log_error(f"Robot-removal validation failed: missing object prims before check: {missing}")
		return False

	robot_prim = stage.GetPrimAtPath(ROBOT_PRIM_PATH)
	if robot_prim.IsValid():
		disabled_count = _set_collision_enabled_recursive(robot_prim, False)
		try:
			UsdGeom.Imageable(robot_prim).MakeInvisible()
		except Exception:
			pass
		carb.log_info(
			"Disabled robot collisions for stability validation "
			f"instead of removing the articulation prim: {ROBOT_PRIM_PATH}, collisions={disabled_count}"
		)
	else:
		carb.log_warn(f"Robot prim not found during stability validation: {ROBOT_PRIM_PATH}")

	max_pos_seen = 0.0
	max_rot_seen = 0.0
	worst_details = []
	for frame in range(ROBOT_REMOVAL_CHECK_FRAMES):
		world.step(render=not ARGS.headless)
		curr = _pose_snapshot(stage, object_paths)
		details = _pose_delta_details(before, curr)
		frame_max_pos = max((item[1] for item in details), default=0.0)
		frame_max_rot = max((item[2] for item in details), default=0.0)
		if frame_max_pos > max_pos_seen or frame_max_rot > max_rot_seen:
			worst_details = details
		max_pos_seen = max(max_pos_seen, frame_max_pos)
		max_rot_seen = max(max_rot_seen, frame_max_rot)
		if frame % 60 == 0:
			carb.log_info(
				f"[RobotRemovalCheck] frame={frame}, max_pos_from_saved={frame_max_pos:.6f}, "
				f"max_rot_from_saved={math.degrees(frame_max_rot):.3f}deg"
			)

	final = _pose_snapshot(stage, object_paths)
	final_moved = [
		(path, dt, dr)
		for path, dt, dr in _pose_delta_details(before, final)
		if dt > ROBOT_REMOVAL_POS_EPS or dr > ROBOT_REMOVAL_ROT_EPS_RAD
	]
	worst_moved = [
		(path, dt, dr)
		for path, dt, dr in worst_details
		if dt > ROBOT_REMOVAL_POS_EPS or dr > ROBOT_REMOVAL_ROT_EPS_RAD
	]
	if final_moved or max_pos_seen > ROBOT_REMOVAL_POS_EPS or max_rot_seen > ROBOT_REMOVAL_ROT_EPS_RAD:
		carb.log_error(
			"Scene validation failed: objects moved after removing robot. "
			f"max_pos_seen={max_pos_seen:.6f}m, max_rot_seen={math.degrees(max_rot_seen):.3f}deg. "
			"Skipping save."
		)
		moved = final_moved if final_moved else worst_moved
		for obj_path, pos_diff, rot_diff in sorted(moved, key=lambda item: item[1], reverse=True)[:8]:
			carb.log_error(
				f"  moved: {obj_path}, pos={pos_diff:.6f}m, rot={math.degrees(rot_diff):.3f}deg"
			)
		return False

	_restore_pose_snapshot(stage, before)
	carb.log_info(
		f"Robot-removal validation passed: max_pos_seen={max_pos_seen:.6f}m, "
		f"max_rot_seen={math.degrees(max_rot_seen):.3f}deg. "
		"Restored object poses to the pre-check snapshot for saving."
	)
	return True


def _wait_until_settled(world: World, stage: Usd.Stage, prim_paths: list[str], max_seconds: float, label: str) -> None:
	fps_assume = 60.0
	max_frames = int(max_seconds * fps_assume)
	stable_count = 0
	prev = _pose_snapshot(stage, prim_paths)
	for frame in range(max_frames):
		world.step(render=not ARGS.headless)
		curr = _pose_snapshot(stage, prim_paths)
		max_pos, max_rot = _pose_delta(prev, curr)
		prev = curr

		if max_pos < SETTLE_POS_EPS and max_rot < SETTLE_ROT_EPS_RAD:
			stable_count += 1
		else:
			stable_count = 0

		if frame % 120 == 0:
			carb.log_info(
				f"[Settle:{label}] frame={frame}, max_pos_delta={max_pos:.6f}, max_rot_delta={max_rot:.6f}, stable_count={stable_count}"
			)

		if stable_count >= SETTLE_STABLE_WINDOW_FRAMES:
			carb.log_info(f"[Settle:{label}] stable")
			return

	carb.log_warn(f"[Settle:{label}] timeout; continuing")


def _get_next_dataset_index(dataset_root: Path) -> int:
	if not dataset_root.exists():
		return 0
	max_idx = -1
	for child in dataset_root.iterdir():
		if not child.is_dir():
			continue
		match = re.fullmatch(r"scene_(\d+)", child.name)
		if match:
			max_idx = max(max_idx, int(match.group(1)))
	return max_idx + 1


class SceneValidationError(RuntimeError):
	pass


def _scene_dir_for_args(dataset_root: Path) -> Path | None:
	if ARGS.scene_num is None:
		return None
	try:
		scene_idx = int(ARGS.scene_num)
	except Exception as exc:
		raise ValueError(f"Invalid --scene-num value: {ARGS.scene_num}") from exc
	return dataset_root / f"scene_{scene_idx:03d}"


def _cleanup_scene_dir_for_failed_validation(dataset_root: Path) -> None:
	scene_dir = _scene_dir_for_args(dataset_root)
	if scene_dir is not None and scene_dir.exists():
		shutil.rmtree(scene_dir)
		carb.log_warn(f"Removed stale scene folder after validation failure: {scene_dir}")


def _abort_scene_save(dataset_root: Path, message: str) -> None:
	_cleanup_scene_dir_for_failed_validation(dataset_root)
	raise SceneValidationError(message)


def _create_dataset_paths(dataset_root: str) -> tuple[Path, Path, Path]:
	root = Path(dataset_root)
	scene_dir = _scene_dir_for_args(root)
	if scene_dir is None:
		idx = _get_next_dataset_index(root)
		scene_dir = root / f"scene_{idx:03d}"
	if scene_dir.exists():
		shutil.rmtree(scene_dir)
	scene_dir.mkdir(parents=True, exist_ok=False)
	return scene_dir, scene_dir / JSON_FILENAME, scene_dir / USDA_FILENAME


def _save_objects_json(
	stage: Usd.Stage,
	object_paths: list[str],
	spawned_assets: dict[str, str],
	save_path: Path,
	target_object_key: str = "",
	layout_metadata: dict | None = None,
	object_metadata: dict[str, dict] | None = None,
) -> None:
	objects = []
	object_metadata = object_metadata or {}
	for path in object_paths:
		prim = stage.GetPrimAtPath(path)
		if not prim.IsValid():
			continue
		m = omni.usd.get_world_transform_matrix(prim)
		mesh_name = prim.GetName().replace("obj_", "")
		mesh_path = os.path.join(OBJ_DIR, f"{mesh_name}.obj")
		obj_data = {
			"id": prim.GetName(),
			"prim_path": path,
			"usd_asset_path": spawned_assets.get(path),
			"frame_id": "world",
			"translation_xyz": _matrix_translation(m),
			"rotation_xyzw": _matrix_quat_xyzw(m),
			"moveit_mesh_path": mesh_path,
			"note": "Fill moveit_mesh_path later.",
		}
		obj_data.update(object_metadata.get(path, {}))
		objects.append(obj_data)

	target_object = ""
	target_object_prim_path = ""
	if target_object_key:
		for obj in objects:
			if target_object_key in obj["id"]:
				target_object = obj["id"]
				target_object_prim_path = obj["prim_path"]
				break
	if not target_object and objects:
		target_object = objects[0]["id"]
		target_object_prim_path = objects[0]["prim_path"]

	data = {
		"target_object": target_object,
		"target_object_prim_path": target_object_prim_path,
		"object_root": OBJECT_ROOT,
		"num_objects": len(objects),
		"objects": objects,
	}
	high_risk_objects = [obj for obj in objects if bool(obj.get("high_risk", False))]
	if high_risk_objects:
		data["high_risk_object_prim_paths"] = [obj["prim_path"] for obj in high_risk_objects]
		data["high_risk_object_ids"] = [obj["id"] for obj in high_risk_objects]
		data["high_risk_object_materials"] = {
			obj["prim_path"]: obj.get("material", obj.get("risk_material", "unknown"))
			for obj in high_risk_objects
		}
	if layout_metadata:
		data["layout_metadata"] = layout_metadata
	save_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
	carb.log_info(f"Saved JSON: {save_path}")


def _save_objects_usda(stage: Usd.Stage, object_paths: list[str], save_path: Path) -> None:
	objects_prim = stage.GetPrimAtPath(OBJECT_ROOT)
	if not objects_prim.IsValid():
		raise RuntimeError(f"Missing object root: {OBJECT_ROOT}")

	dst_stage = Usd.Stage.CreateNew(str(save_path))
	dst_stage.SetDefaultPrim(dst_stage.DefinePrim(OBJECT_ROOT, "Xform"))

	src_layer = stage.GetRootLayer()
	dst_layer = dst_stage.GetRootLayer()
	for path in object_paths:
		Sdf.CopySpec(src_layer, path, dst_layer, path)
	dst_layer.Save()
	carb.log_info(f"Saved USDA: {save_path}")


def _open_gripper(robot: SingleArticulation, controller) -> None:
	q = robot.get_joint_positions()
	if q is None:
		return
	q = np.array(q, dtype=np.float64, copy=True)
	finger_ids = [i for i, name in enumerate(robot.dof_names) if "finger" in name.lower()]
	for idx in finger_ids:
		q[idx] = 0.04
	controller.apply_action(ArticulationAction(joint_positions=q))


def _close_gripper(robot: SingleArticulation, controller) -> None:
	q = robot.get_joint_positions()
	if q is None:
		return
	q = np.array(q, dtype=np.float64, copy=True)
	finger_ids = [i for i, name in enumerate(robot.dof_names) if "finger" in name.lower()]
	for idx in finger_ids:
		q[idx] = 0.0
	controller.apply_action(ArticulationAction(joint_positions=q))


def _spawn_object(
	stage: Usd.Stage,
	prim_path: str,
	asset_path: str,
	xyz: tuple[float, float, float],
	rpy_deg: tuple[float, float, float],
) -> None:
	prim = stage.DefinePrim(prim_path, "Xform")
	prim.GetReferences().AddReference(asset_path)
	_update_frames(1)
	_set_prim_transform(prim, xyz, rpy_deg)
	_apply_physics_to_object(prim)


def _define_omni_glass_material(
	stage: Usd.Stage,
	object_prim_path: str,
	color: np.ndarray,
	ior: float,
	depth: float,
	thin_walled: bool,
) -> UsdShade.Material:
	looks_path = f"{object_prim_path}/Looks"
	stage.DefinePrim(looks_path, "Scope")
	material = UsdShade.Material.Define(stage, f"{looks_path}/glass_material")
	shader = UsdShade.Shader.Define(stage, f"{looks_path}/glass_material/Shader")
	shader.CreateImplementationSourceAttr(UsdShade.Tokens.sourceAsset)
	shader.SetSourceAsset(Sdf.AssetPath("OmniGlass.mdl"), "mdl")
	shader.SetSourceAssetSubIdentifier("OmniGlass", "mdl")
	shader.CreateInput("glass_color", Sdf.ValueTypeNames.Color3f).Set(
		Gf.Vec3f(float(color[0]), float(color[1]), float(color[2]))
	)
	shader.CreateInput("glass_ior", Sdf.ValueTypeNames.Float).Set(float(ior))
	shader.CreateInput("depth", Sdf.ValueTypeNames.Float).Set(float(depth))
	shader.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(bool(thin_walled))
	shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
	material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
	material.CreateVolumeOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
	material.CreateDisplacementOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
	return material


def _apply_glass_material_to_object(
	stage: Usd.Stage,
	object_prim_path: str,
	color: np.ndarray | None = None,
	ior: float | None = None,
	depth: float | None = None,
	thin_walled: bool | None = None,
) -> bool:
	prim = stage.GetPrimAtPath(object_prim_path)
	if not prim.IsValid():
		carb.log_warn(f"Cannot apply glass material; prim not found: {object_prim_path}")
		return False
	color_arr = np.asarray(GLASS_MATERIAL_COLOR if color is None else color, dtype=np.float64).reshape(-1)
	if color_arr.shape[0] != 3:
		color_arr = np.asarray([0.55, 0.85, 1.0], dtype=np.float64)
	material = _define_omni_glass_material(
		stage=stage,
		object_prim_path=object_prim_path,
		color=np.clip(color_arr, 0.0, 1.0),
		ior=GLASS_MATERIAL_IOR if ior is None else float(ior),
		depth=GLASS_MATERIAL_DEPTH if depth is None else float(depth),
		thin_walled=GLASS_MATERIAL_THIN_WALLED if thin_walled is None else bool(thin_walled),
	)
	binding_api = UsdShade.MaterialBindingAPI.Apply(prim)
	binding_api.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
	return True


def _disable_rigidbody(prim: Usd.Prim) -> None:
	if prim.HasAPI(UsdPhysics.RigidBodyAPI):
		UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)


def _is_collision_enabled(prim: Usd.Prim) -> bool:
	if not prim.IsValid() or not prim.HasAPI(UsdPhysics.CollisionAPI):
		return False
	attr = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr()
	if not attr.IsValid():
		return True
	value = attr.Get()
	return value is not False


def _has_collision_enabled_ancestor(prim: Usd.Prim, root_path: str) -> bool:
	current = prim
	while current.IsValid() and str(current.GetPath()).startswith(root_path):
		if _is_collision_enabled(current):
			return True
		current = current.GetParent()
	return False


def _merge_world_configs(*worlds: WorldConfig) -> WorldConfig:
	merged = {
		"cuboid": [],
		"mesh": [],
		"sphere": [],
		"cylinder": [],
		"capsule": [],
	}
	for world_cfg in worlds:
		if world_cfg is None:
			continue
		for key in merged:
			values = getattr(world_cfg, key, None)
			if values:
				merged[key].extend(values)
	return WorldConfig(**merged)


def _extract_collision_enabled_world(
	stage: Usd.Stage,
	root_path: str,
	reference_prim_path: str,
	ignore_substrings: list[str] | None = None,
) -> WorldConfig:
	root_prim = stage.GetPrimAtPath(root_path)
	if not root_prim.IsValid():
		carb.log_warn(f"Collision extraction root not found: {root_path}")
		return WorldConfig(cuboid=[], mesh=[], sphere=[], cylinder=[], capsule=[])

	xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
	transform = None
	if reference_prim_path:
		reference_prim = stage.GetPrimAtPath(reference_prim_path)
		if reference_prim.IsValid():
			transform, _ = get_prim_world_pose(xform_cache, reference_prim, inverse=True)

	obstacles = {
		"cuboid": [],
		"mesh": [],
		"sphere": [],
		"cylinder": [],
		"capsule": [],
	}

	for prim in Usd.PrimRange(root_prim):
		prim_path = str(prim.GetPath())
		if ignore_substrings and any(token in prim_path for token in ignore_substrings):
			continue
		if not _has_collision_enabled_ancestor(prim, root_path):
			continue
		if prim.IsA(UsdGeom.Mesh):
			obstacle = get_mesh_attrs(prim, cache=xform_cache, transform=transform)
			if obstacle is not None:
				obstacles["mesh"].append(obstacle)
		elif prim.IsA(UsdGeom.Cube):
			obstacles["cuboid"].append(get_cube_attrs(prim, cache=xform_cache, transform=transform))
		elif prim.IsA(UsdGeom.Sphere):
			obstacles["sphere"].append(get_sphere_attrs(prim, cache=xform_cache, transform=transform))
		elif prim.IsA(UsdGeom.Cylinder):
			obstacles["cylinder"].append(
				get_cylinder_attrs(prim, cache=xform_cache, transform=transform)
			)
		elif prim.IsA(UsdGeom.Capsule):
			obstacles["capsule"].append(get_capsule_attrs(prim, cache=xform_cache, transform=transform))

	return WorldConfig(**obstacles)


def _build_guard_cuboid_from_prim(
	stage: Usd.Stage,
	prim_path: str,
	reference_prim_path: str,
	padding_xyz: tuple[float, float, float],
	min_dims_xyz: tuple[float, float, float] | None = None,
	transform_to_reference: bool = True,
) -> Cuboid | None:
	prim = stage.GetPrimAtPath(prim_path)
	if not prim.IsValid():
		carb.log_warn(f"Guard cuboid source prim not found: {prim_path}")
		return None

	bbox_cache = UsdGeom.BBoxCache(
		Usd.TimeCode.Default(),
		[UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
	)
	bbox = bbox_cache.ComputeWorldBound(prim)
	aligned = bbox.ComputeAlignedRange()
	if aligned.IsEmpty():
		carb.log_warn(f"Guard cuboid bound is empty: {prim_path}")
		return None

	min_pt = aligned.GetMin()
	max_pt = aligned.GetMax()
	center_world = Gf.Vec3d(
		0.5 * (min_pt[0] + max_pt[0]),
		0.5 * (min_pt[1] + max_pt[1]),
		0.5 * (min_pt[2] + max_pt[2]),
	)
	dims = [
		float(max_pt[0] - min_pt[0]) + float(padding_xyz[0]),
		float(max_pt[1] - min_pt[1]) + float(padding_xyz[1]),
		float(max_pt[2] - min_pt[2]) + float(padding_xyz[2]),
	]
	if min_dims_xyz is not None:
		dims = [max(dims[i], float(min_dims_xyz[i])) for i in range(3)]

	center = center_world
	xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
	if transform_to_reference and reference_prim_path:
		reference_prim = stage.GetPrimAtPath(reference_prim_path)
		if reference_prim.IsValid():
			inv_ref_tf, _ = get_prim_world_pose(xform_cache, reference_prim, inverse=True)
			center_h = inv_ref_tf @ np.array(
				[float(center_world[0]), float(center_world[1]), float(center_world[2]), 1.0],
				dtype=np.float64,
			)
			center = center_h[:3]

	return Cuboid(
		name=f"{prim_path}_guard",
		pose=[float(center[0]), float(center[1]), float(center[2]), 1.0, 0.0, 0.0, 0.0],
		dims=dims,
	)


def _build_env_guard_world(
	stage: Usd.Stage,
	reference_prim_path: str,
	transform_to_reference: bool = True,
) -> WorldConfig:
	guards = []
	board_guard = _build_guard_cuboid_from_prim(
		stage,
		"/env/env/board_0",
		reference_prim_path,
		padding_xyz=(0.03, 0.05, 0.03),
		min_dims_xyz=(0.22, 0.06, 0.03),
		transform_to_reference=transform_to_reference,
	)
	if board_guard is not None:
		guards.append(board_guard)
	return WorldConfig(cuboid=guards)


def _visualize_guard_world(stage: Usd.Stage, guard_world: WorldConfig, root_path: str = "/debug/curobo_guards") -> None:
	_ensure_xform(stage, root_path)
	root_prim = stage.GetPrimAtPath(root_path)
	if root_prim.IsValid():
		root_prim.CreateAttribute("purpose", Sdf.ValueTypeNames.Token, custom=False).Set("default")
	_clear_children(stage, root_path)
	for index, cuboid in enumerate(guard_world.cuboid):
		cube_path = f"{root_path}/guard_{index:02d}"
		cube_geom = UsdGeom.Cube.Define(stage, cube_path)
		cube_prim = cube_geom.GetPrim()
		cube_geom.CreateSizeAttr(1.0)
		set_prim_transform(cube_prim, cuboid.pose, cuboid.dims, use_float=True)
		cube_geom.CreateDisplayColorAttr([Gf.Vec3f(1.0, 0.2, 0.2)])
		cube_geom.CreateDisplayOpacityAttr([0.28])
		cube_prim.CreateAttribute("purpose", Sdf.ValueTypeNames.Token, custom=False).Set("default")
		cube_prim.CreateAttribute("visibility", Sdf.ValueTypeNames.Token, custom=False).Set("inherited")


def _wait_for_app_shutdown() -> None:
	while simulation_app.is_running():
		simulation_app.update()


def _partition_objects_by_z_range(
	stage: Usd.Stage,
	prim_paths: list[str],
	z_min: float = 0.0,
	z_max: float = 0.15,
) -> tuple[list[str], list[tuple[str, float]]]:
	valid_paths = []
	invalid_objects = []
	for path in prim_paths:
		prim = stage.GetPrimAtPath(path)
		if not prim.IsValid():
			continue
		m = omni.usd.get_world_transform_matrix(prim)
		z = m.ExtractTranslation()[2]
		if z < z_min or z > z_max:
			invalid_objects.append((path, z))
		else:
			valid_paths.append(path)
	return valid_paths, invalid_objects


def _log_objects_outside_z_range(invalid_objects: list[tuple[str, float]], z_min: float, z_max: float) -> None:
	if invalid_objects:
		carb.log_warn(f"Objects outside Z range [{z_min}, {z_max}]:")
		for obj_path, z_val in invalid_objects:
			carb.log_warn(f"  - {obj_path}: z={z_val:.6f}")


def _plan_to_grasp_with_curobo(
	world: World,
	robot: SingleArticulation,
	ik_solver: KinematicsSolver,
	robot_prim_path: str,
	target_position: np.ndarray,
	target_orientation_wxyz: np.ndarray,
	ignore_paths: list[str],
	) -> tuple[bool, str | None]:
	"""Solve IK first, then plan collision-aware joint-space trajectory using CuRobo."""
	setup_curobo_logger("warn")
	tensor_args = TensorDeviceType()

	robot_cfg = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))["robot_cfg"]
	usd_help = UsdHelper()
	usd_help.load_stage(world.stage)

	stage_obstacles = usd_help.get_obstacles_from_stage(
		only_paths=["/"],
		reference_prim_path=robot_prim_path,
		ignore_substring=ignore_paths + ["/env/env"],
	).get_collision_check_world()
	env_collision_world = _extract_collision_enabled_world(
		stage=world.stage,
		root_path="/env/env",
		reference_prim_path=robot_prim_path,
		ignore_substrings=ignore_paths,
	).get_collision_check_world()
	env_guard_world = _build_env_guard_world(world.stage, robot_prim_path).get_collision_check_world()
	world_cfg = _merge_world_configs(stage_obstacles, env_collision_world, env_guard_world).get_collision_check_world()
	cache = world_cfg.get_cache_dict()
	cache["obb"] = max(cache.get("obb", 0) + 8, 32)
	cache["mesh"] = max(cache.get("mesh", 0) + 16, 64)
	carb.log_info(
		"CuRobo world prepared: "
		f"other(mesh={len(stage_obstacles.mesh)}, cuboid={len(stage_obstacles.cuboid)}), "
		f"env_collision(mesh={len(env_collision_world.mesh)}, cuboid={len(env_collision_world.cuboid)}), "
		f"env_guard(cuboid={len(env_guard_world.cuboid)}), "
		f"merged(mesh={len(world_cfg.mesh)}, cuboid={len(world_cfg.cuboid)})"
	)

	motion_gen_config = MotionGenConfig.load_from_robot_config(
		robot_cfg,
		world_cfg,
		tensor_args,
		collision_checker_type=CollisionCheckerType.MESH,
		num_trajopt_seeds=12,
		num_graph_seeds=12,
		interpolation_dt=0.05,
		collision_cache=cache,
		collision_activation_distance=0.02,
		collision_max_outside_distance=0.05,
		optimize_dt=True,
		trajopt_tsteps=36,
	)
	motion_gen = MotionGen(motion_gen_config)
	motion_gen.warmup(enable_graph=True, warmup_js_trajopt=False)
	motion_gen.update_world(world_cfg)
	carb.log_info("CuRobo world synced from USD stage.")

	sim_js = robot.get_joints_state()
	if sim_js is None:
		carb.log_warn("CuRobo planning skipped: robot joint state is None.")
		return False, "robot joint state is None"
	if np.any(np.isnan(sim_js.positions)):
		carb.log_warn("CuRobo planning skipped: NaN in joint positions.")
		return False, "NaN in robot joint positions"

	cu_js = CuroboJointState(
		position=tensor_args.to_device(sim_js.positions),
		velocity=tensor_args.to_device(sim_js.velocities) * 0.0,
		acceleration=tensor_args.to_device(sim_js.velocities) * 0.0,
		jerk=tensor_args.to_device(sim_js.velocities) * 0.0,
		joint_names=robot.dof_names,
	)
	cu_js = cu_js.get_ordered_joint_state(motion_gen.kinematics.joint_names)

	# Step 1) Solve IK first to obtain a goal joint configuration.
	ik_action, ik_ok = ik_solver.compute_inverse_kinematics(
		target_position=np.asarray(target_position, dtype=np.float64),
		target_orientation=np.asarray(target_orientation_wxyz, dtype=np.float64),
	)
	if not ik_ok or ik_action is None or ik_action.joint_positions is None:
		carb.log_warn("IK failed for grasp pose, cannot build joint-space goal for CuRobo.")
		return False, "IK failed for grasp pose"

	current_q = robot.get_joint_positions()
	if current_q is None:
		carb.log_warn("Failed to read current robot joint positions for IK goal merge.")
		return False, "Failed to read current robot joint positions"

	goal_joint_positions_robot_order = np.asarray(current_q, dtype=np.float64).copy()
	ik_q = np.asarray(ik_action.joint_positions, dtype=np.float64)
	ik_indices = None
	if getattr(ik_action, "joint_indices", None) is not None:
		ik_indices = np.asarray(ik_action.joint_indices, dtype=np.int64)

	# IK often returns only the 7 arm joints for Franka, while articulation has 9 DOFs including fingers.
	if ik_indices is not None and ik_indices.shape[0] == ik_q.shape[0]:
		for local_i, joint_i in enumerate(ik_indices):
			if 0 <= int(joint_i) < goal_joint_positions_robot_order.shape[0]:
				goal_joint_positions_robot_order[int(joint_i)] = ik_q[local_i]
	elif ik_q.shape[0] == goal_joint_positions_robot_order.shape[0]:
		goal_joint_positions_robot_order[:] = ik_q
	else:
		arm_joint_ids = [
			i
			for i, name in enumerate(robot.dof_names)
			if ("finger" not in name.lower()) and ("gripper" not in name.lower())
		]
		if ik_q.shape[0] == len(arm_joint_ids):
			for local_i, joint_i in enumerate(arm_joint_ids):
				goal_joint_positions_robot_order[joint_i] = ik_q[local_i]
			carb.log_warn(
				f"IK goal dof mismatch handled: got {ik_q.shape[0]} arm joints, merged into {len(robot.dof_names)}-DOF state."
			)
		else:
			carb.log_warn(
				f"IK goal dof mismatch: got {ik_q.shape[0]}, expected {len(robot.dof_names)} or {len(arm_joint_ids)}"
			)
			return False, f"IK goal dof mismatch: got {ik_q.shape[0]}"

	# Reorder goal joints to match CuRobo kinematic joint order.
	name_to_idx = {n: i for i, n in enumerate(robot.dof_names)}
	goal_joint_positions_curobo = []
	for name in motion_gen.kinematics.joint_names:
		if name not in name_to_idx:
			carb.log_warn(f"IK goal mapping failed, missing joint in robot dof list: {name}")
			return False, f"IK goal mapping failed for joint: {name}"
		goal_joint_positions_curobo.append(goal_joint_positions_robot_order[name_to_idx[name]])

	q_goal = tensor_args.to_device(np.asarray(goal_joint_positions_curobo, dtype=np.float32)).view(1, -1)
	goal_state = CuroboJointState.from_position(q_goal, joint_names=motion_gen.kinematics.joint_names)

	plan_attempts = [
		(
			"graph+trajopt",
			MotionGenPlanConfig(
				enable_graph=True,
				enable_graph_attempt=2,
				max_attempts=4,
				enable_finetune_trajopt=True,
				time_dilation_factor=0.5,
			),
		),
		(
			"trajopt-only",
			MotionGenPlanConfig(
				enable_graph=False,
				enable_graph_attempt=None,
				max_attempts=6,
				enable_finetune_trajopt=True,
				time_dilation_factor=0.6,
			),
		),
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

	# Step 2) Plan from current joints -> IK goal joints with collision checking.
	if result is None or not result.success.item():
		return False, f"CuRobo joint-space planning failed: {last_status}"

	cmd_plan = result.get_interpolated_plan()
	cmd_plan = motion_gen.get_full_js(cmd_plan)

	idx_list: list[int] = []
	common_js_names: list[str] = []
	for name in robot.dof_names:
		if name in cmd_plan.joint_names:
			idx_list.append(robot.get_dof_index(name))
			common_js_names.append(name)
	cmd_plan = cmd_plan.get_ordered_joint_state(common_js_names)

	controller = robot.get_articulation_controller()
	for cmd_idx in range(len(cmd_plan.position)):
		cmd_state = cmd_plan[cmd_idx]
		action = ArticulationAction(
			cmd_state.position.cpu().numpy(),
			cmd_state.velocity.cpu().numpy(),
			joint_indices=idx_list,
		)
		controller.apply_action(action)
		world.step(render=not ARGS.headless)
		world.step(render=not ARGS.headless)

	carb.log_info(f"CuRobo joint-space trajectory executed. steps={len(cmd_plan.position)}")
	return True, None


def main() -> None:
	if ARGS.seed is not None:
		random.seed(ARGS.seed)
		np.random.seed(ARGS.seed)

	if not SCENE_USD:
		raise ValueError(f"scene_usd is missing for scene '{ARGS.scene}' in {SCENE_INFO_PATH}")
	if not DATASET_ROOT:
		raise ValueError(f"dataset_root is missing for scene '{ARGS.scene}' in {SCENE_INFO_PATH}")

	scene_usd = _resolve_repo_relative_path(str(SCENE_USD))
	if not scene_usd.is_file():
		raise FileNotFoundError(f"Scene USD not found: {scene_usd}")

	usd_context = omni.usd.get_context()
	if not usd_context.open_stage(str(scene_usd)):
		raise RuntimeError(f"Failed to open stage: {scene_usd}")
	while usd_context.get_stage_loading_status()[2] > 0:
		simulation_app.update()
	_set_viewport_scene_camera(usd_context)

	stage = usd_context.get_stage()
	if stage is None:
		raise RuntimeError("USD stage is not available after open.")

	_ensure_xform(stage, OBJECT_ROOT)
	_clear_children(stage, OBJECT_ROOT)
	_ensure_physics_scene(stage)

	all_assets, ycb_folder = _find_ycb_assets()
	object_asset = _find_object_asset(all_assets)
	other_assets = [p for p in all_assets if p != object_asset]
	if len(other_assets) < ADDITIONAL_OBJECTS:
		raise RuntimeError(f"Not enough non-target YCB assets: {len(other_assets)} < {ADDITIONAL_OBJECTS}")

	carb.log_info(f"YCB folder: {ycb_folder}")
	carb.log_info(f"Target object asset: {object_asset}")
	selected_pose = _select_predefined_pose_entry(OBJECT_KEY)

	object_x = random.uniform(OBJECT_X_MIN, OBJECT_X_MAX)
	object_y = random.uniform(OBJECT_Y_MIN, OBJECT_Y_MAX)
	object_z, object_rot_deg = _select_predefined_spawn_pose(OBJECT_KEY, selected_pose=selected_pose)
	object_xyz = (object_x, object_y, object_z)
	object_rpy_deg = (
		float(object_rot_deg[0]),
		float(object_rot_deg[1]),
		random.uniform(float(object_rot_deg[2]) - OBJECT_RZ_JITTER_DEG, float(object_rot_deg[2]) + OBJECT_RZ_JITTER_DEG),
	)
	object_name = _sanitize_name(object_asset)
	object_prim_path = f"{OBJECT_ROOT}/{object_name}"

	_spawn_object(stage, object_prim_path, object_asset, object_xyz, object_rpy_deg)

	world = World(stage_units_in_meters=1.0)
	robot = world.scene.add(SingleArticulation(prim_path=ROBOT_PRIM_PATH, name="franka"))
	world.reset()
	world.play()

	for _ in range(30):
		world.step(render=not ARGS.headless)

	ik_solver = KinematicsSolver(robot, end_effector_frame_name="right_gripper")
	controller = robot.get_articulation_controller()

	_open_gripper(robot, controller)
	for _ in range(20):
		world.step(render=not ARGS.headless)

	target_pos, grasp_quat, approach_world = _compute_grasp_pose_from_object(
		stage, object_prim_path, OBJECT_KEY, selected_pose=selected_pose
	)
	carb.log_info(
		f"Computed grasp pose from target object frame: pos={np.round(target_pos, 4)}, quat(wxyz)={np.round(grasp_quat, 4)}"
	)
	carb.log_info(
		f"Approach(+Y) in world={np.round(approach_world, 4)} (expected near [0, 0, -1] for current object orientation)"
	)
	if ARGS.debug:
		guard_visual_world = _build_env_guard_world(stage, ROBOT_PRIM_PATH, transform_to_reference=False)
		_visualize_guard_world(stage, guard_visual_world)
		_update_frames(2)

	ignore_paths = [
		ROBOT_PRIM_PATH,
		object_prim_path,
		SCENE_CAMERA_PRIM_PATH,
		"/background",
		"/env/small_KLT",
		"/World/defaultGroundPlane",
		"/physicsScene",
		"/cameras",
	]
	planned, plan_failure_reason = _plan_to_grasp_with_curobo(
		world=world,
		robot=robot,
		ik_solver=ik_solver,
		robot_prim_path=ROBOT_PRIM_PATH,
		target_position=np.asarray(target_pos, dtype=np.float64),
		target_orientation_wxyz=np.asarray(grasp_quat, dtype=np.float64),
		ignore_paths=ignore_paths,
	)

	if not planned:
		if plan_failure_reason:
			carb.log_error(f"Planning failed: {plan_failure_reason}")
		if ARGS.unsafe_direct_ik_fallback:
			carb.log_warn("CuRobo planning failed; using UNSAFE direct IK fallback (collision not checked).")
			ik_action, ik_succ = ik_solver.compute_inverse_kinematics(target_position=target_pos, target_orientation=grasp_quat)
			if not ik_succ:
				raise RuntimeError("CuRobo and direct IK both failed for predefined grasp pose.")
			controller.apply_action(ik_action)
			for _ in range(120):
				world.step(render=not ARGS.headless)
		else:
			raise RuntimeError(
				f"CuRobo collision-aware planning failed ({plan_failure_reason}). Refusing unsafe direct IK fallback. "
				"If you still want to force direct IK, rerun with --unsafe-direct-ik-fallback."
			)

	_close_gripper(robot, controller)
	for _ in range(60):
		world.step(render=not ARGS.headless)

	object_prim = stage.GetPrimAtPath(object_prim_path)
	_disable_rigidbody(object_prim)

	if OBJECT_LAYOUT == "circular_ring":
		selected_others = _select_preferred_ring_assets(
			all_assets,
			object_asset,
			ADDITIONAL_OBJECTS,
			RING_PREFERRED_OBJECT_KEYS,
		)
		carb.log_info(
			"Using circular_ring object layout: "
			f"radius={RING_RADIUS_M:.3f}m, slots={len(selected_others)}, "
			f"preferred_keys={RING_PREFERRED_OBJECT_KEYS}, "
			f"laydown_keys={sorted(RING_LAYDOWN_OBJECT_KEYS)}"
		)
	else:
		selected_others = random.sample(other_assets, ADDITIONAL_OBJECTS)
	spawned_paths = [object_prim_path]
	spawned_assets = {object_prim_path: object_asset}
	ring_slot_xy: dict[str, tuple[float, float]] = {}
	ring_laydown_paths: dict[str, str] = {}

	for i, asset_path in enumerate(selected_others, start=1):
		base = _sanitize_name(asset_path)
		prim_path = f"{OBJECT_ROOT}/{base}_{i:02d}"
		if OBJECT_LAYOUT == "circular_ring":
			spawn_xyz, spawn_rpy_deg = _compute_circular_ring_spawn_pose(
				asset_path,
				slot_index=i - 1,
				slot_count=len(selected_others),
				center_x=object_x,
				center_y=object_y,
			)
			ox, oy, oz = spawn_xyz
			rx, ry, rz = spawn_rpy_deg
			ring_slot_xy[prim_path] = (float(ox), float(oy))
			object_key = _asset_object_key(asset_path)
			if _ring_laydown_offset_deg(object_key) is not None:
				ring_laydown_paths[prim_path] = object_key
		else:
			radius = random.uniform(ADDITIONAL_SPAWN_XY_MIN_RADIUS, ADDITIONAL_SPAWN_XY_MAX_RADIUS)
			theta = random.uniform(0.0, 2.0 * math.pi)
			ox = object_x + radius * math.cos(theta)
			oy = object_y + radius * math.sin(theta)
			oz = object_z + random.uniform(ADDITIONAL_SPAWN_Z_MIN, ADDITIONAL_SPAWN_Z_MAX)
			rx = random.uniform(-25.0, 25.0)
			ry = random.uniform(-25.0, 25.0)
			rz = random.uniform(0.0, 360.0)

		_spawn_object(stage, prim_path, asset_path, (ox, oy, oz), (rx, ry, rz))
		spawned_paths.append(prim_path)
		spawned_assets[prim_path] = asset_path
		_wait_until_settled(
			world,
			stage,
			spawned_paths,
			max_seconds=PER_OBJECT_SETTLE_MAX_SECONDS,
			label=f"spawn_{i:02d}",
		)

	for _ in range(10):
		world.step(render=not ARGS.headless)

	_wait_until_settled(world, stage, spawned_paths, max_seconds=SETTLE_MAX_SECONDS, label="final")
	if OBJECT_LAYOUT == "circular_ring" and ring_slot_xy:
		_restore_circular_ring_xy_slots(stage, ring_slot_xy)
		_wait_until_settled(
			world,
			stage,
			spawned_paths,
			max_seconds=PER_OBJECT_SETTLE_MAX_SECONDS,
			label="ring_xy_restore",
		)

	dataset_root_path = _resolve_repo_relative_path(str(DATASET_ROOT))
	valid_spawned_paths, invalid_objects = _partition_objects_by_z_range(
		stage,
		spawned_paths,
		z_min=Z_MIN,
		z_max=Z_MAX,
	)
	_log_objects_outside_z_range(invalid_objects, z_min=Z_MIN, z_max=Z_MAX)
	if not valid_spawned_paths:
		_abort_scene_save(
			dataset_root_path,
			f"Scene validation failed: no objects remained inside Z range [{Z_MIN}, {Z_MAX}].",
		)
	if len(valid_spawned_paths) != len(spawned_paths):
		carb.log_warn(
			f"Skipping {len(spawned_paths) - len(valid_spawned_paths)} out-of-range objects and saving {len(valid_spawned_paths)} valid objects."
		)

	grasp_still_valid, grasp_validation_reason = _plan_to_grasp_with_curobo(
		world=world,
		robot=robot,
		ik_solver=ik_solver,
		robot_prim_path=ROBOT_PRIM_PATH,
		target_position=np.asarray(target_pos, dtype=np.float64),
		target_orientation_wxyz=np.asarray(grasp_quat, dtype=np.float64),
		ignore_paths=ignore_paths,
	)
	if not grasp_still_valid:
		_abort_scene_save(
			dataset_root_path,
			f"Scene validation failed: final clutter makes grasp pose invalid for CuRobo ({grasp_validation_reason}).",
		)
	carb.log_info("Final grasp-pose CuRobo validation passed before save.")

	if not _validate_objects_stable_after_robot_removal(world, stage, valid_spawned_paths):
		_abort_scene_save(dataset_root_path, "Scene validation failed: objects moved after robot collision removal.")

	timeline = omni.timeline.get_timeline_interface()
	timeline.pause()

	object_metadata: dict[str, dict] = {}
	glass_object_paths: list[str] = []
	glass_candidate_paths = [path for path in valid_spawned_paths if path != object_prim_path]
	if GLASS_RANDOM_COUNT > 0 and glass_candidate_paths:
		glass_count = min(int(GLASS_RANDOM_COUNT), len(glass_candidate_paths))
		if glass_count < int(GLASS_RANDOM_COUNT):
			carb.log_warn(
				f"Requested {GLASS_RANDOM_COUNT} glass objects but only {len(glass_candidate_paths)} "
				"non-target valid candidates are available."
			)
		for path in random.sample(glass_candidate_paths, glass_count):
			if not _apply_glass_material_to_object(stage, path):
				continue
			asset_path = spawned_assets.get(path, "")
			object_key = _asset_object_key(asset_path)
			glass_object_paths.append(path)
			object_metadata[path] = {
				"material": "glass",
				"visual_material": "OmniGlass",
				"risk_material": "glass",
				"risk_category": "fragile",
				"high_risk": True,
				"high_risk_reason": "random_scene_glass_distractor",
				"object_key": object_key,
			}
		if glass_object_paths:
			carb.log_info(f"Applied glass material to {len(glass_object_paths)} objects: {glass_object_paths}")

	scene_dir, json_path, usda_path = _create_dataset_paths(str(dataset_root_path))
	layout_metadata = {
		"scene": str(ARGS.scene),
		"object_layout": OBJECT_LAYOUT,
		"target_center_xy": [float(object_x), float(object_y)],
		"glass_random_count": int(GLASS_RANDOM_COUNT),
		"glass_object_prim_paths": glass_object_paths,
		"glass_material": {
			"name": "OmniGlass",
			"color": [float(v) for v in np.clip(GLASS_MATERIAL_COLOR.reshape(-1)[:3], 0.0, 1.0).tolist()],
			"ior": float(GLASS_MATERIAL_IOR),
			"depth": float(GLASS_MATERIAL_DEPTH),
			"thin_walled": bool(GLASS_MATERIAL_THIN_WALLED),
		},
	}
	if OBJECT_LAYOUT == "circular_ring":
		layout_metadata.update(
			{
				"ring_radius_m": float(RING_RADIUS_M),
				"ring_radius_jitter_m": float(RING_RADIUS_JITTER_M),
				"ring_angle_offset_deg": float(RING_ANGLE_OFFSET_DEG),
				"ring_angle_jitter_deg": float(RING_ANGLE_JITTER_DEG),
				"ring_spawn_z_lift_m": float(RING_SPAWN_Z_LIFT_M),
				"ring_align_yaw_to_center": bool(RING_ALIGN_YAW_TO_CENTER),
				"ring_random_yaw_deg": float(RING_RANDOM_YAW_DEG),
				"ring_laydown_object_keys": sorted(RING_LAYDOWN_OBJECT_KEYS),
				"ring_laydown_rpy_offset_deg": [float(v) for v in RING_LAYDOWN_RPY_OFFSET_DEG.tolist()],
				"ring_laydown_spawn_z_lift_m": float(RING_LAYDOWN_SPAWN_Z_LIFT_M),
				"ring_laydown_paths": ring_laydown_paths,
				"ring_preferred_object_keys": RING_PREFERRED_OBJECT_KEYS,
				"ring_slot_xy": {path: [float(xy[0]), float(xy[1])] for path, xy in ring_slot_xy.items()},
			}
		)
	_save_objects_json(
		stage,
		valid_spawned_paths,
		spawned_assets,
		json_path,
		target_object_key=OBJECT_KEY,
		layout_metadata=layout_metadata,
		object_metadata=object_metadata,
	)
	_save_objects_usda(stage, valid_spawned_paths, usda_path)
	_capture_scene_camera_image(usd_context, scene_dir / SCENE_IMAGE_FILENAME)

	carb.log_info(f"DONE. Saved dataset at: {scene_dir}")
	carb.log_info("Exiting Isaac Sim after successful save.")


if __name__ == "__main__":
	try:
		main()
	except SceneValidationError as exc:
		message = f"[SCENE VALIDATION FAILED] {exc}"
		carb.log_error(message)
		print(message, flush=True)
		raise SystemExit(1)
	except Exception:
		traceback_text = traceback.format_exc()
		carb.log_error(traceback_text)
		print(traceback_text, flush=True)
		if not ARGS.headless:
			carb.log_warn("Script failed. Keeping Isaac Sim open for inspection; close the app window when finished.")
			_wait_for_app_shutdown()
		raise
	finally:
		simulation_app.close()
