"""Shared utilities of the retrieval experiment scripts.

These helpers are intentionally limited to experiment-invariant behavior:
open-space destination construction and grasp validation. Method-specific motion
logic stays inside the experiment script.
"""

from __future__ import annotations

import math
import json
import re
from pathlib import Path

import numpy as np

from experiment_params import (
    GRASP_PRE_ATTACH_MAX_TARGET_MOVE_M,
    GRASP_PRE_ATTACH_MAX_TARGET_ROT_DEG,
    GRIPPER_EMPTY_GRASP_WIDTH_M,
    OPEN_SPACE_DESTINATION_X_CANDIDATES,
    OPEN_SPACE_DESTINATION_Y_CANDIDATES,
    OPEN_SPACE_DESTINATION_Z_CANDIDATES,
)


def open_space_destinations() -> list[np.ndarray]:
    return [
        np.array([x, y, z], dtype=np.float64)
        for x in OPEN_SPACE_DESTINATION_X_CANDIDATES
        for y in OPEN_SPACE_DESTINATION_Y_CANDIDATES
        for z in OPEN_SPACE_DESTINATION_Z_CANDIDATES
    ]


def quat_angle_deg_wxyz(q1: np.ndarray, q2: np.ndarray) -> float:
    a = np.asarray(q1, dtype=np.float64)
    b = np.asarray(q2, dtype=np.float64)
    a_norm = np.linalg.norm(a)
    b_norm = np.linalg.norm(b)
    if a_norm <= 1e-12 or b_norm <= 1e-12:
        return 0.0
    a = a / a_norm
    b = b / b_norm
    dot = float(abs(np.dot(a, b)))
    dot = max(-1.0, min(1.0, dot))
    return float(math.degrees(2.0 * math.acos(dot)))


def gripper_empty_grasp_detail(robot) -> tuple[bool, dict]:
    q = robot.get_joint_positions()
    finger_indices = [i for i, name in enumerate(robot.dof_names) if "finger" in name.lower()]
    finger_positions = []
    if q is not None and finger_indices:
        q = np.array(q, dtype=np.float64, copy=False)
        finger_positions = [float(q[i]) for i in finger_indices]
    finger_width = float(sum(max(v, 0.0) for v in finger_positions)) if finger_positions else None
    detail = {
        "finger_positions_m": finger_positions,
        "finger_width_m": finger_width,
        "empty_width_threshold_m": float(GRIPPER_EMPTY_GRASP_WIDTH_M),
    }
    if finger_width is None:
        return False, detail
    return finger_width <= GRIPPER_EMPTY_GRASP_WIDTH_M, detail


def target_pre_attach_disturbance_detail(
    before_pos: np.ndarray,
    before_quat: np.ndarray,
    after_pos: np.ndarray,
    after_quat: np.ndarray,
) -> tuple[bool, dict]:
    pos_delta = float(np.linalg.norm(np.asarray(after_pos, dtype=np.float64) - np.asarray(before_pos, dtype=np.float64)))
    rot_delta = quat_angle_deg_wxyz(before_quat, after_quat)
    detail = {
        "target_pre_attach_pos_delta_m": pos_delta,
        "target_pre_attach_rot_delta_deg": rot_delta,
        "target_pos_delta_threshold_m": float(GRASP_PRE_ATTACH_MAX_TARGET_MOVE_M),
        "target_rot_delta_threshold_deg": float(GRASP_PRE_ATTACH_MAX_TARGET_ROT_DEG),
    }
    disturbed = pos_delta > GRASP_PRE_ATTACH_MAX_TARGET_MOVE_M or rot_delta > GRASP_PRE_ATTACH_MAX_TARGET_ROT_DEG
    return disturbed, detail


EXPERIMENT_CAPTURE_CAMERA_PRIM_PATH = "/World/ExperimentCaptureBEVCamera"
EXPERIMENT_CAPTURE_SOURCE_CAMERA_PRIM_PATH = "/Franka/panda_hand/FrankaCamera"
EXPERIMENT_CAPTURE_HEIGHT_M = 0.40
EXPERIMENT_CAPTURE_CENTER_TOL_FRAC = 1.0 / 6.0
EXPERIMENT_CAPTURE_SETTLE_FRAMES = 8
EXPERIMENT_CAPTURE_MAX_OBJECT_CLASSES = 15


def experiment_capture_method_from_output_path(output_path: Path | str) -> str:
    path = Path(output_path)
    parts = path.parts
    if "experiment" in parts:
        idx = parts.index("experiment")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    if path.parent.parent.name:
        return path.parent.parent.name
    return path.parent.name or "method"


def experiment_capture_dir(
    workspace_root: Path | str,
    scene_json_path: Path | str,
    output_path: Path | str,
) -> Path:
    scene_json = Path(scene_json_path)
    dataset_name = scene_json.parent.parent.name
    scene_name = scene_json.parent.name
    if not scene_name.startswith("scene_"):
        scene_name = Path(output_path).stem
    return Path(workspace_root) / "capture" / dataset_name / scene_name


def experiment_capture_label(phase: str, trial_index: int, method: str) -> str:
    phase_label = {
        "pre_grasp": "pregrasp",
        "pre_reset": "prereset",
    }.get(str(phase), str(phase).replace(" ", "_"))
    method_label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(method)).strip("_") or "method"
    return f"{phase_label}_{int(trial_index):02d}_{method_label}"


def _capture_step(world, n: int) -> None:
    for _ in range(int(n)):
        world.step(render=True)


def _capture_save_rgb(rgba: np.ndarray, path: Path) -> None:
    import PIL.Image

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(rgba)
    if arr.ndim == 3 and arr.shape[2] == 4:
        img = PIL.Image.fromarray(arr[:, :, :3].astype(np.uint8), "RGB")
    elif arr.ndim == 3 and arr.shape[2] == 3:
        img = PIL.Image.fromarray(arr.astype(np.uint8), "RGB")
    else:
        raise ValueError(f"Unexpected RGB shape: {arr.shape}")
    img.save(str(path))


def _capture_save_depth(depth: np.ndarray, path: Path, expected_hw: tuple[int, int]) -> None:
    import PIL.Image

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(depth)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim == 1 and arr.size == expected_hw[0] * expected_hw[1]:
        arr = arr.reshape(expected_hw)
    if arr.ndim != 2:
        raise ValueError(f"Unexpected depth shape: {arr.shape}")
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    PIL.Image.fromarray(np.clip(arr * 1000.0, 0, 65535).astype(np.uint16)).save(str(path))


def _capture_save_class_mask(class_mask: np.ndarray, path: Path) -> None:
    import PIL.Image

    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(class_mask, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Unexpected class mask shape: {arr.shape}")
    PIL.Image.fromarray(arr).save(str(path))


def _capture_quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)


def _capture_quat_xyzw_to_rotmat(q_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q_xyzw]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], dtype=np.float64)


def _capture_rotmat_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    tr = float(np.trace(rot))
    if tr > 0.0:
        scale = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * scale
        x = (rot[2, 1] - rot[1, 2]) / scale
        y = (rot[0, 2] - rot[2, 0]) / scale
        z = (rot[1, 0] - rot[0, 1]) / scale
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        scale = np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        w = (rot[2, 1] - rot[1, 2]) / scale
        x = 0.25 * scale
        y = (rot[0, 1] + rot[1, 0]) / scale
        z = (rot[0, 2] + rot[2, 0]) / scale
    elif rot[1, 1] > rot[2, 2]:
        scale = np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        w = (rot[0, 2] - rot[2, 0]) / scale
        x = (rot[0, 1] + rot[1, 0]) / scale
        y = 0.25 * scale
        z = (rot[1, 2] + rot[2, 1]) / scale
    else:
        scale = np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
        w = (rot[1, 0] - rot[0, 1]) / scale
        x = (rot[0, 2] + rot[2, 0]) / scale
        y = (rot[1, 2] + rot[2, 1]) / scale
        z = 0.25 * scale
    q = np.array([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return q / norm


def _capture_look_at_quat_xyzw(cam_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    forward = np.asarray(target_pos, dtype=np.float64) - np.asarray(cam_pos, dtype=np.float64)
    norm = float(np.linalg.norm(forward))
    if norm < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    forward = forward / norm

    up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z_axis = -forward
    x_axis = np.cross(up_hint, z_axis)
    x_norm = float(np.linalg.norm(x_axis))
    if x_norm < 1e-8:
        up_hint = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_axis = np.cross(up_hint, z_axis)
        x_norm = float(np.linalg.norm(x_axis))
        if x_norm < 1e-8:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = x_axis / x_norm
    y_axis = np.cross(z_axis, x_axis)
    rot = np.stack([x_axis, y_axis, z_axis], axis=1)
    base_quat = _capture_rotmat_to_quat_xyzw(rot)
    roll_quat = np.array([0.0, 0.0, -np.sqrt(2.0) / 2.0, np.sqrt(2.0) / 2.0], dtype=np.float64)
    return _capture_quat_mul_xyzw(base_quat, roll_quat)


def _capture_get_prim_world_pose(stage, prim_path: str) -> tuple[np.ndarray | None, np.ndarray | None]:
    import omni.usd

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return None, None
    mat = omni.usd.get_world_transform_matrix(prim)
    translation = mat.ExtractTranslation()
    quat = mat.ExtractRotation().GetQuat()
    imag = quat.GetImaginary()
    pos = np.array([float(translation[0]), float(translation[1]), float(translation[2])], dtype=np.float64)
    quat_xyzw = np.array([float(imag[0]), float(imag[1]), float(imag[2]), float(quat.GetReal())], dtype=np.float64)
    return pos, quat_xyzw


def _capture_set_camera_world_pose(stage, camera_prim_path: str, pos: np.ndarray, quat_xyzw: np.ndarray) -> None:
    from pxr import Gf, UsdGeom

    prim = stage.GetPrimAtPath(camera_prim_path)
    if not prim.IsValid():
        raise RuntimeError(f"Camera prim not found: {camera_prim_path}")
    xf = UsdGeom.Xformable(prim)
    translate_op = None
    orient_op = None
    for op in xf.GetOrderedXformOps():
        op_name = op.GetOpName()
        if op_name.endswith("xformOp:translate"):
            translate_op = op
        elif op_name.endswith("xformOp:orient"):
            orient_op = op
    if translate_op is None:
        translate_op = xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble)
    if orient_op is None:
        orient_op = xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)
    translate_op.Set(Gf.Vec3d(float(pos[0]), float(pos[1]), float(pos[2])))
    orient_op.Set(Gf.Quatd(float(quat_xyzw[3]), float(quat_xyzw[0]), float(quat_xyzw[1]), float(quat_xyzw[2])))


def _capture_project_world_to_image(world_pt: np.ndarray, cam_pos: np.ndarray, cam_quat_xyzw: np.ndarray, intrinsics: np.ndarray):
    rot = _capture_quat_xyzw_to_rotmat(cam_quat_xyzw)
    pc = rot.T @ (world_pt - cam_pos)
    if pc[2] >= -1e-8:
        return None
    x = pc[0] / (-pc[2])
    y = pc[1] / (-pc[2])
    return np.array([
        float(intrinsics[0, 0] * x + intrinsics[0, 2]),
        float(intrinsics[1, 1] * y + intrinsics[1, 2]),
    ], dtype=np.float64)


def _capture_ensure_camera_prim_like_source(stage, src_camera_path: str, dst_camera_path: str) -> None:
    from pxr import UsdGeom

    src = stage.GetPrimAtPath(src_camera_path)
    dst = stage.GetPrimAtPath(dst_camera_path)
    if not dst.IsValid():
        UsdGeom.Camera.Define(stage, dst_camera_path)
        dst = stage.GetPrimAtPath(dst_camera_path)
    if not src.IsValid() or src.GetTypeName() != "Camera":
        return
    for attr_name in [
        "projection",
        "cameraProjectionType",
        "focalLength",
        "horizontalAperture",
        "verticalAperture",
        "horizontalApertureOffset",
        "verticalApertureOffset",
        "clippingRange",
        "clippingPlanes",
        "fStop",
        "focusDistance",
    ]:
        src_attr = src.GetAttribute(attr_name)
        if not src_attr or not src_attr.IsValid():
            continue
        value = src_attr.Get()
        if value is None:
            continue
        dst_attr = dst.GetAttribute(attr_name)
        if not dst_attr or not dst_attr.IsValid():
            dst_attr = dst.CreateAttribute(attr_name, src_attr.GetTypeName())
        dst_attr.Set(value)


def _capture_build_intrinsics_payload(camera, stage, camera_prim_path: str) -> dict:
    width, height = [int(v) for v in camera.get_resolution()]
    try:
        intrinsics = np.asarray(camera.get_intrinsics_matrix(), dtype=np.float64)
    except Exception:
        focal_length = float(camera.get_focal_length())
        horizontal_aperture = float(camera.get_horizontal_aperture())
        vertical_aperture = float(camera.get_vertical_aperture())
        fx = width * focal_length / horizontal_aperture if abs(horizontal_aperture) > 1e-12 else 0.0
        fy = height * focal_length / vertical_aperture if abs(vertical_aperture) > 1e-12 else 0.0
        intrinsics = np.array([[fx, 0.0, width * 0.5], [0.0, fy, height * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    projection = None
    prim = stage.GetPrimAtPath(camera_prim_path)
    if prim.IsValid():
        proj_attr = prim.GetAttribute("cameraProjectionType")
        if proj_attr and proj_attr.IsValid():
            projection = proj_attr.Get()
    return {
        "camera_prim_path": camera_prim_path,
        "projection": projection,
        "width": width,
        "height": height,
        "fx": float(intrinsics[0, 0]),
        "fy": float(intrinsics[1, 1]),
        "cx": float(intrinsics[0, 2]),
        "cy": float(intrinsics[1, 2]),
        "K": intrinsics.tolist(),
    }


def _capture_set_semantic_class_label(prim, class_label: str) -> None:
    from pxr import Semantics

    if not prim.IsValid():
        return
    sem_api = Semantics.SemanticsAPI.Apply(prim, "Semantics")
    sem_api.CreateSemanticTypeAttr().Set("class")
    sem_api.CreateSemanticDataAttr().Set(class_label)


def _capture_build_object_class_mapping(
    all_objects_data: list[dict],
    target_prim_path: str,
    max_classes: int = EXPERIMENT_CAPTURE_MAX_OBJECT_CLASSES,
) -> tuple[dict[str, tuple[int, str]], list[dict], dict[str, int]]:
    prim_paths = []
    for obj in all_objects_data:
        path = obj.get("prim_path")
        if path and path not in prim_paths:
            prim_paths.append(path)
    ordered_paths = []
    if target_prim_path in prim_paths:
        ordered_paths.append(target_prim_path)
    ordered_paths.extend([path for path in prim_paths if path != target_prim_path])
    ordered_paths = ordered_paths[:max_classes]
    prim_to_class = {}
    class_entries = []
    label_to_class_id = {}
    for class_id, prim_path in enumerate(ordered_paths, start=1):
        class_label = f"class_{class_id:02d}"
        prim_to_class[prim_path] = (class_id, class_label)
        label_to_class_id[class_label] = class_id
        class_entries.append({
            "class_id": class_id,
            "prim_path": prim_path,
            "label": class_label,
            "is_target": prim_path == target_prim_path,
        })
    return prim_to_class, class_entries, label_to_class_id


def _capture_apply_object_class_semantics(stage, prim_to_class: dict[str, tuple[int, str]]) -> None:
    from pxr import Usd

    for prim_path, (_, class_label) in prim_to_class.items():
        root = stage.GetPrimAtPath(prim_path)
        if not root.IsValid():
            continue
        for prim in Usd.PrimRange(root):
            _capture_set_semantic_class_label(prim, class_label)


def _capture_extract_semantic_payload(semantic_frame) -> tuple[np.ndarray | None, dict | None]:
    if semantic_frame is None:
        return None, None
    if isinstance(semantic_frame, dict):
        data = semantic_frame.get("data")
        info = semantic_frame.get("info")
        return (np.asarray(data) if data is not None else None), (info if isinstance(info, dict) else None)
    return np.asarray(semantic_frame), None


def _capture_collect_labels(payload) -> list[str]:
    labels = []
    if isinstance(payload, str):
        labels.append(payload)
    elif isinstance(payload, dict):
        for value in payload.values():
            if isinstance(value, str):
                labels.append(value)
            elif isinstance(value, (list, tuple)):
                labels.extend([v for v in value if isinstance(v, str)])
    elif isinstance(payload, (list, tuple)):
        labels.extend([v for v in payload if isinstance(v, str)])
    return labels


def _capture_build_semantic_id_to_class_map(info: dict | None, label_to_class_id: dict[str, int]) -> dict[int, int]:
    sid_to_class = {}
    if not info:
        return sid_to_class
    id_maps = []
    for key in ["idToLabels", "idToSemantics"]:
        value = info.get(key)
        if isinstance(value, dict):
            id_maps.append(value)
    for id_map in id_maps:
        for sid_key, payload in id_map.items():
            try:
                sid = int(sid_key)
            except Exception:
                continue
            class_id = 0
            for label in _capture_collect_labels(payload):
                if label in label_to_class_id:
                    class_id = int(label_to_class_id[label])
                    break
            sid_to_class[sid] = class_id
    return sid_to_class


def _capture_semantic_to_class_mask(
    semantic_data: np.ndarray | None,
    expected_hw: tuple[int, int],
    sid_to_class: dict[int, int],
) -> np.ndarray | None:
    if semantic_data is None:
        return None
    arr = np.asarray(semantic_data)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    elif arr.ndim == 1 and arr.size == expected_hw[0] * expected_hw[1]:
        arr = arr.reshape(expected_hw)
    if arr.ndim != 2:
        return None
    flat = np.asarray(arr, dtype=np.uint32).reshape(-1)
    out = np.zeros(flat.shape, dtype=np.uint8)
    for semantic_id in np.unique(flat):
        class_id = sid_to_class.get(int(semantic_id), 0)
        if class_id > 0:
            out[flat == semantic_id] = np.uint8(class_id)
    return out.reshape(arr.shape)


def _capture_rgb_with_retry(camera, world, max_retry_frames: int = 24):
    for _ in range(max_retry_frames + 1):
        rgba = camera.get_rgba()
        if rgba is not None and np.asarray(rgba).size > 0:
            return rgba
        world.step(render=True)
    return None


def _capture_set_prim_visibility(stage, prim_path: str, visible: bool):
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return None
    imageable = UsdGeom.Imageable(prim)
    visibility_attr = imageable.GetVisibilityAttr()
    previous = visibility_attr.Get() if visibility_attr and visibility_attr.IsValid() else None
    visibility_attr.Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)
    return previous


def _capture_restore_prim_visibility(stage, prim_path: str, previous_visibility) -> None:
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    visibility_attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
    if previous_visibility is None:
        visibility_attr.Set(UsdGeom.Tokens.inherited)
    else:
        visibility_attr.Set(previous_visibility)


def _capture_apply_robot_joints(world, robot, controller, joint_positions: np.ndarray, settle_frames: int = 4) -> None:
    if robot is None or joint_positions is None:
        return
    joints = np.asarray(joint_positions, dtype=np.float64)
    try:
        robot.set_joint_positions(joints)
    except Exception:
        pass
    try:
        robot.set_joint_velocities(np.zeros_like(joints))
    except Exception:
        pass
    if controller is not None:
        try:
            from isaacsim.core.utils.types import ArticulationAction

            controller.apply_action(ArticulationAction(joint_positions=joints))
        except Exception:
            pass
    _capture_step(world, settle_frames)


def _capture_load_fixed_bev_pose(pose_json_path: Path | str | None) -> dict | None:
    if pose_json_path is None:
        return None
    path = Path(pose_json_path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        poses = data.get("poses", [])
        if not poses:
            return None
        pose = poses[0]
        cam_pos = pose.get("cam_position")
        cam_quat = pose.get("cam_quaternion_xyzw")
        if cam_pos is None or cam_quat is None:
            return None
        return {
            "pose_json": str(path),
            "cam_position": np.asarray(cam_pos, dtype=np.float64).reshape(3),
            "cam_quaternion_xyzw": np.asarray(cam_quat, dtype=np.float64).reshape(4),
        }
    except Exception:
        return None


def make_experiment_capture_context(
    stage,
    world,
    all_objects_data: list[dict],
    target_prim_path: str,
    robot=None,
    controller=None,
    home_joint_positions: np.ndarray | None = None,
    fixed_bev_pose_json: Path | str | None = None,
    hide_prim_paths: list[str] | tuple[str, ...] | None = None,
    source_camera_prim_path: str = EXPERIMENT_CAPTURE_SOURCE_CAMERA_PRIM_PATH,
    camera_prim_path: str = EXPERIMENT_CAPTURE_CAMERA_PRIM_PATH,
    resolution: tuple[int, int] = (1280, 720),
) -> dict | None:
    """Create a reusable BEV capture camera for experiment debug images."""
    try:
        from isaacsim.sensors.camera import Camera
    except Exception as exc:
        return {"enabled": False, "init_error": f"Camera import failed: {exc}"}

    try:
        _capture_ensure_camera_prim_like_source(stage, source_camera_prim_path, camera_prim_path)
        camera = Camera(
            prim_path=camera_prim_path,
            name="experiment_capture_bev_camera",
            resolution=(int(resolution[0]), int(resolution[1])),
            render_product_path=None,
        )
        world.scene.add(camera)
        camera.initialize()
        prim_to_class, class_entries, label_to_class_id = _capture_build_object_class_mapping(
            all_objects_data=all_objects_data,
            target_prim_path=target_prim_path,
        )
        _capture_apply_object_class_semantics(stage, prim_to_class)
        _capture_step(world, 2)
        return {
            "enabled": True,
            "stage": stage,
            "world": world,
            "camera": camera,
            "camera_prim_path": camera_prim_path,
            "robot": robot,
            "controller": controller,
            "home_joint_positions": (
                np.asarray(home_joint_positions, dtype=np.float64).copy()
                if home_joint_positions is not None
                else None
            ),
            "hide_prim_paths": [str(path) for path in (hide_prim_paths or [])],
            "fixed_bev_pose": _capture_load_fixed_bev_pose(fixed_bev_pose_json),
            "class_entries": class_entries,
            "label_to_class_id": label_to_class_id,
        }
    except Exception as exc:
        return {"enabled": False, "init_error": str(exc)}


def capture_experiment_bev(
    capture_context: dict | None,
    output_dir: Path | str,
    label: str,
    target_prim_path: str,
    height_m: float = EXPERIMENT_CAPTURE_HEIGHT_M,
) -> dict:
    """Save one BEV rgb/depth/class capture and return metadata.

    Capture errors are returned as metadata instead of raising so debug image
    capture never changes experiment success/failure behavior.
    """
    if not capture_context:
        return {"label": label, "enabled": False}
    if not capture_context.get("enabled", False):
        return {"label": label, "enabled": False, "capture_error": capture_context.get("init_error")}
    out_dir = Path(output_dir)
    restore_joint_positions = None
    restore_visibility = []
    try:
        stage = capture_context["stage"]
        world = capture_context["world"]
        camera = capture_context["camera"]
        camera_prim_path = str(capture_context["camera_prim_path"])
        robot = capture_context.get("robot")
        controller = capture_context.get("controller")
        home_joint_positions = capture_context.get("home_joint_positions")
        if robot is not None and home_joint_positions is not None:
            try:
                current_q = robot.get_joint_positions()
                if current_q is not None:
                    restore_joint_positions = np.asarray(current_q, dtype=np.float64).copy()
            except Exception:
                restore_joint_positions = None
            _capture_apply_robot_joints(world, robot, controller, home_joint_positions)
        for prim_path in capture_context.get("hide_prim_paths", []):
            previous = _capture_set_prim_visibility(stage, prim_path, visible=False)
            restore_visibility.append((prim_path, previous))
        if restore_visibility:
            _capture_step(world, 2)

        target_pos, _ = _capture_get_prim_world_pose(stage, target_prim_path)
        if target_pos is None:
            raise RuntimeError(f"Target prim pose unavailable: {target_prim_path}")

        intr = _capture_build_intrinsics_payload(camera, stage, camera_prim_path)
        intrinsics = np.asarray(intr["K"], dtype=np.float64)
        fixed_bev_pose = capture_context.get("fixed_bev_pose")
        camera_pose_source = "target_centered"
        if fixed_bev_pose is not None:
            cam_pos = fixed_bev_pose["cam_position"].copy()
            cam_quat = fixed_bev_pose["cam_quaternion_xyzw"].copy()
            camera_pose_source = fixed_bev_pose.get("pose_json", "fixed_bev_pose")
        else:
            cam_pos = target_pos.copy()
            cam_pos[2] = target_pos[2] + float(height_m)
            cam_quat = _capture_look_at_quat_xyzw(cam_pos, target_pos)
            center = np.array([intr["width"] * 0.5, intr["height"] * 0.5], dtype=np.float64)
            tol_px = np.array([
                intr["width"] * EXPERIMENT_CAPTURE_CENTER_TOL_FRAC,
                intr["height"] * EXPERIMENT_CAPTURE_CENTER_TOL_FRAC,
            ], dtype=np.float64)

            for _ in range(2):
                _capture_set_camera_world_pose(stage, camera_prim_path, cam_pos, cam_quat)
                _capture_step(world, EXPERIMENT_CAPTURE_SETTLE_FRAMES)
                pix = _capture_project_world_to_image(target_pos, cam_pos, cam_quat, intrinsics)
                if pix is None:
                    break
                delta = pix - center
                if abs(delta[0]) <= tol_px[0] and abs(delta[1]) <= tol_px[1]:
                    break
                cam_pos[0] += (delta[0] / max(intrinsics[0, 0], 1e-9)) * float(height_m)
                cam_pos[1] += (delta[1] / max(intrinsics[1, 1], 1e-9)) * float(height_m)
                cam_quat = _capture_look_at_quat_xyzw(cam_pos, target_pos)

        _capture_set_camera_world_pose(stage, camera_prim_path, cam_pos, cam_quat)
        _capture_step(world, EXPERIMENT_CAPTURE_SETTLE_FRAMES)

        rgba = _capture_rgb_with_retry(camera, world)
        if rgba is None:
            raise RuntimeError("Failed to capture RGB frame.")

        out_dir.mkdir(parents=True, exist_ok=True)
        safe_label = str(label).replace("/", "_")
        rgb_path = out_dir / f"{safe_label}.png"

        _capture_save_rgb(rgba, rgb_path)

        actual_cam_pos, actual_cam_quat = _capture_get_prim_world_pose(stage, camera_prim_path)
        if actual_cam_pos is None or actual_cam_quat is None:
            actual_cam_pos = cam_pos
            actual_cam_quat = cam_quat
        rot = _capture_quat_xyzw_to_rotmat(actual_cam_quat)
        cam_matrix = np.eye(4, dtype=np.float64)
        cam_matrix[:3, :3] = rot
        cam_matrix[:3, 3] = actual_cam_pos

        result = {
            "label": label,
            "enabled": True,
            "image": str(rgb_path),
            "camera_pose_source": camera_pose_source,
            "robot_moved_to_home_for_capture": bool(home_joint_positions is not None),
            "hidden_prim_paths": [path for path, _ in restore_visibility],
            "target_position_world": target_pos.tolist(),
            "cam_position": actual_cam_pos.tolist(),
            "cam_quaternion_xyzw": actual_cam_quat.tolist(),
            "cam_matrix": cam_matrix.tolist(),
        }
        for prim_path, previous in reversed(restore_visibility):
            _capture_restore_prim_visibility(stage, prim_path, previous)
        restore_visibility = []
        if restore_joint_positions is not None:
            _capture_apply_robot_joints(world, robot, controller, restore_joint_positions)
        return result
    except Exception as exc:
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_label = str(label).replace("/", "_")
        error_path = out_dir / f"{safe_label}_capture_error.txt"
        error_path.write_text(str(exc), encoding="utf-8")
        try:
            for prim_path, previous in reversed(restore_visibility):
                _capture_restore_prim_visibility(stage, prim_path, previous)
            if restore_joint_positions is not None:
                _capture_apply_robot_joints(world, robot, controller, restore_joint_positions)
        except Exception:
            pass
        return {
            "label": label,
            "enabled": True,
            "dir": str(out_dir),
            "capture_error": str(exc),
            "capture_error_path": str(error_path),
        }
