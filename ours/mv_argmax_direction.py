"""Multi-view argmax baseline: multi-view VLM scores with naive argmax selection.

The VLM scores the same N per-image directions on the same K active-perception
views that our method uses. Instead of the proposed projection-weighted 3D
aggregation, this baseline simply takes the single highest-scoring
(view, direction) pair and executes it.

A per-image direction constrains a 3D direction only up to a half-plane, so the
representative is taken perpendicular to that view's optical axis, i.e. the
direction that moves the object parallel to the image plane. That is also where
our own per-view weight w_i = (d_i/L_i)^gamma attains its maximum, so this is
the most favourable 3D realisation of this baseline rather than a
strawman.

Reads only cached Gemini responses - it never calls the VLM. Writes a
final_3d_direction.json with the same schema that experiment_ours.py consumes,
so no change to the experiment runner is required.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MV_VLM_DIR = SCRIPT_DIR / "mv_vlm"
sys.path.insert(0, str(MV_VLM_DIR))

from data_utils import get_pose_index_to_transforms, rotate_direction_scores_180  # noqa: E402

DATASET_ROOT = REPO_ROOT / "dataset"
MIN_LATITUDE_DEG = 10.0  # same feasibility constraint as the candidate grid in vlm_aggregate.py


def _parse_args() -> argparse.Namespace:
	p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	p.add_argument("--scene", required=True, help="Scene id, e.g. 01")
	p.add_argument("--scene-num", required=True, help="Scene number, e.g. 000")
	p.add_argument("--num-views", type=int, default=4, help="K, the subset size to read.")
	p.add_argument("--num-clock-dirs", type=int, default=12, help="N, directions scored per image.")
	p.add_argument(
		"--ap-dir-name",
		required=True,
		help=(
			"AP directory the result is written under, e.g. active_perception_mvmax. "
			"Required, and must differ from --response-ap-dir-name so that the main "
			"active_perception/vlm_ours result is never overwritten."
		),
	)
	p.add_argument(
		"--response-ap-dir-name",
		default="active_perception",
		help="AP directory holding the AP subset and the cached Gemini responses.",
	)
	p.add_argument(
		"--min-latitude-deg",
		type=float,
		default=MIN_LATITUDE_DEG,
		help="Reject directions below this elevation, matching the candidate grid of the main method.",
	)
	p.add_argument("--output-subdir", default="vlm_ours", help="Output directory name under the AP dir.")
	return p.parse_args()


def _peak_image_delta(index: int, num_dirs: int) -> tuple[float, float]:
	"""Image delta (dx, dy) at which score index `index` peaks.

	Inverts _interpolate_clock_score_from_image_delta in vlm_aggregate.py, whose
	convention is angle = atan2(-dx, -dy) and index i peaking at (i+1)*step.
	The existing y-axis mirror is preserved so that this baseline sees exactly
	the same score-to-image mapping as the proposed method.
	"""
	a = math.radians((index + 1) * 360.0 / float(num_dirs))
	return -math.sin(a), -math.cos(a)


def _project(w2c: np.ndarray, K: np.ndarray, point_world: np.ndarray):
	"""Same pinhole projection as _project_point in vlm_aggregate.py."""
	p_cam = w2c @ np.array([*point_world, 1.0], dtype=np.float64)
	z = float(p_cam[2])
	if abs(z) < 1e-4:
		return None
	return (float(K[0, 0] * p_cam[0] / z + K[0, 2]), float(K[1, 1] * p_cam[1] / z + K[1, 2]), z)


def _assert_round_trip(w2c, K, grasp_world, d_world, dx, dy, view_idx, j, rho: float = 0.1) -> None:
	"""The lifted 3D direction must project back onto the image direction it came from."""
	p0 = _project(w2c, K, grasp_world)
	p1 = _project(w2c, K, grasp_world + rho * d_world)
	if p0 is None or p1 is None:
		raise RuntimeError(f"view {view_idx}: grasp point not projectable")
	du, dv = p1[0] - p0[0], p1[1] - p0[1]
	want = math.degrees(math.atan2(dy, dx)) % 360.0
	got = math.degrees(math.atan2(dv, du)) % 360.0
	err = abs((got - want + 180.0) % 360.0 - 180.0)
	if err > 1.0:
		raise RuntimeError(
			f"view {view_idx} direction {j + 1}: lifted direction projects to {got:.1f} deg "
			f"but the score bin is at {want:.1f} deg (off by {err:.1f} deg)"
		)


def main() -> None:
	args = _parse_args()
	scene_num_int = int(args.scene_num)
	scene_dir = DATASET_ROOT / f"{args.scene}_robot" / f"scene_{scene_num_int:03d}"
	views_dir = scene_dir / "views"
	if str(args.ap_dir_name) == str(args.response_ap_dir_name):
		raise SystemExit(
			"--ap-dir-name must differ from --response-ap-dir-name; writing the baseline into "
			f"{args.ap_dir_name}/{args.output_subdir} would overwrite the main result."
		)
	ap_root = scene_dir / str(args.ap_dir_name)
	response_root = scene_dir / str(args.response_ap_dir_name)

	# Subset and cached responses both come from the real AP run, so this baseline
	# sees exactly the same views and the same VLM outputs as the proposed method.
	subset_path = response_root / "subset" / f"best_subset_{int(args.num_views)}.json"
	if not subset_path.is_file():
		raise FileNotFoundError(f"Subset json not found: {subset_path}")
	selected_indices = [int(i) for i in json.loads(subset_path.read_text())["selected_indices"]]

	intr = json.loads((views_dir / "intrinsics.json").read_text())
	fx, fy = float(intr["fx"]), float(intr["fy"])
	K = np.asarray(intr["K"], dtype=np.float64)
	pose_map = get_pose_index_to_transforms(str(views_dir / "pose.json"))
	grasp_world = np.asarray(
		json.loads((scene_dir / "bev" / "target_point.json").read_text())["grasp_position_world"],
		dtype=np.float64,
	)

	idx_dir = response_root / str(args.output_subdir) / "idx_outputs"
	n = int(args.num_clock_dirs)
	min_z = float(np.sin(np.deg2rad(float(args.min_latitude_deg))))

	candidates = []  # (score, z, view_idx, dir_idx, unit direction)
	used_views = []
	for view_idx in selected_indices:
		resp_path = idx_dir / f"idx_{view_idx:04d}_gemini_response.json"
		if not resp_path.is_file():
			print(f"[WARN] missing cached response, skipping view {view_idx}: {resp_path}", flush=True)
			continue
		resp = json.loads(resp_path.read_text())
		scores = resp.get("Direction scores", resp.get("direction_scores"))
		if not isinstance(scores, list) or len(scores) != n:
			print(f"[WARN] view {view_idx} has {len(scores) if isinstance(scores, list) else '?'} scores, expected {n}; skipping", flush=True)
			continue
		arr = np.asarray([float(x) for x in scores], dtype=np.float32)
		if bool(resp.get("image_rotated_180", False)):
			arr = rotate_direction_scores_180(arr)
		c2w = np.asarray(pose_map[view_idx]["c2w"], dtype=np.float64)
		R_c2w = c2w[:3, :3]
		w2c = np.linalg.inv(c2w)
		p0 = _project(w2c, K, grasp_world)
		if p0 is None:
			print(f"[WARN] grasp point not projectable in view {view_idx}; skipping", flush=True)
			continue
		z0 = p0[2]
		used_views.append(int(view_idx))
		for j in range(n):
			dx, dy = _peak_image_delta(j, n)
			# A step along d_cam projects to (fx*a/z0, fy*b/z0), so the camera-frame
			# components must carry sign(z0). This dataset stores the scene at negative
			# z, which mirrors both image axes; deriving the sign from z0 rather than
			# assuming it keeps this correct under either convention.
			d_cam = z0 * np.array([dx / fx, dy / fy, 0.0], dtype=np.float64)
			d_cam /= np.linalg.norm(d_cam)
			d_world = R_c2w @ d_cam
			d_world /= np.linalg.norm(d_world)
			_assert_round_trip(w2c, K, grasp_world, d_world, dx, dy, view_idx, j)
			candidates.append((float(arr[j]), float(d_world[2]), int(view_idx), int(j), d_world))

	if not candidates:
		raise RuntimeError(f"No usable cached VLM responses under {idx_dir}")

	feasible = [c for c in candidates if c[1] >= min_z]
	latitude_filtered = bool(feasible)
	pool = feasible if feasible else candidates
	if not feasible:
		print(
			f"[WARN] no candidate reaches {args.min_latitude_deg} deg elevation; "
			"falling back to the unfiltered argmax",
			flush=True,
		)
	# Rank by VLM score, then by elevation so ties resolve toward the more liftable direction.
	pool_sorted = sorted(pool, key=lambda c: (-c[0], -c[1], c[2], c[3]))
	best_score, best_z, best_view, best_dir_idx, best_direction = pool_sorted[0]
	num_tied = sum(1 for c in pool if abs(c[0] - best_score) < 1e-9)

	out_dir = ap_root / str(args.output_subdir)
	out_dir.mkdir(parents=True, exist_ok=True)
	direction = [float(x) for x in best_direction.tolist()]
	payload = {
		"scene": args.scene,
		"scene_num": f"{scene_num_int:03d}",
		"source": f"{args.ap_dir_name}/{args.output_subdir}",
		"ap_only": True,
		"method": "multi_view_per_image_argmax",
		"num_clock_dirs": n,
		"geometry_enabled": False,
		"best_dir_idx": int(best_dir_idx),
		"best_direction": direction,
		"best_score": float(best_score),
		"vlm_best_dir_idx": int(best_dir_idx),
		"vlm_best_direction": direction,
		"vlm_best_score": float(best_score),
		"argmax_view_index": int(best_view),
		"argmax_direction_index": int(best_dir_idx),
		"argmax_direction_label": int(best_dir_idx) + 1,
		"num_candidates": len(candidates),
		"num_tied_at_max": int(num_tied),
		"latitude_filter_applied": latitude_filtered,
		"min_latitude_deg": float(args.min_latitude_deg),
		"selected_indices": [int(i) for i in selected_indices],
		"used_selected_indices": used_views,
		"num_views_in_aggregate": len(used_views),
		"response_source": str(idx_dir),
		"subset_json_path": str(subset_path),
	}
	out_path = out_dir / "final_3d_direction.json"
	out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
	print(
		f"[OK] scene_{scene_num_int:03d}: argmax over {len(candidates)} (view, direction) pairs "
		f"-> view {best_view}, direction {best_dir_idx + 1}/{n}, score {best_score:.2f}, "
		f"elevation {math.degrees(math.asin(max(-1.0, min(1.0, best_z)))):.1f} deg"
		f"{'' if num_tied == 1 else f', {num_tied} tied at max'}",
		flush=True,
	)
	print(f"     {out_path}", flush=True)


if __name__ == "__main__":
	main()
