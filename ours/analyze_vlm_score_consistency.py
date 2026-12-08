#!/usr/bin/env python3
"""Analyze Gemini score consistency results and camera-pose correlations."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATASET_ROOT = REPO_ROOT / "dataset"
MV_VLM_DIR = SCRIPT_DIR / "mv_vlm"
if str(MV_VLM_DIR) not in sys.path:
    sys.path.insert(0, str(MV_VLM_DIR))

from data_utils import (  # noqa: E402
    build_image_path,
    get_camera_intrinsics,
    get_pose_index_to_transforms,
    get_target_class_id,
    read_class_map,
    read_depth_image,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze saved VLM score consistency runs.")
    parser.add_argument("--scene", default="01", help="Scene id prefix, e.g. 01 for dataset/01_robot.")
    parser.add_argument("--scene-nums", default="0-4", help="Scene numbers/ranges, e.g. 0-4 or 000,002.")
    parser.add_argument("--num-views", type=int, default=4, help="Subset K used by vlm_score_consistency.py.")
    parser.add_argument(
        "--input-name",
        default="vlm_score_consistency",
        help="Input/output folder name under each scene directory.",
    )
    return parser.parse_args()


def _parse_scene_nums(spec: str) -> list[int]:
    nums: list[int] = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            start = int(left)
            end = int(right)
            step = 1 if end >= start else -1
            nums.extend(range(start, end + step, step))
        else:
            nums.append(int(part))
    out: list[int] = []
    seen = set()
    for n in nums:
        if n not in seen:
            out.append(n)
            seen.add(n)
    return out


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _stats(values: list[float] | np.ndarray) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "median": None, "max": None}
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
    }


def _rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.shape[0], dtype=np.float64)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_values[j] == sorted_values[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.size < 2:
        return None
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= 1e-12:
        return None
    return float(np.dot(x, y) / denom)


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(np.sum(mask)) < 2:
        return None
    return _pearson(_rankdata(x[mask]), _rankdata(y[mask]))


def _pairwise_correlations(scores: np.ndarray) -> tuple[dict[str, float | int | None], dict[str, float | int | None]]:
    pearsons = []
    spearmans = []
    for i, j in itertools.combinations(range(scores.shape[0]), 2):
        p = _pearson(scores[i], scores[j])
        s = _spearman(scores[i], scores[j])
        if p is not None:
            pearsons.append(p)
        if s is not None:
            spearmans.append(s)
    return _stats(pearsons), _stats(spearmans)


def _load_scores(view_dir: Path) -> np.ndarray:
    rows = []
    for path in sorted(view_dir.glob("repeat_[0-9][0-9].json")):
        try:
            data = _load_json(path)
            scores = data.get("Direction scores", data.get("direction_scores"))
            if isinstance(scores, list) and len(scores) == 12:
                rows.append([float(x) for x in scores])
        except Exception:
            continue
    return np.asarray(rows, dtype=np.float64)


def _estimate_target_world(
    scene_dir: Path,
    idx: int,
    target_class_id: int,
    c2w: np.ndarray,
) -> tuple[np.ndarray | None, int, float]:
    class_path = Path(build_image_path(str(scene_dir / "views" / "class"), idx))
    depth_path = Path(build_image_path(str(scene_dir / "views" / "depth"), idx))
    intr_path = scene_dir / "views" / "intrinsics.json"
    class_map = read_class_map(str(class_path))
    depth = read_depth_image(str(depth_path))
    fx, fy, cx, cy, width, height = get_camera_intrinsics(str(intr_path))
    mask = (class_map == int(target_class_id)) & np.isfinite(depth) & (depth > 0)
    target_area_px = int(np.sum(mask))
    target_area_frac = float(target_area_px / max(1, int(width) * int(height)))
    if target_area_px == 0:
        return None, target_area_px, target_area_frac
    ys, xs = np.where(mask)
    if xs.size > 5000:
        step = max(1, xs.size // 5000)
        xs = xs[::step]
        ys = ys[::step]
    z = depth[ys, xs].astype(np.float64)
    x = (xs.astype(np.float64) - cx) * z / fx
    y = -(ys.astype(np.float64) - cy) * z / fy
    p_cam = np.stack([x, y, -z, np.ones_like(z)], axis=1)
    p_world = (np.asarray(c2w, dtype=np.float64) @ p_cam.T).T[:, :3]
    return np.median(p_world, axis=0), target_area_px, target_area_frac


def _camera_pose_metrics(scene_dir: Path, scene_num: int, idx: int) -> dict[str, Any]:
    pose_path = scene_dir / "views" / "pose.json"
    pose_map = get_pose_index_to_transforms(str(pose_path))
    target_class_id = get_target_class_id(str(pose_path))
    c2w = np.asarray(pose_map[int(idx)]["c2w"], dtype=np.float64)
    cam_pos = c2w[:3, 3]
    camera_forward = -c2w[:3, 2]
    camera_forward = camera_forward / max(1e-12, float(np.linalg.norm(camera_forward)))
    top_down_score = float(np.clip(-camera_forward[2], -1.0, 1.0))
    target_world, target_area_px, target_area_frac = _estimate_target_world(scene_dir, idx, target_class_id, c2w)
    target_distance = None
    elevation_angle = None
    if target_world is not None:
        delta = cam_pos - target_world
        target_distance = float(np.linalg.norm(delta))
        horizontal = float(np.linalg.norm(delta[:2]))
        elevation_angle = float(math.degrees(math.atan2(delta[2], max(horizontal, 1e-12))))
    return {
        "scene_num": int(scene_num),
        "view_idx": int(idx),
        "camera_x": float(cam_pos[0]),
        "camera_y": float(cam_pos[1]),
        "camera_z": float(cam_pos[2]),
        "top_down_score": top_down_score,
        "target_distance_m": target_distance,
        "target_elevation_angle_deg": elevation_angle,
        "target_area_px": int(target_area_px),
        "target_area_frac": target_area_frac,
    }


def _analyze_view(scene_dir: Path, scene_num: int, idx: int, view_dir: Path) -> dict[str, Any] | None:
    scores = _load_scores(view_dir)
    if scores.size == 0:
        return None
    top1 = np.argmax(scores, axis=1) + 1
    unique, counts = np.unique(top1, return_counts=True)
    best_mode_idx = int(unique[int(np.argmax(counts))])
    best_mode_count = int(np.max(counts))
    sorted_scores = np.sort(scores, axis=1)
    margins = sorted_scores[:, -1] - sorted_scores[:, -2]
    direction_stds = np.std(scores, axis=0, ddof=1) if scores.shape[0] > 1 else np.zeros(12)
    pearson_stats, spearman_stats = _pairwise_correlations(scores)
    pose = _camera_pose_metrics(scene_dir, scene_num, idx)
    result = {
        **pose,
        "num_repeats": int(scores.shape[0]),
        "avg_direction_std": float(np.mean(direction_stds)),
        "max_direction_std": float(np.max(direction_stds)),
        "overall_mean_mean": float(np.mean(np.mean(scores, axis=1))),
        "overall_mean_std": float(np.std(np.mean(scores, axis=1), ddof=1)) if scores.shape[0] > 1 else 0.0,
        "all_score_mean": float(np.mean(scores)),
        "all_score_std": float(np.std(scores, ddof=1)) if scores.size > 1 else 0.0,
        "top1_mode": best_mode_idx,
        "top1_mode_count": best_mode_count,
        "top1_mode_agreement": float(best_mode_count / scores.shape[0]),
        "top1_unique_count": int(len(unique)),
        "score_margin_mean": float(np.mean(margins)),
        "score_margin_std": float(np.std(margins, ddof=1)) if margins.size > 1 else 0.0,
        "pairwise_pearson_mean": pearson_stats["mean"],
        "pairwise_pearson_std": pearson_stats["std"],
        "pairwise_spearman_mean": spearman_stats["mean"],
        "pairwise_spearman_std": spearman_stats["std"],
    }
    return result


def _correlation_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pose_keys = [
        "camera_z",
        "top_down_score",
        "target_distance_m",
        "target_elevation_angle_deg",
        "target_area_frac",
    ]
    consistency_keys = [
        "avg_direction_std",
        "overall_mean_std",
        "top1_mode_agreement",
        "top1_unique_count",
        "score_margin_mean",
        "pairwise_pearson_mean",
        "pairwise_spearman_mean",
    ]
    out = []
    for x_key in pose_keys:
        x = np.asarray([r.get(x_key, np.nan) for r in rows], dtype=np.float64)
        for y_key in consistency_keys:
            y = np.asarray([r.get(y_key, np.nan) for r in rows], dtype=np.float64)
            mask = np.isfinite(x) & np.isfinite(y)
            out.append(
                {
                    "x": x_key,
                    "y": y_key,
                    "n": int(np.sum(mask)),
                    "pearson": _pearson(x[mask], y[mask]) if int(np.sum(mask)) >= 2 else None,
                    "spearman": _spearman(x[mask], y[mask]) if int(np.sum(mask)) >= 2 else None,
                }
            )
    return out


def _metric_correlation_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = [
        "avg_direction_std",
        "overall_mean_std",
        "top1_mode_agreement",
        "top1_unique_count",
        "score_margin_mean",
        "pairwise_pearson_mean",
        "pairwise_spearman_mean",
    ]
    out = []
    for x_key, y_key in itertools.combinations(keys, 2):
        x = np.asarray([r.get(x_key, np.nan) for r in rows], dtype=np.float64)
        y = np.asarray([r.get(y_key, np.nan) for r in rows], dtype=np.float64)
        mask = np.isfinite(x) & np.isfinite(y)
        out.append(
            {
                "x": x_key,
                "y": y_key,
                "n": int(np.sum(mask)),
                "pearson": _pearson(x[mask], y[mask]) if int(np.sum(mask)) >= 2 else None,
                "spearman": _spearman(x[mask], y[mask]) if int(np.sum(mask)) >= 2 else None,
            }
        )
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _print_summary(
    rows: list[dict[str, Any]],
    correlations: list[dict[str, Any]],
    metric_correlations: list[dict[str, Any]],
) -> None:
    print("\n=== VLM Consistency Analysis ===")
    print(f"views={len(rows)} repeats_per_view={sorted(set(int(r['num_repeats']) for r in rows))}")
    for key in [
        "avg_direction_std",
        "overall_mean_std",
        "top1_mode_agreement",
        "top1_unique_count",
        "score_margin_mean",
        "pairwise_pearson_mean",
        "pairwise_spearman_mean",
    ]:
        st = _stats([float(r[key]) for r in rows if r.get(key) is not None])
        print(
            f"{key:24s} mean={st['mean']:.4f} std={st['std']:.4f} "
            f"min={st['min']:.4f} median={st['median']:.4f} max={st['max']:.4f}"
        )

    print("\nTop views by stability (low avg_direction_std):")
    for row in sorted(rows, key=lambda r: float(r["avg_direction_std"]))[:5]:
        print(
            f"  scene_{row['scene_num']:03d} idx_{row['view_idx']:04d} "
            f"avg_std={row['avg_direction_std']:.4f} top1_agree={row['top1_mode_agreement']:.2f} "
            f"pearson={row['pairwise_pearson_mean']:.3f} topdown={row['top_down_score']:.3f}"
        )

    print("\nLeast stable views (high avg_direction_std):")
    for row in sorted(rows, key=lambda r: float(r["avg_direction_std"]), reverse=True)[:5]:
        print(
            f"  scene_{row['scene_num']:03d} idx_{row['view_idx']:04d} "
            f"avg_std={row['avg_direction_std']:.4f} top1_agree={row['top1_mode_agreement']:.2f} "
            f"pearson={row['pairwise_pearson_mean']:.3f} topdown={row['top_down_score']:.3f}"
        )

    interesting = [
        ("top_down_score", "avg_direction_std"),
        ("top_down_score", "top1_mode_agreement"),
        ("camera_z", "avg_direction_std"),
        ("target_area_frac", "avg_direction_std"),
        ("score_margin_mean", "top1_mode_agreement"),
    ]
    print("\nSelected correlations:")
    for x_key, y_key in interesting:
        hit = next((c for c in correlations if c["x"] == x_key and c["y"] == y_key), None)
        if hit is None:
            continue
        print(
            f"  {x_key:24s} vs {y_key:24s}: "
            f"pearson={hit['pearson'] if hit['pearson'] is not None else float('nan'):.3f}, "
            f"spearman={hit['spearman'] if hit['spearman'] is not None else float('nan'):.3f}, n={hit['n']}"
        )

    print("\nSelected metric correlations:")
    for x_key, y_key in [
        ("avg_direction_std", "top1_mode_agreement"),
        ("pairwise_pearson_mean", "top1_mode_agreement"),
        ("score_margin_mean", "top1_mode_agreement"),
    ]:
        hit = next((c for c in metric_correlations if c["x"] == x_key and c["y"] == y_key), None)
        if hit is None:
            hit = next((c for c in metric_correlations if c["x"] == y_key and c["y"] == x_key), None)
        if hit is None:
            continue
        print(
            f"  {x_key:24s} vs {y_key:24s}: "
            f"pearson={hit['pearson'] if hit['pearson'] is not None else float('nan'):.3f}, "
            f"spearman={hit['spearman'] if hit['spearman'] is not None else float('nan'):.3f}, n={hit['n']}"
        )


def main() -> None:
    args = _parse_args()
    scene_nums = _parse_scene_nums(args.scene_nums)
    rows: list[dict[str, Any]] = []
    for scene_num in scene_nums:
        scene_dir = DATASET_ROOT / f"{args.scene}_robot" / f"scene_{scene_num:03d}"
        result_dir = scene_dir / args.input_name / f"best_subset_{int(args.num_views)}" / "idx_outputs"
        if not result_dir.is_dir():
            print(f"[WARN] missing consistency result dir: {result_dir}")
            continue
        for view_dir in sorted(result_dir.glob("idx_*")):
            idx = int(view_dir.name.split("_")[-1])
            row = _analyze_view(scene_dir, scene_num, idx, view_dir)
            if row is not None:
                rows.append(row)

    if not rows:
        raise RuntimeError("No consistency rows found.")

    correlations = _correlation_table(rows)
    metric_correlations = _metric_correlation_table(rows)
    out_dir = DATASET_ROOT / f"{args.scene}_robot" / args.input_name / f"best_subset_{int(args.num_views)}"
    _write_csv(out_dir / "pose_consistency_analysis.csv", rows)
    _write_csv(out_dir / "pose_consistency_correlations.csv", correlations)
    _write_csv(out_dir / "metric_correlations.csv", metric_correlations)
    _save_json(
        out_dir / "analysis_summary.json",
        {
            "scene": args.scene,
            "scene_nums": scene_nums,
            "num_views": int(args.num_views),
            "num_rows": len(rows),
            "metric_stats": {
                key: _stats([float(r[key]) for r in rows if r.get(key) is not None])
                for key in [
                    "avg_direction_std",
                    "overall_mean_std",
                    "top1_mode_agreement",
                    "top1_unique_count",
                    "score_margin_mean",
                    "pairwise_pearson_mean",
                    "pairwise_spearman_mean",
                ]
            },
            "rows": rows,
            "correlations": correlations,
            "metric_correlations": metric_correlations,
        },
    )
    _print_summary(rows, correlations, metric_correlations)
    print(f"\nSaved: {out_dir / 'analysis_summary.json'}")
    print(f"Saved: {out_dir / 'pose_consistency_analysis.csv'}")
    print(f"Saved: {out_dir / 'pose_consistency_correlations.csv'}")
    print(f"Saved: {out_dir / 'metric_correlations.csv'}")


if __name__ == "__main__":
    main()
