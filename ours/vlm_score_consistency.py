#!/usr/bin/env python3
"""Measure Gemini direction-score consistency on fixed best-subset views.

The script repeatedly queries Gemini with the exact same marked single-view
image, then reports per-clock-direction score statistics and the statistics of
the per-response mean over all 12 directions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DATASET_ROOT = REPO_ROOT / "dataset"
MV_VLM_DIR = SCRIPT_DIR / "mv_vlm"
if str(MV_VLM_DIR) not in sys.path:
    sys.path.insert(0, str(MV_VLM_DIR))

from data_utils import (  # noqa: E402
    build_image_path,
    draw_yellow_circle,
    get_pose_index_to_transforms,
    get_pose_reached_indices,
    get_query_point_from_class_map,
    get_target_class_id,
    read_class_map,
    rotate_image_180,
    rotate_point_180,
    should_rotate_image_180,
)
from gemini_utils import gemini_version, get_gemini_response, parse_single_view_response  # noqa: E402
from prompt import prompt_single  # noqa: E402


CLOCK_DIRECTIONS = tuple(range(1, 13))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Gemini repeatedly on best-subset views and summarize direction-score consistency. "
            "Default evaluates dataset/01_robot scenes 000-004, 4 best-subset views, 20 repeats."
        )
    )
    parser.add_argument("--scene", default="01", help="Scene id prefix, e.g. 01 for dataset/01_robot.")
    parser.add_argument(
        "--scene-nums",
        default="0-4",
        help="Scene numbers/ranges, e.g. 0-4 or 0,2,4 or 000-004.",
    )
    parser.add_argument("--num-views", type=int, default=4, help="Best-subset K to read.")
    parser.add_argument("--repeats", type=int, default=20, help="Number of Gemini calls per selected view.")
    parser.add_argument(
        "--output-name",
        default="vlm_score_consistency",
        help="Output folder name under each scene directory.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare/check inputs and print the planned calls without calling Gemini.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing valid repeat JSON files and query Gemini again.",
    )
    parser.add_argument(
        "--sleep-sec",
        type=float,
        default=0.0,
        help="Optional delay between Gemini calls to avoid rate-limit spikes.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Stop immediately if one Gemini call fails. By default, failed repeats are recorded and skipped in stats.",
    )
    parser.add_argument(
        "--print-direction-stats",
        action="store_true",
        help="Also print 12 per-direction mean/std values for every selected view.",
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
    seen = set()
    out = []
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


def _stats(values: np.ndarray) -> dict[str, float | int | None]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "n": 0,
            "mean": None,
            "std": None,
            "min": None,
            "p25": None,
            "median": None,
            "p75": None,
            "max": None,
        }
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "p75": float(np.percentile(arr, 75)),
        "max": float(np.max(arr)),
    }


def _format_mean_std(stats: dict[str, float | int | None]) -> str:
    if not stats or stats.get("n", 0) == 0:
        return "n/a"
    return f"{float(stats['mean']):.3f}+/-{float(stats['std']):.3f}"


def _valid_score_json(path: Path) -> tuple[bool, dict[str, Any] | None]:
    try:
        data = _load_json(path)
        scores = data.get("Direction scores", data.get("direction_scores", None))
        if not isinstance(scores, list) or len(scores) != 12:
            return False, None
        data["Direction scores"] = [float(x) for x in scores]
        return True, data
    except Exception:
        return False, None


def _load_subset(scene_dir: Path, num_views: int) -> tuple[Path, list[int]]:
    subset_path = scene_dir / "subset" / f"best_subset_{int(num_views)}.json"
    if not subset_path.is_file():
        raise FileNotFoundError(f"Best subset JSON not found: {subset_path}")
    subset = _load_json(subset_path)
    selected = [int(i) for i in subset.get("selected_indices", [])]
    if len(selected) != int(num_views):
        raise RuntimeError(
            f"{subset_path} has {len(selected)} selected_indices, expected {int(num_views)}. "
            "Regenerate the best subset first."
        )
    return subset_path, selected


def _prepare_marked_image(
    scene_dir: Path,
    idx: int,
    target_class_id: int,
    c2w: np.ndarray,
    view_out_dir: Path,
) -> dict[str, Any]:
    rgb_path = Path(build_image_path(str(scene_dir / "views" / "rgb"), int(idx)))
    class_path = Path(build_image_path(str(scene_dir / "views" / "class"), int(idx)))
    if not rgb_path.is_file():
        raise FileNotFoundError(f"RGB image missing: {rgb_path}")
    if not class_path.is_file():
        raise FileNotFoundError(f"Class image missing: {class_path}")

    class_map = read_class_map(str(class_path))
    query_point = get_query_point_from_class_map(class_map, target_class_id)
    marked_image = draw_yellow_circle(str(rgb_path), query_point)
    rotate_180 = should_rotate_image_180(c2w)
    if rotate_180:
        marked_image = rotate_image_180(marked_image)

    h, w = class_map.shape[:2]
    display_query_point = rotate_point_180(query_point, w, h) if rotate_180 else query_point

    view_out_dir.mkdir(parents=True, exist_ok=True)
    input_path = view_out_dir / "input_with_query.png"
    if not input_path.is_file():
        cv2.imwrite(str(input_path), marked_image)

    return {
        "rgb_path": str(rgb_path),
        "class_path": str(class_path),
        "query_point": [int(query_point[0]), int(query_point[1])],
        "display_query_point": [int(display_query_point[0]), int(display_query_point[1])],
        "image_rotated_180": bool(rotate_180),
        "input_with_query_path": str(input_path),
        "marked_image": marked_image,
    }


def _query_one_repeat(
    marked_image: np.ndarray,
    view_out_dir: Path,
    repeat_idx: int,
    image_info: dict[str, Any],
    force: bool,
) -> dict[str, Any]:
    repeat_json_path = view_out_dir / f"repeat_{repeat_idx:02d}.json"
    raw_text_path = view_out_dir / f"repeat_{repeat_idx:02d}_raw.txt"
    if not force:
        valid, cached = _valid_score_json(repeat_json_path)
        if valid and cached is not None:
            return {
                "repeat": int(repeat_idx),
                "ok": True,
                "used_cached_response": True,
                "elapsed_sec": 0.0,
                "response_json_path": str(repeat_json_path),
                "raw_text_path": str(raw_text_path),
                "scores": cached["Direction scores"],
                "parsed_response": cached,
            }

    start = time.time()
    response = get_gemini_response(prompt_single, marked_image)
    elapsed = time.time() - start
    raw_text = getattr(response, "text", "")
    raw_text_path.write_text(raw_text, encoding="utf-8")
    parsed = parse_single_view_response(raw_text)
    parsed["gemini_version"] = gemini_version
    parsed["repeat"] = int(repeat_idx)
    parsed["image_rotated_180"] = bool(image_info["image_rotated_180"])
    parsed["query_point"] = image_info["query_point"]
    parsed["display_query_point"] = image_info["display_query_point"]
    parsed["input_with_query_path"] = image_info["input_with_query_path"]
    parsed["elapsed_sec"] = float(elapsed)
    _save_json(repeat_json_path, parsed)

    return {
        "repeat": int(repeat_idx),
        "ok": True,
        "used_cached_response": False,
        "elapsed_sec": float(elapsed),
        "response_json_path": str(repeat_json_path),
        "raw_text_path": str(raw_text_path),
        "scores": parsed["Direction scores"],
        "parsed_response": parsed,
    }


def _summarize_view(scene_num: int, idx: int, repeat_results: list[dict[str, Any]]) -> dict[str, Any]:
    ok_results = [r for r in repeat_results if r.get("ok") and r.get("scores") is not None]
    scores = np.asarray([r["scores"] for r in ok_results], dtype=np.float64)
    if scores.size == 0:
        return {
            "scene_num": int(scene_num),
            "view_idx": int(idx),
            "num_success": 0,
            "num_failed": len(repeat_results),
            "direction_stats": [],
            "overall_mean_stats": _stats(np.asarray([], dtype=np.float64)),
            "all_score_stats": _stats(np.asarray([], dtype=np.float64)),
            "avg_direction_std": None,
            "max_direction_std": None,
            "best_direction_counts": {},
            "best_direction_entropy": None,
        }

    direction_stats = []
    direction_stds = []
    for col, clock in enumerate(CLOCK_DIRECTIONS):
        st = _stats(scores[:, col])
        direction_stats.append({"clock_direction": int(clock), **st})
        if st["std"] is not None:
            direction_stds.append(float(st["std"]))

    best_dirs = np.argmax(scores, axis=1) + 1
    counts = {str(int(clock)): int(np.sum(best_dirs == clock)) for clock in CLOCK_DIRECTIONS}
    probs = np.asarray([c for c in counts.values()], dtype=np.float64) / max(1, len(best_dirs))
    nonzero_probs = probs[probs > 0]
    entropy = float(-np.sum(nonzero_probs * np.log2(nonzero_probs))) if nonzero_probs.size else 0.0

    return {
        "scene_num": int(scene_num),
        "view_idx": int(idx),
        "num_success": int(scores.shape[0]),
        "num_failed": int(len(repeat_results) - scores.shape[0]),
        "direction_stats": direction_stats,
        "overall_mean_stats": _stats(np.mean(scores, axis=1)),
        "all_score_stats": _stats(scores.reshape(-1)),
        "avg_direction_std": float(np.mean(direction_stds)) if direction_stds else None,
        "max_direction_std": float(np.max(direction_stds)) if direction_stds else None,
        "best_direction_counts": counts,
        "best_direction_entropy": entropy,
    }


def _write_view_csv(scene_out_dir: Path, view_summaries: list[dict[str, Any]]) -> None:
    direction_csv = scene_out_dir / "direction_stats.csv"
    with direction_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scene_num",
                "view_idx",
                "clock_direction",
                "n",
                "mean",
                "std",
                "min",
                "p25",
                "median",
                "p75",
                "max",
            ],
        )
        writer.writeheader()
        for summary in view_summaries:
            for st in summary["direction_stats"]:
                row = {
                    "scene_num": f"{int(summary['scene_num']):03d}",
                    "view_idx": f"{int(summary['view_idx']):04d}",
                    **st,
                }
                writer.writerow(row)

    view_csv = scene_out_dir / "view_summary.csv"
    with view_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scene_num",
                "view_idx",
                "num_success",
                "num_failed",
                "avg_direction_std",
                "max_direction_std",
                "overall_mean_mean",
                "overall_mean_std",
                "all_score_mean",
                "all_score_std",
                "best_direction_mode",
                "best_direction_mode_count",
                "best_direction_entropy",
            ],
        )
        writer.writeheader()
        for summary in view_summaries:
            counts = {int(k): int(v) for k, v in summary["best_direction_counts"].items()}
            mode_dir = max(counts, key=counts.get) if counts else None
            mode_count = counts.get(mode_dir, 0) if mode_dir is not None else 0
            overall = summary["overall_mean_stats"]
            all_score = summary["all_score_stats"]
            writer.writerow(
                {
                    "scene_num": f"{int(summary['scene_num']):03d}",
                    "view_idx": f"{int(summary['view_idx']):04d}",
                    "num_success": summary["num_success"],
                    "num_failed": summary["num_failed"],
                    "avg_direction_std": summary["avg_direction_std"],
                    "max_direction_std": summary["max_direction_std"],
                    "overall_mean_mean": overall["mean"],
                    "overall_mean_std": overall["std"],
                    "all_score_mean": all_score["mean"],
                    "all_score_std": all_score["std"],
                    "best_direction_mode": mode_dir,
                    "best_direction_mode_count": mode_count,
                    "best_direction_entropy": summary["best_direction_entropy"],
                }
            )


def _run_scene(args: argparse.Namespace, scene_num: int) -> dict[str, Any]:
    scene_dir = DATASET_ROOT / f"{args.scene}_robot" / f"scene_{scene_num:03d}"
    if not scene_dir.is_dir():
        raise FileNotFoundError(f"Scene directory not found: {scene_dir}")

    subset_path, selected_indices = _load_subset(scene_dir, args.num_views)
    pose_path = scene_dir / "views" / "pose.json"
    pose_map = get_pose_index_to_transforms(str(pose_path))
    reached_indices = set(get_pose_reached_indices(str(pose_path)))
    target_class_id = get_target_class_id(str(pose_path))

    missing = [idx for idx in selected_indices if idx not in reached_indices or idx not in pose_map]
    if missing:
        raise RuntimeError(f"Selected view(s) missing from reached/pose data for scene {scene_num:03d}: {missing}")

    scene_out_dir = scene_dir / args.output_name / f"best_subset_{int(args.num_views)}"
    idx_out_root = scene_out_dir / "idx_outputs"
    scene_out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[scene_{scene_num:03d}] selected={selected_indices} repeats={int(args.repeats)} "
        f"output={scene_out_dir}",
        flush=True,
    )

    if args.dry_run:
        return {
            "scene_num": int(scene_num),
            "scene_dir": str(scene_dir),
            "subset_path": str(subset_path),
            "selected_indices": selected_indices,
            "dry_run": True,
            "view_summaries": [],
        }

    view_summaries: list[dict[str, Any]] = []
    view_runs: dict[str, list[dict[str, Any]]] = {}
    for idx in selected_indices:
        view_out_dir = idx_out_root / f"idx_{idx:04d}"
        image_info = _prepare_marked_image(scene_dir, idx, target_class_id, pose_map[idx]["c2w"], view_out_dir)
        repeat_results: list[dict[str, Any]] = []
        for repeat_idx in range(int(args.repeats)):
            try:
                result = _query_one_repeat(
                    image_info["marked_image"],
                    view_out_dir,
                    repeat_idx,
                    image_info,
                    bool(args.force),
                )
                repeat_results.append(result)
                source = "cache" if result["used_cached_response"] else "gemini"
                print(
                    f"  [idx {idx:04d}] repeat {repeat_idx + 1:02d}/{int(args.repeats):02d} "
                    f"{source} ok",
                    flush=True,
                )
            except Exception as exc:
                error_record = {
                    "repeat": int(repeat_idx),
                    "ok": False,
                    "error": repr(exc),
                    "response_json_path": str(view_out_dir / f"repeat_{repeat_idx:02d}.json"),
                    "raw_text_path": str(view_out_dir / f"repeat_{repeat_idx:02d}_raw.txt"),
                }
                _save_json(view_out_dir / f"repeat_{repeat_idx:02d}_error.json", error_record)
                repeat_results.append(error_record)
                print(f"  [idx {idx:04d}] repeat {repeat_idx + 1:02d} failed: {exc}", flush=True)
                if args.strict:
                    raise
            if args.sleep_sec > 0 and repeat_idx + 1 < int(args.repeats):
                time.sleep(float(args.sleep_sec))

        view_runs[f"{idx:04d}"] = repeat_results
        summary = _summarize_view(scene_num, idx, repeat_results)
        view_summaries.append(summary)
        print(
            f"  [idx {idx:04d}] ok={summary['num_success']}/{int(args.repeats)} "
            f"avg_dir_std={summary['avg_direction_std'] if summary['avg_direction_std'] is not None else float('nan'):.4f} "
            f"overall_mean={_format_mean_std(summary['overall_mean_stats'])}",
            flush=True,
        )
        if args.print_direction_stats and summary["direction_stats"]:
            line = " ".join(
                f"{int(st['clock_direction']):02d}:{float(st['mean']):.2f}+/-{float(st['std']):.2f}"
                for st in summary["direction_stats"]
            )
            print(f"    direction mean+/-std {line}", flush=True)

    _write_view_csv(scene_out_dir, view_summaries)
    scene_summary = {
        "scene_num": int(scene_num),
        "scene_dir": str(scene_dir),
        "subset_path": str(subset_path),
        "selected_indices": selected_indices,
        "num_views": int(args.num_views),
        "repeats": int(args.repeats),
        "gemini_version": gemini_version,
        "prompt": "prompt_single",
        "view_summaries": view_summaries,
        "view_runs": view_runs,
        "direction_stats_csv": str(scene_out_dir / "direction_stats.csv"),
        "view_summary_csv": str(scene_out_dir / "view_summary.csv"),
    }
    _save_json(scene_out_dir / "summary.json", scene_summary)
    return scene_summary


def _write_global_summary(args: argparse.Namespace, scene_summaries: list[dict[str, Any]]) -> Path:
    root_out = DATASET_ROOT / f"{args.scene}_robot" / args.output_name / f"best_subset_{int(args.num_views)}"
    root_out.mkdir(parents=True, exist_ok=True)

    all_view_summaries = [
        view_summary
        for scene_summary in scene_summaries
        for view_summary in scene_summary.get("view_summaries", [])
    ]
    avg_dir_stds = np.asarray(
        [v["avg_direction_std"] for v in all_view_summaries if v.get("avg_direction_std") is not None],
        dtype=np.float64,
    )
    overall_means = np.asarray(
        [
            v["overall_mean_stats"]["mean"]
            for v in all_view_summaries
            if v.get("overall_mean_stats", {}).get("mean") is not None
        ],
        dtype=np.float64,
    )
    overall_stds = np.asarray(
        [
            v["overall_mean_stats"]["std"]
            for v in all_view_summaries
            if v.get("overall_mean_stats", {}).get("std") is not None
        ],
        dtype=np.float64,
    )

    global_summary = {
        "scene": args.scene,
        "scene_nums": [int(s["scene_num"]) for s in scene_summaries],
        "num_views": int(args.num_views),
        "repeats": int(args.repeats),
        "gemini_version": gemini_version,
        "num_scene_summaries": len(scene_summaries),
        "num_view_summaries": len(all_view_summaries),
        "avg_direction_std_stats_across_views": _stats(avg_dir_stds),
        "overall_mean_value_stats_across_views": _stats(overall_means),
        "overall_mean_std_stats_across_views": _stats(overall_stds),
        "scene_summary_paths": [
            str(DATASET_ROOT / f"{args.scene}_robot" / f"scene_{int(s['scene_num']):03d}" / args.output_name / f"best_subset_{int(args.num_views)}" / "summary.json")
            for s in scene_summaries
        ],
    }
    summary_path = root_out / "summary_all_scenes.json"
    _save_json(summary_path, global_summary)

    table_path = root_out / "view_summary_all_scenes.csv"
    with table_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scene_num",
                "view_idx",
                "num_success",
                "num_failed",
                "avg_direction_std",
                "max_direction_std",
                "overall_mean_mean",
                "overall_mean_std",
                "best_direction_mode",
                "best_direction_mode_count",
            ],
        )
        writer.writeheader()
        for summary in all_view_summaries:
            counts = {int(k): int(v) for k, v in summary["best_direction_counts"].items()}
            mode_dir = max(counts, key=counts.get) if counts else None
            writer.writerow(
                {
                    "scene_num": f"{int(summary['scene_num']):03d}",
                    "view_idx": f"{int(summary['view_idx']):04d}",
                    "num_success": summary["num_success"],
                    "num_failed": summary["num_failed"],
                    "avg_direction_std": summary["avg_direction_std"],
                    "max_direction_std": summary["max_direction_std"],
                    "overall_mean_mean": summary["overall_mean_stats"]["mean"],
                    "overall_mean_std": summary["overall_mean_stats"]["std"],
                    "best_direction_mode": mode_dir,
                    "best_direction_mode_count": counts.get(mode_dir, 0) if mode_dir is not None else 0,
                }
            )

    return summary_path


def _print_compact_table(scene_summaries: list[dict[str, Any]]) -> None:
    print("\n=== VLM Score Consistency Summary ===")
    print("scene  view  ok    avg_dir_std  max_dir_std  overall_mean     best_mode")
    print("--------------------------------------------------------------------------")
    for scene_summary in scene_summaries:
        for summary in scene_summary.get("view_summaries", []):
            counts = {int(k): int(v) for k, v in summary["best_direction_counts"].items()}
            mode_dir = max(counts, key=counts.get) if counts else None
            mode_count = counts.get(mode_dir, 0) if mode_dir is not None else 0
            avg_std = summary["avg_direction_std"]
            max_std = summary["max_direction_std"]
            print(
                f"{int(summary['scene_num']):03d}    "
                f"{int(summary['view_idx']):04d}  "
                f"{int(summary['num_success']):2d}/{int(summary['num_success']) + int(summary['num_failed']):2d}  "
                f"{avg_std if avg_std is not None else math.nan:11.4f}  "
                f"{max_std if max_std is not None else math.nan:11.4f}  "
                f"{_format_mean_std(summary['overall_mean_stats']):>14}  "
                f"{mode_dir if mode_dir is not None else 'n/a'} ({mode_count})"
            )


def main() -> None:
    args = _parse_args()
    scene_nums = _parse_scene_nums(args.scene_nums)
    if not scene_nums:
        raise ValueError("--scene-nums did not select any scenes.")

    if not args.dry_run:
        load_dotenv(str(MV_VLM_DIR / ".env"))
        load_dotenv(str(REPO_ROOT / ".env"))
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set. Put it in .env at the repository root or export it.")
        os.environ["GEMINI_API_KEY"] = api_key

    scene_summaries: list[dict[str, Any]] = []
    for scene_num in scene_nums:
        scene_summaries.append(_run_scene(args, scene_num))

    if args.dry_run:
        print("\n[dry-run] Gemini was not called.")
        return

    summary_path = _write_global_summary(args, scene_summaries)
    _print_compact_table(scene_summaries)
    print(f"\nSaved global summary: {summary_path}")


if __name__ == "__main__":
    main()
