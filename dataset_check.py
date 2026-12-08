#!/usr/bin/env python3
"""Check dataset scene artifacts before running expensive experiments."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = REPO_ROOT / "dataset"
BEV_FILES = (
    "rgb_bev.png",
    "depth_bev.png",
    "class_bev.png",
    "intrinsics.json",
    "pose.json",
    "target_point.json",
)


def _load_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _ox(ok: bool, detail: str | int | None = None) -> str:
    prefix = "O" if ok else "X"
    if detail is None or detail == "":
        return prefix
    return f"{prefix}({detail})"


def _count_pngs(path: Path) -> int:
    return len(list(path.glob("*.png"))) if path.is_dir() else 0


def _scene_sort_key(path: Path) -> tuple[int, str]:
    m = re.search(r"scene_(\d+)$", path.name)
    return (int(m.group(1)) if m else 10**9, path.name)


def _parse_scene_tokens(tokens: Iterable[str]) -> set[str]:
    selected: set[str] = set()
    for raw in tokens:
        for token in str(raw).split(","):
            token = token.strip()
            if not token:
                continue
            if "-" in token:
                start_s, end_s = token.split("-", 1)
                start, end = int(start_s), int(end_s)
                step = 1 if start <= end else -1
                for idx in range(start, end + step, step):
                    selected.add(f"scene_{idx:03d}")
            else:
                selected.add(f"scene_{int(token):03d}")
    return selected


def _selected_indices(path: Path) -> list[int]:
    payload = _load_json(path)
    values = payload.get("selected_indices", [])
    if not isinstance(values, list):
        return []
    out = []
    for value in values:
        try:
            out.append(int(value))
        except Exception:
            pass
    return out


def _subset_files(folder: Path) -> dict[int, Path]:
    found: dict[int, Path] = {}
    if not folder.is_dir():
        return found
    for path in folder.glob("best_subset_*.json"):
        m = re.match(r"best_subset_(\d+)\.json$", path.name)
        if not m:
            continue
        found[int(m.group(1))] = path
    return found


def _subset_cell(folder: Path, required_ks: tuple[int, ...]) -> str:
    found = _subset_files(folder)
    if not required_ks:
        ok = bool(found)
        detail = ",".join(f"k{k}:{len(_selected_indices(p))}" for k, p in sorted(found.items()))
        return _ox(ok, detail or None)
    missing = [k for k in required_ks if k not in found]
    detail_parts = []
    for k in required_ks:
        if k in found:
            detail_parts.append(f"k{k}:{len(_selected_indices(found[k]))}")
        else:
            detail_parts.append(f"k{k}:X")
    return _ox(not missing, ",".join(detail_parts))


def _views_info(scene_dir: Path) -> dict:
    views_dir = scene_dir / "views"
    pose_path = views_dir / "pose.json"
    pose_payload = _load_json(pose_path)
    reached = pose_payload.get("reached_indices", [])
    if not isinstance(reached, list):
        reached = []
    rgb = _count_pngs(views_dir / "rgb")
    depth = _count_pngs(views_dir / "depth")
    cls = _count_pngs(views_dir / "class")
    ok = (
        views_dir.is_dir()
        and (views_dir / "intrinsics.json").is_file()
        and pose_path.is_file()
        and rgb > 0
        and depth > 0
        and cls > 0
    )
    return {
        "ok": ok,
        "rgb": rgb,
        "depth": depth,
        "class": cls,
        "reached": len(reached),
    }


def _ap_info(scene_dir: Path) -> dict:
    summary_path = scene_dir / "active_perception" / "summary.json"
    payload = _load_json(summary_path)
    used = set()
    for value in payload.get("used_candidate_indices", []):
        try:
            used.add(int(value))
        except Exception:
            pass
    for view in payload.get("views", []):
        if not isinstance(view, dict):
            continue
        idx = view.get("candidate_index")
        if idx is not None:
            try:
                used.add(int(idx))
            except Exception:
                pass
    valid = []
    missing = []
    for idx in sorted(used):
        if (
            (scene_dir / f"views/rgb/{idx:04d}.png").is_file()
            and (scene_dir / f"views/depth/{idx:04d}.png").is_file()
        ):
            valid.append(idx)
        else:
            missing.append(idx)
    return {
        "summary": summary_path.is_file(),
        "used": len(used),
        "valid": len(valid),
        "missing": missing,
        "view_records": len(payload.get("views", [])) if isinstance(payload.get("views", []), list) else 0,
    }


def _vlm_cell(folder: Path) -> str:
    final_path = folder / "final_3d_direction.json"
    result_path = folder / "vlm_result.json"
    ok = final_path.is_file() and result_path.is_file()
    used = None
    if final_path.is_file():
        payload = _load_json(final_path)
        used_indices = payload.get("used_selected_indices", payload.get("selected_indices", []))
        if isinstance(used_indices, list):
            used = len(used_indices)
    return _ox(ok, used)


def _scene_row(scene_dir: Path, required_ks: tuple[int, ...]) -> dict[str, str]:
    views = _views_info(scene_dir)
    ap = _ap_info(scene_dir)
    objects_ok = (scene_dir / "isaac_objects.usda").is_file() and (scene_dir / "isaac_objects_for_moveit.json").is_file()
    bev_ok = (scene_dir / "bev").is_dir() and all((scene_dir / "bev" / name).is_file() for name in BEV_FILES)
    ap_root = scene_dir / "active_perception"
    ap_vlm = ap_root / "vlm_ours"
    ap_vlm_geo15 = ap_root / "vlm_ours_geo15"
    return {
        "scene": scene_dir.name.replace("scene_", ""),
        "objects": _ox(objects_ok),
        "views": _ox(views["ok"], f"{views['rgb']}/{views['depth']}/{views['class']}"),
        "bev": _ox(bev_ok),
        "subset": _subset_cell(scene_dir / "subset", required_ks),
        "vlm_ours": _vlm_cell(scene_dir / "vlm_ours"),
        "ap": _ox(ap["summary"], f"{ap['valid']}/{ap['used']}" if ap["summary"] else None),
        "ap_subset": _subset_cell(ap_root / "subset", required_ks),
        "ap_vlm": _vlm_cell(ap_vlm),
        "ap_vlm_geo15": _vlm_cell(ap_vlm_geo15),
    }


def _detail_row(scene_dir: Path, required_ks: tuple[int, ...]) -> dict[str, str]:
    views = _views_info(scene_dir)
    ap = _ap_info(scene_dir)
    subset_found = _subset_files(scene_dir / "subset")
    ap_subset_found = _subset_files(scene_dir / "active_perception" / "subset")

    def fmt_subsets(found: dict[int, Path]) -> str:
        if required_ks:
            return ",".join(
                f"k{k}:{len(_selected_indices(found[k]))}" if k in found else f"k{k}:X"
                for k in required_ks
            )
        if not found:
            return "-"
        return ",".join(f"k{k}:{len(_selected_indices(path))}" for k, path in sorted(found.items()))

    return {
        "scene": scene_dir.name.replace("scene_", ""),
        "views_rgb/depth/class": f"{views['rgb']}/{views['depth']}/{views['class']}",
        "reached": str(views["reached"]),
        "subset_ks": fmt_subsets(subset_found),
        "ap_used/valid": f"{ap['used']}/{ap['valid']}",
        "ap_missing": ",".join(f"{idx:04d}" for idx in ap["missing"]) if ap["missing"] else "-",
        "ap_subset_ks": fmt_subsets(ap_subset_found),
    }


def _print_table(title: str, rows: list[dict[str, str]], columns: list[str]) -> None:
    print(f"\n=== {title} ===")
    if not rows:
        print("(no rows)")
        return
    widths = {col: max(len(col), *(len(str(row.get(col, ""))) for row in rows)) for col in columns}
    header = "  ".join(col.ljust(widths[col]) for col in columns)
    print(header)
    print("-" * len(header))
    for row in rows:
        print("  ".join(str(row.get(col, "")).ljust(widths[col]) for col in columns))


def _print_summary(rows: list[dict[str, str]], columns: list[str]) -> None:
    print("\n=== Missing Summary ===")
    check_cols = [c for c in columns if c != "scene"]
    for col in check_cols:
        bad = [row["scene"] for row in rows if not str(row.get(col, "")).startswith("O")]
        print(f"{col:<12} X={len(bad):>3} " + (", ".join(bad) if bad else "OK"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Print O/X readiness tables for dataset scene artifacts.")
    parser.add_argument("--root", type=Path, default=DEFAULT_DATASET_ROOT, help="Dataset root directory.")
    parser.add_argument("--dataset", default="01_robot", help="Dataset directory name under --root, or 'all'.")
    parser.add_argument("--scenes", nargs="*", default=None, help="Optional scene indices/ranges, e.g. 0 3 10-14.")
    parser.add_argument(
        "--subset-ks",
        nargs="*",
        type=int,
        default=[4],
        help="Required subset k values to check, default: 4. Pass no values as --subset-ks to accept any subset file.",
    )
    parser.add_argument("--no-detail", action="store_true", help="Only print the main O/X matrix.")
    parser.add_argument("--only-missing", action="store_true", help="Only print rows with at least one X in the main matrix.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    root = args.root.resolve()
    dataset_dirs = sorted([p for p in root.iterdir() if p.is_dir()]) if args.dataset == "all" else [root / args.dataset]
    selected_names = _parse_scene_tokens(args.scenes) if args.scenes else None
    required_ks = tuple(int(k) for k in args.subset_ks)

    main_columns = [
        "scene",
        "objects",
        "views",
        "bev",
        "subset",
        "vlm_ours",
        "ap",
        "ap_subset",
        "ap_vlm",
        "ap_vlm_geo15",
    ]
    detail_columns = [
        "scene",
        "views_rgb/depth/class",
        "reached",
        "subset_ks",
        "ap_used/valid",
        "ap_missing",
        "ap_subset_ks",
    ]

    print("legend: O=present/pass, X=missing/incomplete")
    print("views cell: O(rgb/depth/class)")
    print("ap cell: O(valid_ap_views/used_ap_candidates)")

    for dataset_dir in dataset_dirs:
        if not dataset_dir.is_dir():
            print(f"\nDataset not found: {dataset_dir}")
            continue
        scene_dirs = sorted(dataset_dir.glob("scene_*"), key=_scene_sort_key)
        if selected_names is not None:
            scene_dirs = [p for p in scene_dirs if p.name in selected_names]
        main_rows = [_scene_row(scene_dir, required_ks) for scene_dir in scene_dirs]
        if args.only_missing:
            main_rows = [
                row for row in main_rows
                if any(not str(value).startswith("O") for key, value in row.items() if key != "scene")
            ]
        _print_table(f"Dataset Check / {dataset_dir.name}", main_rows, main_columns)
        _print_summary(main_rows, main_columns)
        if not args.no_detail:
            detail_rows = [_detail_row(scene_dir, required_ks) for scene_dir in scene_dirs]
            if args.only_missing:
                missing_scenes = {row["scene"] for row in main_rows}
                detail_rows = [row for row in detail_rows if row["scene"] in missing_scenes]
            _print_table(f"Dataset Detail / {dataset_dir.name}", detail_rows, detail_columns)


if __name__ == "__main__":
    main()
