#!/usr/bin/env python3
"""Aggregate the per-stage timings written by scripts/profile_latency.sh.

Reports the latency of the pipeline, separating the cost paid once per scene
(perception, VLM and geometry scoring) from the cost paid per retrieval. VLM
inference is additionally summarised over every original run, since
inference_sec was already recorded there and gives a far larger sample than the
profiled scenes.
"""
import argparse
import json
import statistics as st
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = REPO_ROOT / "dataset"
EXPERIMENT_ROOT = REPO_ROOT / "experiment"

# (display name, source, stage key, per_trial?)
STAGES = [
	("Active perception: NBV selection",  "ap",  "nbv_selection",          False),
	("Active perception: view motion",    "ap",  "view_motion",            False),
	("Active perception: RGB-D capture",  "ap",  "rgbd_capture",           False),
	("Active perception: map update",     "ap",  "occupancy_update",       False),
	("View subset selection",             "sub", "subset_search",          False),
	("VLM inference (K views, parallel)", "agg", "vlm_inference",          False),
	("TSDF build + geometry scoring",     "agg", "tsdf_geometry_scoring",  False),
	("3D direction aggregation",          "agg", "direction_aggregation",  False),
	("Score fusion + argmax",             "agg", "score_fusion",           False),
	("Retrieval execution",               "exe", "retrieval_straight_line", True),
	("Transport planning (cuRobo)",       "exe", "transport_planning",      True),
	("Transport execution",               "exe", "transport_execution",     True),
]
EXCLUDED = [("Visualization and disk I/O", "agg", "visualization_and_io")]


def _load(path):
	try:
		return json.loads(Path(path).read_text(encoding="utf-8"))
	except Exception:
		return None


def _fmt(vals):
	if not vals:
		return "-", None
	m = st.mean(vals)
	s = st.pstdev(vals) if len(vals) > 1 else 0.0
	return (f"{m:.2f} +/- {s:.2f}" if len(vals) > 1 else f"{m:.2f}"), m


def _collect(args):
	got = {k: {} for k in ("ap", "sub", "agg", "exe")}
	trials = []
	scenes = []
	for d in sorted(DATASET_ROOT.glob(f"{args.scene}_robot/scene_*")):
		num = d.name.split("_")[-1]
		srcs = {
			"ap":  _load(d / args.ap_dir_name / "summary.json"),
			"sub": _load(d / args.ap_dir_name / "subset" / f"best_subset_{args.num_views}.json"),
			"agg": _load(d / args.ap_dir_name / "vlm_ours" / "final_3d_direction.json"),
			"exe": _load(EXPERIMENT_ROOT / args.experiment_group / args.dataset / f"scene_{num}.json"),
		}
		if not any(v and "timings" in v for v in srcs.values() if v):
			continue
		scenes.append(num)
		for key, doc in srcs.items():
			t = (doc or {}).get("timings")
			if not t:
				continue
			for name, info in t["stages"].items():
				got[key].setdefault(name, []).append(info["total_sec"])
				got[key].setdefault(f"__count__{name}", []).append(info["count"])
			got[key].setdefault("__unattributed__", []).append(t["unattributed_sec"])
		if srcs["exe"]:
			trials.append(len(srcs["exe"].get("sim_result", [])))
	return got, trials, scenes


def _section(title, spec, got, n_trials):
	print(f"\n{title}")
	print(f"  {'Stage':<38}{'seconds':>18}{'basis':>14}")
	print("  " + "-" * 68)
	once = per = 0.0
	for label, src, key, per_trial in spec:
		vals = got[src].get(key)
		counts = got[src].get(f"__count__{key}")
		if per_trial and vals and n_trials:
			vals = [v / n_trials for v in vals]
		text, mean = _fmt(vals)
		basis = "per retrieval" if per_trial else "per scene"
		if mean is not None:
			if per_trial:
				per += mean
			else:
				once += mean
		calls = f" (n={int(st.mean(counts))})" if counts and not per_trial and st.mean(counts) > 1.5 else ""
		print(f"  {label + calls:<38}{text:>18}{basis:>14}")
	print("  " + "-" * 68)
	print(f"  {'Once per scene':<38}{once:>15.2f} s")
	print(f"  {'Per retrieval':<38}{per:>15.2f} s")
	print(f"  {'Total for one retrieval':<38}{once + per:>15.2f} s")
	return once, per


def main():
	p = argparse.ArgumentParser(description=__doc__)
	p.add_argument("--scene", default="01")
	p.add_argument("--dataset", default="01_robot")
	p.add_argument("--num-views", type=int, default=4)
	p.add_argument("--ap-dir-name", default="active_perception_profile")
	p.add_argument("--experiment-group", default="ours_ap_profile")
	args = p.parse_args()

	got, trials, scenes = _collect(args)
	if not scenes:
		raise SystemExit("No instrumented runs found. Run scripts/profile_latency.sh first.")

	n_trials = int(st.mean(trials)) if trials else 1
	print("=" * 72)
	print(f"PIPELINE LATENCY   scenes profiled: {len(scenes)} ({', '.join(scenes)})")
	print("=" * 72)

	once, per = _section("STAGES", STAGES, got, n_trials)
	print(f"  {'Amortised over 8 retrievals per scene':<38}{once / 8 + per:>15.2f} s")

	print("\n  [Excluded from the critical path]")
	for label, src, key in EXCLUDED:
		text, _ = _fmt(got[src].get(key))
		print(f"  {label:<38}{text:>18}")
	for src, name in (("ap", "Active perception"), ("agg", "VLM aggregation")):
		text, _ = _fmt(got[src].get("__unattributed__"))
		if text != "-":
			print(f"  {name + ': startup/scene load':<38}{text:>18}")

	per_call, per_scene_wall = [], []
	for d in sorted(DATASET_ROOT.glob(f"{args.scene}_robot/scene_*")):
		doc = _load(d / "active_perception" / "vlm_ours" / "vlm_result.json")
		if not doc:
			continue
		per_call.extend(float(v["inference_sec"]) for v in doc.get("per_view_results", [])
		                if v.get("inference_sec") and not v.get("used_cached_response"))
		if doc.get("parallel_execution_sec"):
			per_scene_wall.append(float(doc["parallel_execution_sec"]))
	if per_call:
		print("\n" + "=" * 72)
		print("VLM INFERENCE over every original run (larger sample than the profile)")
		print("=" * 72)
		print(f"  per-view calls   n={len(per_call):<5} mean {st.mean(per_call):6.2f} s  "
		      f"median {st.median(per_call):6.2f} s  max {max(per_call):6.2f} s")
		print(f"  per-scene wall   n={len(per_scene_wall):<5} mean {st.mean(per_scene_wall):6.2f} s  "
		      f"median {st.median(per_scene_wall):6.2f} s")


if __name__ == "__main__":
	main()
