import argparse
import json
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
EXPERIMENT_ROOT = REPO_ROOT / "experiment"
OUTPUT_PATH = EXPERIMENT_ROOT / "eval_final.json"

DATASETS = ["01_robot"]

# Final paper protocol: non-jittered runs reuse the same grasp setting across the
# eight destination trials, while jittered runs provide eight distinct grasp trials.
# To avoid overweighting the repeated non-jittered grasp, use only raw trial 0 from
# the base method and all trials from the _jit method: 30 scenes x (1 + 8) trials.
BASE_TRIAL_INDICES = {0}


def _list_scene_files(folder):
	return sorted(folder.glob("scene_*.json")) if folder.is_dir() else []


# Practical thresholds for counting an object as affected.
# aff_cnt2 preserves the previous default threshold: 1 cm, 1 deg.
AFFECTED_THRESHOLDS = [
	{"key": "affected_object_cnt1", "label": "aff_cnt1", "pos_eps_m": 0.005, "rot_eps_deg": 0.5},
	{"key": "affected_object_cnt2", "label": "aff_cnt2", "pos_eps_m": 0.010, "rot_eps_deg": 1.0},
	{"key": "affected_object_cnt3", "label": "aff_cnt3", "pos_eps_m": 0.020, "rot_eps_deg": 2.0},
]
DEFAULT_AFFECTED_KEY = "affected_object_cnt2"
OUTLIER_POS_M = 1.0
FAILURE_TYPE_1_PREFIX = "failure type 1:"
FAILURE_TYPE_2_PREFIX = "failure type 2:"
FAILURE_TYPE_3_PREFIX = "failure type 3:"


def _quat_to_wxyz(q):
	# Stored as xyzw in experiment outputs.
	return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]


def _quat_angle_deg_xyzw(q1, q2):
	a = _quat_to_wxyz(q1)
	b = _quat_to_wxyz(q2)
	dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
	dot = max(-1.0, min(1.0, abs(dot)))
	return math.degrees(2.0 * math.acos(dot))


def _failure_trial_metric():
	metric = {
		"success": 0,
		"diff_sum_pos_m": 0.0,
		"diff_max_pos_m": 0.0,
		"diff_sum_rot_deg": 0.0,
		"diff_max_rot_deg": 0.0,
	}
	for threshold in AFFECTED_THRESHOLDS:
		metric[threshold["key"]] = 0
	metric["affected_object_cnt"] = metric[DEFAULT_AFFECTED_KEY]
	return metric


def _find_execution_outliers(initial_objects, objects_after, excluded_prim_paths=()):
	excluded_prim_paths = set(excluded_prim_paths)
	init_map = {obj.get("prim_path"): obj for obj in initial_objects if obj.get("prim_path")}
	outliers = []
	for after in objects_after:
		prim_path = after.get("prim_path")
		if not prim_path or prim_path in excluded_prim_paths or prim_path not in init_map:
			continue
		before = init_map[prim_path]
		p0 = before.get("translation_xyz", [0.0, 0.0, 0.0])
		p1 = after.get("translation_xyz", [0.0, 0.0, 0.0])
		pos_diff = math.dist([float(p0[0]), float(p0[1]), float(p0[2])], [float(p1[0]), float(p1[1]), float(p1[2])])
		if pos_diff >= OUTLIER_POS_M:
			outliers.append({
				"prim_path": prim_path,
				"pos_diff_m": float(pos_diff),
			})
	return outliers


def _failure_reason_status_code(reason):
	reason = str(reason or "")
	if reason.startswith(FAILURE_TYPE_1_PREFIX):
		return "1"
	if reason.startswith(FAILURE_TYPE_2_PREFIX):
		return "2"
	if reason.startswith(FAILURE_TYPE_3_PREFIX):
		return "3"
	return None


def _evaluate_one_trial(initial_objects, objects_after, success, excluded_prim_paths=()):
	excluded_prim_paths = set(excluded_prim_paths)
	if not success:
		return _failure_trial_metric()

	init_map = {obj.get("prim_path"): obj for obj in initial_objects if obj.get("prim_path")}
	affected_counts = {threshold["key"]: 0 for threshold in AFFECTED_THRESHOLDS}
	sum_pos = 0.0
	max_pos = 0.0
	sum_rot = 0.0
	max_rot = 0.0

	for after in objects_after:
		prim_path = after.get("prim_path")
		if not prim_path or prim_path in excluded_prim_paths or prim_path not in init_map:
			continue
		before = init_map[prim_path]
		p0 = before.get("translation_xyz", [0.0, 0.0, 0.0])
		p1 = after.get("translation_xyz", [0.0, 0.0, 0.0])
		q0 = before.get("rotation_xyzw", [0.0, 0.0, 0.0, 1.0])
		q1 = after.get("rotation_xyzw", [0.0, 0.0, 0.0, 1.0])

		pos_diff = math.dist([float(p0[0]), float(p0[1]), float(p0[2])], [float(p1[0]), float(p1[1]), float(p1[2])])
		rot_diff = _quat_angle_deg_xyzw(q0, q1)

		sum_pos += pos_diff
		max_pos = max(max_pos, pos_diff)
		sum_rot += rot_diff
		max_rot = max(max_rot, rot_diff)

		for threshold in AFFECTED_THRESHOLDS:
			if pos_diff > threshold["pos_eps_m"] or rot_diff > threshold["rot_eps_deg"]:
				affected_counts[threshold["key"]] += 1

	metric = {
		"success": 1,
		"diff_sum_pos_m": float(sum_pos),
		"diff_max_pos_m": float(max_pos),
		"diff_sum_rot_deg": float(sum_rot),
		"diff_max_rot_deg": float(max_rot),
	}
	for key, value in affected_counts.items():
		metric[key] = int(value)
	metric["affected_object_cnt"] = metric[DEFAULT_AFFECTED_KEY]
	return metric


def _trial_records_from_scene(scene_data, trial_indices=None):
	initial_objects = scene_data.get("initial_objects", [])
	sim_result = scene_data.get("sim_result", [])
	target_prim_path = scene_data.get("target_object_prim_path")
	excluded_prim_paths = {target_prim_path} if target_prim_path else set()
	trial_index_filter = set(trial_indices) if trial_indices is not None else None
	trial_records = []
	excluded_ik_failures = []
	execution_outlier_failures = []
	status_codes = []
	affected_counts = []
	for trial_idx, trial in enumerate(sim_result):
		if trial_index_filter is not None and trial_idx not in trial_index_filter:
			continue
		# Type 1 is pre-evaluation setup/grasp failure. Type 2 is post-grasp failure and stays in the denominator.
		ik_success = trial.get("ik_success", True)
		reason = str(trial.get("failure_reason") or "")
		reason_code = _failure_reason_status_code(reason)
		exclude_from_eval = reason.startswith(FAILURE_TYPE_1_PREFIX) or reason.startswith(FAILURE_TYPE_3_PREFIX)
		include_as_failure = reason.startswith(FAILURE_TYPE_2_PREFIX)
		if exclude_from_eval or (ik_success is False and not include_as_failure):
			status_codes.append(reason_code or "3")
			affected_counts.append("X")
			excluded_ik_failures.append({
				"trial": trial.get("trial"),
				"trial_idx": int(trial_idx),
				"destination": trial.get("destination", trial.get("destination_xyz")),
				"failure_reason": trial.get("failure_reason"),
				"failure_detail": trial.get("failure_detail"),
			})
			continue
		objects_after = trial.get("objects_after", [])
		outliers = _find_execution_outliers(initial_objects, objects_after, excluded_prim_paths=excluded_prim_paths)
		if outliers:
			status_codes.append("4")
			affected_counts.append("X")
			execution_outlier_failures.append({
				"trial": trial.get("trial"),
				"trial_idx": int(trial_idx),
				"destination": trial.get("destination", trial.get("destination_xyz")),
				"outlier_objects": outliers,
			})
			trial_records.append({"trial_idx": int(trial_idx), "metric": _failure_trial_metric()})
			continue

		success = bool(trial.get("move_success", trial.get("fetch_success", False)))
		status_codes.append("0" if success else (reason_code or "3"))
		metric = _evaluate_one_trial(
			initial_objects,
			objects_after,
			success=success,
			excluded_prim_paths=excluded_prim_paths,
		)
		affected_counts.append(str(int(metric["affected_object_cnt"])) if success else "X")
		trial_records.append({"trial_idx": int(trial_idx), "metric": metric})
	return (
		trial_records,
		excluded_ik_failures,
		execution_outlier_failures,
		"".join(status_codes),
		" / ".join(affected_counts) if affected_counts else "-",
	)


def _trial_metrics_from_scene(scene_data, trial_indices=None):
	trial_records, excluded_ik_failures, execution_outlier_failures, status, affected_counts = _trial_records_from_scene(
		scene_data,
		trial_indices=trial_indices,
	)
	return (
		[record["metric"] for record in trial_records],
		excluded_ik_failures,
		execution_outlier_failures,
		status,
		affected_counts,
	)


def _summarize_failure_reasons(excluded_ik_failures):
	reason_counts = {}
	for item in excluded_ik_failures:
		reason = str(item.get("failure_reason", "unknown"))
		reason_counts[reason] = reason_counts.get(reason, 0) + 1
	# Sort by count desc then reason text for stable output
	sorted_items = sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))
	return [{"reason": k, "count": v} for k, v in sorted_items]


def _aggregate_trial_metrics(trial_metrics, num_scenes):
	n = len(trial_metrics)
	if n == 0:
		return {
			"num_scenes": int(num_scenes),
			"num_trials": 0,
			"success_count": 0,
			"success_rate_pct": 0.0,
			"avg_affected_object_cnt1": 0.0,
			"avg_affected_object_cnt2": 0.0,
			"avg_affected_object_cnt3": 0.0,
			"avg_affected_object_cnt": 0.0,
			"avg_diff_sum_pos_m": 0.0,
			"avg_diff_max_pos_m": 0.0,
			"avg_diff_sum_rot_deg": 0.0,
			"avg_diff_max_rot_deg": 0.0,
		}

	success_metrics = [m for m in trial_metrics if m["success"]]
	success_sum = len(success_metrics)

	def avg_success(key):
		return sum(m[key] for m in success_metrics) / success_sum if success_sum > 0 else 0.0

	return {
		"num_scenes": int(num_scenes),
		"num_trials": n,
		"success_count": int(success_sum),
		"success_rate_pct": 100.0 * success_sum / n,
		"avg_affected_object_cnt1": avg_success("affected_object_cnt1"),
		"avg_affected_object_cnt2": avg_success("affected_object_cnt2"),
		"avg_affected_object_cnt3": avg_success("affected_object_cnt3"),
		"avg_affected_object_cnt": avg_success(DEFAULT_AFFECTED_KEY),
		"avg_diff_sum_pos_m": avg_success("diff_sum_pos_m"),
		"avg_diff_max_pos_m": avg_success("diff_max_pos_m"),
		"avg_diff_sum_rot_deg": avg_success("diff_sum_rot_deg"),
		"avg_diff_max_rot_deg": avg_success("diff_max_rot_deg"),
	}


def _evaluate_method_dataset(method, dataset, scene_names=None, trial_indices=None):
	folder = EXPERIMENT_ROOT / method / dataset
	scene_files = _list_scene_files(folder)
	if scene_names is not None:
		scene_name_set = set(scene_names)
		scene_files = [path for path in scene_files if path.name in scene_name_set]
	trial_metrics = []
	excluded_ik_failures = []
	execution_outlier_failures = []
	scene_status_codes = []

	for path in scene_files:
		try:
			scene_data = json.loads(path.read_text(encoding="utf-8"))
			scene_trial_metrics, scene_excluded, scene_execution_outliers, scene_status, scene_affected_counts = _trial_metrics_from_scene(
				scene_data,
				trial_indices=trial_indices,
			)
			scene_status_codes.append({
				"scene_file": str(path.relative_to(REPO_ROOT)),
				"status": scene_status,
				"affected_counts": scene_affected_counts,
			})
			trial_metrics.extend(scene_trial_metrics)
			for item in scene_excluded:
				excluded_ik_failures.append({
					"scene_file": str(path.relative_to(REPO_ROOT)),
					**item,
				})
			for item in scene_execution_outliers:
				execution_outlier_failures.append({
					"scene_file": str(path.relative_to(REPO_ROOT)),
					**item,
				})
		except Exception:
			# Skip unreadable files but keep evaluation robust.
			continue

	reason_summary = _summarize_failure_reasons(excluded_ik_failures)

	return {
		"method": method,
		"dataset": dataset,
		"excluded_ik_fail_trials": len(excluded_ik_failures),
		"excluded_ik_fail_reason_counts": reason_summary,
		"excluded_ik_fail_details": excluded_ik_failures,
		"execution_outlier_fail_trials": len(execution_outlier_failures),
		"execution_outlier_fail_details": execution_outlier_failures,
		"scene_status_codes": scene_status_codes,
		**_aggregate_trial_metrics(trial_metrics, num_scenes=len(scene_files)),
	}


def _print_summary_table(rows, title="Experiment Evaluation"):
	headers = [
		"method",
		"dataset",
		"num",
		"succ_n",
		"aff_cnt1",
		"aff_cnt2",
		"aff_cnt3",
		"sum_pos",
		"sum_rot",
		"max_pos",
		"max_rot",
	]
	print(f"\n=== {title} ===")
	print(
		f"{headers[0]:<22} {headers[1]:<10} {headers[2]:>4} {headers[3]:>8} {headers[4]:>8} "
		f"{headers[5]:>8} {headers[6]:>8} {headers[7]:>10} {headers[8]:>10} "
		f"{headers[9]:>10} {headers[10]:>10}"
	)
	print("-" * 118)
	for r in rows:
		method_label = str(r["method"])
		print(
			f"{method_label:<22} {r['dataset']:<10} {r['num_trials']:>4d} "
			f"{int(r.get('success_count', 0)):>8d} "
			f"{r['avg_affected_object_cnt1']:>8.3f} {r['avg_affected_object_cnt2']:>8.3f} "
			f"{r['avg_affected_object_cnt3']:>8.3f} "
			f"{r['avg_diff_sum_pos_m']:>10.6f} {r['avg_diff_sum_rot_deg']:>10.4f} "
			f"{r['avg_diff_max_pos_m']:>10.6f} {r['avg_diff_max_rot_deg']:>10.4f}"
		)


def _load_method_trial_metric_map(method, dataset, trial_indices=None):
	folder = EXPERIMENT_ROOT / method / dataset
	scene_files = _list_scene_files(folder)
	trial_metric_map = {}
	for path in scene_files:
		try:
			scene_data = json.loads(path.read_text(encoding="utf-8"))
			trial_records, _, _, _, _ = _trial_records_from_scene(
				scene_data,
				trial_indices=trial_indices,
			)
		except Exception:
			continue
		for record in trial_records:
			trial_metric_map[(path.name, int(record["trial_idx"]))] = record["metric"]
	return trial_metric_map


def _evaluate_all_methods_on_ours_ap_success(dataset, base_methods_with_jit):
	ours_ap_base_map = _load_method_trial_metric_map(
		"ours_ap",
		dataset,
		trial_indices=BASE_TRIAL_INDICES,
	)
	ours_ap_jit_map = _load_method_trial_metric_map("ours_jit_ap", dataset)
	ours_ap_base_success_keys = {key for key, metric in ours_ap_base_map.items() if metric["success"]}
	ours_ap_jit_success_keys = {key for key, metric in ours_ap_jit_map.items() if metric["success"]}
	reference_trial_count = len(ours_ap_base_success_keys) + len(ours_ap_jit_success_keys)
	rows = []
	for base_method, jit_method in base_methods_with_jit:
		base_map = _load_method_trial_metric_map(
			base_method,
			dataset,
			trial_indices=BASE_TRIAL_INDICES,
		)
		jit_map = _load_method_trial_metric_map(jit_method, dataset)
		selected_metrics = []
		selected_scene_names = set()
		for key in sorted(ours_ap_base_success_keys):
			metric = base_map.get(key)
			if metric is None:
				continue
			selected_metrics.append(metric)
			selected_scene_names.add(key[0])
		for key in sorted(ours_ap_jit_success_keys):
			metric = jit_map.get(key)
			if metric is None:
				continue
			selected_metrics.append(metric)
			selected_scene_names.add(key[0])
		rows.append({
			"method": f"{base_method}_all",
			"dataset": dataset,
			"reference_method": "ours_ap_all",
			"ours_ap_success_reference_trials": int(reference_trial_count),
			**_aggregate_trial_metrics(selected_metrics, num_scenes=len(selected_scene_names)),
		})
	return rows


def _combine_metrics(base_result, jit_result):
	"""Combine metrics from base and jittered variants into an _all aggregate."""
	if base_result["num_trials"] == 0 and jit_result["num_trials"] == 0:
		return {
			"num_scenes": 0,
			"num_trials": 0,
			"success_count": 0,
			"success_rate_pct": 0.0,
			"avg_affected_object_cnt1": 0.0,
			"avg_affected_object_cnt2": 0.0,
			"avg_affected_object_cnt3": 0.0,
			"avg_affected_object_cnt": 0.0,
			"avg_diff_sum_pos_m": 0.0,
			"avg_diff_max_pos_m": 0.0,
			"avg_diff_sum_rot_deg": 0.0,
			"avg_diff_max_rot_deg": 0.0,
		}

	total_trials = base_result["num_trials"] + jit_result["num_trials"]
	base_successes = int(base_result.get("success_count", 0))
	jit_successes = int(jit_result.get("success_count", 0))
	total_successes = base_successes + jit_successes

	def weighted_success_avg(key):
		if total_successes <= 0:
			return 0.0
		return (
			base_result[key] * base_successes
			+ jit_result[key] * jit_successes
		) / total_successes

	return {
		"num_scenes": max(base_result["num_scenes"], jit_result["num_scenes"]),
		"num_trials": total_trials,
		"success_count": total_successes,
		"success_rate_pct": 100.0 * total_successes / total_trials if total_trials > 0 else 0.0,
		"avg_affected_object_cnt1": weighted_success_avg("avg_affected_object_cnt1"),
		"avg_affected_object_cnt2": weighted_success_avg("avg_affected_object_cnt2"),
		"avg_affected_object_cnt3": weighted_success_avg("avg_affected_object_cnt3"),
		"avg_affected_object_cnt": weighted_success_avg("avg_affected_object_cnt"),
		"avg_diff_sum_pos_m": weighted_success_avg("avg_diff_sum_pos_m"),
		"avg_diff_max_pos_m": weighted_success_avg("avg_diff_max_pos_m"),
		"avg_diff_sum_rot_deg": weighted_success_avg("avg_diff_sum_rot_deg"),
		"avg_diff_max_rot_deg": weighted_success_avg("avg_diff_max_rot_deg"),
	}


def _parse_args():
	parser = argparse.ArgumentParser(
		description=(
			"Final eval: combine only base trial_idx=0 with all _jit trials "
			"so each scene contributes up to 9 trials."
		)
	)
	return parser.parse_args()


def _has_results(method):
	return any((EXPERIMENT_ROOT / method / dataset).is_dir() for dataset in DATASETS)


def _base_methods_with_jit():
	"""(nominal group, jittered group) pairs, in table order.

	Pairs without any result folder are skipped. The proposed method is repeated
	as the reference row of every ablation block; a repetition that ends up
	directly below itself is dropped.
	"""
	pairs = []
	for pair in _all_base_methods_with_jit():
		if not any(_has_results(method) for method in pair):
			continue
		if pairs and pairs[-1] == pair:
			continue
		pairs.append(pair)
	return pairs


def _all_base_methods_with_jit():
	return [
		# main
		("ours_ap", "ours_jit_ap"),

		# ablation: VLM score only, and the number of views used for the geometry score
		("ours_vlm_ap", "ours_vlm_jit_ap"), 				# 4 views vlm only
		("ours_ap_geo1", "ours_jit_ap_geo1"), 				# 4 views vlm + 1 view geometry
		("ours_ap", "ours_jit_ap"), 						# 4 views vlm + 4 views geometry
		("ours_ap_geo15", "ours_jit_ap_geo15"), 			# 4 views vlm + 15 views geometry
		# ("ours_ap_geoperfect", "ours_jit_ap_geoperfect"), 	# 4 views vlm + perfect object geometry

		# ablation: vlm input cnt
		("ours_vlm2", "ours_vlm2_jit"), # 2 views vlm input
		("ours_vlm3", "ours_vlm3_jit"), # 3 views vlm input
		("ours_ap", "ours_jit_ap"), 	# 4 views vlm input
		("ours_vlm5", "ours_vlm5_jit"), # 5 views vlm input

		# ablation: view selection
		("ours_fixed", "ours_jit_fixed"), # fixed 4-view input
		("ours_random_seed0", "ours_jit_random_seed0"), # random 4-view input
		("ours_ap_count", "ours_jit_ap_count"),
		("ours_ap_nofp", "ours_jit_ap_nofp"),
		("ours_ap", "ours_jit_ap"),

		# ablation: multi-view information vs. the proposed scoring/selection.
		# All rows below use the same AP views and the same cached VLM scores.
		("ours_ap_mvmax", "ours_jit_ap_mvmax"), 		# 4 views, per-image argmax, no geometry
		("ours_vlm_ap_uniw", "ours_vlm_jit_ap_uniw"), 	# 4 views, uniform average, no geometry
		("ours_vlm_ap", "ours_vlm_jit_ap"), 			# 4 views, weighted aggregation, no geometry
		("ours_ap_uniw", "ours_jit_ap_uniw"), 			# 4 views, uniform average + geometry
		("ours_ap", "ours_jit_ap"), 					# 4 views, weighted aggregation + geometry

		# ablation: number of per-image candidate directions q^k
		("ours_ap_dir6", "ours_jit_ap_dir6"), 	# 6 directions, 60 deg spacing
		("ours_ap_dir8", "ours_jit_ap_dir8"), 	# 8 directions, 45 deg spacing
		("ours_ap", "ours_jit_ap"), 			# 12 directions, 30 deg spacing
		("ours_ap_dir18", "ours_jit_ap_dir18"), # 18 directions, 20 deg spacing
	]


def main():
	_parse_args()
	rows = []
	base_methods_with_jit = _base_methods_with_jit()
	if not base_methods_with_jit:
		raise SystemExit(f"No results found under {EXPERIMENT_ROOT}. Run scripts/add_experiment.sh first.")
	for dataset in DATASETS:
		for base_method, jit_method in base_methods_with_jit:
			base_result = _evaluate_method_dataset(
				base_method,
				dataset,
				trial_indices=BASE_TRIAL_INDICES,
			)
			jit_result = _evaluate_method_dataset(jit_method, dataset)
			rows.append({
				"method": f"{base_method}_all",
				"dataset": dataset,
				**_combine_metrics(base_result, jit_result),
				"base_method": base_method,
				"jit_method": jit_method,
				"base_trial_indices": sorted(BASE_TRIAL_INDICES),
			})

	ours_ap_success_subset_rows = []
	for dataset in DATASETS:
		ours_ap_success_subset_rows.extend(
			_evaluate_all_methods_on_ours_ap_success(dataset, base_methods_with_jit)
		)

	_print_summary_table(
		rows,
		title="Final Experiment Evaluation (base trial 0 + all jit trials)",
	)
	_print_summary_table(
		ours_ap_success_subset_rows,
		title="All Methods on ours_ap_all Success Trials (final protocol)",
	)

	out = {
		"experiment_root": str(EXPERIMENT_ROOT),
		"methods": [row["method"] for row in rows],
		"datasets": DATASETS,
		"notes": {
			"destination_handling": (
				"Final protocol aggregates only raw sim_result trial_idx=0 from each non-jittered "
				"base method and all trials from the corresponding _jit method. With complete data, "
				"each scene contributes 9 trials: 1 base + 8 jittered."
			),
			"denominator_rule": "failure type 1 and failure type 3 trials are excluded from num_trials and success_count denominator; failure type 2 trials are included as failures.",
			"avg_denominator_rule": "Average affected-object and pose-difference metrics are divided by success_count only; failed trials still count toward success_rate_pct but not these averages.",
			"target_exclusion": "target_object_prim_path is excluded from affected-object and pose-difference metrics.",
			"affected_thresholds": {
				threshold["label"]: {
					"pos_eps_m": threshold["pos_eps_m"],
					"rot_eps_deg": threshold["rot_eps_deg"],
				}
				for threshold in AFFECTED_THRESHOLDS
			},
			"execution_outlier_rule": f"Trials with any non-target object position delta >= {OUTLIER_POS_M} m are treated as execution failures: they remain in num_trials, are removed from success_count, and contribute zero disturbance metrics.",
			"rotation_unit": "degrees",
			"position_unit": "meters",
			"all_aggregation": "Combines base trial_idx=0 with all _jit variant trials.",
			"ours_ap_success_subset": (
				"Rows are evaluated only on trials where the corresponding final-protocol ours_ap_all "
				"reference trial succeeded."
			),
		},
		"results": rows,
		"ours_ap_success_subset_results": ours_ap_success_subset_rows,
	}
	try:
		OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
		OUTPUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
		print(f"\nSaved: {OUTPUT_PATH}")
	except PermissionError as exc:
		print(f"\n[WARN] Could not save {OUTPUT_PATH}: {exc}")


if __name__ == "__main__":
	main()
