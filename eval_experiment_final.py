import argparse
import json
import math
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
EXPERIMENT_ROOT = REPO_ROOT / "experiment"
OUTPUT_PATH = EXPERIMENT_ROOT / "eval_final.json"

METHODS = [
	"curobo",
	"curobo_jit",
	"curobo_withobj",
	"curobo_withobj_jit",
	"curobo_partial_1",
	"curobo_partial_1_jit",
	"curobo_partial_2",
	"curobo_partial_2_jit",
	"curobo_partial_3",
	"curobo_partial_3_jit",
	"curobo_partial15_notarget",
	"curobo_partial15_notarget_jit",
	"curobo_partial_4",
	"curobo_partial_4_jit",
	"heuristic_approach",
	"heuristic_vertical",
    "heuristic_approach_jit",
    "heuristic_vertical_jit",
    "rrt",
    "rrt_jit",
    "rrt_withobj",
    "rrt_withobj_jit",
	"imitation",
	"imitation_jit",
	"vlm_g",
	"vlm_g_jit",
	"vlm_gr",
	"vlm_gr_jit",
	"vlm_g4",
	"vlm_g4_jit",
	"vlm_g5",
	"vlm_g5_jit",
	"vlm_m",
	"vlm_m_jit",
	"vlm_grp",
	"vlm_grp_jit",
	"ours",
	"ours_jit",
	"ours_vlm",
	"ours_vlm_jit",
	"ours_vlm2",
	"ours_vlm2_jit",
	"ours_vlm3",
	"ours_vlm3_jit",
	"ours_vlm5",
	"ours_vlm5_jit",
	"ours_fixed",
	"ours_jit_fixed",
	"ours_random_seed0",
	"ours_jit_random_seed0",
	"ours_ap",
	"ours_jit_ap",
	"ours_ap_nofp",
	"ours_jit_ap_nofp",
	"ours_ap_count",
	"ours_jit_ap_count",
	"ours_ap_dir6",
	"ours_jit_ap_dir6",
	"ours_ap_dir8",
	"ours_jit_ap_dir8",
	"ours_ap_dir18",
	"ours_jit_ap_dir18",
	"ours_ap_mvmax",
	"ours_jit_ap_mvmax",
	"ours_ap_uniw",
	"ours_jit_ap_uniw",
	"ours_vlm_ap_uniw",
	"ours_vlm_jit_ap_uniw",
	"ours_ap_geo1",
	"ours_jit_ap_geo1",
	"ours_ap_geo15",
	"ours_jit_ap_geo15",
	"ours_ap_geoperfect",
	"ours_jit_ap_geoperfect",
	"ours_vlm_ap",
	"ours_vlm_jit_ap",
]

DATASETS = ["01_robot"]

# Final paper protocol: non-jittered runs reuse the same grasp setting across the
# eight destination trials, while jittered runs provide eight distinct grasp trials.
# To avoid overweighting the repeated non-jittered grasp, use only raw trial 0 from
# the base method and all trials from the _jit method: 30 scenes x (1 + 8) trials.
BASE_TRIAL_INDICES = {0}

DEFAULT_DIFFICULTY_REFERENCE_METHODS = [
	"heuristic_approach",
	"heuristic_approach_jit",
	"heuristic_vertical",
	"heuristic_vertical_jit",
]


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
METHOD_DISPLAY_ALIASES = {
	"curobo_partial15_notarget": "curobo_p15_notar",
	"curobo_partial15_notarget_jit": "curobo_p15_notar_jit",
	"curobo_partial15_notarget_all": "curobo_p15_notar_all",
}
LEGACY_INCLUDE_FAILURE_KEYWORDS = (
	"Intermediate position error",
	"RRTConnect failed to find a path",
)


def _method_label(method):
	return METHOD_DISPLAY_ALIASES.get(str(method), str(method))


def _display_scene_file(scene_file):
	label = str(scene_file or "")
	for method, alias in sorted(METHOD_DISPLAY_ALIASES.items(), key=lambda item: -len(item[0])):
		label = label.replace(f"experiment/{method}/", f"experiment/{alias}/")
	return label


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
	if any(k in reason for k in LEGACY_INCLUDE_FAILURE_KEYWORDS):
		return "2"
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
		include_as_failure = reason.startswith(FAILURE_TYPE_2_PREFIX) or any(k in reason for k in LEGACY_INCLUDE_FAILURE_KEYWORDS)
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


def _unique_pairs(pairs):
	seen = set()
	out = []
	for pair in pairs:
		if pair in seen:
			continue
		seen.add(pair)
		out.append(pair)
	return out


def _scene_sort_key(scene_name):
	stem = Path(scene_name).stem
	try:
		return (0, int(stem.rsplit("_", 1)[1]))
	except Exception:
		return (1, stem)


def _scene_names_for_dataset(dataset):
	scene_names = set()
	dataset_dir = REPO_ROOT / "dataset" / dataset
	if dataset_dir.is_dir():
		for scene_dir in sorted(dataset_dir.glob("scene_*")):
			if scene_dir.is_dir():
				scene_names.add(f"{scene_dir.name}.json")
	for method in METHODS:
		folder = EXPERIMENT_ROOT / method / dataset
		for path in _list_scene_files(folder):
			scene_names.add(path.name)
	return sorted(scene_names, key=_scene_sort_key)


def _trial_indices_for_final_method(method):
	return None if "_jit" in str(method) else BASE_TRIAL_INDICES


def _trial_metrics_for_method_scene(method, dataset, scene_name, trial_indices=None):
	path = EXPERIMENT_ROOT / method / dataset / scene_name
	if not path.is_file():
		return []
	try:
		scene_data = json.loads(path.read_text(encoding="utf-8"))
		trial_records, _, _, _, _ = _trial_records_from_scene(
			scene_data,
			trial_indices=trial_indices,
		)
	except Exception:
		return []
	return [record["metric"] for record in trial_records]


def _difficulty_scene_scores(dataset, reference_methods):
	"""Return scene_name -> avg heuristic affected count over successful trials."""
	scene_scores = {}
	for scene_name in _scene_names_for_dataset(dataset):
		success_metrics = []
		for method in reference_methods:
			for metric in _trial_metrics_for_method_scene(
				method,
				dataset,
				scene_name,
				trial_indices=_trial_indices_for_final_method(method),
			):
				if metric.get("success"):
					success_metrics.append(metric)
		if success_metrics:
			scene_scores[scene_name] = (
				sum(float(metric[DEFAULT_AFFECTED_KEY]) for metric in success_metrics)
				/ len(success_metrics)
			)
		else:
			scene_scores[scene_name] = None
	return scene_scores


def _split_scenes_by_difficulty(dataset, reference_methods, threshold):
	scene_scores = _difficulty_scene_scores(dataset, reference_methods)
	easy_scenes = sorted(
		[name for name, score in scene_scores.items() if score is not None and score < float(threshold)],
		key=_scene_sort_key,
	)
	hard_scenes = sorted(
		[name for name, score in scene_scores.items() if score is not None and score >= float(threshold)],
		key=_scene_sort_key,
	)
	unknown_scenes = sorted(
		[name for name, score in scene_scores.items() if score is None],
		key=_scene_sort_key,
	)
	return {
		"dataset": dataset,
		"reference_methods": list(reference_methods),
		"threshold": float(threshold),
		"scene_scores": scene_scores,
		"easy_scenes": easy_scenes,
		"hard_scenes": hard_scenes,
		"unknown_scenes": unknown_scenes,
	}


def _print_difficulty_split(split):
	def scene_list_label(scene_names, max_items=12):
		stems = [Path(name).stem for name in scene_names]
		if len(stems) > max_items:
			return ", ".join(stems[:max_items]) + f", ... (+{len(stems) - max_items})"
		return ", ".join(stems) if stems else "-"

	print(f"\n=== Difficulty Split / {split['dataset']} ===")
	print(
		"reference="
		+ ", ".join(split["reference_methods"])
		+ f", hard if heuristic avg {DEFAULT_AFFECTED_KEY} >= {split['threshold']:.3f}"
	)
	print(f"easy ({len(split['easy_scenes'])}): {scene_list_label(split['easy_scenes'])}")
	print(f"hard ({len(split['hard_scenes'])}): {scene_list_label(split['hard_scenes'])}")
	if split["unknown_scenes"]:
		print(f"unknown/no heuristic success ({len(split['unknown_scenes'])}): {scene_list_label(split['unknown_scenes'])}")


def _scene_method_status(method, dataset, scene_name):
	path = EXPERIMENT_ROOT / method / dataset / scene_name
	if not path.is_file():
		return "X"
	try:
		scene_data = json.loads(path.read_text(encoding="utf-8"))
		trial_metrics, _, _, _, _ = _trial_metrics_from_scene(scene_data)
	except Exception:
		return "X"
	return "." if any(metric["success"] for metric in trial_metrics) else "X"


def _print_scene_method_failure_matrix(base_methods_with_jit) -> None:
	method_groups = [
		(base_method, (base_method, jit_method))
		for base_method, jit_method in base_methods_with_jit
	]
	method_codes = [(f"m{idx + 1:02d}", label, methods) for idx, (label, methods) in enumerate(method_groups)]
	for dataset in DATASETS:
		scene_names = _scene_names_for_dataset(dataset)
		if not scene_names:
			continue
		method_x_counts = {label: 0 for _, label, _ in method_codes}
		matrix_rows = []
		for scene_name in scene_names:
			cells = []
			for _, label, methods in method_codes:
				statuses = [_scene_method_status(method, dataset, scene_name) for method in methods]
				cell = "." if any(status == "." for status in statuses) else "X"
				cells.append(cell)
				if cell == "X":
					method_x_counts[label] += 1
			matrix_rows.append((scene_name, cells))
		print(f"\n=== Missing/All-Failed Scene x Method Matrix / {dataset} ===")
		print("legend: .=base or jit has at least one successful evaluated trial, X=both missing/unreadable/all-failed")
		print("method legend:")
		for code, label, methods in method_codes:
			print(f"  {code}: {_method_label(label)} / {_method_label(methods[1])} (X={method_x_counts[label]}/{len(scene_names)})")
		header = f"{'scene':<10} " + " ".join(code for code, _, _ in method_codes) + "  X_cnt"
		print(header)
		print("-" * len(header))
		for scene_name, cells in matrix_rows:
			print(f"{Path(scene_name).stem:<10} " + "   ".join(cells) + f"  {cells.count('X'):>5d}")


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
	for row_idx, r in enumerate(rows):
		if row_idx > 0 and r['method'] == "heuristic_vertical_all":
			print("-" * 118)
		method_label = _method_label(r["method"])
		print(
			f"{method_label:<22} {r['dataset']:<10} {r['num_trials']:>4d} "
			f"{int(r.get('success_count', 0)):>8d} "
			f"{r['avg_affected_object_cnt1']:>8.3f} {r['avg_affected_object_cnt2']:>8.3f} "
			f"{r['avg_affected_object_cnt3']:>8.3f} "
			f"{r['avg_diff_sum_pos_m']:>10.6f} {r['avg_diff_sum_rot_deg']:>10.4f} "
			f"{r['avg_diff_max_pos_m']:>10.6f} {r['avg_diff_max_rot_deg']:>10.4f}"
		)


def _print_table(rows, ours_ap_success_subset_rows=None, print_per_json=False, difficulty_tables=None):
	_print_summary_table(rows, title="Experiment Evaluation")
	for item in difficulty_tables or []:
		_print_summary_table(item["rows"], title=item["title"])
	if ours_ap_success_subset_rows is not None:
		_print_summary_table(
			ours_ap_success_subset_rows,
			title="All Methods on ours_ap_all Success Trials",
		)

	print("\n=== Excluded IK-Fail Trials (Not in denominator) ===")
	for r in rows:
		excluded_n = int(r.get("excluded_ik_fail_trials", 0))
		if excluded_n <= 0:
			continue
		print(f"- {_method_label(r['method'])} / {r['dataset']}: excluded={excluded_n}")
		reasons = r.get("excluded_ik_fail_reason_counts", [])
		for rc in reasons:
			print(f"    reason[{rc['count']}]: {rc['reason']}")

	print("\n=== Execution Outlier Failures (In denominator, not succ_n) ===")
	for r in rows:
		fail_n = int(r.get("execution_outlier_fail_trials", 0))
		if fail_n <= 0:
			continue
		print(f"- {_method_label(r['method'])} / {r['dataset']}: execution_fail={fail_n}")
		for ex in r.get("execution_outlier_fail_details", [])[:3]:
			objects = ex.get("outlier_objects", [])
			max_obj = max(objects, key=lambda item: item.get("pos_diff_m", 0.0)) if objects else {}
			print(
				f"    example: scene={_display_scene_file(ex.get('scene_file'))} "
				f"dest={ex.get('destination')} "
				f"max={max_obj.get('pos_diff_m', 0.0):.3f} "
				f"prim={max_obj.get('prim_path')}"
			)


	if print_per_json:
		print("\n=== Per-JSON Trial Status Codes ===")
		print("legend: 0=success, 1=failure type 1, 2=failure type 2, 3=failure type 3/unknown excluded, 4=execution outlier >=1m")
		for r in rows:
			statuses = r.get("scene_status_codes", [])
			if not statuses:
				continue
			print(f"- {_method_label(r['method'])} / {r['dataset']} ({len(statuses)})")
			for item in statuses:
				scene_name = Path(item.get("scene_file", "")).name
				print(f"    {scene_name:<14} {item.get('status', ''):<10} {item.get('affected_counts', '')}")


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


def _affected_object_label(metric):
	if metric is None:
		return "-"
	if metric["success"]:
		return str(int(metric["affected_object_cnt"]))
	return "X"


def _format_affected_object_sequence(trial_metrics, reference_metrics=None):
	items = []
	reference_metrics = reference_metrics or []
	for idx, metric in enumerate(trial_metrics):
		label = _affected_object_label(metric)
		if reference_metrics:
			reference_metric = reference_metrics[idx] if idx < len(reference_metrics) else None
			label = f"{label} ({_affected_object_label(reference_metric)})"
		items.append(label)
	return " / ".join(items) if items else "-"


def _avg_affected_object_count(trial_metrics):
	success_metrics = [m for m in trial_metrics if m is not None and m["success"]]
	if not success_metrics:
		return None
	return sum(m["affected_object_cnt"] for m in success_metrics) / len(success_metrics)


def _reference_method_for_per_scene_detail(method):
	return {
		"ours": "curobo_withobj",
		"ours_jit": "curobo_withobj_jit",
	}.get(method)


def _print_ours_per_scene(dataset: str, method: str = "ours") -> None:
	"""Print per-scene move_success count and avg affected object count for ours variants."""
	folder = EXPERIMENT_ROOT / method / dataset
	scene_files = _list_scene_files(folder)
	if not scene_files:
		return
	reference_method = _reference_method_for_per_scene_detail(method)
	reference_map = _load_method_trial_metric_map(reference_method, dataset) if reference_method else {}
	method_label = f"{method} ({reference_method})" if reference_method else method
	print(f"\n=== {method_label} / {dataset} per-scene detail ===")
	print(f"{'scene':<10} {'move_ok/trials':>14} {'avg_aff_obj':>18}  aff_by_trial")
	print("-" * 80)
	for path in scene_files:
		try:
			scene_data = json.loads(path.read_text(encoding="utf-8"))
		except Exception:
			continue
		trial_records, _, _, _, _ = _trial_records_from_scene(scene_data)
		trial_metrics = [record["metric"] for record in trial_records]
		total = len(trial_metrics)
		success_metrics = [m for m in trial_metrics if m["success"]]
		move_ok = len(success_metrics)
		avg_aff = _avg_affected_object_count(trial_metrics)
		reference_metrics = [
			reference_map.get((path.name, int(record["trial_idx"])))
			for record in trial_records
		] if reference_method else None
		reference_avg_aff = _avg_affected_object_count(reference_metrics or [])
		avg_label = f"{avg_aff:.3f}" if avg_aff is not None else "-"
		if reference_method:
			reference_avg_label = f"{reference_avg_aff:.3f}" if reference_avg_aff is not None else "-"
			avg_label = f"{avg_label} ({reference_avg_label})"
		aff_sequence = _format_affected_object_sequence(trial_metrics, reference_metrics)
		print(f"{path.stem:<10} {f'{move_ok}/{total}':>14} {avg_label:>18}  {aff_sequence}")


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


def _evaluate_rows_for_scene_subset(dataset, scene_names, base_methods_with_jit):
	rows = []
	for base_method, jit_method in base_methods_with_jit:
		base_result = _evaluate_method_dataset(
			base_method,
			dataset,
			scene_names=scene_names,
			trial_indices=BASE_TRIAL_INDICES,
		)
		jit_result = _evaluate_method_dataset(
			jit_method,
			dataset,
			scene_names=scene_names,
		)
		rows.append({
			"method": f"{base_method}_all",
			"dataset": dataset,
			**_combine_metrics(base_result, jit_result),
			"base_method": base_method,
			"jit_method": jit_method,
			"base_trial_indices": sorted(BASE_TRIAL_INDICES),
		})
	return rows


def _parse_args():
	parser = argparse.ArgumentParser(
		description=(
			"Final eval: combine only base trial_idx=0 with all _jit trials "
			"so each scene contributes up to 9 trials."
		)
	)
	parser.add_argument(
		"--difficulty-threshold",
		type=float,
		default=2.0,
		help=(
			"Hard-scene threshold for heuristic average affected-object count. "
			"Scenes with heuristic avg >= threshold are hard; lower scenes are easy."
		),
	)
	parser.add_argument(
		"--difficulty-reference-methods",
		default=",".join(DEFAULT_DIFFICULTY_REFERENCE_METHODS),
		help=(
			"Comma-separated methods used to compute scene difficulty. "
			"Non-jit methods use trial_idx=0 only; _jit methods use all trials."
		),
	)
	parser.add_argument(
		"--no-difficulty-split",
		action="store_true",
		help="Disable easy/hard split tables.",
	)
	return parser.parse_args()


def _has_results(method):
	return any((EXPERIMENT_ROOT / method / dataset).is_dir() for dataset in DATASETS)


def _base_methods_with_jit():
	"""(nominal group, jittered group) pairs, in table order.

	The list also names the baseline groups of the paper so that the released raw
	results can be tabulated. Pairs without any result folder are skipped. The
	proposed method is repeated as the reference row of every ablation block; a
	repetition that ends up directly below itself is dropped.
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
		("heuristic_vertical", "heuristic_vertical_jit"),
		("heuristic_approach", "heuristic_approach_jit"),
		("rrt", "rrt_jit"),
		("rrt_withobj", "rrt_withobj_jit"),
		("curobo_partial15_notarget", "curobo_partial15_notarget_jit"), # 15 views geometry curobo, separate no-attach ablation
		("curobo_partial_3", "curobo_partial_3_jit"),
		("imitation", "imitation_jit"),
		("vlm_g", "vlm_g_jit"),
		("vlm_gr", "vlm_gr_jit"),
		("vlm_g4", "vlm_g4_jit"),
		("vlm_g5", "vlm_g5_jit"),
		("vlm_m", "vlm_m_jit"),
		("vlm_grp", "vlm_grp_jit"),
		("ours_ap", "ours_jit_ap"),

		# ablation: robustness to geometry accuracy
		("curobo_partial_1", "curobo_partial_1_jit"), 		# 1 view geometry curobo
		("curobo_partial_4", "curobo_partial_4_jit"), 		# 4 views geometry curobo
		("curobo_partial_3", "curobo_partial_3_jit"), 		# 15 views geometry curobo
		# ("curobo_withobj", "curobo_withobj_jit"), 			# perfect geometry curobo
		("ours_vlm_ap", "ours_vlm_jit_ap"), 				# 4 views vlm only
		("ours_ap_geo1", "ours_jit_ap_geo1"), 				# 4 views vlm + 1 view geometry
		("ours_ap", "ours_jit_ap"), 						# 4 views vlm + 4 views geometry
		("ours_ap_geo15", "ours_jit_ap_geo15"), 			# 4 views vlm + 15 views geometry
		# ("ours_ap_geoperfect", "ours_jit_ap_geoperfect"), 	# 4 views vlm + perfect object geometry

		# ablation: vlm input cnt
		("vlm_g", "vlm_g_jit"),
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
		("vlm_g", "vlm_g_jit"), 						# 1 view, per-image argmax, no geometry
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
	args = _parse_args()
	difficulty_reference_methods = [
		item.strip()
		for item in str(args.difficulty_reference_methods).split(",")
		if item.strip()
	]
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

	difficulty_splits = []
	difficulty_tables = []
	# The easy/hard split needs results of the reference (heuristic) methods.
	if not args.no_difficulty_split and any(_has_results(method) for method in difficulty_reference_methods):
		for dataset in DATASETS:
			split = _split_scenes_by_difficulty(
				dataset,
				difficulty_reference_methods,
				float(args.difficulty_threshold),
			)
			difficulty_splits.append(split)
			_print_difficulty_split(split)
			for label, scene_names, comparator in (
				("easy", split["easy_scenes"], f"< {split['threshold']:.3f}"),
				("hard", split["hard_scenes"], f">= {split['threshold']:.3f}"),
			):
				if not scene_names:
					continue
				difficulty_tables.append({
					"dataset": dataset,
					"difficulty": label,
					"scene_names": scene_names,
					"title": (
						f"Final Experiment Evaluation / {dataset} / {label} "
						f"({len(scene_names)} scenes, heuristic avg {comparator})"
					),
					"rows": _evaluate_rows_for_scene_subset(
						dataset,
						scene_names,
						base_methods_with_jit,
					),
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
	for item in difficulty_tables:
		_print_summary_table(item["rows"], title=item["title"])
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
			"denominator_rule": "failure type 1 and failure type 3 trials are excluded from num_trials and success_count denominator; failure type 2 trials are included as failures. Legacy hardcoded planning-failure reasons are still included for old outputs.",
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
			"difficulty_split": (
				"Easy/hard tables are split by the average heuristic affected-object count over successful "
				"reference-method trials for each scene. Non-jit reference methods use trial_idx=0 only; "
				"_jit reference methods use all trials. Hard scenes have avg >= difficulty_threshold."
			),
			"ours_ap_success_subset": (
				"Rows are evaluated only on trials where the corresponding final-protocol ours_ap_all "
				"reference trial succeeded."
			),
		},
		"results": rows,
		"ours_ap_success_subset_results": ours_ap_success_subset_rows,
		"difficulty_reference_methods": difficulty_reference_methods,
		"difficulty_threshold": float(args.difficulty_threshold),
		"difficulty_splits": difficulty_splits,
		"difficulty_results": [
			{
				"dataset": item["dataset"],
				"difficulty": item["difficulty"],
				"scene_names": item["scene_names"],
				"results": item["rows"],
			}
			for item in difficulty_tables
		],
	}
	try:
		OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
		OUTPUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
		print(f"\nSaved: {OUTPUT_PATH}")
	except PermissionError as exc:
		print(f"\n[WARN] Could not save {OUTPUT_PATH}: {exc}")


if __name__ == "__main__":
	main()
