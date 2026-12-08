# Post-Grasp Retrieval in Cluttered Scenes via Zero-Shot VLM-guided Spatial Reasoning and Active Perception

This is the repository for "Post-Grasp Retrieval in Cluttered Scenes via Zero-Shot VLM-guided Spatial Reasoning and Active Perception", accepted to IEEE Robotics and Automation Letters (RA-L), 2026.

It contains the simulation code of the proposed method: scene generation, the retrieval pipeline, its ablations, and the evaluation, all running in Isaac Sim with a Franka Panda. The baselines of the paper are not part of this repository.

## Method

After the target object is grasped, the robot chooses a 3D direction along which to pull it out of the clutter.

| Stage | Code |
| --- | --- |
| Voxel-based active perception: next-best-view selection over predefined view candidates, with unknown-voxel scoring and an observation-failure penalty | `scenes/experiment_active_perception.py`, `view_candidates/` |
| Informative view subset selection for the VLM | `scenes/get_best_subset.py` |
| Zero-shot VLM directional scoring per view, aggregation into a 3D direction field, TSDF-based geometry score, score fusion | `ours/vlm_aggregate.py`, `ours/mv_vlm/` (the prompt is in `ours/mv_vlm/prompt.py`) |
| Straight-line retrieval along the selected direction, then transport to an open-space destination with cuRobo | `scenes/experiment_ours.py` |

## Repository layout

```text
scenes/                      Isaac Sim scripts
  robot_scene_curobo.py        scene generation (clutter around the grasped target)
  robot_get_bev_view.py        bird's-eye-view capture and target point
  robot_get_views.py           capture at every predefined view candidate
  robot_scene_grasp_aug.py     feasible jittered grasp orientations
  experiment_active_perception.py     active perception
  get_best_subset.py                  view subset selection
  experiment_ours.py                  retrieval and transport
  experiment_params.py, experiment_utils.py     shared parameters and helpers
  01_base.usda, scene_info.json, predefined_grasp_pose.json
ours/                        VLM scoring, 3D aggregation, geometry scoring
  vlm_aggregate.py             main entry point
  mv_vlm/                      prompt, Gemini client, TSDF and visualization utilities
  mv_argmax_direction.py       multi-view argmax selection (ablation)
  vlm_score_consistency.py, analyze_vlm_score_consistency.py     repeatability of the VLM scores
view_candidates/             the 100 predefined camera view candidates
scripts/                     pipelines over scenes (see below)
docker/                      Isaac Sim + cuRobo image
eval_experiment_final.py     metrics and tables
collect_timings.py, stage_timer.py     per-stage latency
dataset_check.py             lists which per-scene artifacts exist
```

## Setup

### Environment

- NVIDIA GPU supported by Isaac Sim (we used an RTX 4090)
- Isaac Sim 5.1.0 and its Python 3.11 (`/isaac-sim/python.sh`)
- cuRobo v0.7.8
- the Python packages pinned in `docker/requirements.txt`

The scene files reference the robot, room and object models of the Isaac Sim 5.1 online asset library, so the simulator needs internet access (or a local mirror of those assets).

### Connecting the repository to Isaac Sim

The repository is not installed into Isaac Sim. It stays in its own directory and is made visible to Isaac Sim's Python, which runs every simulator script.

**Docker (what we used).** `docker/` builds the image from the official Isaac Sim container and starts a container; see [docker/README.md](docker/README.md).

```bash
git clone --branch v0.7.8 https://github.com/NVlabs/curobo.git curobo
docker/build_base.sh    # Isaac Sim 5.1.0 + CUDA 12.8 compiler + cuRobo's dependencies (pulls about 23 GB, once)
docker/build.sh         # + cuRobo and the packages of docker/requirements.txt
chmod -R a+rwX .        # the container user (uid 1234) writes results into the repository; repeat after adding data
docker/run.sh pgr       # container "pgr", shell in /isaac-sim/<directory name>
```

`docker/run.sh` bind-mounts the clone into the container's Isaac Sim directory, at `/isaac-sim/<directory name>` (`/isaac-sim/post-grasp-retrieval` for a default clone). The image contains no project code: files edited on the host are the files the container runs, and `dataset/` and `experiment/` written inside the container appear in the clone. With a container of your own, add the same mount: `-v /path/to/post-grasp-retrieval:/isaac-sim/post-grasp-retrieval`.

**Isaac Sim installed on the host.** No mount is needed. Leave the clone where it is, or link it into the Isaac Sim directory (`ln -s /path/to/post-grasp-retrieval <isaac-sim>/post-grasp-retrieval`), and point the scripts to the launcher with `export ISAAC_PYTHON=<isaac-sim>/python.sh`. cuRobo and the packages of `docker/requirements.txt` must be installed into that Python.

The scripts locate the repository from their own path, so the name of the directory and the place where it is mounted or linked do not matter. All commands below are run from the repository root (inside the container when using Docker).

### Data

Download and extract into the repository root:

<!-- TODO: add the download links -->

| Folder | Content | Link |
| --- | --- | --- |
| `dataset/01_robot/` | the 30 scenes | |
| `obj/` | YCB collision meshes, read only by the complete-geometry ablation (`scripts/add_ours_ap_geoperfect.sh`) | |
| `experiment/` | raw results of the paper (optional) | |

```bash
chmod -R a+rwX dataset  # after extracting: step 2 below writes into every scene folder as the container user
```

`dataset/`, `obj/` and `experiment/` are git-ignored. JSON files in the data record absolute paths of the machine that produced them (`/isaac-sim/ral2026/...`); the code does not depend on them.

### VLM access

The method queries Gemini (`gemini-3.1-pro-preview`, set in `ours/mv_vlm/gemini_utils.py`). Put the key in `.env` at the repository root:

```bash
cp .env.example .env    # then set GEMINI_API_KEY
```

## Running

Every script takes scene indices: `0-29` (default), `6 10 14`, `6,10-14`. `--help` prints the options.

### 1. Scenes (skip when using the released dataset)

```bash
scripts/add_scene.sh 0-29
HEADLESS=1 scripts/add_scene.sh 0-29     # without the Isaac Sim window
```

Scene generation is random, so the generated scenes differ from the released ones. A clutter that makes the predefined grasp infeasible is rejected and generated again (`MAX_TRIES`, default 10). By default the script opens the Isaac Sim window, which needs access to the X server (see [docker/README.md](docker/README.md)); `HEADLESS=1` runs without it and only skips the preview image `sceneCamera.png`.

### 2. Perception and direction selection

```bash
scripts/add_precompute.sh 0-29
```

Runs active perception, view subset selection, and VLM + geometry scoring. Results go to `dataset/01_robot/scene_XXX/active_perception/`; the selected direction is `vlm_ours/final_3d_direction.json`, next to score maps and visualizations. Steps whose output exists are skipped (`FORCE_AP=1`, `FORCE_SUBSET=1`, `FORCE_VLM=1` recompute). VLM responses are cached per view; `ours/vlm_aggregate.py --skip-gemini` re-aggregates from the cache without new queries (`GEMINI_API_KEY` must still be set).

### 3. Retrieval

```bash
scripts/add_experiment.sh 0-29
METHODS="ours_ap ours_vlm_ap" scripts/add_experiment.sh 0-29
```

Each method runs twice per scene, with the nominal grasp and with jittered grasp orientations; each run moves the target to 8 open-space destinations. Results are written to `experiment/<group>/01_robot/scene_XXX.json`.

| `METHODS` value | Variant | Output groups (nominal, jittered) |
| --- | --- | --- |
| `ours_ap` (default) | full method | `ours_ap`, `ours_jit_ap` |
| `ours_vlm_ap` | VLM score only | `ours_vlm_ap`, `ours_vlm_jit_ap` |
| `ours`, `ours_vlm` | the same two on the pre-rendered views of the dataset instead of active perception (needs `RUN_PRERENDERED=1 scripts/add_precompute.sh`) | `ours`, `ours_jit`, `ours_vlm`, `ours_vlm_jit` |

### 4. Evaluation

```bash
python3 eval_experiment_final.py
```

Prints the tables and writes `experiment/eval_final.json`. Per scene it uses the first trial of the nominal-grasp run and all 8 trials of the jittered run (30 scenes x 9 trials). Trials in which the predefined grasp could not be established are excluded. Reported per group: execution success rate, number of affected objects, and the mean translation / rotation change of the surrounding objects.

The script tabulates the result groups of the paper's tables and skips the ones without results. Groups outside those tables (the pre-rendered-view variants `ours` / `ours_vlm`, and `ours_ap_geoperfect`) are written to `experiment/` but not listed; add their (nominal, jittered) pair to `_all_base_methods_with_jit()` to include them. The script also knows the group names of the paper's baselines, so the downloaded raw results give the full tables; the easy / hard scene split is derived from the heuristic baseline's results and appears only when they are present.

### Ablations

Each script runs its own precompute and experiments and writes to separate folders, so the main results are untouched. They expect steps 2 and 3 to have been run for the same scenes.

| Script | Ablation | Output groups |
| --- | --- | --- |
| `add_ours_ap_geo_ablation.sh` | number of views used for the geometry score | `ours_ap_geo1`, `ours_ap_geo15` |
| `add_ours_ap_geoperfect.sh` | geometry score from the complete object meshes | `ours_ap_geoperfect` |
| `add_ours_vlm_view_ablation.sh` | number of VLM input views | `ours_vlm2`, `ours_vlm3`, `ours_vlm5` |
| `add_ours_ap_count_ablation.sh` | active perception by unknown-voxel count only | `ours_ap_count` |
| `add_ours_ap_nofp_ablation.sh` | active perception without the failure penalty | `ours_ap_nofp` |
| `add_ours_view_selection_ablation.sh` | fixed / random views instead of the informative subset | `ours_fixed`, `ours_random_seed0` |
| `add_ours_ndir.sh` | number of per-image candidate directions (6, 8, 18) | `ours_ap_dir6`, `ours_ap_dir8`, `ours_ap_dir18` |
| `add_ours_mvbaseline.sh` | multi-view argmax and uniform view weighting, on the same views and cached VLM scores | `ours_ap_mvmax`, `ours_ap_uniw`, `ours_vlm_ap_uniw` |
| `profile_latency.sh` | per-stage latency of the pipeline, summarized by `collect_timings.py` | `ours_ap_profile` |

## Dataset format

```text
dataset/01_robot/scene_XXX/
├── isaac_objects.usda               objects of the scene
├── isaac_objects_for_moveit.json    target object, object poses, mesh paths
├── possible_jitter.json             feasible jittered grasp orientations
├── sceneCamera.png
├── bev/                             bird's-eye view: rgb, depth, class map, intrinsics, pose, target point
├── views/                           rgb/, depth/, class/, intrinsics.json, pose.json at the view candidates
└── active_perception/               written by step 2
    ├── summary.json                   acquired views
    ├── subset/best_subset_4.json      views given to the VLM
    └── vlm_ours/                      final_3d_direction.json, cached VLM responses, score maps
```

Scenes 0-9, 10-19 and 20-29 use the gelatin box, the mustard bottle and the pudding box as the target object.

## Acknowledgements

This code builds on [Isaac Sim](https://github.com/isaac-sim/IsaacSim) and [cuRobo](https://github.com/NVlabs/curobo). Objects are from the YCB object set.
