> [!WARNING]
> This repository is a prototype and a work-in-progress. It was not meant to be user-friendly. While the core was carefully designed, peripheral components such as visualizers were hastily thrown together and any sustained continuation of use would require a good clean-up. Still, please feel free to fiddle with it!

# rl-mesh-deformation

## 3D robustness study

[Open in Google Colab](https://colab.research.google.com/github/Panizzutti/rl-mesh-deformation/blob/experiments/3d-robust/notebooks/mesh_3d_colab.ipynb) · [Main findings](experiments/robustness/README.md) · [Study design](experiments/robustness/protocol.md) · [Measured results](experiments/robustness/results.md) · [Per-run data](experiments/robustness/runs.csv)

Run the following commands at the repository root after `pixi install`. For the minimal CPU setup in the [original experiment notes](experiments/mesh3d/README.md), also install `scikit-image`.

```sh
# Geometry-only baseline with the lowest average error on the challenge set
pixi run python scripts/deform_mesh.py --config-name robust target=horseshoe seed=10 method=surface

# Three learned decisions on a bent tube, followed by surface refinement
pixi run python scripts/deform_mesh.py --config-name robust target=horseshoe seed=10

# Compare one vs three matches on the same input
pixi run python scripts/deform_mesh.py -m --config-name robust \
  target=antlers seed=10 fixed.rematch_every=null,4

# Train a new policy using per-decision returns
pixi run python scripts/train_mesh.py fixed.rematch_every=4

# Reproduce the full CPU study, or run a small integration check
pixi run python scripts/benchmark_mesh.py workers=4
pixi run python scripts/benchmark_mesh.py 'seeds=[0]' scenario.num_iters=2 eval_samples=256
```

The `robust` preset expects one closed, outward-oriented mesh on each side with the same topology. It preserves source face indices. Use `target=antlers`, `horseshoe`, `twisted_star`, `quadruped` or a local path. Procedural challenges are randomized and normalized by construction. A sphere cannot deform into a torus by moving vertices alone. Running `target=torus` tests the explicit topology rejection.

The learned phase takes 12 SGD steps. With `fixed.rematch_every=4` it recomputes policy correspondences on the current mesh at steps 0, 4 and 8 while preserving optimizer momentum. `null` fixes the original matches for all 12 steps. Both options subsequently resample and update nearest neighbors at every surface-refinement step. For multi-decision training the existing REINFORCE objective uses terminal reward minus the reward at the start of each interval with an EMA baseline. The default checkpoint was trained with one decision. Add `checkpoint=experiments/robustness/rematch.pt` to try the policy trained with three decisions. Set the interval explicitly when evaluating your own checkpoint.

Guarded fits write `quality.json` alongside the mesh, preview and CSV. Inspect the selected stage, discarded updates, crossings and worst triangle quality. An initialization or proposal may be selected if refinement fails to improve the validation score. A fallback to the aligned sphere is counted as a failure. The detector excludes coplanar overlaps, contact at boundaries and intersections involving incident edges. No finite set of checks guarantees a valid fit.

## 3D triangle meshes

**Quick start** — Run `pixi run python scripts/deform_mesh.py --config-name dolphin_rl` to fit a sphere to the bundled dolphin using the [trained 3D matcher](#3d-learned-matching).

Run from the repository root after `pixi install`. The 3D commands use PyTorch, PyG and trimesh from the existing environment. They can run on CPU without building PyTorch3D. The original 2D commands and full test suite still use PyTorch3D.

```sh
# Sphere to ellipsoid
pixi run python scripts/deform_mesh.py

# Sphere to the included dolphin, with a coarse affine initialization
pixi run python scripts/deform_mesh.py --config-name dolphin

# Custom pair, already in the same coordinate system
pixi run python scripts/deform_mesh.py source=a.obj target=b.obj normalize=false

# Compare multiple settings with Hydra
pixi run python scripts/deform_mesh.py -m target=box,ellipsoid scenario.w_edge=0.05,0.2 seed=0,1
pixi run pytest -q tests/test_mesh*.py
```

Inputs can be `sphere`, `ellipsoid`, `box` or local triangle meshes readable by trimesh. `subdivisions` sets the resolution of procedural meshes. Different source and target connectivity and vertex counts are fine. By default each mesh is centered at its own vertex mean and uniformly scaled to unit maximum radius. **The exported OBJ uses the resulting coordinate system.** Set `normalize=false` to keep input units and tune the learning rate to your scale.

Each run saves `deformed.obj` with the source face indices, `preview.png` (disable with `preview=false`), a long-format `results.csv` and the Hydra configuration. Single runs go under `outputs/deform_mesh/` or an explicit `hydra.run.dir=...`. For large changes in aspect ratio, `align=true` first matches vertex means and covariances. The extra `aligned` row separates this step from local deformation. Uneven tessellation influences this initialization.

Adam fits vertex offsets using fresh area-weighted triangle samples and bidirectional nearest neighbors each iteration. `scenario.w_edge` penalizes changes in rest lengths, `scenario.w_laplacian` smooths offsets, `scenario.w_normal` aligns matched surface normals and `scenario.w_bend` discourages sharp folds on consistently wound triangles. The aligned mesh, when used, defines the rest shape. The fit keeps connectivity fixed and cannot create holes or guarantee freedom from self-intersections.

The reported `chamfer_sym` averages the two directed mean squared distances. `normal_sym` averages 1 minus the absolute cosine of paired normals. Lower is better for both. The metrics use a separate seed and the same target samples at all stages. Independent surface sampling leaves a nonzero noise floor. Use the same `eval_samples` and `seed` across comparisons. Nearest-neighbor search is tiled for memory, with quadratic work in sample count.

### 3D learned matching

Run the included CPU example with a trained policy, or train another model. The [experiment notes](experiments/mesh3d/README.md) include measurements, limitations and a minimal Linux CPU setup.

```sh
# End-to-end sphere → dolphin using the bundled checkpoint
pixi run python scripts/deform_mesh.py --config-name dolphin_rl

# Compare learned, nearest-vertex, and surface-only methods
pixi run python scripts/deform_mesh.py -m --config-name dolphin_rl method=learned,knn,surface

# Train a new matcher, then use its checkpoint without surface refinement
pixi run python scripts/train_mesh.py hydra.run.dir=outputs/my_train
pixi run python scripts/deform_mesh.py method=learned checkpoint=outputs/my_train/matcher.pt
```

`method=learned` and `method=knn` each assign one target vertex per source vertex. The assignments stay fixed during `fixed.num_iters` steps of SGD. Setting `refine=true` applies surface optimization afterward and logs the intermediate fit as `fixed`. The dolphin preset enables refinement because the initial matching can leave folds. Check `sharp_edges` in the CSV for neighboring faces with normals more than 90° apart. Intentional creases and inconsistent winding can also contribute.

## Environment Installation

Install `pixi`: https://pixi.prefix.dev/latest/installation/

```sh
pixi install
```

This will resolve and install the environment in the local project directory. You can then activate the environment using `pixi shell`. Or, you can run commands with the environment without activating it by using `pixi run <command>`. 

Environment specifications are stored inside `pixi.toml`. There's also a lockfile `pixi.lock` that `pixi` itself generates after environment resolution for pinning package versions. **Both files must be committed and up-to-date in the repository to ensure environment consistency.**

Some libraries are more of a pain to install than others, especially if we have to consider possible GPU usage. Take a look at `[tasks]` under `pixi.toml` for such libraries. We currently have a build-from-source command for pytorch3d, and you can install it by:
```sh
pixi run pytorch3d-install
```

### CUDA environment (linux-64 only)

For running on GPU servers, a separate `cuda` environment is available. It requires CUDA 12.8 and uses the official PyTorch CUDA wheels. Activate it by passing `-e cuda` to any pixi command:

```sh
pixi shell -e cuda
pixi run -e cuda python train.py
pixi run -e cuda pytorch3d-install  # build pytorch3d against the CUDA torch
```

The default CPU environment is unaffected — omitting `-e cuda` always gives you the standard environment.

## Usage

All scripts use Hydra; common knobs can be overridden inline as `key=value`. Outputs land under `outputs/<script>/<date>/<time>/` unless overridden. The dataset root defaults to `data_generation/generated_dataset/` — set `RLMD_DATASET=/path` to point elsewhere.

### Generate a dataset

```sh
# Produce ${RLMD_DATASET}/triangle_centered_set/ with 2000 samples
pixi run python scripts/generate.py \
  dataset=triangle_only dataset/transform=centered \
  dataset_name=triangle_centered_set N=2000
```

Common knobs: `dataset=<group>` (shape spec, see `configs/dataset/`), `dataset/transform=<group>` (augmentation, see `configs/dataset/transform/`), `N` (sample count), `dataset_name` (output subdir), `seed`.

To (re)generate every set referenced by `configs/dataset_{src,tgt}/*_set.yaml` in one go:

```sh
./generate_datasets.sh          # N=2000 per set by default
N=50000 ./generate_datasets.sh  # override sample count
```

### Evaluation harness

Runs `(src, tgt)` pairs through a matcher + scenario and writes a long-format CSV plus optional PNGs.

```sh
# Default: circle_translated_set → any_set with KNN matcher + SGD scenario
pixi run python scripts/evaluate_harness.py

# Swap components, name the run, enable per-sample cell figures
pixi run python scripts/evaluate_harness.py \
  dataset_src=circle_centered_set dataset_tgt=triangle_centered_set \
  scenario=sgd_quick run_name=triangle_quick \
  visualize_deformations=true vis_save_cells=true

# Record an MP4 of the deformation for the first batch
pixi run python scripts/evaluate_harness.py \
  record_deformation.enabled=true record_deformation.first_k=8
```

Common knobs: `dataset_src=` / `dataset_tgt=` (any `*_set` under `configs/dataset_{src,tgt}/`), `matcher=` (`knn_3d`, `learned`, `learned_stochastic`), `scenario=` (`sgd_default`, `sgd_quick`, `sgd_fixed_match`), `eval_num_samples` (subset size), `batch_size`, `device=auto|cpu|cuda`, `resample_M=<int>` (uniform arc-length resample — required when matcher is `learned*`, must match training `M`).

### Train the learned matcher

```sh
# Defaults: src=circle_centered, tgt=triangle_centered, learned_stochastic + sgd_fixed_match
pixi run -e cuda python scripts/train_matcher.py

# Swap datasets (note the @-syntax for eval overrides — see CLAUDE.md for the dataset pair walkthrough)
pixi run -e cuda python scripts/train_matcher.py \
  src=circle_centered tgt=triangle_centered \
  dataset_src@eval.dataset_src=circle_centered_set \
  dataset_tgt@eval.dataset_tgt=triangle_centered_set

# Smaller budget, EMA baseline, periodic eval every 250 steps
pixi run -e cuda python scripts/train_matcher.py \
  total_trajectories=200_000 \
  baseline.type=ema baseline.momentum=0.9 \
  eval.every_steps=250 checkpoint_every_steps=250
```

Common knobs: `total_trajectories` (sample budget), `batch_size`, `M` (resample target — also the eval-time `resample_M`), `optimizer.lr`, `entropy_coef`, `reward.w_chamfer` / `reward.w_normal`, `baseline.type` (`none`, `ema`, `prior`, `chamfer_sgd`), `eval.every_steps` / `eval.compare_to_knn`, `checkpoint_every_steps`.

### Evaluate a trained matcher

Point the harness at the `matcher=learned` config and pass the checkpoint produced by training. `resample_M` must match the `M` used during training (16 by default).

```sh
pixi run -e cuda python scripts/evaluate_harness.py \
  matcher=learned \
  matcher.checkpoint_path=outputs/train_matcher/2026-05-22/12-00-00/matcher.pt \
  dataset_src=circle_centered_set dataset_tgt=triangle_centered_set \
  resample_M=16 run_name=learned_eval
```

Use `matcher=learned_stochastic` to evaluate with the sampling policy instead of argmax. Tweak `matcher.temperature` (and `matcher.override_temperature=true` for `learned`) to sharpen or soften the matching distribution.
