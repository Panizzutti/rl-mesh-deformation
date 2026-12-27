# Does rematching improve a 3D fit?

[Study design](protocol.md) · [Paired results and intervals](results.md) · [Raw scores](runs.csv) · [Retrained policy scores](retrained.csv) · [Colab notebook](../../notebooks/mesh_3d_colab.ipynb)

For these shapes, **start with guarded surface fitting** (`--config-name robust method=surface`). It had the lowest average squared surface distance and passed the geometry checks in all 40 cases. Use the learned variants to study correspondences. The `robust` preset by itself exercises three learned decisions.

## What changed

We ran five methods on the same 20 generated targets at two resolutions. All use 350 steps of surface refinement with refreshed nearest neighbors. The learned variants first take 12 vertex updates. In the repeated variant the policy sees the current deformed mesh at steps 0, 4 and 8. The single-decision variant keeps the first set of correspondences. These comparisons use the [same frozen network](../mesh3d/matcher.pt) trained to make one decision.

| Method | Geometric failures | 162 vertices | 642 vertices | Mean squared Chamfer |
| --- | ---: | ---: | ---: | ---: |
| Surface only | 14/40 | 0.004840 | 0.003682 | 0.004261 |
| Learned proposal and refinement | 21/40 | 0.005071 | 0.004070 | 0.004571 |
| Guarded surface only | 0/40 | 0.001408 | 0.000778 | 0.001093 |
| Guarded, one decision | 0/40 | 0.001423 | 0.000805 | 0.001114 |
| Guarded, three decisions | 0/40 | 0.001515 | 0.000766 | 0.001141 |

All three distance columns are lower-is-better averages, including fits with geometric failures. Each target has unit maximum vertex radius after centering.

* **Geometry.** The guarded one-decision fit reduced mean squared Chamfer by 75.6% relative to the original learned pipeline. This comparison combines the new initialization, update smoothing, shape penalties, validation and rollback. Every guarded run started from either the radial map or the centerline sweep. The one-decision model had a mean error ratio of 1.019 against guarded geometry alone, with a paired 95% bootstrap interval of 0.987–1.065. There is little evidence for a gain from the learned proposal here.
* **Repeated decisions.** Three matches improved 10 fits, tied one and worsened 29 relative to one match. Average error rose by 2.4% (ratio 1.024, interval 1.005–1.046). The mean improved at 642 vertices despite only seven wins there. The guard damped 24 of 40 repeated proposals compared with seven single proposals. These are observations on a small challenge set. A general rule for choosing the interval by mesh resolution needs a fresh test.
* **Shape detail.** The horseshoe opening is preserved in the example below, but the guarded antlers still have webbing between branches and some quadruped limbs merge. Sharp folds can increase even when no crossings are detected. The detector excludes coplanar overlap and boundary contact. The torus control is rejected because a sphere cannot gain a handle by moving vertices alone.

![Original and guarded one-decision fits next to each target at seed 10 with 642 source vertices](comparison.png)

The three columns show the original one-decision fit, guarded one-decision fit and target for seed 10. Every family is shown. See [the full report](results.md) for all seeds, resolution breakdowns, checkpoint rejections and failure definitions in the [protocol](protocol.md).

## How much does one shape matter?

The apparent advantage for three decisions at 642 vertices depends on quadruped seed 14. Removing that target changes the mean from 4.8% better to 0.7% worse than one decision at this resolution. This is a post hoc sensitivity check. All headline results retain the target.

![One and three decisions at both resolutions, with the most influential quadruped target](quadruped.png)

At 162 vertices, the repeated fit rejected all 14 refinement checkpoints and returned the radial initialization. At 642 vertices the repeated fit accepted a quarter of the proposed move and returned a refined mesh with lower error. Both fits still merge legs. The case shows why we report the selected stage and inspect the meshes alongside the numerical scores.

## Exploratory follow-up with a policy trained for three decisions

We also trained [a second network](rematch.pt) on synthetic bent ellipsoids for 200 updates with seed 0. It used the same batch size and 12 inner steps with three policy decisions per trajectory. On 16 held-out synthetic pairs its sampled-policy mean squared Chamfer fell from 0.094113 to 0.019979. The greedy policy changed only from 0.005117 to 0.005102.

We then repeated the three-decision condition with those weights. On the [same 40 cases](retrained.csv) it produced zero detected failures, with mean squared Chamfer 0.001448 at 162 vertices and 0.000817 at 642 vertices (overall 0.001133). Its paired mean error ratio was 0.993 (0.920–1.058) against three decisions with the original weights and 1.017 (0.961–1.075) against one decision with the original weights. These are exploratory comparisons after inspecting the main results. They use the same target bootstrap and a single training seed. The intervals omit training variance. Further testing needs independent training seeds, new targets and explicit measures of branch separation.

## Reproduction

Run at the repository root in the project environment. The study used Linux CPU workers with Python 3.12.14, PyTorch 2.10.0+cpu, torch-geometric 2.8.1, NumPy 2.5.5, SciPy 1.18.1, trimesh 5.2.6 and scikit-image 0.26.0. Sampling, software and hardware can affect the outcome. The single-example CLI uses a different evaluation seed from the paired benchmark.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
pixi run python scripts/benchmark_mesh.py workers=4 hydra.run.dir=outputs/paired
pixi run python scripts/benchmark_mesh.py report_from=outputs/paired/cases
pixi run python experiments/robustness/rematching.py --cases outputs/paired/cases
pixi run python scripts/train_mesh.py seed=0 fixed.rematch_every=4 hydra.run.dir=outputs/three
pixi run python scripts/benchmark_mesh.py workers=4 checkpoint=experiments/robustness/rematch.pt hydra.run.dir=outputs/retrained
```

The rematching script recomputes paired contrasts from the two published CSVs. Omit `--cases` to skip rendering the quadruped. The last command reruns every method with the second network for the learned variants. Use only its `method=rematch` rows for the follow-up, pairing on `family`, `seed` and `subdivisions`. The two reference rows record assignment overhead in the raw seconds column. The report omits these times. The main and follow-up runs used concurrent workers, so timing comparisons are approximate.
