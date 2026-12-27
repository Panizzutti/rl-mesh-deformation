# Triangle mesh matching experiment

## Run without a GPU

The repository's Pixi environment supports the commands in the [main README](../../README.md). For a smaller Linux CPU environment, these commands use Python 3.12 and uv from the repository root. The mesh code works without PyTorch3D.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
uv pip install -e . torch-geometric hydra-core matplotlib numpy scipy trimesh pytest
export OMP_NUM_THREADS=1
python -m pytest -q tests/test_mesh*.py
python scripts/deform_mesh.py --config-name dolphin_rl
```

## Model and training

The policy uses the repository's EdgeConv graph network with XYZ input, width 32 and unit-length output features. It builds an undirected graph from triangle edges and scores vertex pairs by cosine similarity. The stochastic matcher samples one action per source vertex. The bandit objective uses REINFORCE with an exponential moving average baseline. Reward is minus the symmetric squared surface Chamfer distance minus 0.02 times the normal distance. Training uses no known vertex correspondences.

Each batch contains 32 spheres paired with random bent ellipsoids. Both have 42 vertices and 80 faces. The long axis, scales and bends vary by item. The triangle table is shared within each side of a batch. For evaluation the model can match different vertex counts and connectivity. Learned scores require a dense matrix of size batch × source vertices × target vertices. Use coarse meshes for training.

`matcher.pt` is the final seed-0 model from the following CPU sweep. It contains weights and model settings for inference. Each training directory contains a checkpoint, per-update `training.csv`, per-sample `evaluation.csv` and the Hydra configuration.

```sh
python scripts/train_mesh.py -m seed=0,1,2 hydra.sweep.dir=outputs/rl
python scripts/deform_mesh.py -m --config-name dolphin_rl method=learned,knn,surface
```

## Reference measurements

The following means use the same 16 held-out synthetic pairs for all three seeds, 512 independent samples per surface, and 12 inner SGD iterations. Each run trained for 200 updates (6,400 trajectories). Both metrics are lower-is-better.

| Policy | Mean squared Chamfer | Normal error |
| --- | ---: | ---: |
| Undeformed | 0.081799 | 0.08713 |
| Nearest vertex | 0.004993 | 0.02257 |
| Sampled before training | 0.089088 | 0.37441 |
| Sampled after training | 0.005363 | 0.04623 |
| Argmax before training | 0.005054 | 0.03321 |
| Argmax after training | 0.004979 | 0.02455 |

Training clearly improved the sampled policy. The greedy policy started close to nearest-vertex quality. Its small final Chamfer advantage and higher normal error leave the comparison inconclusive.

The bundled dolphin uses a 642-vertex source and a 2,562-vertex target, with 4,096 evaluation samples per surface. All methods start from the same aligned sphere. Surface refinement uses 350 Adam iterations.

| Stage | Mean squared Chamfer | Adjacent pairs over 90° |
| --- | ---: | ---: |
| Original sphere | 0.417788 | 0 |
| After affine alignment | 0.007187 | 0 |
| Learned fixed matching | 0.003668 | 11 |
| Learned matching with refinement | 0.000153 | 0 |
| Nearest vertex with refinement | 0.000151 | 1 |
| Surface refinement alone after alignment | 0.000156 | 0 |

Nearest-vertex matching scored 0.005152 before refinement. The learned proposals reduced error more at this stage, and all three methods reached similar final distances. Alignment accounts for most of the initial improvement. This is a single demonstration outside the training distribution. Sampling, hardware and library versions can change the numbers. A low count of sharp edges does not exclude self-intersections.
