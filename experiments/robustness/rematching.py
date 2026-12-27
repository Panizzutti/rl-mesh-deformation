"""Recompute the reported rematching contrasts and optional post hoc figure."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from rlmd.evaluation.benchmark_summary import _paired


def read_scores(path, method):
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == method]
    cases = {(r["family"], int(r["seed"]), int(r["subdivisions"])): float(r["chamfer_sym"])
             for r in rows}
    keys = list(product(("antlers", "horseshoe", "quadruped", "twisted_star"),
                        range(10, 15), (2, 3)))
    if len(rows) != len(keys) or set(cases) != set(keys):
        raise ValueError(f"{path} requires exactly one {method} score per case")
    return np.array([cases[k] for k in keys]).reshape(4, 5, 2)


def compare(label, candidate, reference):
    count, samples = _paired(candidate, reference)
    ratios = samples[:, 0] / samples[:, 1]
    lo, hi = np.quantile(ratios[1:], [0.025, 0.975])
    wins = (candidate < reference).sum()
    ties = (candidate == reference).sum()
    print(f"{label}  {ratios[0]:.3f} [{lo:.3f}, {hi:.3f}]  "
          f"wins {wins}, ties {ties}, pairs {count}")


def plot_case(cases, output):
    from rlmd.data.meshes import load_mesh
    from rlmd.data.stress import stress_target
    from rlmd.visualization.benchmark import save_comparison

    goal, faces = stress_target("quadruped", seed=14)
    rows = []
    for sub, vertices in ((2, 162), (3, 642)):
        directory = cases / f"quadruped-14-{sub}"
        fitted = []
        for method in ("guarded_rl", "rematch"):
            v, f = load_mesh(directory / f"{method}.obj", normalize=False)
            fitted.append((v[0], f))
        rows.append((f"{vertices} vertices", *fitted, (goal[0], faces)))
    save_comparison(output, rows, headers=("One decision", "Three decisions", "Target"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent)
    parser.add_argument("--cases", type=Path, help="Main benchmark cases folder with saved OBJ files")
    parser.add_argument("--output", type=Path, default=Path("quadruped.png"))
    args = parser.parse_args()
    once = read_scores(args.data / "runs.csv", "guarded_rl")
    repeated = read_scores(args.data / "runs.csv", "rematch")
    trained = read_scores(args.data / "retrained.csv", "rematch")
    compare("Three / one", repeated, once)
    compare("Retrained three / frozen three", trained, repeated)
    compare("Retrained three / frozen one", trained, once)
    # Sensitivity of the unweighted per-resolution means to quadruped seed 14.
    mask = np.ones(once.shape[:2], dtype=bool)
    mask[2, 4] = False
    print("Three / one at 162 and 642 vertices")
    print("All 20 targets", repeated.mean((0, 1)) / once.mean((0, 1)))
    print("Other 19 targets", repeated[mask].mean(0) / once[mask].mean(0))
    if args.cases:
        plot_case(args.cases, args.output)


if __name__ == "__main__":
    main()
