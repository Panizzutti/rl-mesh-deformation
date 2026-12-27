"""Reproduce the paired CPU study or rebuild its report from per-case outputs."""
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from multiprocessing import get_context
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
import torch

from rlmd.data.meshes import load_mesh, save_mesh
from rlmd.data.stress import STRESS_NAMES, stress_target
from rlmd.evaluation.benchmark_summary import summarize
from rlmd.evaluation.stress import run_case
from rlmd.training.mesh import load_mesh_matcher
from rlmd.visualization.benchmark import save_comparison


METHODS = ("initial", "aligned", "surface", "rl", "guarded_surface", "guarded_rl", "rematch")


def _worker(job):
    cfg, folder, family, seed, sub = job
    torch.set_num_threads(1)
    directory = folder / f"{family}-{seed}-{sub}"
    directory.mkdir(parents=True, exist_ok=True)
    model = load_mesh_matcher(cfg.checkpoint)
    for row, (vertices, faces) in run_case(
        family, seed, sub, METHODS, model, instantiate(cfg.fixed),
        instantiate(cfg.scenario), cfg.eval_samples,
    ):
        method = row["method"]
        if vertices is not None:
            save_mesh(directory / f"{method}.obj", vertices[0], faces)
        (directory / f"{method}.json").write_text(json.dumps(row) + "\n")
    print(f"Finished {directory.name}", flush=True)


def _report(cases, seeds, output):
    rows = []
    examples = []
    for family, seed, sub in product(STRESS_NAMES, seeds, (2, 3)):
        directory = cases / f"{family}-{seed}-{sub}"
        for method in METHODS:
            row = json.loads((directory / f"{method}.json").read_text())
            if (row["family"], row["seed"], row["subdivisions"], row["method"]) != (
                family, seed, sub, method
            ):
                raise ValueError(f"Inconsistent run metadata in {directory}/{method}.json")
            rows.append(row)
        if seed == seeds[0] and sub == 3:
            def fitted(name):
                V, F = load_mesh(directory / f"{name}.obj", normalize=False)
                return V[0], F

            target, faces = stress_target(family, seed=seed)
            if all((directory / f"{name}.obj").exists() for name in ("rl", "guarded_rl")):
                examples.append((family.replace("_", " "), fitted("rl"), fitted("guarded_rl"),
                                 (target[0], faces)))
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output / "results.md").write_text(summarize(rows))
    if len(examples) == len(STRESS_NAMES):
        save_comparison(output / "comparison.png", examples)
    print(f"Wrote {len(rows)} measurements to {output}")


@hydra.main(version_base=None, config_path="../configs", config_name="benchmark_mesh")
def main(cfg):
    if cfg.device != "cpu" or cfg.fixed.rematch_every is not None or cfg.fixed.num_iters != 12:
        raise ValueError("This benchmark requires CPU and 12 vertex steps with rematching set per method")
    if len(set(cfg.seeds)) != len(cfg.seeds) or not cfg.seeds or cfg.workers < 1:
        raise ValueError("Use distinct seeds and at least one worker")
    output = Path(HydraConfig.get().runtime.output_dir)
    if cfg.report_from:
        cases = Path(cfg.report_from)
    else:
        cases = output / "cases"
        jobs = [(cfg, cases, *case) for case in product(STRESS_NAMES, cfg.seeds, (2, 3))]
        if cfg.workers == 1:
            for job in jobs:
                _worker(job)
        else:
            with ProcessPoolExecutor(cfg.workers, mp_context=get_context("spawn")) as pool:
                list(pool.map(_worker, jobs))
    _report(cases, cfg.seeds, output)


if __name__ == "__main__":
    main()
