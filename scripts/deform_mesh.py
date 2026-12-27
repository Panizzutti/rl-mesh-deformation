"""Deform a triangle mesh and write OBJ, before/after metrics and a preview."""
import csv
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from rlmd.data.meshes import load_mesh, save_mesh
from rlmd.evaluation.scenarios.mesh import evaluate_mesh
from rlmd.ops.mesh import align_moments


def run(cfg, output_dir):
    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    options = dict(subdivisions=cfg.subdivisions, normalize=cfg.normalize, device=device)
    source = load_mesh(cfg.source, **options)
    target = load_mesh(cfg.target, **options)
    scenario = instantiate(cfg.scenario)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    start = source
    stages = [("initial", source)]
    if cfg.align:
        start = (align_moments(source[0], target[0]), source[1])
        stages.append(("aligned", start))
    final = scenario.run(start, target, generator=rng)
    deformed = (final, source[1])

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_mesh(output / "deformed.obj", final[0], source[1])
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "target", "seed", "stage", "metric", "value"])
        for stage, mesh in stages + [("final", deformed)]:
            scores = evaluate_mesh(mesh, target, num_samples=cfg.eval_samples, seed=cfg.seed + 1)
            for metric, value in scores.items():
                print(f"{stage} {metric} = {value.item():.6g}")
                writer.writerow([cfg.source, cfg.target, cfg.seed, stage, metric, value.item()])
    if cfg.preview:
        from rlmd.visualization.meshes import save_preview

        save_preview(output / "preview.png",
                     *((v[0], f) for v, f in (source, deformed, target)))
    print(f"Wrote {output}")


@hydra.main(version_base=None, config_path="../configs", config_name="deform_mesh")
def main(cfg: DictConfig) -> None:
    run(cfg, HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()
