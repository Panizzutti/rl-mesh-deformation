"""Deform a triangle mesh and write OBJ, before/after metrics and a preview."""
import csv
import json
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig

from rlmd.data.meshes import load_mesh, save_mesh
from rlmd.evaluation.scenarios.mesh import evaluate_mesh
from rlmd.evaluation.scenarios.mesh_fixed import mesh_graph, nearest_vertex
from rlmd.ops.mesh import align_moments, sharp_edge_count
from rlmd.training.mesh import load_mesh_matcher


def run(cfg, output_dir):
    device = cfg.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    options = dict(subdivisions=cfg.subdivisions, normalize=cfg.normalize, device=device)
    source = load_mesh(cfg.source, **options)
    if cfg.target in ("antlers", "horseshoe", "twisted_star", "quadruped", "torus"):
        from rlmd.data.stress import stress_target

        target = stress_target(cfg.target, seed=cfg.seed, device=device)
    else:
        target = load_mesh(cfg.target, **options)
    rng = torch.Generator(device=device).manual_seed(cfg.seed)
    start = source
    stages = [("initial", source)]
    if cfg.align:
        start = (align_moments(source[0], target[0]), source[1])
        stages.append(("aligned", start))
    if cfg.method not in ("surface", "knn", "learned"):
        raise ValueError("method must be surface, knn or learned")
    matcher = None
    if cfg.method != "surface":
        matcher = nearest_vertex if cfg.method == "knn" else load_mesh_matcher(cfg.checkpoint)
    fixed = instantiate(cfg.fixed)
    if cfg.guarded:
        from rlmd.evaluation.guarded import guarded_fit
        from rlmd.evaluation.mesh_quality import mesh_quality

        if not cfg.refine:
            raise ValueError("Guarded mode requires refine=true")
        final, metadata = guarded_fit(
            source, start, target, matcher, fixed, instantiate(cfg.scenario), generator=rng,
        )
        deformed = (final, source[1])
        metadata.update(mesh_quality(*deformed))
        print("Guard diagnostics", metadata)
    else:
        if matcher is not None:
            prediction = fixed.run(mesh_graph(start), mesh_graph(target), matcher)
            start = (prediction, source[1])
            if cfg.refine:
                stages.append(("fixed", start))
        if cfg.method == "surface" or cfg.refine:
            final = instantiate(cfg.scenario).run(start, target, generator=rng)
            deformed = (final, source[1])
        else:
            deformed = start

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if cfg.guarded:
        (output / "quality.json").write_text(json.dumps(metadata, indent=2) + "\n")
    vertices, faces = deformed
    save_mesh(output / "deformed.obj", vertices[0], faces)
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "target", "seed", "method", "stage", "metric", "value"])
        for stage, mesh in stages + [("final", deformed)]:
            scores = evaluate_mesh(mesh, target, num_samples=cfg.eval_samples, seed=cfg.seed + 1)
            scores["sharp_edges"] = sharp_edge_count(*mesh)
            for metric, value in scores.items():
                print(f"{stage} {metric} = {value.item():.6g}")
                writer.writerow([cfg.source, cfg.target, cfg.seed, cfg.method, stage, metric, value.item()])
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
