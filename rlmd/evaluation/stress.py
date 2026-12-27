"""Paired out-of-distribution evaluation. See experiments/robustness/protocol.md."""
from dataclasses import replace
from time import perf_counter

import torch

from rlmd.data.meshes import load_mesh
from rlmd.data.stress import stress_target
from rlmd.evaluation.mesh_quality import mesh_quality
from rlmd.evaluation.scenarios.mesh_fixed import mesh_graph
from rlmd.ops.mesh import align_moments, sample_surface, surface_neighbors


@torch.no_grad()
def measure(mesh, goal, seed, samples):
    # Draw the target first so the same points are used for every method.
    rng = torch.Generator(device=goal[0].device).manual_seed(seed)
    y, ny = sample_surface(*goal, samples, generator=rng)
    x, nx = sample_surface(*mesh, samples, generator=rng)
    xy, yx = surface_neighbors(x, y)
    a = (x[0] - y[0, xy[0]]).square().sum(-1)
    b = (y[0] - x[0, yx[0]]).square().sum(-1)
    cos_a = (nx[0] * ny[0, xy[0]]).sum(-1).abs()
    cos_b = (ny[0] * nx[0, yx[0]]).sum(-1).abs()
    quality = mesh_quality(*mesh)
    return dict(
        chamfer_sym=float((a.mean() + b.mean()) / 2),
        normal_sym=float(1 - (cos_a.mean() + cos_b.mean()) / 2),
        p95=float(torch.quantile(b.sqrt(), 0.95)),
        **quality,
    )


def run_case(family, seed, subdivisions, methods, model, fixed, scenario, samples):
    target = stress_target(family, seed=seed)
    sphere, faces = load_mesh("sphere", subdivisions=subdivisions)
    aligned = (align_moments(sphere, target[0]), faces)
    eval_seed = seed + 10000
    for method in methods:
        row = dict(family=family, seed=seed, subdivisions=subdivisions, method=method,
                   fallback=0, failed=0, error="")
        started = perf_counter()
        try:
            if method == "initial":
                V = sphere
            elif method == "aligned":
                V = aligned[0]
            else:
                proposal = None
                if method == "rl":
                    proposal = fixed.run(mesh_graph(aligned), mesh_graph(target), model)
                rng = torch.Generator().manual_seed(seed)
                if method in ("guarded_surface", "guarded_rl", "rematch"):
                    from rlmd.evaluation.guarded import guarded_fit

                    scenario_fixed = replace(fixed, rematch_every=4) if method == "rematch" else fixed
                    V, metadata = guarded_fit(
                        (sphere, faces), aligned, target,
                        None if method == "guarded_surface" else model,
                        scenario_fixed, scenario, generator=rng,
                    )
                    row.update(metadata)
                elif method in ("surface", "rl"):
                    start = aligned if proposal is None else (proposal, faces)
                    V = scenario.run(start, target, generator=rng)
                else:
                    raise ValueError(f"Unknown method {method!r}")
            row["seconds"] = perf_counter() - started
            row.update(measure((V, faces), target, eval_seed, samples))
            row["failed"] = int(bool(
                row["crossings"] or row["degenerate_faces"] or not row["watertight"]
                or row["euler"] != 2 or row["signed_volume"] <= 0 or row["fallback"]
            ))
        except (ValueError, FloatingPointError, RuntimeError) as exc:
            row.update(failed=1, error=str(exc), seconds=perf_counter() - started)
            V = None
        yield row, (V, faces)
