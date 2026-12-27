import csv
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir

from rlmd.data.meshes import load_mesh
from rlmd.evaluation.scenarios.mesh import MeshScenario, evaluate_mesh
from scripts.deform_mesh import run


def test_mesh_cli_workflow_improves_surface_and_keeps_source_topology(tmp_path):
    with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        cfg = compose(config_name="deform_mesh", overrides=[
            "device=cpu", "subdivisions=1", "target=box",
            "scenario.num_iters=45", "scenario.num_samples=192", "eval_samples=512",
        ])
    run(cfg, tmp_path)
    V, F = load_mesh(tmp_path / "deformed.obj", normalize=False)
    initial, faces = load_mesh("sphere", subdivisions=1)
    assert torch.equal(F, faces)
    assert (V - initial).abs().amax(dim=1).min() > 0.1
    assert (tmp_path / "preview.png").read_bytes().startswith(b"\x89PNG")
    with (tmp_path / "results.csv").open() as stream:
        values = {(r["stage"], r["metric"]): float(r["value"]) for r in csv.DictReader(stream)}
    assert values["final", "chamfer_sym"] < 0.5 * values["initial", "chamfer_sym"]


def test_batched_mesh_fit_tracks_opposing_depth_shifts_and_replays():
    V, faces = load_mesh("sphere", subdivisions=1)
    src = (V.expand(2, -1, -1), faces)
    shifts = torch.tensor([0.3, -0.3])
    goal = src[0].clone()
    goal[..., 2] += shifts[:, None]
    tgt = (goal, faces)
    scenario = MeshScenario(num_iters=90, num_samples=384, w_normal=0.01)
    fitted = scenario.run(src, tgt, generator=torch.Generator().manual_seed(1))
    replay = scenario.run(src, tgt, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(fitted, replay)
    torch.testing.assert_close(fitted.mean(1)[:, 2], shifts, atol=0.07, rtol=0)
    assert not fitted.requires_grad
    for metric, before in evaluate_mesh(src, tgt, num_samples=512, seed=2).items():
        after = evaluate_mesh((fitted, faces), tgt, num_samples=512, seed=2)[metric]
        assert (after < before).all()
