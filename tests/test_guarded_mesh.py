import json
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from rlmd.data.meshes import load_mesh
from rlmd.data.stress import stress_target
from rlmd.evaluation.guarded import _Guard, _smoother, guarded_fit
from rlmd.evaluation.mesh_quality import mesh_quality
from rlmd.evaluation.scenarios.mesh import MeshScenario
from rlmd.evaluation.scenarios.mesh_fixed import MeshFixedScenario
from rlmd.evaluation.stress import measure, run_case
from rlmd.ops.mesh import align_moments
from rlmd.ops.mesh_init import sphere_candidates
from scripts.deform_mesh import run


def test_sweep_preserves_a_deep_gap_and_keeps_source_topology():
    sphere = load_mesh("sphere", subdivisions=2)
    target = stress_target("horseshoe", seed=0)
    candidate = dict(sphere_candidates(sphere, target))["sweep"]
    aligned = align_moments(sphere[0], target[0])
    before = measure((aligned, sphere[1]), target, seed=89, samples=1024)
    after = measure((candidate, sphere[1]), target, seed=89, samples=1024)
    assert after["crossings"] == 0 and after["euler"] == 2 and after["signed_volume"] > 0
    assert after["chamfer_sym"] < 0.5 * before["chamfer_sym"]


def test_checkpoint_rollback_on_inversion_and_nonfinite_update():
    V, F = load_mesh("sphere", subdivisions=1)
    guard = _Guard(V, F, _smoother(V, F), 51)
    delta = torch.zeros_like(V)
    guard.project(25, delta, delta.clone())
    for step, value in [(50, -3 * V), (51, torch.full_like(V, float("nan")))]:
        guard.project(step, value, delta)
        torch.testing.assert_close(value, delta)
    assert guard.rejections == 2


def test_torus_is_an_incompatible_target_and_stays_out_of_main_scores():
    src = load_mesh("sphere", subdivisions=2)
    target = stress_target("torus", seed=10)
    assert mesh_quality(*target)["euler"] == 0
    with pytest.raises(ValueError, match="Topology mismatch"):
        guarded_fit(src, src, target, None, MeshFixedScenario(), MeshScenario(),
                    generator=torch.Generator())


def test_complete_paired_case_has_consistent_topology():
    methods = ["initial", "aligned", "surface", "rl", "guarded_surface", "guarded_rl", "rematch"]
    from rlmd.evaluation.scenarios.mesh_fixed import nearest_vertex
    rows = list(run_case("horseshoe", 1, 2, methods, nearest_vertex, MeshFixedScenario(),
                         MeshScenario(num_iters=3, lr=0.004, num_samples=64), 128))
    assert [r["method"] for r, _ in rows] == methods
    for row, (vertices, faces) in rows:
        assert not row["error"] and row["euler"] == 2
        assert vertices.shape == (1, 162, 3) and torch.equal(faces, rows[0][1][1])
        assert row["p95"] > 0 and row["chamfer_sym"] > 0


def test_robust_cli_checks_export(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    with initialize_config_dir(version_base=None, config_dir=str(root / "configs")):
        cfg = compose(config_name="robust", overrides=[
            "device=cpu", "preview=false", "scenario.num_iters=5", "subdivisions=2",
            "scenario.num_samples=128", "eval_samples=256",
        ])
    run(cfg, tmp_path)
    info = json.loads((tmp_path / "quality.json").read_text())
    output = load_mesh(tmp_path / "deformed.obj", normalize=False)
    assert info["initializer"] == "sweep"
    assert info["crossings"] == mesh_quality(*output)["crossings"] == 0
