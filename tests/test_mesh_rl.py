import csv
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from rlmd.data.meshes import load_mesh, synthetic_pairs
from rlmd.evaluation.matchers import StochasticLearnedMatcher
from rlmd.evaluation.scenarios.mesh_fixed import MeshFixedScenario, mesh_graph, nearest_vertex
from rlmd.training import BanditObjective, ScalarBaseline
from rlmd.training.mesh import MeshFeatures, MeshReward, load_mesh_matcher
from scripts.deform_mesh import run
from scripts.train_mesh import train


def test_mesh_bandit_policy_gradients_and_frozen_pairs():
    torch.manual_seed(12)
    src, tgt = synthetic_pairs(4)
    graphs = mesh_graph(src), mesh_graph(tgt)
    assert graphs[0][1].shape == (4, 120, 2)
    model = MeshFeatures(width=12)
    policy = StochasticLearnedMatcher(model, temperature=0.1)
    reward = MeshReward(src[1], tgt[1], num_samples=64)
    scenario = MeshFixedScenario(num_iters=5)
    objective = BanditObjective(scenario, reward, ScalarBaseline("ema"))
    update = objective.compute(policy, *graphs)
    update.loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and g.isfinite().all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0
    assert update.metrics["reward_mean"] < 0

    calls = []

    def spy(a, b):
        calls.append(1)
        return nearest_vertex(a, b)

    fitted = scenario.run(*graphs, spy)
    assert len(calls) == 1
    assert not fitted.requires_grad and fitted.shape == src[0].shape
    assert torch.isfinite(fitted).all()


def test_mesh_checkpoint_and_eval_on_different_topologies(tmp_path):
    with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[1] / "configs")):
        cfg = compose(config_name="train_mesh", overrides=[
            "device=cpu", "batch_size=4", "steps=2", "width=12",
            "eval.batch_size=2", "eval.every=1", "eval.num_samples=64",
            "reward_samples=64", "fixed.num_iters=3",
        ])
        train(cfg, tmp_path)
        path = tmp_path / "matcher.pt"
        state = torch.load(path, weights_only=True)
        assert state["step"] == 2
        policy = load_mesh_matcher(path)
        assert policy.temperature == cfg.temperature
        with (tmp_path / "evaluation.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert {r["method"] for r in rows} == {"initial", "knn", "sampled", "learned"}
        assert {r["step"] for r in rows} == {"0", "1", "2"}

        deform = compose(config_name="deform_mesh", overrides=[
            "device=cpu", "subdivisions=1", "target=box",
            "method=learned", f"checkpoint={path}", "refine=true",
            "scenario.num_samples=64", "scenario.num_iters=3",
            "preview=false", "eval_samples=128",
        ])
        run(deform, tmp_path)
        V, faces = load_mesh(tmp_path / "deformed.obj", normalize=False)
        assert torch.equal(faces, load_mesh("sphere", subdivisions=1)[1])
        assert V.shape == (1, 42, 3)
        with (tmp_path / "results.csv").open() as stream:
            assert {r["stage"] for r in csv.DictReader(stream)} == {"initial", "fixed", "final"}


def test_missing_mesh_checkpoint_has_actionable_error():
    with pytest.raises(ValueError, match="checkpoint"):
        load_mesh_matcher(None)


def test_bundled_dolphin_policy_improves_aligned_surface(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    with initialize_config_dir(version_base=None, config_dir=str(root / "configs")):
        cfg = compose(config_name="dolphin_rl", overrides=[
            "device=cpu", "preview=false", "refine=false", "eval_samples=512",
        ])
    run(cfg, tmp_path)
    with (tmp_path / "results.csv").open() as stream:
        values = {(r["stage"], r["metric"]): float(r["value"]) for r in csv.DictReader(stream)}
    assert values["final", "chamfer_sym"] < values["aligned", "chamfer_sym"]
    assert values["initial", "sharp_edges"] == 0
