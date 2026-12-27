import pytest
import torch

from rlmd.data.meshes import synthetic_pairs
from rlmd.evaluation.matchers import FixedMatcher, StochasticLearnedMatcher
from rlmd.evaluation.scenarios.mesh_fixed import MeshFixedScenario, mesh_graph, nearest_vertex
from rlmd.ops import Matching
from rlmd.training import RematchObjective, ScalarBaseline
from rlmd.training.mesh import MeshFeatures, MeshReward


def test_rematch_uses_current_mesh_and_keeps_momentum_through_short_last_interval():
    v = torch.tensor([[[0., 0, 0], [1, 0, 0], [0, 1, 0]]], requires_grad=True)
    faces = torch.tensor([[0, 1, 2]])
    shift = torch.tensor([0., 0, 1])
    src = mesh_graph((v, faces))
    tgt = mesh_graph((torch.cat((v + shift, v - shift), dim=1), torch.cat((faces, faces + 3))))
    seen = []

    def alternate(current, goal):
        assert not current[0].requires_grad
        seen.append(current[0])
        rows = torch.arange(3)[None]
        target = rows + (3 if len(seen) == 2 else 0)
        return [Matching(rows, target, torch.ones_like(rows, dtype=torch.bool))]

    scenario = MeshFixedScenario(num_iters=5, rematch_every=2, lr=0.25, momentum=0.5)
    with torch.no_grad():
        rollout = scenario.run_policy(src, tgt, alternate)
        assert not torch.is_grad_enabled()

    # Pure translation leaves both regularizers zero. Each step adds half the
    # remaining depth difference and half the previous step, even at a rematch.
    # Goals +1,+1,-1,-1,+1 give depths 0.5, 1, 0.25, -0.75, -0.375.
    depths = torch.tensor([0., 1., -0.75, -0.375])
    expected = v.detach() + depths[:, None, None, None] * shift
    torch.testing.assert_close(torch.stack(seen), expected[:-1])
    torch.testing.assert_close(rollout.boundary_V, expected)
    torch.testing.assert_close(rollout.V_final, expected[-1])
    assert not rollout.boundary_V.requires_grad and not rollout.V_final.requires_grad
    assert rollout.log_prob is None and rollout.entropy is None
    assert v.grad is None


def test_default_and_full_length_interval_match_one_frozen_action():
    src, tgt = map(mesh_graph, synthetic_pairs(2, generator=torch.Generator().manual_seed(7)))
    frozen = FixedMatcher(nearest_vertex(src, tgt))
    expected = MeshFixedScenario(num_iters=5).run(src, tgt, frozen)
    for interval in (None, 5, 8):
        scenario = MeshFixedScenario(num_iters=5, rematch_every=interval)
        rollout = scenario.run_policy(src, tgt, nearest_vertex)
        torch.testing.assert_close(rollout.boundary_V, torch.stack((src[0], expected)))
        torch.testing.assert_close(rollout.V_final, expected)


@pytest.mark.parametrize("credit_mode", ["dense", "joint"])
def test_policy_receives_correct_credit_at_every_decision(credit_mode):
    torch.manual_seed(7)
    source, target = synthetic_pairs(2, subdivisions=0)
    src, tgt = mesh_graph(source), mesh_graph(target)
    src[0].requires_grad_()
    tgt[0].requires_grad_()
    model = MeshFeatures(width=8)
    policy = StochasticLearnedMatcher(model, temperature=0.2)
    score = MeshReward(source[1], target[1], num_samples=32)
    decisions, rewards = [], []

    def sample(current, goal):
        pairs, log_prob, entropy = policy(current, goal)
        log_prob.retain_grad()
        entropy.retain_grad()
        decisions.append((log_prob, entropy))
        return pairs, log_prob, entropy

    def reward(current, goal):
        result = score(current, goal)
        rewards.append(result.reward)
        return result

    scenario = MeshFixedScenario(num_iters=5, rematch_every=2)
    objective = RematchObjective(scenario, reward, ScalarBaseline("none"),
                                 entropy_coef=0.03, credit_mode=credit_mode)
    update = objective.compute(sample, src, tgt)
    assert len(decisions) == 3 and len(rewards) == 4
    assert all(p.grad is None for p in model.parameters())
    assert torch.isfinite(update.loss)
    update.loss.backward()

    for step, (log_prob, entropy) in enumerate(decisions):
        advantage = rewards[-1] - rewards[step] if credit_mode == "dense" else rewards[-1]
        torch.testing.assert_close(log_prob.grad, -advantage / len(src[0]))
        torch.testing.assert_close(entropy.grad, torch.full_like(entropy, -0.03 / 6))
        assert log_prob.grad.isfinite().all() and log_prob.grad.abs().sum() > 0
    assert src[0].grad is None and tgt[0].grad is None
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and g.isfinite().all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0


@pytest.mark.parametrize("interval", [0, -1])
def test_nonpositive_rematch_interval_is_rejected(interval):
    src, tgt = map(mesh_graph, synthetic_pairs(1, subdivisions=0))
    with pytest.raises(ValueError, match="rematch_every"):
        MeshFixedScenario(rematch_every=interval).run_policy(src, tgt, nearest_vertex)
