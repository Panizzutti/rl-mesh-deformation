import pytest
import torch
import trimesh

from rlmd.data.stress import STRESS_NAMES, stress_target


@pytest.mark.parametrize("name", STRESS_NAMES + ("torus",))
def test_stress_target_geometry_and_repeatability(name):
    volumes = []
    for seed in (0, 17, 93):
        V, F = stress_target(name, seed=seed)
        assert V.shape[0] == 1 and 800 <= V.size(1) <= 5000 and V.shape[2] == 3
        assert V.dtype == torch.float32 and F.dtype == torch.long
        assert F.ndim == 2 and F.size(1) == 3 and F.device == V.device
        torch.testing.assert_close(V.mean(dim=1), torch.zeros(1, 3), atol=1e-6, rtol=0)
        assert V.norm(dim=-1).max().item() == pytest.approx(1.0)
        mesh = trimesh.Trimesh(V[0].numpy(), F.numpy(), process=False)
        assert mesh.area_faces.min() > 0
        assert mesh.body_count == 1 and mesh.is_volume
        assert mesh.euler_number == (0 if name == "torus" else 2)
        volumes.append(mesh.volume)
    # Rotation alone would leave the volume unchanged.
    assert max(volumes) - min(volumes) > 1e-5
    V2, F2 = stress_target(name, seed=93)
    assert torch.equal(V2, V) and torch.equal(F2, F)


def test_torus_is_a_separate_topology_challenge():
    assert len(STRESS_NAMES) == 4 and "torus" not in STRESS_NAMES
    with pytest.raises(ValueError, match="Unknown stress target"):
        stress_target("missing", seed=0)
