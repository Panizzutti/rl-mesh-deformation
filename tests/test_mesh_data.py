from pathlib import Path

import pytest
import torch

from rlmd.data.meshes import load_mesh, save_mesh, synthetic_pairs


@pytest.mark.parametrize("spec, num_faces", [
    ("sphere", 80), ("ellipsoid", 80), ("box", 48),
    (Path(__file__).resolve().parents[1] / "dolphin.obj", 5120),
])
def test_load_normalized_mesh(spec, num_faces):
    V, F = load_mesh(spec, subdivisions=1)
    assert V.shape == (1, V.shape[1], 3) and V.dtype == torch.float32
    assert F.shape == (num_faces, 3) and F.dtype == torch.long
    assert F.device == V.device
    assert F.min() == 0 and F.max() == V.size(1) - 1
    assert torch.allclose(V.mean(dim=1), torch.zeros(1, 3), atol=1e-6)
    assert V.norm(dim=-1).max().item() == pytest.approx(1.0)
    if spec == "ellipsoid":
        torch.testing.assert_close(V.abs().amax(dim=1), torch.tensor([[0.5, 0.75, 1.0]]))


def test_obj_round_trip_preserves_vertex_ids_and_winding(tmp_path):
    # Two distinct vertex IDs at the origin must not be welded by I/O.
    vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.],
                             [0., 0., 0.], [0., 0., 1.25]], requires_grad=True)
    faces = torch.tensor([[0, 1, 2], [3, 2, 4]])
    path = tmp_path / "roundtrip.obj"
    save_mesh(path, vertices, faces)
    V, F = load_mesh(path, normalize=False)
    assert torch.equal(V[0], vertices)
    assert torch.equal(F, faces)


@pytest.mark.parametrize("face", ["", "f 1 2 2", "f 1 2 4"])
def test_reject_bad_surface(tmp_path, face):
    path = tmp_path / "bad.obj"
    path.write_text(f"v 0 0 0\nv 1 0 0\nv 0 1 0\n{face}\n")
    with pytest.raises(ValueError):
        load_mesh(path)


def test_synthetic_pairs_are_reproducible_bent_surfaces():
    gen = torch.Generator().manual_seed(7)
    (src, fs), (tgt, ft) = synthetic_pairs(6, generator=gen)
    assert torch.equal(fs, ft)
    assert src.shape == tgt.shape == (6, 42, 3)
    torch.testing.assert_close(src.norm(dim=-1), torch.ones(6, 42))
    torch.testing.assert_close(tgt.norm(dim=-1).amax(dim=1), torch.ones(6))
    torch.testing.assert_close(tgt.mean(dim=1), torch.zeros(6, 3), atol=1e-6, rtol=0)
    # A purely linear scaling would leave antipodal pairs centered.
    antipodes = torch.cdist(src[0], -src[0]).argmin(dim=1)
    assert ((tgt + tgt[:, antipodes]).abs().amax(dim=(1, 2)) > 1e-3).all()
    assert not torch.equal(tgt[0], tgt[1])
    assert not torch.equal(tgt, synthetic_pairs(6, generator=gen)[1][0])
    assert torch.equal(tgt, synthetic_pairs(6, generator=gen.manual_seed(7))[1][0])
