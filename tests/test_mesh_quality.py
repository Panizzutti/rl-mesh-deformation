import math

import pytest
import torch

from rlmd.evaluation.mesh_quality import mesh_quality


def _measure(vertices, faces):
    V = torch.tensor([vertices], dtype=torch.float64, requires_grad=True)
    return mesh_quality(V, torch.tensor(faces))


def test_closed_tetrahedron_and_reversed_winding():
    v = torch.tensor([[[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]])
    f = torch.tensor([[2, 1, 0], [0, 1, 3], [3, 2, 0], [1, 2, 3]])
    expected = dict(crossings=0, sharp_edges=3, signed_volume=1 / 6,
                    min_quality=math.sqrt(3) / 2, degenerate_faces=0, watertight=1, euler=2)
    result = mesh_quality(v, f)
    assert result == pytest.approx(expected)
    assert all(type(x) in (float, int) for x in result.values())
    # Reversing all faces changes the volume sign, keeping the angles fixed.
    expected["signed_volume"] = -8 / 6
    assert mesh_quality(2 * v + 100, f.flip(1)) == pytest.approx(expected)


def test_open_equilateral_triangle_with_unreferenced_vertex():
    q = _measure([[0, 0, 0], [1, 0, 0], [0.5, math.sqrt(3) / 2, 0], [2, 3, 4]],
                 [[0, 1, 2]])
    assert q["min_quality"] == pytest.approx(1)
    assert q["watertight"] == 0 and q["euler"] == 1
    assert q["sharp_edges"] == q["crossings"] == 0


def test_collapsed_faces_are_finite_and_nonmanifold():
    q = _measure([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2], [1, 1, 1]])
    assert q["degenerate_faces"] == 2 and q["min_quality"] == 0
    assert q["crossings"] == q["watertight"] == q["sharp_edges"] == 0
    assert all(math.isfinite(x) for x in q.values())


@pytest.mark.parametrize("scale", [1e-8, 1.0, 1e8])
def test_two_transversal_hits_are_scale_independent(scale):
    v = torch.tensor([[[-2, -2, 0], [2, -2, 0], [0, 3, 0],
                       [0, 0, -1], [-1, 0, 1], [1, 0, 1]]], dtype=torch.double)
    f = torch.tensor([[0, 1, 2], [3, 4, 5]])
    assert mesh_quality(v * scale, f)["crossings"] == 2
    assert mesh_quality(v * scale, f.flip(1))["crossings"] == 2


def test_edge_shared_by_two_faces_is_counted_once():
    q = _measure([[-2, -2, 0], [2, -2, 0], [0, 3, 0],
                  [0, 0, -1], [0, 0, 1], [0.5, 0, 0], [-0.5, 0, 0]],
                 [[0, 1, 2], [3, 4, 5], [4, 3, 6]])
    assert q["crossings"] == 1


@pytest.mark.parametrize("other", [
    [[0, 0, 0], [-1, 0, 1], [1, 0, 1]],     # vertex on face
    [[0, -2, -1], [0, -2, 1], [0, 0, 0]],   # edge on edge
    [[-2, -2, 0], [0, 2, 0], [2, -2, 0]],   # coplanar overlap
    [[2, 2, -1], [2, 2, 1], [1.5, 2, 0]],   # overlapping boxes only
])
def test_boundary_contacts_and_coplanar_overlap_are_excluded(other):
    q = _measure([[-2, -2, 0], [2, -2, 0], [0, 3, 0]] + other,
                 [[0, 1, 2], [3, 4, 5]])
    assert q["crossings"] == 0


def test_rejects_batch_and_bad_indices():
    with pytest.raises(ValueError, match="one"):
        mesh_quality(torch.rand(2, 3, 3), torch.tensor([[0, 1, 2]]))
    with pytest.raises(ValueError, match="indices"):
        mesh_quality(torch.rand(1, 3, 3), torch.tensor([[0, 1, -1]]))
