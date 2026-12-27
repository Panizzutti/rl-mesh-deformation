import pytest
import torch
import torch.nn.functional as F

from rlmd.ops.mesh import (
    adjacent_faces,
    align_moments,
    bending_loss,
    edge_strain,
    laplacian_loss,
    mesh_edges,
    sample_surface,
    surface_distance,
    surface_neighbors,
)


def test_mesh_edges_include_boundary_once_and_drop_self_loops():
    faces = torch.tensor([[2, 0, 1], [1, 0, 3], [3, 0, 3]])
    expected = torch.tensor([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3]])
    torch.testing.assert_close(mesh_edges(faces), expected)


def test_sample_surface_area_weights_barycenters_and_winding():
    # Two parallel triangles. The larger one switches between batches.
    V = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                      [0, 0, 1], [3, 0, 1], [0, 1, 1]], dtype=torch.double)
    V = torch.stack((V, V[[3, 4, 5, 0, 1, 2]]))
    faces = torch.tensor([[0, 1, 2], [3, 5, 4], [0, 0, 0]])
    points, normals = sample_surface(V, faces, 8192, generator=torch.Generator().manual_seed(7))
    assert points.shape == normals.shape == (2, 8192, 3)
    assert points.dtype == normals.dtype == V.dtype
    x, y, z = points.unbind(-1)
    assert (x >= 0).all() and (y >= 0).all()
    assert (x / (1 + 2 * z) + y <= 1).all()
    # Expected mean integrates each triangle's centroid weighted by its area.
    expected = V.new_tensor([5 / 6, 1 / 3, 3 / 4]).expand(2, 3)
    torch.testing.assert_close(points.mean(1), expected, atol=0.02, rtol=0)
    torch.testing.assert_close(normals[..., 2], (1 - 2 * z) * V.new_tensor([[1], [-1]]))


def test_sample_surface_gradients_and_collapsed_batch_item():
    V = torch.tensor([[[0., 0, 1], [2, 0, 1], [0, 1, 1]], [[2., 2, 2]] * 3],
                     requires_grad=True)
    faces = torch.tensor([[0, 1, 2]])
    points, normals = sample_surface(V, faces, 32)
    torch.testing.assert_close(points[1], torch.full_like(points[1], 2))
    torch.testing.assert_close(normals[1], torch.zeros_like(normals[1]))
    for output in (points, normals):
        grad, = torch.autograd.grad(output.sum(), V, retain_graph=True)
        assert grad.isfinite().all() and grad[0, :, 2].abs().sum() > 0


def test_surface_distance_matches_dense_value_and_gradient():
    rng = torch.Generator().manual_seed(11)

    def cloud(n):
        return tuple(torch.randn(2, n, 3, generator=rng, dtype=torch.double, requires_grad=True)
                     for _ in range(2))

    src, tgt = cloud(5), cloud(7)
    d, n = surface_distance(src, tgt, chunk_size=3)
    d2 = (src[0][:, :, None] - tgt[0][:, None, :]).square().sum(-1)
    normals = 1 - F.cosine_similarity(src[1][:, :, None], tgt[1][:, None, :], dim=-1).abs()
    fwd, rev = d2.min(2), d2.min(1)
    d_ref = (fwd.values.mean(1) + rev.values.mean(1)) * 0.5
    n_ref = (normals.gather(2, fwd.indices.unsqueeze(2)).mean((1, 2))
             + normals.gather(1, rev.indices.unsqueeze(1)).mean((1, 2))) * 0.5
    torch.testing.assert_close((d, n), (d_ref, n_ref))
    actual = torch.autograd.grad((d + n).sum(), src + tgt)
    expected = torch.autograd.grad((d_ref + n_ref).sum(), src + tgt)
    torch.testing.assert_close(actual, expected)


def test_surface_distance_z_axis_flipped_normals_and_ties():
    src = torch.tensor([[[0., 0, 1]]])
    tgt = torch.tensor([[[0., 0, 0], [0, 0, 2]]])
    fwd, rev = surface_neighbors(src, tgt, chunk_size=1)
    assert fwd.tolist() == [[0]] and rev.tolist() == [[0, 0]]
    d, n = surface_distance((src, src), (tgt, -src.expand_as(tgt)))
    torch.testing.assert_close(d, torch.ones(1))
    torch.testing.assert_close(n, torch.zeros(1))


def test_edge_strain_and_laplacian_per_item():
    # Open chain with one isolated vertex. Translate one item and scale the other.
    edges = torch.tensor([[0, 1], [1, 2]])
    rest = torch.tensor([[[0., 0, 0], [0, 0, 1], [0, 0, 3], [3, 4, 5]]]).expand(2, -1, -1)
    V = torch.stack((rest[0] + 4, rest[1] * 2)).requires_grad_()
    strain = edge_strain(V, rest, edges)
    lap = laplacian_loss(V - rest, edges)
    torch.testing.assert_close(strain, torch.tensor([0., (1 + 4) / 2]))
    torch.testing.assert_close(lap, torch.tensor([0., (1 + 0.25 + 4) / 4]))
    (strain + lap).sum().backward()
    assert V.grad.isfinite().all() and V.grad[1].abs().sum() > 0


def test_invalid_surface_arguments():
    V = torch.ones(1, 3, 3)
    with pytest.raises(ValueError, match="non-empty"):
        sample_surface(V, torch.empty(0, 3, dtype=torch.long), 2)
    with pytest.raises(ValueError, match="num_samples"):
        sample_surface(V, torch.tensor([[0, 1, 2]]), 0)
    with pytest.raises(ValueError, match="chunk_size"):
        surface_neighbors(V, V, chunk_size=0)


def test_bending_loss_penalizes_a_fold_but_not_a_flat_sheet():
    faces = torch.tensor([[0, 1, 2], [1, 0, 3]])
    V = torch.tensor([[[0., 0, 0], [1., 0, 0], [0., 1, 0], [0., -1, 0]]])
    flat = adjacent_faces(faces)
    assert flat.shape == (1, 2)
    torch.testing.assert_close(bending_loss(V, faces, flat), torch.zeros(1))
    V[0, 3] = torch.tensor([0., 0, 1])
    torch.testing.assert_close(bending_loss(V, faces, flat), torch.tensor([3.5]))


def test_align_moments_matches_different_vertex_clouds_without_reflection():
    gen = torch.Generator().manual_seed(7)
    src = torch.randn(2, 60, 3, generator=gen)
    tgt = torch.randn(2, 20, 3, generator=gen) * torch.tensor([2., 0.4, 1.]) + 3
    aligned = align_moments(src, tgt)
    torch.testing.assert_close(aligned.mean(1), tgt.mean(1))
    for a, b in zip(aligned, tgt):
        torch.testing.assert_close(a.T.cov(correction=0), b.T.cov(correction=0))
    transform = torch.linalg.lstsq(src - src.mean(1, keepdim=True),
                                   aligned - aligned.mean(1, keepdim=True)).solution
    assert (torch.linalg.det(transform) > 0).all()
