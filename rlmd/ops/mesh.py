"""Triangle mesh operations for (B, N, 3) vertices with shared (F, 3) faces."""

import torch
import torch.nn.functional as F


def mesh_edges(faces):
    """Return one sorted index pair per undirected edge, excluding self-loops."""
    pairs = torch.stack((faces, faces.roll(-1, dims=1)), dim=-1).reshape(-1, 2)
    pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    return pairs.sort(dim=1).values.unique(dim=0)


def sample_surface(V, faces, num_samples, *, generator=None):
    """Draw area-uniform points and oriented unit face normals, both (B, S, 3).

    The face draw is discrete. Positions and normals retain gradients through
    the selected triangles. Zero-area triangles have zero probability unless
    the entire mesh collapses, in which case sample faces uniformly and report
    zero normals.
    """
    if faces.ndim != 2 or faces.shape[1] != 3 or len(faces) == 0:
        raise ValueError("Expected a non-empty (F, 3) triangle array")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    a, b, c = V[:, faces].unbind(dim=2)
    ab, ac = b - a, c - a
    cross = torch.linalg.cross(ab, ac)
    with torch.no_grad():
        weights = cross.norm(dim=-1)
        weights = torch.where(weights.sum(dim=1, keepdim=True) > 0, weights, 1.0)
        idx = torch.multinomial(weights, num_samples, replacement=True, generator=generator)

    batch = torch.arange(len(V), device=V.device)[:, None]
    # Reflect the upper half of the unit square into the reference triangle.
    uv = torch.rand(len(V), num_samples, 2, device=V.device, dtype=V.dtype, generator=generator)
    u, v = torch.where(uv.sum(dim=-1, keepdim=True) > 1, 1 - uv, uv).split(1, dim=-1)
    points = a[batch, idx] + u * ab[batch, idx] + v * ac[batch, idx]
    normals = cross[batch, idx]
    lengths = normals.norm(dim=-1, keepdim=True)
    normals = normals / torch.where(lengths > 0, lengths, 1.0)
    return points, normals


@torch.no_grad()
def surface_neighbors(src_points, tgt_points, *, chunk_size=512):
    """Find both nearest-neighbor index maps, using at most one distance tile.

    Inputs are unpadded (B, S, 3) and (B, T, 3) clouds. The returned (B, S)
    and (B, T) indices select points in the opposite cloud. Ties go to the
    first index, including across chunk boundaries.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if src_points.size(0) != tgt_points.size(0):
        raise ValueError("Both point clouds must have the same batch size")
    if src_points.size(1) == 0 or tgt_points.size(1) == 0:
        raise ValueError("Both point clouds must be non-empty")

    def init(points):
        shape = points.shape[:2]
        return points.new_full(shape, torch.inf), points.new_zeros(shape, dtype=torch.long)

    def update(state, start, offset, result):
        best, indices = state
        dist, idx = result
        sl = slice(start, start + dist.size(1))
        take = dist < best[:, sl]
        indices[:, sl] = torch.where(take, idx + offset, indices[:, sl])
        best[:, sl] = torch.minimum(best[:, sl], dist)

    forward, reverse = init(src_points), init(tgt_points)
    for i, src in enumerate(src_points.split(chunk_size, dim=1)):
        for j, tgt in enumerate(tgt_points.split(chunk_size, dim=1)):
            # Direct differences avoid cancellation for nearby points far from the origin.
            dist = torch.cdist(src, tgt, compute_mode="donot_use_mm_for_euclid_dist")
            update(forward, i * chunk_size, j * chunk_size, dist.min(dim=2))
            update(reverse, j * chunk_size, i * chunk_size, dist.min(dim=1))
            del dist
    return forward[1], reverse[1]


def surface_distance(src, tgt, *, chunk_size=512):
    """Per-item symmetric squared Chamfer and unoriented normal distance.

    Each input is a (points, normals) pair from sample_surface. Average the two
    directed means, giving equal weight to each surface even at unequal sample
    counts. Gather after the discrete search to avoid keeping distance tiles
    in the autograd graph.
    """
    fwd, rev = surface_neighbors(src[0], tgt[0], chunk_size=chunk_size)
    batch = torch.arange(len(src[0]), device=src[0].device)[:, None]

    def directed(a, b, idx):
        delta = a[0] - b[0][batch, idx]
        cos = F.cosine_similarity(a[1], b[1][batch, idx], dim=-1)
        return delta.square().sum(-1).mean(1), (1 - cos.abs().clamp_max(1)).mean(1)

    d1, n1 = directed(src, tgt, fwd)
    d2, n2 = directed(tgt, src, rev)
    return (d1 + d2) * 0.5, (n1 + n2) * 0.5


def edge_strain(V, V0, edges):
    """Per-item mean squared change in edge length from rest vertices V0."""
    i, j = edges.unbind(dim=1)
    lengths = (V[:, i] - V[:, j]).norm(dim=-1)
    rest = (V0[:, i] - V0[:, j]).norm(dim=-1)
    return (lengths - rest).square().sum(1) / max(len(edges), 1)


def laplacian_loss(V, edges):
    """Per-item mean squared uniform Laplacian. Isolated vertices contribute zero."""
    i, j = edges.unbind(dim=1)
    difference = V[:, i] - V[:, j]
    lap = torch.zeros_like(V)
    lap.index_add_(1, i, difference)
    lap.index_add_(1, j, -difference)
    degree = V.new_zeros(V.size(1))
    degree.index_add_(0, edges.flatten(), V.new_ones(edges.numel()))
    lap = lap / degree.clamp_min(1)[:, None]
    return lap.square().sum(-1).mean(1)


def adjacent_faces(faces):
    """Pairs sharing a manifold edge. Skip boundaries and non-manifold edges."""
    sides = torch.stack((faces, faces.roll(-1, dims=1)), dim=-1).reshape(-1, 2)
    _, group, counts = sides.sort(dim=1).values.unique(
        dim=0, return_inverse=True, return_counts=True
    )
    ordered = group.argsort()
    return ordered[(counts == 2)[group[ordered]]].view(-1, 2) // 3


def bending_loss(V, faces, adjacent):
    """Penalize folds between neighboring, consistently wound triangles."""
    a, b, c = V[:, faces].unbind(dim=2)
    normals = F.normalize(torch.linalg.cross(b - a, c - a), dim=-1)
    i, j = adjacent.unbind(dim=1)
    deviation = 0.5 * (normals[:, i] - normals[:, j]).square().sum(-1)
    # Sharply increase the cost of dihedral angles above 60 degrees.
    return (deviation + 10 * F.relu(deviation - 0.5).square()).sum(1) / max(len(i), 1)


def align_moments(source, target):
    """Match vertex means and covariances without any correspondences.

    Whiten, then re-color using symmetric positive definite transforms.
    Clamp small eigenvalues relative to the shape scale for flat inputs.
    """
    def centered_root(points):
        center = points.mean(dim=1, keepdim=True)
        X = points - center
        d, U = torch.linalg.eigh(X.transpose(1, 2) @ X / X.size(1))
        floor = d[:, -1:].clamp_min(torch.finfo(d.dtype).tiny) * 1e-5
        root = (U * d.maximum(floor).sqrt()[:, None]) @ U.transpose(1, 2)
        return center, root

    mu, src_root = centered_root(source)
    goal, tgt_root = centered_root(target)
    return (source - mu) @ torch.linalg.solve(src_root, tgt_root) + goal


def sharp_edge_count(V, faces):
    """Count manifold edges whose incident face normals differ by over 90°."""
    i, j = adjacent_faces(faces).unbind(dim=1)
    a, b, c = V[:, faces].unbind(dim=2)
    normals = torch.linalg.cross(b - a, c - a)
    return ((normals[:, i] * normals[:, j]).sum(-1) < 0).sum(-1)
