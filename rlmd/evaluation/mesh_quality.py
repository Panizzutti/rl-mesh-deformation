"""CPU diagnostics for a single indexed triangle mesh."""

import numpy as np


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _starts_inside(low, high, starts, *, side):
    """Find (interval, point) pairs via contiguous runs of sorted points."""
    order = np.argsort(starts)
    starts = starts[order]
    first = np.searchsorted(starts, low, side=side)
    count = np.searchsorted(starts, high, side="right") - first
    intervals = np.repeat(np.arange(len(low)), count)
    # Map each run in the output back to its start in the sorted array.
    offset = first - (count.cumsum() - count)
    points = order[np.arange(len(intervals)) + offset[intervals]]
    return intervals, points


def _box_pairs(segments, triangles):
    """Sweep on the longest axis, then check the other two box projections."""
    elo, ehi = segments.min(axis=1), segments.max(axis=1)
    flo, fhi = triangles.min(axis=1), triangles.max(axis=1)
    axis, *rest = np.argsort(fhi.max(0) - flo.min(0))[::-1]
    # Overlapping intervals contain the other's start in at least one direction.
    # Assign equal starts to the first direction to visit each pair once.
    for edges, faces in (
        _starts_inside(elo[:, axis], ehi[:, axis], flo[:, axis], side="left"),
        _starts_inside(flo[:, axis], fhi[:, axis], elo[:, axis], side="right")[::-1],
    ):
        for d in rest:
            hit = (elo[edges, d] <= fhi[faces, d]) & (flo[faces, d] <= ehi[edges, d])
            edges, faces = edges[hit], faces[hit]
        yield edges, faces


def _crossings(vertices, edges, faces):
    """Count strict segment/triangle crossings using the Möller–Trumbore test."""
    if not len(faces):
        return 0
    segments, triangles = vertices[edges], vertices[faces]
    total = 0
    for ei, fi in _box_pairs(segments, triangles):
        incident = (edges[ei, :, None] == faces[fi, None, :]).any(axis=(1, 2))
        p, q = segments[ei[~incident]].transpose(1, 0, 2)
        a, b, c = triangles[fi[~incident]].transpose(1, 0, 2)
        direction, ab, ac, ap = q - p, b - a, c - a, p - a
        h = np.cross(direction, ac)
        k = np.cross(ap, ab)
        det = _dot(ab, h)
        # A scale-relative tolerance excludes parallel or ill-conditioned tests.
        scale = np.sqrt(_dot(direction, direction) * _dot(ab, ab) * _dot(ac, ac))
        inv = np.divide(1., det, out=np.zeros_like(det), where=np.abs(det) > 1e-12 * scale)
        u, v, t = _dot(ap, h) * inv, _dot(direction, k) * inv, _dot(ac, k) * inv
        eps = 1e-10
        hit = (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)
        total += int(hit.sum())
    return total


def mesh_quality(V, faces) -> dict[str, int | float]:
    """Measure one mesh with vertices (1, N, 3) and indexed faces (F, 3).

    * crossings counts unique edge/triangle pairs with transversal interior
      hits. Shared vertices, boundary contacts and coplanar overlaps are
      excluded. This floating-point test cannot certify absence of collisions.
    * sharp_edges counts two-face edges whose normals differ by more than 90°.
    * signed_volume is the oriented sum of tetrahedral volumes. It measures
      enclosed volume only for a closed, consistently wound, embedded surface.
    * min_quality is the minimum 4√3 area / sum of squared side lengths
      (1 for equilateral). Quality ≤ 1e-12 counts as degenerate.
    * watertight checks two faces per edge, independent of geometry or winding.
      Euler characteristic V - E + F counts only referenced vertices.
    """
    if V.ndim != 3 or V.shape[0] != 1 or V.shape[2] != 3:
        raise ValueError("Expected one (1, N, 3) vertex tensor")
    vertices = V[0].detach().cpu().double().numpy()
    faces = faces.detach().cpu().numpy()
    if not np.isfinite(vertices).all():
        raise ValueError("Expected finite vertices")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
            or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Expected a non-empty (F, 3) array of valid vertex indices")

    a, b, c = vertices[faces].transpose(1, 0, 2)
    ab, ac, bc = b - a, c - a, c - b
    normals = np.cross(ab, ac)
    twice_area = np.linalg.norm(normals, axis=1)
    denom = _dot(ab, ab) + _dot(ac, ac) + _dot(bc, bc)
    quality = np.divide(2 * np.sqrt(3) * twice_area, denom,
                        out=np.zeros_like(denom), where=denom > 0)
    valid = quality > 1e-12

    sides = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges, group, counts = np.unique(
        np.sort(sides, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    group = group.ravel()
    order = np.argsort(group)
    i, j = (order[counts[group[order]] == 2].reshape(-1, 2) // 3).T
    sharp = valid[i] & valid[j] & (_dot(normals[i], normals[j]) < 0)
    return {
        "crossings": _crossings(vertices, edges, faces[valid]),
        "sharp_edges": int(sharp.sum()),
        "signed_volume": float(_dot(a - vertices.mean(0), normals).sum() / 6),
        "min_quality": float(quality.min()),
        "degenerate_faces": int((~valid).sum()),
        "watertight": int((counts == 2).all() and (edges[:, 0] != edges[:, 1]).all()),
        "euler": int(len(np.unique(faces)) - len(edges) + len(faces)),
    }
