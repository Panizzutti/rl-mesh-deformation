"""Geometry-only candidate maps for an icosphere, selected before matching."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import torch


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _radial(sphere, points):
    # Approximate a star-shaped surface by interpolating radii in direction space.
    dist, idx = cKDTree(_unit(points)).query(sphere, k=3)
    weights = 1 / np.maximum(dist, 1e-8)**2
    radius = np.linalg.norm(points, axis=1)
    return sphere * ((radius[idx] * weights).sum(1) / weights.sum(1))[:, None]


def _sweep(sphere, triangles, points, faces):
    """Sweep source rings along a centerline derived from intrinsic distances.

    A pair of approximate graph-diameter endpoints supplies a longitudinal
    coordinate. Points on opposite sides of a narrow gap can be far apart
    along this axis. For highly branched or short meshes this candidate can
    be poor or invalid, so callers must score and validate it.
    """
    sides = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1)
    i, j = np.unique(np.sort(sides.reshape(-1, 2), axis=-1), axis=0).T
    lengths = np.linalg.norm(points[i] - points[j], axis=1)
    graph = csr_matrix((lengths, (i, j)), shape=(len(points),) * 2)
    pole = np.argmax(np.linalg.norm(points, axis=1))
    for _ in range(2):
        distances = dijkstra(graph, directed=False, indices=pole)
        if not np.isfinite(distances).all():
            return None
        pole = distances.argmax()
    opposite = dijkstra(graph, directed=False, indices=pole)
    u = 0.5 * (1 + (opposite - distances) / distances.max())

    # Estimate the central path and local cross-section radius in 64 slices.
    grid = np.linspace(0, 1, 64)
    weights = np.exp(-0.5 * ((grid[:, None] - u[None, :]) / 0.036)**2)
    path = gaussian_filter1d((weights @ points) / weights.sum(1, keepdims=True), 1.3, axis=0)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if np.min(np.diff(arc)) < 1e-9:
        return None
    tangent = _unit(np.gradient(path, arc, axis=0))
    widths = []
    for t, center, axis in zip(grid, path, tangent):
        band = points[np.abs(u - t) < 0.05]
        if len(band) == 0:
            return None
        widths.append(np.quantile(np.linalg.norm(np.cross(band - center, axis), axis=1), 0.4))
    median = np.median(widths)
    path[0] -= 0.6 * median * tangent[0]
    path[-1] += 0.6 * median * tangent[-1]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]

    # Transport a transverse frame instead of twisting at inflection points.
    normal = np.empty_like(tangent)
    normal[0] = _unit(np.cross(tangent[0], np.eye(3)[np.argmin(abs(tangent[0]))]))
    for k in range(1, len(grid)):
        prev, axis = normal[k-1], tangent[k]
        normal[k] = _unit(prev - axis * (prev @ axis))
    binormal = np.cross(tangent, normal)

    # Map each graph-distance ring to the same axial coordinate. Using raw
    # latitude here creates diagonal folds on long, thin targets.
    i, j = triangles.ravel(), np.roll(triangles, 1, axis=1).ravel()
    adjacency = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(sphere),) * 2)
    rings = dijkstra(adjacency, directed=False, indices=0, unweighted=True)
    along = arc[-1] * rings / rings.max()
    pole = sphere[0]
    right = _unit(np.cross(pole, np.eye(3)[np.argmin(abs(pole))]))
    up = np.cross(-pole, right)

    def interpolate(frame):
        return np.stack([np.interp(along, arc, component) for component in frame.T], axis=1)

    radial = (interpolate(normal) * (sphere @ right)[:, None]
              + interpolate(binormal) * (sphere @ up)[:, None])
    radius = np.minimum(np.interp(along, arc, gaussian_filter1d(widths, 2) * 0.85),
                        1.5 * median)
    cap = np.clip(np.minimum(along, arc[-1]-along) / np.maximum(radius, 1e-8), 0, 1)
    return interpolate(path) + _unit(radial) * (radius * np.sqrt(cap * (2-cap)))[:, None]


def sphere_candidates(source, target):
    """Optional maps for a single sphere. Both preserve the source face table."""
    V, F = source
    Y, G = target
    sphere = V[0].detach().cpu().double().numpy()
    sphere = sphere - sphere.mean(axis=0)
    radii = np.linalg.norm(sphere, axis=1)
    if np.ptp(radii) > 1e-4 * radii.max():
        return
    sphere = _unit(sphere)
    points = Y[0].detach().cpu().double().numpy()
    center = points.mean(axis=0)
    points = points - center
    yield "radial", V.new_tensor(_radial(sphere, points) + center).unsqueeze(0)
    sweep = _sweep(sphere, F.cpu().numpy(), points, G.cpu().numpy())
    if sweep is not None:
        yield "sweep", V.new_tensor(sweep + center).unsqueeze(0)
