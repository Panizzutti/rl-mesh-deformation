"""Seeded, held-out 3D surfaces for testing deformation beyond ellipsoids."""
import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes


def _surface(field, step):
    # Negative inside. A single level set avoids internal faces at junctions.
    # Keep intersections away from grid corners to avoid float32 slivers.
    field = np.copysign(np.maximum(np.abs(field), .01 * step), field)
    vertices, faces, _, _ = marching_cubes(
        field, level=0, spacing=(step,) * 3, allow_degenerate=False,
    )
    return trimesh.Trimesh(vertices, faces, process=False)


def _capsules(parts, step):
    """Extract the boundary of the union of rounded line segments."""
    starts, ends, radii = map(np.asarray, zip(*parts))
    margin = radii.max() + 2 * step
    bounds = np.vstack([starts, ends])
    lo, hi = bounds.min(axis=0) - margin, bounds.max(axis=0) + margin
    grid = np.mgrid[tuple(slice(a, b, step) for a, b in zip(lo, hi))]
    field = np.full(grid.shape[1:], np.inf)
    for a, b, radius in zip(starts, ends, radii):
        direction = b - a
        delta = grid - a[:, None, None, None]
        t = np.einsum("i,ijkl->jkl", direction, delta) / (direction @ direction)
        delta -= direction[:, None, None, None] * t.clip(0, 1)
        np.minimum(field, np.linalg.norm(delta, axis=0) - radius, out=field)
    return _surface(field, step)


def _antlers(rng):
    width = rng.uniform(0.82, 1.0)
    parts = [((-.22, 0, -.8), (.22, 0, -.8), .095)]
    for sign in (-1, 1):
        base = (sign * .22, 0, -.8)
        for i, t in enumerate((.16, .40, .65, 1.0)):
            x = .22 + (width - .22) * t + .12 * np.sin(np.pi * t)
            joint = (sign * x, .1 * t * t, -.8 + 1.6 * t)
            parts.append((base, joint, .086 - .007 * i))
            if t < 1:
                tip = (sign * (x - rng.uniform(.14, .20)), rng.uniform(-.24, -.1),
                       joint[2] + rng.uniform(.38, .55))
                parts.append((joint, tip, .058))
            base = joint
    return _capsules(parts, step=.037)


def _quadruped(rng):
    height = rng.uniform(.65, .9)
    neck = rng.uniform(.37, .56)
    parts = [
        ((-.43, 0, 0), (.42, 0, 0), .25),  # torso
        ((.40, 0, 0), (.63, 0, neck), .14),
        ((.63, 0, neck), (.91, 0, neck - .07), .145),
        ((-.43, 0, .06), (-.97, 0, rng.uniform(.3, .65)), .075),
    ]
    for x in (-.38, .38):
        for sign in (-1, 1):
            foot = (x + rng.uniform(-.14, .14), sign * .21, -height)
            parts.append(((x, sign * .14, 0), foot, .082))
    return _capsules(parts, step=.047)


def _horseshoe(rng):
    # Distance to a circular arc, including the two rounded ends in the gap.
    radius = rng.uniform(.69, .76)
    tube = rng.uniform(.16, .22)
    gap = rng.uniform(.41, .61)
    step = .05
    x, y, z = np.ogrid[-1.1:1.1:step, -1.1:1.1:step, -.31:.31:step]
    d = np.where(np.abs(np.arctan2(y, x)) < gap,
                 np.hypot(x - radius * np.cos(gap), np.abs(y) - radius * np.sin(gap)),
                 np.hypot(x, y) - radius)
    return _surface(np.hypot(d, z) - tube, step)


def _twisted_star(rng):
    mesh = trimesh.creation.icosphere(subdivisions=4)
    lobes = rng.integers(5, 10)
    twist = rng.uniform(.7, 1.25)
    depth = rng.uniform(.35, .50)
    x, y, z = mesh.vertices.T
    # Positive radial scaling preserves the spherical partition of the faces.
    phase = lobes * (np.arctan2(y, x) + twist * z)
    mesh.vertices *= (1 + depth * (1 - z**2) * np.cos(phase))[:, None]
    mesh.apply_scale([1, 1, rng.uniform(.6, .85)])
    return mesh


_BUILDERS = {"antlers": _antlers, "horseshoe": _horseshoe,
             "twisted_star": _twisted_star, "quadruped": _quadruped}
STRESS_NAMES = tuple(_BUILDERS)


def stress_target(name: str, *, seed: int, device="cpu"):
    """Make one centered, unit-radius target with a random rigid rotation.

    Returns float32 vertices (1, N, 3) and long outward faces (F, 3). The
    four STRESS_NAMES have genus zero. The separate 'torus' intentionally
    changes genus to probe the limits of fixed sphere connectivity.
    """
    rng = np.random.default_rng(seed)
    if name == "torus":
        mesh = trimesh.creation.torus(major_radius=.72, minor_radius=rng.uniform(.17, .29),
                                      major_sections=64, minor_sections=32)
    elif name in STRESS_NAMES:
        mesh = _BUILDERS[name](rng)
    else:
        raise ValueError(f"Unknown stress target {name!r}. Choose from {STRESS_NAMES} or 'torus'.")

    if mesh.volume < 0:
        mesh.invert()
    vertices = Rotation.random(random_state=rng).apply(mesh.vertices)
    vertices -= vertices.mean(axis=0)
    vertices /= np.linalg.norm(vertices, axis=1).max()
    return (torch.tensor(vertices, dtype=torch.float32, device=device).unsqueeze(0),
            torch.tensor(mesh.faces.copy(), dtype=torch.long, device=device))
