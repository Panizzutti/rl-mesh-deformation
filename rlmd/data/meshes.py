"""Triangle surfaces with one face table shared by all items in a batch."""
from pathlib import Path

import numpy as np
import torch
import trimesh


def _validate(vertices, faces):
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Expected finite vertices of shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError("Expected a nonempty array of triangle faces (F, 3)")
    if faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Face indices must be integers in [0, N)")
    a, b, c = vertices[faces].transpose(1, 0, 2)
    if (np.cross(b - a, c - a) == 0).all(axis=1).any():
        raise ValueError("Mesh contains zero-area triangles")


def load_mesh(spec: str | Path, *, subdivisions: int = 2, normalize: bool = True,
              device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Return float32 vertices (1, N, 3) and long faces (F, 3).

    Choose 'sphere', 'ellipsoid' (radii 0.5, 0.75, 1) or 'box', or provide a
    local mesh path. Only procedural shapes use subdivisions. Normalization
    subtracts the vertex mean and scales uniformly to unit maximum radius.
    """
    if spec in ("sphere", "ellipsoid", "box"):
        if subdivisions < 0:
            raise ValueError("subdivisions must be nonnegative")
        if spec == "box":
            mesh = trimesh.creation.box()
            for _ in range(subdivisions):
                mesh = mesh.subdivide()
        else:
            mesh = trimesh.creation.icosphere(subdivisions=subdivisions)
            if spec == "ellipsoid":
                mesh.apply_scale([0.5, 0.75, 1.0])
    else:
        path = Path(spec).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Mesh file not found: {path}")
        try:
            mesh = trimesh.load_mesh(path, process=False, maintain_order=True)
        except (IndexError, ValueError) as exc:
            raise ValueError(f"Cannot load mesh {path}: {exc}") from exc

    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    if normalize and len(vertices):
        vertices = vertices - vertices.mean(axis=0)
        radius = np.linalg.norm(vertices, axis=1).max()
        if radius > 0:
            vertices /= radius
    vertices = vertices.astype(np.float32)
    _validate(vertices, faces)
    return (torch.tensor(vertices, device=device).unsqueeze(0),
            torch.tensor(faces, dtype=torch.long, device=device))


def save_mesh(path: str | Path, V: torch.Tensor, faces: torch.Tensor) -> None:
    """Write one (N, 3) vertex array and (F, 3) triangle array as OBJ.

    Preserve ordering, including coincident vertices with distinct indices.
    """
    vertices = V.detach().cpu().numpy()
    triangles = faces.detach().cpu().numpy()
    _validate(vertices, triangles)
    with Path(path).open("w", encoding="ascii") as output:
        np.savetxt(output, vertices, fmt="v %.9g %.9g %.9g")
        np.savetxt(output, triangles + 1, fmt="f %d %d %d")


def synthetic_pairs(batch_size: int, *, subdivisions: int = 1, device="cpu",
                    generator: torch.Generator | None = None):
    """Pair unit spheres with randomly bent ellipsoids on the same topology.

    Each item chooses a long axis uniformly. The two transverse coordinates
    are scaled independently and bent quadratically along that axis. Both
    surfaces have zero vertex mean and unit maximum radius. Pass a generator
    on the requested device for reproducible batches.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    sphere, faces = load_mesh("sphere", subdivisions=subdivisions, device=device)
    src = sphere.expand(batch_size, -1, -1).contiguous()
    axis = torch.randint(3, (batch_size, 1), generator=generator, device=device)
    u = torch.rand(batch_size, 2, 3, generator=generator, device=device, dtype=src.dtype)
    scales = (0.45 + 0.4 * u[:, 0]).scatter_(1, axis, 1.0)
    bend = (0.7 * u[:, 1] - 0.35).scatter_(1, axis, 0.0)
    z2 = src.gather(2, axis[:, None].expand(-1, src.size(1), -1)).square()
    tgt = src * scales[:, None] + (z2 - z2.mean(dim=1, keepdim=True)) * bend[:, None]
    tgt /= tgt.norm(dim=-1).amax(dim=1)[:, None, None]
    return (src, faces), (tgt, faces)
