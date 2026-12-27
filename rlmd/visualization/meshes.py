"""Orthographic triangle mesh previews for headless runs."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure


def _draw_surface(ax, triangles, color):
    # Coordinates are screen right, screen up and toward the viewer.
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    normals[normals[:, 2] < 0] *= -1  # two-sided lighting for open surfaces
    diffuse = np.maximum(0, normals @ [-0.4, 0.6, 0.69])
    rgb = color * (0.32 + 0.68 * diffuse[:, None])
    # Back-to-front ordering approximates occlusion without a 3D backend.
    order = np.argsort(triangles[:, :, 2].mean(axis=1))
    ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal")
    ax.set_axis_off()
    ax.add_collection(PolyCollection(
        triangles[order, :, :2], facecolors=rgb[order],
        edgecolors=0.82 * rgb[order], linewidths=0.32,
    ))


def save_preview(path, source, deformed, target):
    """Save two views at a common world scale as a PNG.

    Each argument is a single mesh with (N, 3) vertex and (F, 3) triangle
    tensors. Shared framing preserves relative translation and scale.
    """
    meshes = [(v.detach().cpu().double().numpy(), f.detach().cpu().numpy())
              for v, f in (source, deformed, target)]
    points = np.concatenate([v for v, _ in meshes])
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    radius = max(np.ptp(points, axis=0).max() * 0.55, 1e-8)

    fig = Figure(figsize=(12, 8.5), dpi=150, facecolor="#f8fafc")
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=0.058, right=0.98, bottom=0.03, top=0.88,
                        wspace=0.08, hspace=0.04)
    columns = [
        ("Source", [0.59, 0.72, 0.86]),
        ("Deformed", [0.19, 0.76, 0.68]),
        ("Target", [1.0, 0.68, 0.36]),
    ]
    for col, ((vertices, faces), (title, color)) in enumerate(zip(meshes, columns)):
        box = axes[0, col].get_position()
        x = box.x0 + box.width / 2
        fig.text(x, 0.94, title, ha="center", color="#14293b", size=16, weight="bold")
        fig.text(x, 0.90, f"{len(vertices):,} vertices  ·  {len(faces):,} faces",
                 ha="center", color="#42556a", size=10)
        triangles = (vertices[faces] - center) / radius
        _draw_surface(axes[0, col], triangles[..., [2, 1, 0]] * [1, 1, -1], color)
        _draw_surface(axes[1, col], triangles[..., [2, 0, 1]], color)
    for row, label in enumerate(("Side  ·  ZY", "Top  ·  ZX")):
        box = axes[row, 0].get_position()
        fig.text(0.03, box.y0 + box.height / 2, label, ha="center", va="center",
                 rotation=90, color="#42556a", size=11, weight="bold")
    canvas.print_png(path)
