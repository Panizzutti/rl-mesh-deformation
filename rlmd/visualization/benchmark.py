"""Headless side-by-side previews for the 3D deformation benchmark."""
from textwrap import fill

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from rlmd.visualization.meshes import _draw_surface


def _camera(target):
    """Frame the two longest target axes with a slight tilt to reveal depth."""
    _, _, axes = np.linalg.svd(target - target.mean(axis=0), full_matrices=False)
    right, up = axes[:2]
    # Resolve arbitrary SVD signs and keep a right-handed coordinate system.
    for axis in (right, up):
        if axis[np.abs(axis).argmax()] < 0:
            axis *= -1
    front = np.cross(right, up)
    front += 0.22 * right + 0.4 * up
    front /= np.linalg.norm(front)
    right = np.cross(up, front)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(front, right), front))


def save_comparison(path, rows, *, headers=("RL + refinement", "Guarded fit", "Target")):
    """Write a PNG with rows of (label, baseline, robust, target).

    Meshes are unbatched (vertices, faces) tensor pairs. Camera, translation,
    scale and shading are shared across each row to expose differences in fit.
    """
    if not rows:
        raise ValueError("At least one mesh comparison is required")
    height = 0.55 + 2.35 * len(rows)
    fig = Figure(figsize=(11.5, height), dpi=150, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(len(rows), 3, squeeze=False)
    fig.subplots_adjust(left=0.16, right=0.995, bottom=0, top=1 - 0.55 / height,
                        wspace=0, hspace=0)
    for ax, title in zip(axes[0], headers, strict=True):
        ax.set_title(title, fontsize=14, weight="bold", color="#163042", pad=10)

    for row, (label, baseline, robust, target) in enumerate(rows):
        meshes = [(v.detach().cpu().double().numpy(), f.detach().cpu().numpy())
                  for v, f in (baseline, robust, target)]
        camera = _camera(meshes[-1][0])
        projected = [v @ camera for v, _ in meshes]
        points = np.concatenate(projected)
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        # The drawing area is wider than tall. Fit all three silhouettes.
        span = np.ptp(points, axis=0)
        scale = max(span[0] / 1.35, span[1], 1e-8) * 0.56
        for ax, vertices, (_, faces) in zip(axes[row], projected, meshes):
            triangles = (vertices[faces] - center) / scale
            _draw_surface(ax, triangles, [0.46, 0.72, 0.84])
            ax.set_xlim(-1.35, 1.35)

        box = axes[row, 0].get_position()
        caption = fill(label.replace("_", " "), width=16, max_lines=9, placeholder="…")
        fig.text(0.018, box.y0 + box.height / 2, caption, va="center",
                 fontsize=11, weight="medium", color="#163042", parse_math=False)
        fig.add_artist(Line2D([0.015, 0.985], [box.y1, box.y1], transform=fig.transFigure,
                              color="#dbe3e7", linewidth=0.8))
    canvas.print_png(path)
