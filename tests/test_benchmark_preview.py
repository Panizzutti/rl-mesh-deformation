import numpy as np
import torch
from matplotlib.image import imread

from rlmd.visualization.benchmark import _camera, save_comparison


def test_comparison_uses_orthographic_camera_and_shared_framing(tmp_path):
    vertices = torch.tensor([[-2., -1., 0.], [2., -1., 0.], [0., 2., 0.]])
    faces = torch.tensor([[0, 1, 2]])
    camera = _camera(vertices.numpy())
    np.testing.assert_allclose(camera.T @ camera, np.eye(3), atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(camera), 1.0, atol=1e-6)

    path = tmp_path / "comparison.png"
    target = (vertices, faces)
    smaller = (vertices * 0.5, faces)
    save_comparison(path, [("A long label for a thin triangle", smaller, target, target)])

    # A half-scale mesh should cover a quarter of the area of its target.
    image = imread(path)
    cells = image[image.shape[0] // 5:, int(0.16 * image.shape[1]):, :3]
    counts = [(panel.mean(axis=-1) < 0.9).sum() for panel in np.array_split(cells, 3, axis=1)]
    assert counts[2] > 0
    np.testing.assert_allclose(counts[:2], np.array([0.25, 1]) * counts[2], rtol=0.1)
