"""One matching action per mesh, frozen during vertex optimization."""
from dataclasses import dataclass

import torch

from rlmd.ops import Matching, distance_loss
from rlmd.ops.mesh import edge_strain, laplacian_loss, mesh_edges, surface_neighbors


def mesh_graph(mesh):
    """Adapt shared triangle connectivity to the project's graph matcher API."""
    V, faces = mesh
    edges = mesh_edges(faces)
    nv = faces.new_full((len(V),), V.size(1))
    ne = faces.new_full((len(V),), len(edges))
    return V, edges.expand(len(V), -1, -1), nv, ne


def nearest_vertex(src, tgt):
    """Same one-action-per-source-vertex budget as the stochastic policy."""
    idx, _ = surface_neighbors(src[0], tgt[0])
    rows = torch.arange(idx.size(1), device=idx.device).expand_as(idx)
    return [Matching(rows, idx, torch.ones_like(idx, dtype=torch.bool))]


@dataclass
class MeshFixedScenario:
    """SGD on fixed pairs and source edge regularizers. Inputs are mesh_graph tuples."""

    num_iters: int = 12
    lr: float = 0.12
    momentum: float = 0.5
    w_edge: float = 0.3
    w_laplacian: float = 0.8

    @torch.enable_grad()
    def run(self, src, tgt, matcher):
        if self.num_iters < 1 or self.lr <= 0:
            raise ValueError("num_iters and lr must be positive")
        V0, goal = src[0].detach(), tgt[0].detach()
        edges = src[1][0]  # shared, unpadded topology
        with torch.no_grad():
            pairs = matcher(src, tgt)
        delta = torch.zeros_like(V0, requires_grad=True)
        # distance_loss takes the mean over vertices, so scale SGD to keep
        # the per-vertex step size consistent across tessellations.
        opt = torch.optim.SGD([delta], lr=self.lr * V0.size(1), momentum=self.momentum)
        for _ in range(self.num_iters):
            opt.zero_grad(set_to_none=True)
            V = V0 + delta
            loss = (distance_loss(V, goal, pairs)
                    + self.w_edge * edge_strain(V, V0, edges).sum()
                    + self.w_laplacian * laplacian_loss(delta, edges).sum())
            loss.backward()
            opt.step()
        return V0 + delta.detach()
