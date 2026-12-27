"""Vertex matching with optional re-matching on the current mesh."""
from dataclasses import dataclass

import torch

from rlmd.evaluation.scenarios.sgd_rematch import RematchRollout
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
    """SGD with fixed pairs per interval and a common rest shape. Inputs are mesh_graph tuples."""

    num_iters: int = 12
    lr: float = 0.12
    momentum: float = 0.5
    w_edge: float = 0.3
    w_laplacian: float = 0.8

    rematch_every: int | None = None

    def run(self, src, tgt, matcher):
        @torch.no_grad()
        def infer(a, b):
            return matcher(a, b)
        return self.run_policy(src, tgt, infer).V_final

    @torch.enable_grad()
    def run_policy(self, src, tgt, matcher):
        """Keep momentum across decisions. Only policy log probabilities carry gradients."""
        interval = self.num_iters if self.rematch_every is None else self.rematch_every
        if interval < 1:
            raise ValueError("rematch_every must be positive or null")
        if self.num_iters < 1 or self.lr <= 0:
            raise ValueError("num_iters and lr must be positive")
        V0, goal = src[0].detach(), tgt[0].detach()
        edges = src[1][0]  # shared, unpadded topology
        boundaries, log_probs, entropies = [], [], []
        delta = torch.zeros_like(V0, requires_grad=True)
        # distance_loss takes the mean over vertices, so scale SGD to keep
        # the per-vertex step size consistent across tessellations.
        opt = torch.optim.SGD([delta], lr=self.lr * V0.size(1), momentum=self.momentum)
        for step in range(self.num_iters):
            if step % interval == 0:
                current = (V0 + delta).detach()
                boundaries.append(current)
                action = matcher((current, *src[1:]), (goal, *tgt[1:]))
                if isinstance(action, tuple):
                    pairs, log_prob, entropy = action
                    log_probs.append(log_prob)
                    entropies.append(entropy)
                else:
                    pairs = action
            opt.zero_grad(set_to_none=True)
            V = V0 + delta
            loss = (distance_loss(V, goal, pairs)
                    + self.w_edge * edge_strain(V, V0, edges).sum()
                    + self.w_laplacian * laplacian_loss(delta, edges).sum())
            loss.backward()
            opt.step()
        final = V0 + delta.detach()
        return RematchRollout(
            V_final=final, boundary_V=torch.stack([*boundaries, final]),
            log_prob=torch.stack(log_probs) if log_probs else None,
            entropy=torch.stack(entropies) if entropies else None,
        )
