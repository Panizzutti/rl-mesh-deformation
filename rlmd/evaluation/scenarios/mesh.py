"""Fit triangle meshes by optimizing XYZ offsets at the source vertices."""
from dataclasses import dataclass

import torch

from rlmd.ops.mesh import (
    adjacent_faces, bending_loss, edge_strain, laplacian_loss, mesh_edges, sample_surface, surface_distance,
)


@dataclass
class MeshScenario:
    """Surface Chamfer with elastic edges and smooth displacement.

    Source and target have independent face tables, each shared across its
    batch. Only the source vertices move. The displacement Laplacian vanishes
    for a translation and does not penalize curvature of the rest mesh.
    """

    num_iters: int = 150
    lr: float = 0.03
    num_samples: int = 1024
    w_edge: float = 0.1
    w_laplacian: float = 1.0
    w_normal: float = 0.0
    w_bend: float = 0.0

    @torch.enable_grad()
    def run(self, source, target, *, generator=None, guard=None):
        V0, faces = source
        goal, goal_faces = target
        if self.num_iters < 1 or self.lr <= 0:
            raise ValueError("num_iters and lr must be positive")
        if V0.shape[0] != goal.shape[0]:
            raise ValueError("Mesh batches must have equal size")
        V0, goal = V0.detach(), goal.detach()
        edges = mesh_edges(faces)
        if self.w_bend:
            adjacent = adjacent_faces(faces)
        delta = torch.zeros_like(V0, requires_grad=True)
        optimizer = torch.optim.Adam([delta], lr=self.lr)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, self.num_iters, eta_min=self.lr * 0.05
        )
        for step in range(1, self.num_iters + 1):
            optimizer.zero_grad(set_to_none=True)
            V = V0 + delta
            src = sample_surface(V, faces, self.num_samples, generator=generator)
            tgt = sample_surface(goal, goal_faces, self.num_samples, generator=generator)
            chamfer, normal = surface_distance(src, tgt)
            loss = chamfer + self.w_normal * normal
            loss = (loss + self.w_edge * edge_strain(V, V0, edges)
                    + self.w_laplacian * laplacian_loss(delta, edges))
            if self.w_bend:
                loss = loss + self.w_bend * bending_loss(V, faces, adjacent)
            if guard is not None:
                loss = loss + guard.penalty(V)
            # Independent per-item fits, irrespective of batch size.
            loss.sum().backward()
            if guard is not None:
                previous = delta.detach().clone()
            optimizer.step()
            if guard is not None:
                guard.project(step, delta, previous)
            schedule.step()
        return V0 + delta.detach()


@torch.no_grad()
def evaluate_mesh(source, target, *, num_samples, seed):
    """Use a separate, repeatable set of draws for before/after comparison."""
    generator = torch.Generator(device=source[0].device).manual_seed(seed)
    tgt = sample_surface(*target, num_samples, generator=generator)
    src = sample_surface(*source, num_samples, generator=generator)
    chamfer, normal = surface_distance(src, tgt)
    return {"chamfer_sym": chamfer, "normal_sym": normal}
