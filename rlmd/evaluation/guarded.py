"""Conservative inference for a single closed, outward-oriented source mesh."""
import torch
import trimesh

from rlmd.evaluation.scenarios.mesh_fixed import mesh_graph
from rlmd.ops.mesh_init import sphere_candidates

from rlmd.evaluation.mesh_quality import mesh_quality
from rlmd.evaluation.scenarios.mesh import evaluate_mesh
from rlmd.ops.mesh import mesh_edges


def _smoother(V, faces):
    edges = mesh_edges(faces)
    src, dst = torch.cat((edges, edges.flip(1))).unbind(dim=1)
    degree = torch.bincount(src, minlength=V.shape[1]).clamp_min(1)
    averaging = torch.sparse_coo_tensor(
        torch.stack((src, dst)), 1.0 / degree[src].to(V.dtype),
        size=(V.shape[1], V.shape[1]), device=V.device,
    ).coalesce()

    def smooth(field, iterations):
        for _ in range(iterations):
            field = (field + torch.sparse.mm(averaging, field[0])[None]) * 0.5
        return field
    return smooth


def _safe(V, faces):
    if not torch.isfinite(V).all():
        return False
    q = mesh_quality(V, faces)
    return (q["watertight"] and q["signed_volume"] > 0 and not q["crossings"]
            and q["min_quality"] > 0.015 and not q["degenerate_faces"])


class _Guard:
    def __init__(self, base, faces, smooth, steps):
        self.base, self.faces, self.smooth = base, faces, smooth
        self.steps = steps
        self.accepted = torch.zeros_like(base)
        self.rejections = 0

    def penalty(self, V):
        a, b, c = V[:, self.faces].unbind(2)
        u, v = b - a, c - a
        area2 = torch.linalg.cross(u, v).norm(dim=-1)
        lengths2 = (u.square() + v.square() + (u - v).square()).sum(-1)
        quality = (12 ** 0.5) * area2 / lengths2.clamp_min(1e-12)
        return 0.02 * (0.25 - quality).clamp_min(0).square().mean(1)

    @torch.no_grad()
    def project(self, step, delta, previous):
        # Coarse displacements first, finer local updates near convergence.
        k = 3 if step <= self.steps // 2 else 1
        delta.copy_(previous + self.smooth(delta - previous, k))
        if step % 25 and step != self.steps:
            return
        if not _safe(self.base + delta, self.faces):
            self.rejections += 1
            delta.copy_(self.accepted)
        else:
            self.accepted.copy_(delta)


def _topology(mesh):
    vertices, faces = mesh
    if len(vertices) != 1:
        raise ValueError("Guarded mode processes one pair at a time")
    obj = trimesh.Trimesh(vertices[0].detach().cpu().numpy(), faces.cpu().numpy(), process=False)
    if obj.body_count != 1 or not obj.is_volume:
        raise ValueError("Guarded fit requires one closed, consistently wound outward surface")
    return obj.euler_number


@torch.no_grad()
def guarded_fit(source, aligned, target, matcher, fixed, scenario, *, generator):
    """Select a safe initialization, damp learned moves, and check refinement."""
    if _topology(source) != _topology(target):
        raise ValueError("Topology mismatch: fixed connectivity cannot change the number of handles")
    base, faces = aligned
    if not _safe(base, faces):
        raise ValueError("Guarded fit needs a non-intersecting, outward, closed source")

    # Separate from both the optimization RNG and the final evaluation stream.
    def validation(V):
        scores = evaluate_mesh((V, faces), target, num_samples=1024, seed=7351)
        return scores["chamfer_sym"].item()

    initial = "aligned"
    score = validation(base)
    for name, candidate in sphere_candidates(source, target):
        if _safe(candidate, faces):
            error = validation(candidate)
            if error < score:
                initial, base, score = name, candidate, error

    smooth = _smoother(base, faces)
    weight = 0.0
    start = base
    if matcher is not None:
        proposal = fixed.run(mesh_graph((base, faces)), mesh_graph(target), matcher)
        offset = smooth(proposal - base, 5)
        for t in (1.0, 0.5, 0.25):
            trial = base + t * offset
            if _safe(trial, faces):
                start, weight = trial, t
                break

    guard = _Guard(start, faces, smooth, scenario.num_iters)
    fitted = scenario.run((start, faces), target, generator=generator, guard=guard)
    options = {"initialization": base, "proposal": start, "refined": fitted}
    selected = min(options, key=lambda stage: validation(options[stage]))
    best = options[selected]
    return best, dict(initializer=initial, selected=selected, proposal_weight=weight,
                      rejected=guard.rejections, fallback=int(torch.equal(best, aligned[0])))
