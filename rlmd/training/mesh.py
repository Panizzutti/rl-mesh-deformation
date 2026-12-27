"""Triangle-surface terminal reward and graph policy for the bandit objective."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from rlmd.evaluation.matchers import LearnedMatcher
from rlmd.models import PolygonGNN
from rlmd.ops.mesh import sample_surface, surface_distance
from rlmd.training.reward import RewardOut


class MeshFeatures(PolygonGNN):
    """Cosine similarity keeps the policy temperature independent of feature scale."""

    def __init__(self, width=32):
        super().__init__(in_channels=3, hidden_channels=(width, width), out_channels=width)

    def forward(self, V, edges, nv):
        features = super().forward(V, edges, nv)
        return F.normalize(features, dim=-1)


def load_mesh_matcher(path):
    if not path:
        raise ValueError("method=learned requires checkpoint=<path to matcher.pt>")
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = MeshFeatures(ck["width"])
    model.load_state_dict(ck["feature_extractor_state_dict"])
    return LearnedMatcher(model, temperature=ck["temperature"])


@dataclass
class MeshReward:
    """Score only the final surface, independently of the policy's vertex pairs."""

    src_faces: torch.Tensor
    tgt_faces: torch.Tensor
    num_samples: int = 192
    w_normal: float = 0.02

    @torch.no_grad()
    def __call__(self, src, tgt):
        a = sample_surface(src[0], self.src_faces, self.num_samples)
        b = sample_surface(tgt[0], self.tgt_faces, self.num_samples)
        chamfer, normal = surface_distance(a, b)
        return RewardOut(-(chamfer + self.w_normal * normal), chamfer, normal)
