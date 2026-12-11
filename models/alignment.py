"""Residual bridges and alignment in the shared semantic space."""

import torch
from torch import nn
from torch.nn import functional as F


class ResidualLatentBridge(nn.Module):
    """Predict a target latent with a residual MLP initialized to identity."""

    def __init__(self, dim):
        super().__init__()
        first = nn.Linear(dim, dim)
        last = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(first.weight)
        nn.init.zeros_(first.bias)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.delta = nn.Sequential(first, nn.GELU(), last)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.delta(z)


class JointLatentBridge(nn.Module):
    """Map MRI and available clinical evidence into a clinical-group latent.

    The MRI path keeps the original residual bridge as its base mapping.  A
    zero-initialized joint correction receives ``[z_img, z_clin]`` so the
    model starts from the MRI-only recovery behavior while learning to use
    available clinical evidence.  When no clinical evidence is available,
    callers pass a zero ``z_clin`` tensor.
    """

    def __init__(self, dim):
        super().__init__()
        self.base = ResidualLatentBridge(dim)
        first = nn.Linear(dim * 2, dim)
        last = nn.Linear(dim, dim)
        nn.init.xavier_uniform_(first.weight)
        nn.init.zeros_(first.bias)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.joint_delta = nn.Sequential(first, nn.GELU(), last)

    def forward(
        self, z_img: torch.Tensor, z_clin: torch.Tensor | None = None
    ) -> torch.Tensor:
        if z_clin is None:
            z_clin = torch.zeros_like(z_img)
        return self.base(z_img) + self.joint_delta(torch.cat([z_img, z_clin], dim=1))


class SharedAnchorProjector(nn.Module):
    """Project a full latent vector to a lower-dimensional shared semantic anchor."""

    def __init__(self, dim: int, anchor_dim: int, hidden_dim: int | None = None):
        super().__init__()
        hidden_dim = hidden_dim or dim
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, anchor_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class SemanticAlignment(nn.Module):
    def __init__(self, dim, groups, anchor_dim):
        super().__init__()
        self.clin_to_img_bridge = ResidualLatentBridge(dim)
        self.img_to_group_bridges = nn.ModuleDict(
            {g: JointLatentBridge(dim) for g in groups}
        )
        self.img_anchor = SharedAnchorProjector(dim, anchor_dim)
        self.group_anchors = nn.ModuleDict(
            {g: SharedAnchorProjector(dim, anchor_dim) for g in groups}
        )

    def forward(
        self,
        z_img,
        z_groups,
        img_present,
        completeness,
        predicted_img,
        predicted_groups,
    ):
        img_anchor = self.img_anchor(z_img)
        clinical_sum = torch.zeros_like(img_anchor)
        total_weight = torch.zeros_like(img_present, dtype=z_img.dtype)
        pairs, consistency, samples = [], [], []
        for group, latent in z_groups.items():
            weight = completeness[group].to(z_img)
            observed = weight > 0
            valid = img_present & observed
            anchor = self.group_anchors[group](latent)
            clinical_sum = clinical_sum + anchor * weight[:, None]
            total_weight = total_weight + weight
            if valid.any():
                source = F.normalize(img_anchor[valid], dim=1)
                target = F.normalize(anchor[valid], dim=1)
                predicted = F.normalize(
                    self.group_anchors[group](predicted_groups[group][valid]), dim=1
                )
                weights = weight[valid] / weight[valid].sum()
                pairs.append(((source - target).square().mean(1) * weights).sum())
                consistency.append(
                    ((predicted - source.detach()).square().mean(1) * weights).sum()
                )
                samples.append(anchor[valid])

        paired = img_present & (total_weight > 0)
        if paired.any():
            samples.append(img_anchor[paired])
            clinical = F.normalize(
                clinical_sum[paired] / total_weight[paired, None], dim=1
            )
            predicted = F.normalize(self.img_anchor(predicted_img[paired]), dim=1)
            consistency.append(F.mse_loss(predicted, clinical.detach()))
        variance = [
            F.relu(1 - (s.var(0, unbiased=False) + 1e-4).sqrt()).mean()
            for s in samples
            if len(s) >= 2
        ]
        zero = img_anchor[:0].sum()

        def average(terms):
            return torch.stack(terms).mean() if terms else zero

        return {
            "anchor": average(pairs) + average(variance),
            "consistency": average(consistency),
        }
