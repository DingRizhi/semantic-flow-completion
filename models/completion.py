"""Completion of encoded MRI and clinical features from observed sources."""

import math

import torch
from torch import nn

from .alignment import SemanticAlignment
from .flow import BranchFlow, SharedGaussianPrior


class SemanticFlowCompletion(nn.Module):
    def __init__(self, groups, dim=256, steps=32, hidden_dim=64, anchor_dim=64):
        super().__init__()
        self.groups = tuple(groups)
        if not self.groups or len(set(self.groups)) != len(self.groups):
            raise ValueError(
                "Supply at least one clinical group and use unique group names."
            )
        self.image_flow = BranchFlow(dim, steps, hidden_dim)
        self.group_flows = nn.ModuleDict(
            {g: BranchFlow(dim, steps, hidden_dim) for g in self.groups}
        )
        self.prior = SharedGaussianPrior(dim)
        self.alignment = SemanticAlignment(dim, self.groups, anchor_dim)

    def forward(self, image, clinical, image_present, completeness, *, nc_status=None):
        """Complete missing rows. In training mode also compute the component losses.

        image and each clinical tensor have shape [B, D]. image_present is a
        boolean [B] mask. Each completeness vector is [B] in [0, 1], with
        zero indicating a missing group. nc_status selects the training prior.
        """
        if image_present.shape != image.shape[:1] or image_present.dtype != torch.bool:
            raise ValueError("image_present must be a boolean vector of length B.")
        if set(clinical) != set(self.groups) or set(completeness) != set(self.groups):
            raise ValueError(
                "Supply a feature tensor and completeness vector for each configured group."
            )
        if self.training and (
            nc_status is None
            or nc_status.shape != image_present.shape
            or not ((nc_status == 0) | (nc_status == 1)).all()
        ):
            raise ValueError("Training requires binary nc_status of shape [B].")

        def encode(flow, features, present):
            safe = features.masked_fill(~present[:, None], 0)
            z, logdet = flow(safe)
            return z.masked_fill(~present[:, None], 0), logdet

        z_img, img_det = encode(self.image_flow, image, image_present)
        group_z, group_det, observed = {}, {}, {}
        for g in self.groups:
            weight = completeness[g]
            if clinical[g].shape != image.shape or weight.shape != image_present.shape:
                raise ValueError(f"Inconsistent feature or completeness shape for {g}.")
            if not ((weight >= 0) & (weight <= 1)).all():
                raise ValueError(f"Completeness for {g} must be in [0, 1].")
            observed[g] = weight > 0
            group_z[g], group_det[g] = encode(
                self.group_flows[g], clinical[g], observed[g]
            )

        count = torch.stack(list(observed.values())).sum(0)
        total = torch.stack(list(group_z.values())).sum(0)
        context = total / count.clamp_min(1)[:, None]
        predicted_img = self.alignment.clin_to_img_bridge(context)
        image_available = image_present | (count > 0)
        completed_img = torch.where(
            image_present[:, None], image, self.image_flow.inverse(predicted_img)
        )
        completed_groups, group_available, predictions = {}, {}, {}
        for g in self.groups:
            # Build the context from the other branches only, even when g is observed.
            other_sum = sum(
                (group_z[h] for h in self.groups if h != g), torch.zeros_like(z_img)
            )
            other_count = count - observed[g].long()
            context = other_sum / other_count.clamp_min(1)[:, None]
            predictions[g] = self.alignment.img_to_group_bridges[g](z_img, context)
            recovered = self.group_flows[g].inverse(predictions[g])
            group_available[g] = observed[g] | image_present
            features = torch.where(observed[g][:, None], clinical[g], recovered)
            completed_groups[g] = features.masked_fill(~group_available[g][:, None], 0)

        result = dict(
            image=completed_img.masked_fill(~image_available[:, None], 0),
            clinical=completed_groups,
            image_available=image_available,
            clinical_available=group_available,
        )
        if self.training:

            def observed_nll(z, det, present):
                if not present.any():
                    return z[:0].sum()
                ll = self.prior(z[present], det[present], nc_status[present])
                return (-ll / (math.log(2) * z.shape[1])).clamp_min(0).mean()

            losses = self.alignment(
                z_img, group_z, image_present, completeness, predicted_img, predictions
            )
            group_losses = [
                observed_nll(group_z[g], group_det[g], observed[g]) for g in self.groups
            ]
            losses["flow"] = (
                observed_nll(z_img, img_det, image_present)
                + torch.stack(group_losses).mean()
            )
            result["losses"] = losses
        return result
