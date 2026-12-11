"""Feature-space affine coupling adapted from DiCMoR (Apache-2.0)."""

import math

import torch
from torch import nn


class ZeroConv2d(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.conv = nn.Conv2d(in_channel, out_channel, 1, padding=0)
        self.conv.weight.data.zero_()
        self.conv.bias.data.zero_()
        self.scale = nn.Parameter(torch.zeros(1, out_channel, 1, 1))

    def forward(self, input):
        return self.conv(input) * torch.exp(self.scale * 3)


class AffineCoupling(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim // 2, hidden_dim, 1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 1),
            nn.ReLU(),
            ZeroConv2d(hidden_dim, dim),
        )
        for layer in (self.net[0], self.net[2]):
            nn.init.normal_(layer.weight, std=0.05)
            nn.init.zeros_(layer.bias)

    def coefficients(self, first):
        log_scale, shift = self.net(first).chunk(2, dim=1)
        return torch.sigmoid(log_scale + 2), shift

    def forward(self, x):
        first, second = x.chunk(2, dim=1)
        scale, shift = self.coefficients(first)
        return torch.cat((first, (second + shift) * scale), dim=1), scale.log().flatten(
            1
        ).sum(1)

    def inverse(self, z):
        first, second = z.chunk(2, dim=1)
        scale, shift = self.coefficients(first)
        return torch.cat((first, second / scale - shift), dim=1)


class BranchFlow(nn.Module):
    """Invert a stack of affine couplings on [batch, dim] encoded features."""

    def __init__(self, dim, steps, hidden_dim):
        super().__init__()
        if dim < 2 or dim % 2 or steps < 1 or hidden_dim < 1:
            raise ValueError(
                "Expected a positive even dim and positive steps and hidden_dim."
            )
        self.layers = nn.ModuleList(
            AffineCoupling(dim, hidden_dim) for _ in range(steps)
        )

    def forward(self, features):
        x = features[:, :, None, None]
        logdet = features.new_zeros(len(features))
        for layer in self.layers:
            x, delta = layer(x)
            logdet = logdet + delta
        return x.flatten(1), logdet

    def inverse(self, latent):
        x = latent[:, :, None, None]
        for layer in reversed(self.layers):
            x = layer.inverse(x)
        return x.flatten(1)


class SharedGaussianPrior(nn.Module):
    """Two diagonal Gaussians shared by all branches (0 = non-NC, 1 = NC)."""

    def __init__(self, dim):
        super().__init__()
        self.priors = nn.ModuleList(ZeroConv2d(dim, 2 * dim) for _ in range(2))

    def forward(self, z, logdet, nc_status=None):
        zero = z.new_zeros(1, z.shape[1], 1, 1)
        scores = []
        for prior in self.priors:
            mean, log_sd = prior(zero).flatten(1).chunk(2, dim=1)
            log_p = (
                -0.5 * math.log(2 * math.pi)
                - log_sd
                - 0.5 * ((z - mean) / log_sd.exp()).square()
            )
            scores.append(log_p.sum(1))
        scores = torch.stack(scores, dim=1)
        if nc_status is None:
            return logdet + torch.logsumexp(scores, dim=1) - math.log(2)
        return logdet + scores.gather(1, nc_status.long().unsqueeze(1)).squeeze(1)
