"""Circular 2D convolutional reservoir for the epiplexity estimator.

A line-for-line 2D analogue of the repo's ``RCEpiplexity1D``: same depth /
kernel structure (kernel 3 in every layer but the last, kernel 1 in the last),
same ``PreActNorm`` over the channel axis immediately before every ELU (the
Appendix A.3 edge-of-chaos normalization), same shared-across-sites ridge
readout with one column per stacked horizon. Only the convolution (and the
site flattening) is 2D.
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

_REPO_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "learnable-novelty", "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from rc_epiplexity.core import RCEpiplexity, RCEpiplexityOutput  # noqa: E402
from rc_epiplexity.reservoirs import PreActNorm  # noqa: E402


class GainPreActNorm(nn.Module):
    """PreActNorm with a global gain, mirroring the authors' criticality script.

    ``gain=1.0`` reproduces ``rc_epiplexity.reservoirs.PreActNorm`` exactly. The
    gain is the knob A2 uses to hold the per-layer perturbation multiplier chi
    at 1 for input distributions where the plain normalization does not.
    """

    def __init__(self, gain: float = 1.0):
        super().__init__()
        self.gain = gain

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = x.var(dim=1, unbiased=False, keepdim=True)
        return self.gain * (x - mean) / torch.sqrt(var + 1e-5)


class RCEpiplexity2D(RCEpiplexity):
    """Toroidal 2D conv reservoir with one readout shared across lattice sites.

    Inputs ``(batch, input_channels, H, W)``, targets ``(batch, target_channels,
    H, W)``. Each target channel gets its own ridge readout from the shared
    per-site reservoir features, exactly as in ``RCEpiplexity1D``.
    """

    def __init__(
        self,
        depth: int,
        channels: int,
        kernel_size: int,
        input_channels: int = 1,
        ridge_lambda: float = 0.1,
        sigma_y: float = 1.0,
        lambda_code: float = 1.0,
        eps: float = 1e-8,
        device: str | torch.device = "cpu",
        gain: float = 1.0,
    ):
        super().__init__(channels, ridge_lambda, sigma_y, lambda_code, eps, device)
        self.channels = channels
        self.gain = gain
        layers = []
        in_channels = input_channels
        for layer_idx in range(depth):
            is_last = layer_idx == depth - 1
            current_kernel = 1 if is_last else kernel_size
            padding = current_kernel // 2
            layers.append(
                nn.Conv2d(
                    in_channels,
                    channels,
                    current_kernel,
                    padding=padding,
                    padding_mode="circular" if padding > 0 else "zeros",
                    bias=True,
                    device=self.device,
                )
            )
            if not is_last:
                layers.append(PreActNorm() if gain == 1.0 else GainPreActNorm(gain))
                layers.append(nn.ELU())
            in_channels = channels
        self.phi = nn.Sequential(*layers)

    def multioutput_epiplexity(
        self, features: torch.Tensor, target: torch.Tensor
    ) -> RCEpiplexityOutput:
        """Same math as the base class, with ONE shared QR factorization.

        The base implementation vmaps ``ridge_least_squares`` over target
        columns, which re-factorizes the identical augmented feature matrix
        once per column (32x waste at tau = 32). The augmented matrix does not
        depend on the target, so factorize once and solve all columns against
        it. Normalization, ridge parameter, and the SVD log-volume are copied
        verbatim from ``RCEpiplexity.multioutput_epiplexity`` (verified to
        agree with the vmap path to float32 precision).
        """
        from rc_epiplexity.core import svd_log_volume

        feature_dim = features.shape[1]
        target = (target - torch.mean(target, dim=0, keepdim=True)) / self.sigma_y
        features = (features - torch.mean(features, dim=0, keepdim=True)) / (
            torch.std(features, dim=0, correction=0, keepdim=True)
            * (feature_dim**0.5)
            + self.eps
        )
        identity = torch.eye(feature_dim, dtype=features.dtype, device=features.device)
        augmented = torch.cat([features, (self.ridge_lambda**0.5) * identity], dim=0)
        augmented_target = torch.cat(
            [target, torch.zeros(feature_dim, target.shape[1],
                                 dtype=target.dtype, device=target.device)],
            dim=0,
        )
        q, r = torch.linalg.qr(augmented, mode="reduced")
        w = torch.linalg.solve_triangular(r, q.mT @ augmented_target, upper=True)
        residual = target - features @ w
        return RCEpiplexityOutput(
            epiplexity=svd_log_volume(w, self.lambda_code),
            residual=residual,
        )

    def epiplexity(self, x: torch.Tensor, y: torch.Tensor) -> RCEpiplexityOutput:
        # x: (batch, input_channels, H, W); y: (batch, target_channels, H, W)
        self.eval()
        h = self.phi(x)  # (batch, channels, H, W)
        features = h.movedim(1, 3).reshape(-1, self.channels)
        target = y.movedim(1, 3).reshape(-1, y.shape[1])
        return self.multioutput_epiplexity(features, target)


def make_reservoir_2d(
    seed: int,
    depth: int,
    channels: int,
    kernel_size: int = 3,
    ridge_lambda: float = 0.03,
    device: str | torch.device = "cpu",
    gain: float = 1.0,
) -> RCEpiplexity2D:
    torch.manual_seed(seed)
    reservoir = RCEpiplexity2D(
        depth=depth,
        channels=channels,
        kernel_size=kernel_size,
        ridge_lambda=ridge_lambda,
        eps=1e-8,
        device=device,
        gain=gain,
    )
    for param in reservoir.parameters():
        param.requires_grad_(False)
    return reservoir
