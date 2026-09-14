"""
2D FNO - Fourier Neural Operator model for vorticity evolution prediction.

Standard FNO (Li et al., 2021) adapted for 2D fields:

    input  : w(x, y, t=0)            shape (batch, N, N) or (batch, 1, N, N)
    output : w(x, y, t=T)            shape (batch, N, N)

Architecture
------------
1. Lifting Layer       : pointwise Linear, in_channels -> width
2. L Fourier Layers    : SpectralConv2d (torch.fft.rfft2 / irfft2) + residual
                         pointwise 1x1 convolution + GELU activation
3. Projection Layer    : two pointwise Linears, width -> 128 -> out_channels

Frequency truncation (project rule)
-----------------------------------
Every SpectralConv2d applies an **isotropic circular truncation**: only the
Fourier modes with kx^2 + ky^2 <= K^2 are kept, where K is the truncation
wavenumber (configurable, e.g. 12, 16, 24) and (kx, ky) are the normalized
wavenumbers on the rfft2 grid. The circular mask is a fixed buffer, so the
corner modes of the K x K block never participate in training.

All code comments, file names and figure annotations are in English, and every
artifact name contains the keyword "2D FNO".

Usage:
    from 2d_fno_model import FNO2d
    model = FNO2d(modes=12, width=32, n_layers=4, in_channels=1, out_channels=1)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpectralConv2d(nn.Module):
    """
    Spectral convolution on the truncated Fourier modes (2D, real rfft2).

    The complex weight operates on the K x K low-frequency block of the rfft2
    spectrum; the isotropic circular truncation kx^2 + ky^2 <= K^2 is applied
    to the input spectrum before the multiplication.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        K: int,
        domain_length: float = 2.0 * np.pi,
        grid_size: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = K
        self.domain_length = domain_length
        self.grid_size = grid_size

        # Complex spectral weights (Glorot-like scaling).
        scale = 1.0 / (in_channels * out_channels)
        real = torch.rand(in_channels, out_channels, K, K) * scale
        imag = torch.rand(in_channels, out_channels, K, K) * scale
        self.w1 = nn.Parameter(torch.complex(real, imag))  # positive kx block
        self.w2 = nn.Parameter(torch.complex(real.clone(), imag.clone()))  # negative kx block

        # Isotropic circular truncation mask on the rfft2 frequency grid:
        # keep only the modes with kx^2 + ky^2 <= K^2 (normalized wavenumbers).
        freqs_x = torch.fft.fftfreq(grid_size, d=domain_length / grid_size) * (2.0 * np.pi)
        freqs_y = torch.fft.rfftfreq(grid_size, d=domain_length / grid_size) * (2.0 * np.pi)
        kx, ky = torch.meshgrid(freqs_x, freqs_y, indexing="ij")
        mask = (kx ** 2 + ky ** 2 <= K ** 2).float()
        self.register_buffer("circular_mask", mask)

    @staticmethod
    def compl_mul2d(input_: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Complex spectral multiplication, einsum-vectorized (no Python loops)."""
        return torch.einsum("bixy,ioxy->boxy", input_, weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, h, w = x.shape
        x_ft = torch.fft.rfft2(x)                 # (batch, in, H, W//2+1)
        x_ft = x_ft * self.circular_mask          # isotropic circular truncation
        out_ft = torch.zeros(
            batch, self.out_channels, h, w // 2 + 1,
            device=x.device, dtype=torch.cfloat,
        )
        # positive kx quadrant (kx in [0, K), ky in [0, K))
        out_ft[:, :, : self.K, : self.K] = self.compl_mul2d(
            x_ft[:, :, : self.K, : self.K], self.w1
        )
        # negative kx quadrant (kx in [-K, 0), ky in [0, K))
        out_ft[:, :, -self.K :, : self.K] = self.compl_mul2d(
            x_ft[:, :, -self.K :, : self.K], self.w2
        )
        return torch.fft.irfft2(out_ft, s=(h, w))

class FNO2d(nn.Module):
    """
    Standard 2D Fourier Neural Operator.

    Parameters
    ----------
    modes : int
        Truncation wavenumber K for the isotropic circular truncation
        (kx^2 + ky^2 <= K^2). Configurable for ablation studies (12, 16, 24...).
    width : int
        Hidden width of the Fourier layers.
    n_layers : int
        Number of stacked Fourier layers.
    in_channels / out_channels : int
        Input / output channels (1 for scalar vorticity fields).
    """

    def __init__(
        self,
        modes: int = 12,
        width: int = 32,
        n_layers: int = 4,
        in_channels: int = 1,
        out_channels: int = 1,
        domain_length: float = 2.0 * np.pi,
        grid_size: int = 64,
    ) -> None:
        super().__init__()
        self.modes = modes
        self.width = width
        self.n_layers = n_layers
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Lifting layer.
        self.fc0 = nn.Linear(in_channels, width)

        # Fourier layers.
        self.spectral_convs = nn.ModuleList(
            [
                SpectralConv2d(width, width, modes, domain_length, grid_size)
                for _ in range(n_layers)
            ]
        )
        self.pointwise = nn.ModuleList(
            [nn.Conv2d(width, width, 1) for _ in range(n_layers)]
        )

        # Projection layer.
        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Map the initial vorticity field to the final vorticity field.

        x : (batch, N, N) or (batch, in_channels, N, N)
        returns : (batch, out_channels, N, N)
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)
        # Lifting: (batch, C, H, W) -> (batch, H, W, width) -> (batch, width, H, W)
        x = self.fc0(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        for i in range(self.n_layers):
            x = self.spectral_convs[i](x) + self.pointwise[i](x)
            x = F.gelu(x)
        # Projection: (batch, width, H, W) -> (batch, H, W, width) -> Linears
        x = self.fc1(x.permute(0, 2, 3, 1))
        x = F.gelu(x)
        x = self.fc2(x)  # (batch, H, W, out_channels)
        return x.permute(0, 3, 1, 2)

    def num_params(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

