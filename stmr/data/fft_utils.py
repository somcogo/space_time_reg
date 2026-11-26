"""Centred orthonormal 2D FFT on real-channel complex tensors, and the masked forward operator.

Complex images and k-space are [B, 2, H, W] (channel 1 = real / imaginary), as fastmri's
fft2c_new / ifft2c_new but with the complex channel at dim 1 instead of last.
"""

import torch
from torch import nn


def _to_complex(x: torch.Tensor) -> torch.Tensor:
    return torch.view_as_complex(x.movedim(1, -1).contiguous())


def _to_real(z: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(z).movedim(-1, 1)


def fft2c(x: torch.Tensor) -> torch.Tensor:
    """Centred orthonormal FFT over the last two dims: [B, 2, H, W] image -> k-space."""
    z = torch.fft.ifftshift(_to_complex(x), dim=(-2, -1))
    z = torch.fft.fftn(z, dim=(-2, -1), norm="ortho")
    return _to_real(torch.fft.fftshift(z, dim=(-2, -1)))


def ifft2c(k: torch.Tensor) -> torch.Tensor:
    """Centred orthonormal inverse FFT over the last two dims: [B, 2, H, W] k-space -> image."""
    z = torch.fft.ifftshift(_to_complex(k), dim=(-2, -1))
    z = torch.fft.ifftn(z, dim=(-2, -1), norm="ortho")
    return _to_real(torch.fft.fftshift(z, dim=(-2, -1)))


class MaskedFT(nn.Module):
    """Forward operator A = M F: centred FFT, then the (per-frame) k-space mask. The output keeps
    the full [T, 2, H, W] shape with zeros at unmeasured entries. Its adjoint is ifft2c(M k)."""

    def __init__(self, mask: torch.Tensor):
        super().__init__()
        self.register_buffer("mask", mask)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return fft2c(image) * self.mask
