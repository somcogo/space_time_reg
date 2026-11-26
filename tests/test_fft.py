import numpy as np
import torch

from stmr.data.fft_utils import MaskedFT, fft2c, ifft2c


def _rand(t=2, h=12, w=18, dtype=torch.float64):
    return torch.randn(t, 2, h, w, dtype=dtype)


def _np(x):
    return x[:, 0].numpy() + 1j * x[:, 1].numpy()


def test_matches_numpy_centred_orthonormal_fft():
    x = _rand(h=11, w=18)  # odd and even sizes: the shifts must be ifftshift -> fft -> fftshift
    ref = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(_np(x), axes=(-2, -1)), norm="ortho"),
                          axes=(-2, -1))
    assert np.allclose(_np(fft2c(x)), ref, atol=1e-12)
    ref_inv = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(_np(x), axes=(-2, -1)), norm="ortho"),
                              axes=(-2, -1))
    assert np.allclose(_np(ifft2c(x)), ref_inv, atol=1e-12)


def test_roundtrip_and_parseval():
    x = _rand()
    assert torch.allclose(ifft2c(fft2c(x)), x, atol=1e-12)
    assert torch.allclose((fft2c(x) ** 2).sum(), (x ** 2).sum())  # unitary


def test_dc_is_at_the_centre():
    x = torch.zeros(1, 2, 8, 10, dtype=torch.float64)
    x[:, 0] = 1.0
    k = fft2c(x)
    assert k[0, 0, 4, 5] > 0 and torch.allclose(k[0, 0].sum(), k[0, 0, 4, 5])


def test_masked_ft_adjoint_is_ifft_of_masked():
    # <M F x, y> == <x, F^H M y> (real inner product on the 2-channel tensors)
    mask = torch.rand(2, 1, 12, 1) > 0.5
    mask = mask.expand(2, 2, 12, 18)
    ft = MaskedFT(mask)
    x, y = _rand(), _rand()
    lhs = (ft(x) * y).sum()
    rhs = (x * ifft2c(mask * y)).sum()
    assert torch.allclose(lhs, rhs, atol=1e-10)
