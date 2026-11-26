"""The nmAPG init's closed-form energy and gradient must match the objective, differentiated by
autograd: E(x) = lambda_st/2 ||M F x - y||^2 + lambda_recon (R(Re x) + R(Im x)) per frame."""
from types import SimpleNamespace

import pytest
import torch

from stmr.data.fft_utils import fft2c
from stmr.data.recon_init import get_functions, pack_measurements
from stmr.losses.recon_reg import get_recon_regularizer


def _cfg():
    return SimpleNamespace(device="cpu", reg_alpha=1.0, reg_beta=3.0, recon_scale=3.55,
                           lambda_recon=0.04, lambda_st=1.0)


@pytest.fixture(scope="module")
def problem():
    g = torch.Generator().manual_seed(0)
    T, H, W = 3, 32, 48
    x = 0.05 * torch.randn(T, 2, H, W, generator=g, dtype=torch.float64)
    mask = torch.zeros(T, 2, H, W, dtype=torch.bool)
    mask[:, :, ::3] = True
    kdata = mask * fft2c(0.05 * torch.randn(T, 2, H, W, generator=g, dtype=torch.float64))
    reg = get_recon_regularizer(_cfg()).double()
    return x, kdata, mask, reg


def _reference_energy(cfg, reg, x, kdata, mask):
    df = 0.5 * ((mask * fft2c(x) - kdata) ** 2).sum((1, 2, 3))
    r = reg.g(x.flatten(0, 1).unsqueeze(1)).reshape(x.shape[0], 2).sum(1)
    return cfg.lambda_st * df + cfg.lambda_recon * r


def test_analytic_matches_autograd(problem):
    x, kdata, mask, reg = problem
    cfg = _cfg()
    *_, energy, energy_grad, energy_and_grad = get_functions(cfg, reg)
    y = pack_measurements(kdata, mask)
    e_ana, g_ana = energy_and_grad(x, y)

    xr = x.clone().requires_grad_(True)
    e_ref = _reference_energy(cfg, reg, xr, kdata, mask)
    e_ref.sum().backward()

    assert torch.allclose(e_ana, e_ref.detach(), rtol=1e-10)
    assert torch.allclose(energy(x, y), e_ref.detach(), rtol=1e-10)
    assert (g_ana - xr.grad).norm() / xr.grad.norm() < 1e-8
    assert torch.equal(energy_grad(x, y), g_ana)
    assert not g_ana.requires_grad


def test_frame_subset(problem):
    # nmAPG drops converged frames by indexing x[idx], y[idx]: each frame must stand alone with
    # its own mask, taken from y.
    x, kdata, mask, reg = problem
    mask = mask.clone()
    mask[1, :, 1::3] = True  # a different mask on frame 1
    *_, energy_and_grad = get_functions(_cfg(), reg)
    y = pack_measurements(kdata, mask)
    e_all, g_all = energy_and_grad(x, y)
    e_one, g_one = energy_and_grad(x[1:2], y[1:2])
    assert torch.allclose(e_one, e_all[1:2], rtol=1e-12)
    assert torch.allclose(g_one, g_all[1:2], rtol=1e-10, atol=1e-14)
