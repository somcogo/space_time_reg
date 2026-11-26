"""The regularizer's closed-form gradient (recon_reg.reg_energy's backward, WCRR.grad) must equal
autograd through R = ParameterLearningWrapper(CRR).g, and the frozen (cached Lipschitz) energy the
unfrozen one."""
from types import SimpleNamespace

import pytest
import torch

from stmr.losses.recon_reg import _WEIGHTS, get_recon_regularizer, reg_energy
from stmr.regularizers import WCRR, ParameterLearningWrapper


def _cfg(device="cpu"):
    return SimpleNamespace(device=device, recon_scale=3.55, reg_alpha=1.0, reg_beta=3.0)


def _unfrozen(device="cpu"):
    """The same regularizer without freeze(): Lipschitz constant recomputed every call, eager."""
    reg = WCRR(sigma=0.1, weak_convexity=0.0).to(device)
    wrapped = ParameterLearningWrapper(reg, device=device)
    w = torch.load(_WEIGHTS, map_location=device)
    w['scale'] = 3.55 * torch.ones_like(wrapped.scale)
    w['alpha'] = 1.0 * torch.ones_like(wrapped.alpha)
    w['regularizer.beta'] = 3.0 * torch.ones_like(reg.beta)
    wrapped.load_state_dict(w)
    return wrapped


def test_pretrained_weights_load_with_overrides():
    reg = get_recon_regularizer(_cfg())
    assert reg.regularizer._frozen and reg.regularizer.weak_cvx == 0.0
    assert reg.scale.item() == pytest.approx(3.55) and reg.alpha.item() == 1.0
    assert reg.regularizer.beta.item() == 3.0
    assert not any(p.requires_grad for p in reg.parameters())


@pytest.mark.parametrize("amp", [0.01, 0.3])  # mostly quadratic zone / mostly linear zone
def test_closed_form_gradient_matches_autograd(amp):
    fast = get_recon_regularizer(_cfg()).double()
    ref = _unfrozen().double()
    g = torch.Generator().manual_seed(0)
    x = amp * torch.randn(3, 1, 24, 40, generator=g, dtype=torch.float64)
    w = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)  # non-uniform upstream gradient
    xf, xr = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    ef, er = reg_energy(fast, xf), ref.g(xr)
    (ef * w).sum().backward()
    (er * w).sum().backward()
    assert ef.grad_fn.name() == "_RegEnergyBackward"
    assert torch.allclose(ef, er, rtol=1e-10, atol=0)
    assert (xf.grad - xr.grad).norm() / xr.grad.norm() < 1e-10
    with torch.no_grad():  # energy-only path (nmAPG line search)
        assert torch.allclose(fast.g(x), er.detach(), rtol=1e-10, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled path needs CUDA")
def test_compiled_cuda_matches():
    fast, ref = get_recon_regularizer(_cfg("cuda")), _unfrozen("cuda")
    assert fast.regularizer._pointwise is not fast.regularizer._potential
    x = 0.2 * torch.randn(4, 1, 64, 96, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    xf, xr = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    ef, er = reg_energy(fast, xf), ref.g(xr)
    ef.sum().backward()
    er.sum().backward()
    assert torch.allclose(ef, er, rtol=1e-5)
    assert (xf.grad - xr.grad).norm() / xr.grad.norm() < 1e-3  # TF32 convs, other cuDNN algorithms
