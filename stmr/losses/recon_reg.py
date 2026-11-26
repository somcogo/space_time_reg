"""The pretrained convex ridge regularizer (CRR) used as the per-frame image prior."""

from pathlib import Path

import torch

from stmr.regularizers import WCRR, ParameterLearningWrapper

_WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "bilevel_CT" / "CRR_bilevel_JFB_for_CT.pt"


def get_recon_regularizer(config) -> ParameterLearningWrapper:
    """R(x) = exp(alpha) / exp(s)^2 * CRR(exp(s) x) with the pretrained filters and alpha, s, beta
    overridden by config.reg_alpha, config.recon_scale and config.reg_beta. Frozen: no gradients
    to its parameters, the Lipschitz constant is cached and (on CUDA) the pointwise potential is
    torch.compile'd."""
    reg = WCRR(sigma=0.1, weak_convexity=0.0).to(config.device)  # weak_convexity 0 = CRR
    wrapped_reg = ParameterLearningWrapper(reg, device=config.device)
    weights = torch.load(_WEIGHTS, map_location=config.device)
    weights['scale'] = config.recon_scale * torch.ones_like(wrapped_reg.scale)
    weights['alpha'] = config.reg_alpha * torch.ones_like(wrapped_reg.alpha)
    weights['regularizer.beta'] = config.reg_beta * torch.ones_like(reg.beta)
    wrapped_reg.load_state_dict(weights)
    wrapped_reg.eval()
    for p in wrapped_reg.parameters():
        p.requires_grad_(False)
    reg.freeze(compile_potential=str(config.device).startswith('cuda'))
    return wrapped_reg


class _RegEnergy(torch.autograd.Function):
    """reg.g(x) whose backward is the regularizer's own closed-form gradient (reg.grad, computed
    with the energy in the forward): no autograd graph through the 64-channel filter responses."""

    @staticmethod
    def forward(ctx, x, reg):
        energy, grad = reg.grad(x, get_energy=True)
        ctx.save_for_backward(grad)
        return energy

    @staticmethod
    def backward(ctx, grad_energy):
        (grad,) = ctx.saved_tensors
        return grad_energy.view(-1, *[1] * (grad.dim() - 1)) * grad, None


def reg_energy(reg, x: torch.Tensor) -> torch.Tensor:
    """Per-image R(x) [B] of x [B, 1, H, W], differentiable in x via the closed-form gradient."""
    if torch.is_grad_enabled() and x.requires_grad:
        return _RegEnergy.apply(x, reg)
    return reg.g(x)
