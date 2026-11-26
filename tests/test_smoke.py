import torch
from torch import nn

from stmr.config import Config
from stmr.data.fft_utils import MaskedFT, fft2c
from stmr.losses.losses import calculate_losses, get_loss_specs
from stmr.models.siren import build_velocity_net
from stmr.registration import get_model_outputs
from stmr.state import Inputs
from stmr.utils.spatial_utils import generate_coord_tensor


def test_end_to_end_motion_and_loss_backward_on_cpu():
    """Velocity net + ODE flow + losses + backward produce finite gradients for both the recon
    and the net (lambda_recon = 0, so no regularizer weights are needed)."""
    config = Config(device="cpu", time_points=3, siren_depth=2, siren_dim=16, step_size=0.5,
                    lambda_grad_phi=1e-2, lambda_recon=0.0, lambda_rl2=1.0).finalize()
    h, w = 8, 10
    func = build_velocity_net(config)
    moving = nn.Parameter(torch.randn(3, 2, h, w))
    mask = torch.ones(3, 2, h, w, dtype=torch.bool)
    inputs = Inputs(moving=moving, fixed=fft2c(moving.detach()), forward=MaskedFT(mask),
                    phi_shape=[-1, h, w, 2])
    coord = generate_coord_tensor((h, w), "cpu")
    losses = get_loss_specs(config)
    model_outputs = get_model_outputs(config, func, coord, inputs.phi_shape)
    loss_sum, loss_outputs = calculate_losses(inputs, model_outputs, coord, losses, None)
    assert torch.isfinite(loss_sum)
    loss_sum.backward()
    assert moving.grad is not None and torch.isfinite(moving.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in func.parameters())
    assert set(loss_outputs.losses) == {"sim", "grad_phi", "imdiff"}
