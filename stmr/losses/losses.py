"""The joint-stage losses. Images [T, 2, H, W], k-space [T, 2, H, W], phi [T-1, H*W, 2].

  sim       0.5 * |M F x_t - y_t|^2                     k-space data consistency
  recon_reg R(Re x_t) + R(Im x_t)                       CRR prior (as in the nmAPG init)
  imdiff    (|x_{t+1}| - |warp(x_t, phi_t)|)^2          image-space temporal consistency
  grad_phi  ||D phi_t - Id||_F, in pixel units          deformation smoothness

sim + recon_reg are the nmAPG init's energy: summed over the pixels of each frame as there (so
lambda_recon means the same in the init and here), then averaged over the T frames. The motion
terms are per-pixel means.
"""

import time

import torch

from stmr.data.data_utils import complex_abs
from stmr.losses.grad_calc import get_Jacobian
from stmr.losses.recon_reg import reg_energy
from stmr.state import Inputs, LossOutputs, ModelOutputs

PER_IMAGE_LOSSES = ('sim', 'recon_reg')


def get_loss_specs(config) -> dict:
    """The active losses (weight > 0): {key: {'name', 'lambda', 'time'}}. 'sim' is always on."""
    candidates = [
        ('sim', 'Similarity loss', config.lambda_st),
        ('grad_phi', 'Grad phi (Dphi - Id)', config.lambda_grad_phi),
        ('recon_reg', 'Reconstruction reg', config.lambda_recon),
        ('imdiff', 'Image space diff', config.lambda_rl2),
    ]
    return {key: {'name': name, 'lambda': lam, 'time': 0.}
            for key, name, lam in candidates if key == 'sim' or lam > 0}


def calculate_losses(inputs: Inputs, model_outputs: ModelOutputs, coord_tensor, losses: dict,
                     recon_regularizer=None):
    loss_sum = 0.
    moved_im = None
    T = inputs.moving.shape[0]
    for loss_name, loss_dict in losses.items():
        t1 = time.time()
        if loss_name == 'sim':
            l = similarity_loss(inputs)
        elif loss_name == 'recon_reg':
            l = recon_reg_loss(inputs, recon_regularizer)
        elif loss_name == 'imdiff':
            l, moved_im = im_space_l2_loss(inputs, model_outputs)
        elif loss_name == 'grad_phi':
            l = grad_phi_loss(model_outputs, coord_tensor, inputs.phi_shape)
        else:
            raise ValueError(f"Unknown loss {loss_name!r}")
        mean = l.sum() / T if loss_name in PER_IMAGE_LOSSES else l.mean()
        loss_dict['mean'] = mean.detach().cpu()
        loss_dict['loss'] = l.detach()
        loss_dict['time'] += time.time() - t1
        loss_sum = loss_sum + loss_dict['lambda'] * mean
    return loss_sum, LossOutputs(losses=losses, moved_imspace=moved_im)


def similarity_loss(inputs: Inputs) -> torch.Tensor:
    """[T, 2, H, W]; zero at unmeasured entries (both the prediction and fixed are masked)."""
    return 0.5 * (inputs.forward(inputs.moving) - inputs.fixed) ** 2


def im_space_l2_loss(inputs: Inputs, model_outputs: ModelOutputs):
    """(|x_{t+1}| - |warp(x_t)|)^2, [T-1, 1, H, W]: the complex frame is warped (both channels
    with the same phi), then compared in magnitude. Returns the warped magnitudes for visuals."""
    moving = inputs.moving
    moved_im = model_outputs.transformer.apply(moving[:-1])
    target = complex_abs(moving[1:], eps=1e-8)
    moved_mag = complex_abs(moved_im, eps=1e-8)
    return (target - moved_mag) ** 2, moved_mag.detach().cpu()


def recon_reg_loss(inputs: Inputs, recon_regularizer) -> torch.Tensor:
    """Per frame [T]: R(Re x_t) + R(Im x_t)."""
    moving = inputs.moving
    T = moving.shape[0]
    loss = reg_energy(recon_regularizer, moving.flatten(0, 1).unsqueeze(1))  # [2T]
    return loss.reshape(T, -1).sum(1)


def _pixel_phi_Jacobian(abs_phi: torch.Tensor, coord_tensor: torch.Tensor, shape: list):
    """D phi in pixel units, [B, H, W, 2, 2]: exactly Id for phi = identity, including at the
    replicate-padded border.

    phi and the grid live in [-1, 1] on both axes, so one normalised unit is (H-1)/2 pixels
    along y and (W-1)/2 along x. Differencing them as-is would weight each component by 1 / its
    span (2.5x more for rows than columns on 204x512), and normalising by the identity's FD
    Jacobian alone only fixes stretches, not shears. Rescaling phi and the grid to pixels first
    and then right-multiplying by inv(D id) gives the Jacobian in pixel units: rotation-invariant
    and isotropic on non-square images."""
    H, W = shape[1:-1]
    span = torch.tensor([(H - 1) / 2, (W - 1) / 2], device=coord_tensor.device,
                        dtype=coord_tensor.dtype)
    phi_J = get_Jacobian(abs_phi * span, shape)
    I = get_Jacobian(coord_tensor * span, shape)
    return phi_J @ torch.linalg.inv(I)


def grad_phi_loss(model_outputs: ModelOutputs, coord_tensor, shape) -> torch.Tensor:
    """||D phi - Id||_F per pixel, [T-1, H, W]: penalises the gradient of the displacement."""
    J = _pixel_phi_Jacobian(model_outputs.abs_phi, coord_tensor, shape)
    eye = torch.eye(2, device=J.device, dtype=J.dtype)
    return torch.linalg.matrix_norm(J - eye, dim=(-2, -1), ord='fro')
