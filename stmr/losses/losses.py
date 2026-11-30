"""The joint-stage losses. Images [T, 2, H, W], k-space [T, 2, H, W], phi [T-1, H*W, 2].

  sim       0.5 * |M F x_t - y_t|^2                     k-space data consistency
  recon_reg R(Re x_t) + R(Im x_t)                       CRR prior (as in the nmAPG init)
  imdiff    (|x_{t+1}| - |warp(x_t, phi_t)|)^2          image-space temporal consistency
            (r^2 for imdiff_penalty 'l2'; 'charbonnier' 2 eps^2 (sqrt(1 + (r/eps)^2) - 1))
  grad_phi  ||D phi_t - Id||_F, in pixel units          deformation smoothness
  vnorm     ||v_t||_V^2, in pixel units                 velocity norm (config.v_reg)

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
        ('vnorm', 'Velocity norm', config.lambda_v),
    ]
    return {key: {'name': name, 'lambda': lam, 'time': 0.}
            for key, name, lam in candidates if key == 'sim' or lam > 0}


def calculate_losses(inputs: Inputs, model_outputs: ModelOutputs, coord_tensor, losses: dict,
                     recon_regularizer=None, config=None, noise_var: float = 0.0):
    """config: the motion-loss options (imdiff_penalty, imdiff_eps, v_reg, v_reg_alpha);
    None = the defaults. noise_var: per-channel noise variance whose interpolation
    reduction imdiff subtracts (0 = off, see Config.imdiff_debias)."""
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
            l, moved_im = im_space_l2_loss(
                inputs, model_outputs, noise_var, getattr(config, 'imdiff_penalty', 'l2'),
                getattr(config, 'imdiff_eps', 0.02))
        elif loss_name == 'grad_phi':
            l = grad_phi_loss(model_outputs, coord_tensor, inputs.phi_shape)
        elif loss_name == 'vnorm':
            l = velocity_norm(model_outputs.rel_vel, inputs.phi_shape,
                              getattr(config, 'v_reg', 'h1'), getattr(config, 'v_reg_alpha', 4.0))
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


def interp_noise_factor(grid: torch.Tensor) -> torch.Tensor:
    """a(s) = prod_axes ((1 - s)^2 + s^2), [B, 1, H, W]: the factor by which bilinear sampling at
    grid (a GridSampleTransformer's [B, H, W, 2] (x, y) grid, align_corners=True) scales the
    variance of white noise; s = the fractional pixel position. 1 on the pixel grid, 1/4 midway
    between four pixels. Differentiable in the grid (piecewise quadratic)."""
    H, W = grid.shape[1:3]
    n = torch.tensor([W - 1, H - 1], device=grid.device, dtype=grid.dtype)
    p = (grid + 1) / 2 * n
    s = p - p.detach().floor()
    return ((1 - s) ** 2 + s ** 2).prod(-1).unsqueeze(1)


def im_space_l2_loss(inputs: Inputs, model_outputs: ModelOutputs, noise_var: float = 0.0,
                     penalty: str = 'l2', eps: float = 0.02):
    """rho(|x_{t+1}| - |warp(x_t)|), [T-1, 1, H, W]: the complex frame is warped (both channels
    with the same phi), then compared in magnitude. penalty: 'l2' r^2 | 'charbonnier'
    2 eps^2 (sqrt(1 + (r / eps)^2) - 1) (= r^2 to first order, linear for |r| >> eps).
    noise_var > 0: minus noise_var * a(s) (interp_noise_factor), the noise variance the bilinear
    interpolation removed. Returns the warped magnitudes for visuals."""
    moving = inputs.moving
    transformer = model_outputs.transformer
    moved_mag = complex_abs(transformer.apply(moving[:-1]), eps=1e-8)
    r = complex_abs(moving[1:], eps=1e-8) - moved_mag
    if penalty == 'l2':
        loss = r ** 2
    elif penalty == 'charbonnier':
        loss = 2 * eps ** 2 * (torch.sqrt(1 + (r / eps) ** 2) - 1)
    else:
        raise ValueError(f"Unknown imdiff penalty {penalty!r}")
    if noise_var > 0:
        loss = loss - noise_var * interp_noise_factor(transformer.grid)
    return loss, moved_mag.detach().cpu()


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


def _velocity_px(rel_vel: torch.Tensor, shape: list) -> torch.Tensor:
    """[B, H*W, 2] normalised velocity -> [B, 2, H, W] in pixels per unit time."""
    H, W = shape[1:-1]
    span = torch.tensor([(H - 1) / 2, (W - 1) / 2], device=rel_vel.device, dtype=rel_vel.dtype)
    return (rel_vel * span).reshape(-1, H, W, 2).permute(0, 3, 1, 2)


def velocity_norm(rel_vel: torch.Tensor, shape: list, kind: str = 'h1',
                  alpha: float = 4.0) -> torch.Tensor:
    """||v_t||_V^2 per pixel, [T-1, H', W'] (interior pixels of the finite-difference stencil),
    for v in pixels on the pixel grid:
      'h1'      |D v|_F^2 = sum_ij (d_j v_i)^2                 forward differences
      'bending' sum_i (d_yy v_i)^2 + 2 (d_xy v_i)^2 + (d_xx v_i)^2
      'lddmm'   |v - alpha Lap v|^2                            5-point Laplacian
    The LDDMM norm with L = Id - alpha Lap; alpha (px^2) sets the length scale sqrt(alpha) below
    which the motion is smoothed."""
    v = _velocity_px(rel_vel, shape)
    if kind == 'h1':
        dy = v[:, :, 1:, :-1] - v[:, :, :-1, :-1]
        dx = v[:, :, :-1, 1:] - v[:, :, :-1, :-1]
        return (dy ** 2 + dx ** 2).sum(1)
    c = v[:, :, 1:-1, 1:-1]
    dyy = v[:, :, 2:, 1:-1] - 2 * c + v[:, :, :-2, 1:-1]
    dxx = v[:, :, 1:-1, 2:] - 2 * c + v[:, :, 1:-1, :-2]
    if kind == 'bending':
        dxy = (v[:, :, 2:, 2:] - v[:, :, 2:, :-2] - v[:, :, :-2, 2:] + v[:, :, :-2, :-2]) / 4
        return (dyy ** 2 + 2 * dxy ** 2 + dxx ** 2).sum(1)
    if kind == 'lddmm':
        return ((c - alpha * (dyy + dxx)) ** 2).sum(1)
    raise ValueError(f"Unknown v_reg {kind!r}")
