"""The joint-stage losses. Images [T, 2, H, W], k-space [T, 2, H, W], phi [T-1, H*W, 2].

  sim       0.5 * |M F x_t - y_t|^2                     k-space data consistency
  recon_reg R(Re x_t) + R(Im x_t)                       CRR prior (as in the nmAPG init)
  imdiff    (|x_{t+1}| - |warp(x_t, phi_t)|)^2          image-space temporal consistency
            (r^2 for imdiff_penalty 'l2'; 'charbonnier' 2 eps^2 (sqrt(1 + (r/eps)^2) - 1));
            with motion_data 'kspace': |M_{t+1} F warp(x_t) - y_{t+1}|^2 per measured sample
  grad_phi  ||D phi_t - Id||_F, in pixel units          deformation smoothness
  vnorm     ||v_t||_V^2, in pixel units                 velocity norm (config.v_reg)

sim + recon_reg are the nmAPG init's energy: summed over the pixels of each frame as there (so
lambda_recon means the same in the init and here), then averaged over the T frames. The motion
terms are per-pixel means.
"""

import time

import torch

from stmr.data.data_utils import acs_rows, complex_abs
from stmr.data.fft_utils import fft2c, ifft2c
from stmr.losses.grad_calc import get_Jacobian
from stmr.losses.recon_reg import reg_energy
from stmr.state import Inputs, LossOutputs, ModelOutputs
from stmr.utils.spatial_transformer import GridSampleTransformer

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
        elif loss_name == 'imdiff' and getattr(config, 'motion_data', 'image') == 'kspace':
            l, moved_im = kspace_diff_loss(inputs, model_outputs,
                                           getattr(config, 'kspace_phase', 'none'),
                                           getattr(config, 'acs_lines', 24))
        elif loss_name == 'imdiff' and getattr(config, 'motion_data', 'image') == 'hybrid':
            l, moved_im = hybrid_diff_loss(inputs, model_outputs,
                                           getattr(config, 'kspace_phase', 'none'),
                                           getattr(config, 'acs_lines', 24))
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


def _cmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Complex product of [B, 2, ...] real-channel tensors."""
    return torch.stack([a[:, 0] * b[:, 0] - a[:, 1] * b[:, 1],
                        a[:, 0] * b[:, 1] + a[:, 1] * b[:, 0]], 1)


def _conj(a: torch.Tensor) -> torch.Tensor:
    return torch.stack([a[:, 0], -a[:, 1]], 1)


def acs_phase(kspace: torch.Tensor, acs_lines: int, eps: float = 1e-3) -> torch.Tensor:
    """Unit-modulus low-resolution phase map of every frame, [T, 2, H, W], from its `acs_lines`
    centre k-space rows (Hann-windowed; measured in every frame by the 'st' and 'full' masks):
    z_lo / (|z_lo| + eps * max |z_lo|). Uses only the measurements."""
    H = kspace.shape[-2]
    rows = sorted(acs_rows(H, acs_lines))
    win = torch.zeros(H, dtype=kspace.dtype, device=kspace.device)
    win[rows] = torch.hann_window(len(rows) + 2, periodic=False, dtype=kspace.dtype,
                                  device=kspace.device)[1:-1]
    lo = ifft2c(kspace * win.view(1, 1, H, 1))
    mag = complex_abs(lo, eps=0.)
    return lo / (mag + eps * mag.amax(dim=(1, 2, 3), keepdim=True))


def kspace_diff_loss(inputs: Inputs, model_outputs: ModelOutputs, phase: str = 'none',
                     acs_lines: int = 24):
    """|M_{t+1} F warp(x_t) - y_{t+1}|^2 summed over the complex channels, divided by the
    measured fraction of frame t+1's k-space, [T-1, 1, H, W] (zero off the mask): its mean is
    the squared residual per measured sample, which for white errors matches the per-pixel
    complex image residual (Parseval), so lambda_rl2 keeps the imdiff scale. Frame t+1 enters
    only through its measurements. Returns the warped magnitudes for visuals.

    phase 'acs': frames are compared after aligning their phase, p_{t+1} warp(conj(p_t) x_t),
    p_t = acs_phase of frame t's measurements (real cine frames change phase between frames,
    globally by up to 180 deg; the image imdiff, on magnitudes, never sees this).
    phase 'recon': only magnitudes cross frames, p_{t+1} warp(|x_t|), with p_{t+1} the
    full-resolution phase of frame t+1's current recon (detached): no phase has to match
    between frames; frame t+1's recon enters only through its phase."""
    x_prev = inputs.moving[:-1]
    p = None
    if phase == 'acs':
        p = acs_phase(inputs.fixed, acs_lines)
        x_prev = _cmul(x_prev, _conj(p[:-1]))
        moved = model_outputs.transformer.apply(x_prev)
    elif phase == 'recon':
        nxt = inputs.moving[1:].detach()
        p = nxt / complex_abs(nxt, eps=1e-12)
        moved = model_outputs.transformer.apply(complex_abs(x_prev, eps=1e-8))
    elif phase == 'none':
        moved = model_outputs.transformer.apply(x_prev)
    else:
        raise ValueError(f"Unknown kspace phase {phase!r}")
    if phase == 'acs':
        moved = _cmul(moved, p[1:])
    elif phase == 'recon':
        moved = moved * p                                             # real magnitude x unit phase
    mask = inputs.forward.mask[1:].to(moved.dtype)
    r = fft2c(moved) * mask - inputs.fixed[1:]
    frac = mask.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12)
    loss = r.pow(2).sum(1, keepdim=True) / frac
    return loss, complex_abs(moved, eps=1e-8).detach().cpu()


def hybrid_diff_loss(inputs: Inputs, model_outputs: ModelOutputs, phase: str = 'none',
                     acs_lines: int = 24):
    """kspace_diff_loss with the recon detached (its gradient reaches only phi) plus the image
    imdiff (l2) with phi detached (its gradient reaches only the recon), [T-1, 1, H, W]: the
    motion is fitted to the next frame's measurements, the recon is coupled through magnitudes
    as by the default imdiff. Returns the warped magnitudes (image part) for visuals."""
    frozen_x = Inputs(moving=inputs.moving.detach(), fixed=inputs.fixed, forward=inputs.forward,
                      phi_shape=inputs.phi_shape)
    l_k, _ = kspace_diff_loss(frozen_x, model_outputs, phase, acs_lines)
    phi = model_outputs.abs_phi.detach()
    frozen_phi = ModelOutputs(rel_vel=None, abs_phi=phi,
                              transformer=GridSampleTransformer(phi, inputs.phi_shape))
    l_i, moved_im = im_space_l2_loss(inputs, frozen_phi)
    return l_k + l_i, moved_im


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
