"""Joint optimisation of the recon x [T, 2, H, W] and the velocity net.

Each epoch: phi_t = ODE flow of the identity grid under v_t over t in [0, 1] (one GroupedSiren
group per frame interval), the losses on (x, phi), one Adam step on both.
"""

import copy
import math
from logging import Logger

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchdiffeq import odeint

from stmr.config import Config
from stmr.data.known_motion import noise_sigma
from stmr.losses.losses import PER_IMAGE_LOSSES, calculate_losses, get_loss_specs
from stmr.losses.recon_reg import get_recon_regularizer
from stmr.metrics.calc_metrics import calculate_metrics
from stmr.state import EvalInputs, Inputs, LossOutputs, ModelOutputs, RegistrationResult
from stmr.utils.logging import log_metrics
from stmr.utils.spatial_transformer import GridSampleTransformer
from stmr.utils.spatial_utils import generate_coord_tensor


class IsotropicField(nn.Module):
    """The velocity net in isotropic coordinates: the ODE state stays in the normalised [-1, 1]
    grid of the transformer, the net sees and returns coordinates scaled by s = span / max(span)
    (the longest axis spans [-1, 1], both axes the same pixel spacing):
    v(x) = net(s * x) / s, i.e. the flow of psi = s * phi under the net itself."""

    def __init__(self, net: nn.Module, phi_shape: list):
        super().__init__()
        self.net = net
        H, W = phi_shape[1:-1]
        span = torch.tensor([H - 1., W - 1.])
        self.register_buffer('s', span / span.max(), persistent=False)

    def forward(self, t, x):
        s = self.s.to(x)
        return self.net(t, x * s) / s


def velocity_field(config: Config, func: nn.Module, phi_shape: list) -> nn.Module:
    """The velocity v(t, x) on normalised coordinates that the ODE integrates (config.vel_coords)."""
    if config.vel_coords == 'isotropic':
        return IsotropicField(func, phi_shape)
    return func


def velocity(field: nn.Module, coord_tensor: torch.Tensor, n_intervals: int) -> torch.Tensor:
    """v_t on the identity grid, [T-1, N, 2] (the net ignores its time argument)."""
    return field(torch.tensor(1.), coord_tensor.expand((n_intervals, -1, -1)))


def _gauss_kernel(sigma: float, dtype, device) -> torch.Tensor:
    r = int(math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=dtype, device=device)
    k = torch.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_smooth(f: torch.Tensor, shape: list, sigma: float) -> torch.Tensor:
    """Gaussian filter (std sigma px, zero padded) of a field [B, H*W, C] on the grid `shape`."""
    H, W = shape[1:-1]
    k = _gauss_kernel(sigma, f.dtype, f.device)
    r = (k.numel() - 1) // 2
    B, _, C = f.shape
    x = f.reshape(B, H, W, C).permute(0, 3, 1, 2).reshape(B * C, 1, H, W)
    x = F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r))
    x = F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))
    return x.reshape(B, C, H, W).permute(0, 2, 3, 1).reshape(B, H * W, C)


class _SobolevGrad(torch.autograd.Function):
    """Identity forward; backward Gaussian-smooths the incoming gradient: the L2 gradient of the
    image term w.r.t. phi becomes the Sobolev (V-) gradient K * grad of LDDMM / metamorphosis,
    so edge information reaches flat regions in one step instead of diffusing pixel by pixel."""

    @staticmethod
    def forward(ctx, phi, shape, sigma):
        ctx.shape, ctx.sigma = shape, sigma
        return phi.view_as(phi)

    @staticmethod
    def backward(ctx, grad):
        return gaussian_smooth(grad, ctx.shape, ctx.sigma), None, None


def sobolev_grad(phi: torch.Tensor, shape: list, sigma: float) -> torch.Tensor:
    """phi, with its gradient Gaussian-smoothed (std sigma px) on the way back; sigma 0 = phi."""
    return _SobolevGrad.apply(phi, shape, sigma) if sigma > 0 and phi.requires_grad else phi


def get_model_outputs(config: Config, func: nn.Module, coord_tensor: torch.Tensor,
                      phi_shape: list, with_vel: bool = False) -> ModelOutputs:
    """phi_t = x + int_0^1 v_t(phi_t(s)) ds from phi_t(0) = x (the identity grid), solved with a
    fixed-step `config.solver` and backpropagated through directly. rel_vel = v_t on the identity
    grid: with gradient if the velocity norm is on (lambda_v > 0), without when only with_vel
    (metrics and visuals), else None."""
    n = config.time_points - 1
    time_points = torch.tensor([0., 1.], device=config.device)
    field = velocity_field(config, func, phi_shape)
    init_value = coord_tensor.expand((n, -1, -1))
    rel_vel = None
    if config.lambda_v > 0:
        rel_vel = velocity(field, coord_tensor, n)
    elif with_vel:
        with torch.no_grad():
            rel_vel = velocity(field, coord_tensor, n)
    abs_phi = odeint(field, init_value, time_points, method=config.solver,
                     options={'step_size': config.step_size})[1]  # [0] is init_value
    # The image term sees phi through sobolev_grad (config.vgrad_sigma); the regularizers do not.
    return ModelOutputs(rel_vel=rel_vel, abs_phi=abs_phi, transformer=GridSampleTransformer(
        sobolev_grad(abs_phi, phi_shape, config.vgrad_sigma), phi_shape))


def get_fixed_motion_outputs(config: Config, inputs: Inputs, eval_inputs: EvalInputs) -> ModelOutputs:
    """Motion held fixed instead of learned: no motion ('identity', control), the known motion of
    the synthetic frames ('gt', oracle), or a saved motion (a path to a .pt holding phi
    [T-1, H*W, 2], bare or under 'phi' as in res.pt: e.g. a motion estimated with
    learn_recon=false, for a two-stage motion-then-recon run)."""
    T = inputs.moving.shape[0]
    coord = generate_coord_tensor(inputs.phi_shape[1:-1], config.device)
    if config.fixed_motion == 'identity':
        abs_phi = coord.expand(T - 1, -1, -1).contiguous()
    elif config.fixed_motion == 'gt':
        if eval_inputs.gt_phi is None:
            raise ValueError("fixed_motion='gt' needs frames with a known motion (set synth_flow)")
        abs_phi = eval_inputs.gt_phi.to(config.device)
    else:
        saved = torch.load(config.fixed_motion, map_location=config.device, weights_only=False)
        abs_phi = saved['phi'] if isinstance(saved, dict) else saved
        if tuple(abs_phi.shape) != (T - 1, coord.shape[0], 2):
            raise ValueError(f"fixed_motion {config.fixed_motion!r} holds phi of shape "
                             f"{tuple(abs_phi.shape)}, need {(T - 1, coord.shape[0], 2)}")
    abs_phi = abs_phi.to(inputs.moving.dtype)
    # The metrics/visuals expect a velocity; for a fixed motion the displacement stands in.
    return ModelOutputs(rel_vel=abs_phi - coord, abs_phi=abs_phi,
                        transformer=GridSampleTransformer(abs_phi, inputs.phi_shape))


def velocity_lr_factor(config: Config, step: int) -> float:
    """Multiplier on config.lr for optimizer step `step` (0-based): cosine from lr to lr_min at
    the last epoch."""
    progress = step / max(1, config.epochs - 1)
    lr = config.lr_min + 0.5 * (config.lr - config.lr_min) * (1 + np.cos(np.pi * progress))
    return lr / config.lr


def registration(config: Config, writer: SummaryWriter, logger: Logger, inputs: Inputs,
                 eval_inputs: EvalInputs, func: nn.Module) -> RegistrationResult:
    moving = inputs.moving
    optimizer = torch.optim.Adam(func.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    if config.learn_recon:
        optimizer.add_param_group({'params': moving, 'lr': config.recon_lr,
                                   'weight_decay': 0., 'eps': config.recon_eps})
    # Only the velocity net (group 0) is scheduled: the recon is in an early-stopping regime
    # where the result tracks recon_lr * epochs, so decaying it would change the recon.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [lambda step: velocity_lr_factor(config, step)]
        + [lambda step: 1.0] * (len(optimizer.param_groups) - 1))
    # Frozen recon (learn_recon=false): no gradient, only the motion losses are computed.
    moving.requires_grad_(config.learn_recon)
    logger.info(f'Recon learned: {config.learn_recon}')

    coord_tensor = generate_coord_tensor(inputs.phi_shape[1:-1], config.device)

    # Fixed motion: built once and reused every epoch; the motion net gets no gradient.
    fixed_outputs = None
    if config.fixed_motion:
        fixed_outputs = get_fixed_motion_outputs(config, inputs, eval_inputs)
        logger.info(f'Motion fixed ({config.fixed_motion!r}), not learned')

    losses_to_calc = get_loss_specs(config)
    if not config.learn_recon:  # sim / recon_reg are constants of the frozen recon: skip them
        losses_to_calc = {k: v for k, v in losses_to_calc.items() if k not in PER_IMAGE_LOSSES}
    recon_regularizer = get_recon_regularizer(config) if 'recon_reg' in losses_to_calc else None
    noise_var = 0.0
    if config.imdiff_debias and 'imdiff' in losses_to_calc:
        noise_var = noise_sigma(moving.detach()).item() ** 2
        logger.info(f'imdiff noise debias: sigma {noise_var ** 0.5:.3e}')
    best_loss = 1e8
    all_metrics = []

    for epoch in range(1, config.epochs + 1):
        metric_epoch = epoch == 1 or epoch % config.metric_cadence == 0 or epoch == config.epochs
        optimizer.zero_grad()

        model_outputs = (fixed_outputs if fixed_outputs is not None
                         else get_model_outputs(config, func, coord_tensor, inputs.phi_shape,
                                                with_vel=metric_epoch))
        loss_sum, loss_outputs = calculate_losses(inputs, model_outputs, coord_tensor,
                                                  losses_to_calc, recon_regularizer, config,
                                                  noise_var)
        loss_sum.backward()

        # Snapshot before optimizer.step() mutates moving/func, so the saved state is exactly
        # the one loss_sum was computed on. Epoch 1 is never kept (the untrained motion).
        if loss_sum <= best_loss and epoch > 1:
            best_loss = loss_sum.detach()
            best_model_out = ModelOutputs(
                model_outputs.rel_vel.detach().clone() if model_outputs.rel_vel is not None else None,
                model_outputs.abs_phi.detach().clone(), None)
            best_loss_out = LossOutputs(
                copy.deepcopy(loss_outputs.losses),
                loss_outputs.moved_imspace.clone() if loss_outputs.moved_imspace is not None else None)
            best_moving = moving.detach().clone()
            best_st_dict = copy.deepcopy(func.state_dict())
            best_epoch = epoch

        velocity_lr = optimizer.param_groups[0]['lr']
        optimizer.step()
        scheduler.step()

        if metric_epoch:
            with torch.no_grad():
                extended_log = config.debug and (epoch % 25 == 0 or epoch == 1)
                metrics, imgs_to_save = calculate_metrics(config, func, inputs, eval_inputs,
                                                          model_outputs, loss_outputs, extended_log)
                log_metrics(config, metrics, writer, epoch, imgs_to_save)
                writer.add_scalar('optim/velocity lr', velocity_lr, epoch)
                # Per-frame sums on CPU only: keeping the per-pixel GPU maps leaks GPU memory
                # linearly in epochs. The summary pdf only uses per-frame sums.
                slim_losses = {name: {**{k: v for k, v in d.items() if k != 'loss'},
                                      'loss': (d['loss'].sum(dim=tuple(range(1, d['loss'].dim())))
                                               if d['loss'].dim() > 1 else d['loss']).cpu()}
                               for name, d in loss_outputs.losses.items()}
                all_metrics.append({'epoch': epoch, 'metrics': copy.deepcopy(metrics),
                                    'losses': slim_losses})

        if epoch == 1 or epoch % config.log_cadence == 0:
            log_msg = f'Epoch {epoch:4d}/{config.epochs}, Losses '
            for loss_type, loss_dict in loss_outputs.losses.items():
                log_msg += f"{loss_type}  {loss_dict['lambda'] * loss_dict['mean']:.5f}     "
            logger.info(log_msg)

    if best_model_out.rel_vel is None:  # not a metric epoch: rebuild v from the best weights
        best_func = copy.deepcopy(func)
        best_func.load_state_dict(best_st_dict)
        with torch.no_grad():
            best_model_out.rel_vel = velocity(velocity_field(config, best_func, inputs.phi_shape),
                                              coord_tensor, config.time_points - 1)

    return RegistrationResult(model_outputs=best_model_out, loss_outputs=best_loss_out,
                              best_moving=best_moving, st_dict=best_st_dict, epoch=best_epoch,
                              all_metrics=all_metrics)
