"""Joint optimisation of the recon x [T, 2, H, W] and the velocity net.

Each epoch: phi_t = ODE flow of the identity grid under v_t over t in [0, 1] (one GroupedSiren
group per frame interval), the losses on (x, phi), one Adam step on both.
"""

import copy
from logging import Logger

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchdiffeq import odeint

from stmr.config import Config
from stmr.losses.losses import calculate_losses, get_loss_specs
from stmr.losses.recon_reg import get_recon_regularizer
from stmr.metrics.calc_metrics import calculate_metrics
from stmr.state import EvalInputs, Inputs, LossOutputs, ModelOutputs, RegistrationResult
from stmr.utils.logging import log_metrics
from stmr.utils.spatial_transformer import GridSampleTransformer
from stmr.utils.spatial_utils import generate_coord_tensor


def velocity(func: nn.Module, coord_tensor: torch.Tensor, n_intervals: int) -> torch.Tensor:
    """v_t on the identity grid, [T-1, N, 2] (the net ignores its time argument)."""
    return func(torch.tensor(1.), coord_tensor.expand((n_intervals, -1, -1)))


def get_model_outputs(config: Config, func: nn.Module, coord_tensor: torch.Tensor,
                      phi_shape: list, with_vel: bool = False) -> ModelOutputs:
    """phi_t = x + int_0^1 v_t(phi_t(s)) ds from phi_t(0) = x (the identity grid), solved with a
    fixed-step `config.solver` and backpropagated through directly. with_vel: also v_t on the
    identity grid (no grad; for metrics and visuals)."""
    n = config.time_points - 1
    time_points = torch.tensor([0., 1.], device=config.device)
    init_value = coord_tensor.expand((n, -1, -1))
    rel_vel = None
    if with_vel:
        with torch.no_grad():
            rel_vel = velocity(func, coord_tensor, n)
    abs_phi = odeint(func, init_value, time_points, method=config.solver,
                     options={'step_size': config.step_size})[1]  # [0] is init_value
    return ModelOutputs(rel_vel=rel_vel, abs_phi=abs_phi,
                        transformer=GridSampleTransformer(abs_phi, phi_shape))


def get_fixed_motion_outputs(config: Config, inputs: Inputs, eval_inputs: EvalInputs) -> ModelOutputs:
    """Motion held fixed instead of learned (controls): no motion ('identity') or the known
    motion of the synthetic frames ('gt')."""
    T = inputs.moving.shape[0]
    coord = generate_coord_tensor(inputs.phi_shape[1:-1], config.device)
    if config.fixed_motion == 'identity':
        abs_phi = coord.expand(T - 1, -1, -1).contiguous()
    elif config.fixed_motion == 'gt':
        if eval_inputs.gt_phi is None:
            raise ValueError("fixed_motion='gt' needs frames with a known motion (set synth_flow)")
        abs_phi = eval_inputs.gt_phi.to(config.device)
    else:
        raise ValueError(f"Unknown fixed_motion {config.fixed_motion!r}")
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
    optimizer.add_param_group({'params': moving, 'lr': config.recon_lr,
                               'weight_decay': 0., 'eps': config.recon_eps})
    # Only the velocity net (group 0) is scheduled: the recon is in an early-stopping regime
    # where the result tracks recon_lr * epochs, so decaying it would change the recon.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, [lambda step: velocity_lr_factor(config, step), lambda step: 1.0])
    moving.requires_grad_(True)

    coord_tensor = generate_coord_tensor(inputs.phi_shape[1:-1], config.device)

    # Fixed motion: built once and reused every epoch; the motion net gets no gradient.
    fixed_outputs = None
    if config.fixed_motion:
        fixed_outputs = get_fixed_motion_outputs(config, inputs, eval_inputs)
        logger.info(f'Motion fixed ({config.fixed_motion!r}), not learned')

    losses_to_calc = get_loss_specs(config)
    recon_regularizer = get_recon_regularizer(config) if 'recon_reg' in losses_to_calc else None
    best_loss = 1e8
    all_metrics = []

    for epoch in range(1, config.epochs + 1):
        metric_epoch = epoch == 1 or epoch % config.metric_cadence == 0 or epoch == config.epochs
        optimizer.zero_grad()

        model_outputs = (fixed_outputs if fixed_outputs is not None
                         else get_model_outputs(config, func, coord_tensor, inputs.phi_shape,
                                                with_vel=metric_epoch))
        loss_sum, loss_outputs = calculate_losses(inputs, model_outputs, coord_tensor,
                                                  losses_to_calc, recon_regularizer)
        loss_sum.backward()

        # Snapshot before optimizer.step() mutates moving/func, so the saved state is exactly
        # the one loss_sum was computed on. Epoch 1 is never kept (the untrained motion).
        if loss_sum <= best_loss and epoch > 1:
            best_loss = loss_sum.detach()
            best_model_out = ModelOutputs(
                model_outputs.rel_vel.clone() if model_outputs.rel_vel is not None else None,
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
            best_model_out.rel_vel = velocity(best_func, coord_tensor, config.time_points - 1)

    return RegistrationResult(model_outputs=best_model_out, loss_outputs=best_loss_out,
                              best_moving=best_moving, st_dict=best_st_dict, epoch=best_epoch,
                              all_metrics=all_metrics)
