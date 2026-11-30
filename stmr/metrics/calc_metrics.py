"""Metrics (scalars) and TensorBoard image grids, at the start (zero-filled + nmAPG init) and on
the metric epochs of the joint stage."""

import torch
from torch import nn

from stmr.data.fft_utils import fft2c
from stmr.metrics.metric_utils import (
    add_cmr_eval_metrics,
    add_gt_error,
    add_losses,
    add_velocity_norms,
)
from stmr.metrics.motion_metrics import endpoint_error, fold_stats, warp_residual
from stmr.metrics.prep_visuals import (
    prep_flow_vis,
    prep_grid_def_vis,
    prep_image_space_comp,
    prep_map_vis,
    prep_moved_img_vis,
    prep_recon,
    prep_sim_meas_vis,
    prep_vel_vis,
)
from stmr.utils.spatial_utils import generate_coord_tensor


def dc_metrics(x: torch.Tensor, fixed: torch.Tensor, mask: torch.Tensor, gt_im: torch.Tensor,
               prefix: str = 'dc') -> dict:
    """Data consistency of x [T, 2, H, W] against the measurements, and how well it recovers the
    k-space that was NOT measured:
      measured residual    ||M F x - y||^2 / ||y||^2           (0 = fits the data exactly)
      unmeasured energy    ||(1-M) F x||^2 / ||(1-M) F gt||^2  (what x puts in the missing rows,
                                                              relative to the truth; zero-filled 0)
      unmeasured error     ||(1-M)(F x - F gt)||^2 / ||(1-M) F gt||^2
                                                             (zero-filled = 1, < 1 = the missing
                                                              k-space is partly recovered)
    The unmeasured ones are skipped for a fully sampled mask."""
    m = mask.to(x)
    kx, kgt = fft2c(x), fft2c(gt_im.to(x))
    out = {f'{prefix}/measured residual': (((m * kx - fixed) ** 2).sum() / (fixed ** 2).sum()).item()}
    missing = (((1 - m) * kgt) ** 2).sum()
    if missing > 0:
        out[f'{prefix}/unmeasured energy'] = ((((1 - m) * kx) ** 2).sum() / missing).item()
        out[f'{prefix}/unmeasured error'] = ((((1 - m) * (kx - kgt)) ** 2).sum() / missing).item()
    return out


def calc_init_metrics(inputs, eval_inputs) -> tuple[dict, dict]:
    """Logged at step 0: the init under the same tags as the joint stage's recon (so the curves
    start at the init), and the zero-filled baseline under 'zero-filled *'."""
    gt, mask = eval_inputs.gt_im, inputs.forward.mask
    metrics = add_cmr_eval_metrics(eval_inputs.init_recon, gt, {})
    add_cmr_eval_metrics(eval_inputs.zero_filled, gt, metrics, prefix='zero-filled')
    metrics.update(dc_metrics(eval_inputs.init_recon, inputs.fixed, mask, gt))
    metrics.update(dc_metrics(eval_inputs.zero_filled, inputs.fixed, mask, gt, prefix='zero-filled dc'))
    imgs = {'imgs/init_recon': prep_recon(eval_inputs.init_recon),
            'imgs/zero_filled': prep_recon(eval_inputs.zero_filled)}
    return metrics, imgs


def motion_metrics(moving: torch.Tensor, eval_inputs, abs_phi: torch.Tensor) -> dict:
    H, W = moving.shape[-2:]
    phi = abs_phi.detach()
    out = {f'motion/{k}': v for k, v in fold_stats(phi, H, W).items()}
    out.update({f'motion/recon {k}': v for k, v in warp_residual(moving.detach(), phi).items()})
    out.update({f'motion/gt {k}': v for k, v in warp_residual(eval_inputs.gt_im, phi).items()})
    if eval_inputs.gt_phi is not None:
        epe = endpoint_error(phi, eval_inputs.gt_phi, eval_inputs.gt_im)
        out.update({f'known motion/{k}': v for k, v in epe.items()})
    return out


def calculate_metrics(config, func: nn.Module, inputs, eval_inputs, model_outputs, loss_outputs,
                      extended_log: bool = False) -> tuple[dict, dict | None]:
    losses = loss_outputs.losses
    moving = inputs.moving.detach()
    gt_im = eval_inputs.gt_im
    H, W = moving.shape[-2:]

    metrics = add_losses(losses, {})
    add_cmr_eval_metrics(moving, gt_im, metrics)
    add_gt_error(moving.cpu(), gt_im, eval_inputs.init_recon, metrics)
    metrics.update(dc_metrics(moving, inputs.fixed, inputs.forward.mask, gt_im))
    metrics.update(motion_metrics(moving, eval_inputs, model_outputs.abs_phi))

    rel_vel = None
    if model_outputs.rel_vel is not None:
        rel_vel = model_outputs.rel_vel.detach().cpu().reshape(-1, H, W, 2)
        add_velocity_norms(rel_vel, metrics)

    if not extended_log:
        return metrics, None

    if func is not None and next(func.parameters()).grad is not None:
        grads = torch.stack([p.grad.norm() for p in func.parameters()])
        metrics['grad_stats/mean_grad'] = grads.mean()
        metrics['grad_stats/max_grad'] = grads.max()
    abs_phi = model_outputs.abs_phi.detach().cpu()
    rel_phi = (abs_phi - generate_coord_tensor((H, W), 'cpu')).reshape(-1, H, W, 2)
    imgs = {
        'flows/flow': prep_flow_vis(rel_phi),
        'grid_deform/grid_def_last_step': prep_grid_def_vis(abs_phi.reshape(-1, H, W, 2)[-1]),
        'imgs/comp_imspace': prep_image_space_comp(moving, gt_im),
    }
    if loss_outputs.moved_imspace is not None:  # only the imdiff loss warps an image
        reg_last, reg_all, reg_imspace, moving_im = prep_moved_img_vis(loss_outputs.moved_imspace, moving)
        imgs.update({'imgs/reg_last': reg_last, 'imgs/reg_all': reg_all,
                     'imgs/reg_imspace': reg_imspace, 'imgs/moving': moving_im})
    if 'sim' in losses:  # not computed with a frozen recon
        imgs['energies/sim_loss'], imgs['energies/log_sim_loss'] = prep_sim_meas_vis(
            losses['sim']['loss'].cpu())
    if 'imdiff' in losses:
        imgs['energies/im_diff_loss'] = prep_map_vis(losses['imdiff']['loss'].cpu())
    if 'grad_phi' in losses:
        imgs['vel_J_det/grad_phi'] = prep_map_vis(losses['grad_phi']['loss'].cpu())
    if rel_vel is not None:
        imgs['flows/vel_col'], imgs['flows/vel_norm'] = prep_vel_vis(rel_vel)
    return metrics, imgs
