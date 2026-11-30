from logging import Logger

import torch
from torch.utils.tensorboard import SummaryWriter

from stmr.metrics.calc_metrics import calculate_metrics
from stmr.metrics.visualisation import prep_vis_summary_pdf
from stmr.state import EvalInputs, Inputs, RegistrationResult
from stmr.utils.logging import log_metrics

# Logged at the end of the run, for the best-epoch state.
SUMMARY_KEYS = ('cmr evals official/ssim', 'cmr evals official/psnr', 'cmr evals all/cropped psnr',
                'cmr evals all/full psnr',
                'dc/measured residual', 'dc/unmeasured error', 'motion/detJ_min',
                'motion/fold_frac', 'motion/recon warp_residual_ratio_crop',
                'motion/gt warp_residual_ratio_crop', 'known motion/epe_crop',
                'known motion/gt_motion_crop', 'known motion/epe_rel_crop')


def evaluate(config, writer: SummaryWriter, logger: Logger, output: RegistrationResult,
             inputs: Inputs, eval_inputs: EvalInputs) -> dict:
    """Metrics and images of the best-epoch state; summary pdfs. Returns the final metrics and
    images as {'metrics': ..., 'images': ...}."""
    with torch.no_grad():
        # inputs.moving is the live recon parameter, mutated by the final optimizer step after
        # the best snapshot was taken: evaluate the best-epoch recon instead.
        best_inputs = Inputs(output.best_moving, inputs.fixed, inputs.forward, inputs.phi_shape)
        metrics, imgs = calculate_metrics(config, None, best_inputs, eval_inputs,
                                          output.model_outputs, output.loss_outputs,
                                          extended_log=config.save_visuals)
    log_metrics(config, {f'final/{k}': v for k, v in metrics.items()}, writer, output.epoch,
                imgs, last_val=True)
    logger.info(f'Best epoch {output.epoch}:')
    for k in SUMMARY_KEYS:
        if k in metrics:
            logger.info(f'  {k:<40} {float(metrics[k]):.5f}')
    if config.save_visuals:
        prep_vis_summary_pdf(config, eval_inputs.gt_im, eval_inputs.init_recon, output.best_moving,
                             output.model_outputs.abs_phi, output.model_outputs.rel_vel,
                             output.all_metrics)
    return {'metrics': metrics, 'images': imgs}
