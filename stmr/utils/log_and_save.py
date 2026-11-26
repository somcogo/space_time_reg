import os

import numpy as np
import torch
from PIL import Image

from stmr.state import EvalInputs, Inputs, RegistrationResult


def _scalars(metrics: dict) -> dict:
    return {k: float(v) for k, v in metrics.items() if np.ndim(v) == 0}


def _common(config, inputs: Inputs, eval_inputs: EvalInputs) -> dict:
    return {
        'config': config.to_dict(),
        'recon_init': eval_inputs.init_recon.detach().cpu(),
        'zero_filled': eval_inputs.zero_filled.detach().cpu(),
        'gt_im': eval_inputs.gt_im.detach().cpu(),
        'gt_phi': eval_inputs.gt_phi.detach().cpu() if eval_inputs.gt_phi is not None else None,
        'fixed': inputs.fixed.detach().cpu(),
        'mask': inputs.forward.mask.detach().cpu(),  # [T, 2, H, W] bool
        'phi_shape': inputs.phi_shape,                # [-1, H, W, 2]
    }


def save_init_results(config, inputs: Inputs, eval_inputs: EvalInputs, metrics: dict) -> None:
    torch.save({**_common(config, inputs, eval_inputs), 'metrics': _scalars(metrics)},
               os.path.join(config.log_path, 'res.pt'))


def save_results(config, output: RegistrationResult, inputs: Inputs, eval_inputs: EvalInputs,
                 final: dict) -> None:
    mo = output.model_outputs
    moved = output.loss_outputs.moved_imspace
    torch.save({
        **_common(config, inputs, eval_inputs),
        'phi': mo.abs_phi.detach().cpu(),
        'vel': mo.rel_vel.detach().cpu() if mo.rel_vel is not None else None,
        'st_dict': output.st_dict,
        'epoch': output.epoch,
        'moving': output.best_moving.detach().cpu(),
        'moved_img_space': moved.detach().cpu() if moved is not None else None,
        'final_metrics': _scalars(final['metrics']),
        # scalar metrics every metric_cadence epochs, readable without TensorBoard
        'metric_curve': [{'epoch': m['epoch'], **_scalars(m['metrics'])} for m in output.all_metrics],
        'peak_mem_gb': (torch.cuda.max_memory_allocated(config.device) / 2**30
                        if str(config.device).startswith('cuda') else None),
    }, os.path.join(config.log_path, 'res.pt'))
    if config.debug:
        torch.save(output.all_metrics, os.path.join(config.log_path, 'metrics.pt'))
    if final['images']:
        img_dir = os.path.join(config.log_path, 'imgs')
        os.makedirs(img_dir, exist_ok=True)
        for k, v in final['images'].items():
            Image.fromarray(v.numpy()).save(os.path.join(img_dir, f"{k.split('/')[1]}.png"))
