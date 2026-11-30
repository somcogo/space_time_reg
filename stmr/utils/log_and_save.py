import os

import numpy as np
import torch
from PIL import Image

from stmr.state import EvalInputs, Inputs, RegistrationResult


def _scalars(metrics: dict) -> dict:
    return {k: float(v) for k, v in metrics.items() if np.ndim(v) == 0}


def _cpu(t):
    return t.detach().cpu() if t is not None else None


def _common(config, inputs: Inputs, eval_inputs: EvalInputs) -> dict:
    """The run's inputs: reproducible from the config, so saved only with save_res='full'."""
    return {
        'recon_init': _cpu(eval_inputs.init_recon),
        'zero_filled': _cpu(eval_inputs.zero_filled),
        'gt_im': _cpu(eval_inputs.gt_im),
        'gt_phi': _cpu(eval_inputs.gt_phi),
        'fixed': _cpu(inputs.fixed),
        'mask': _cpu(inputs.forward.mask),  # [T, 2, H, W] bool
    }


def init_res(config, inputs: Inputs, eval_inputs: EvalInputs, metrics: dict) -> dict:
    res = {'config': config.to_dict(), 'save_res': config.save_res,
           'phi_shape': inputs.phi_shape,  # [-1, H, W, 2]
           'recon_init': _cpu(eval_inputs.init_recon),  # an init_only run's result
           'metrics': _scalars(metrics)}
    if config.save_res == 'full':
        res.update(_common(config, inputs, eval_inputs))
    return res


def final_res(config, output: RegistrationResult, inputs: Inputs, eval_inputs: EvalInputs,
              final: dict) -> dict:
    mo = output.model_outputs
    res = {
        'config': config.to_dict(), 'save_res': config.save_res,
        'phi_shape': inputs.phi_shape,  # [-1, H, W, 2]
        'phi': _cpu(mo.abs_phi),
        'st_dict': output.st_dict,
        'epoch': output.epoch,
        'moving': _cpu(output.best_moving),
        'final_metrics': _scalars(final['metrics']),
        # scalar metrics every metric_cadence epochs, readable without TensorBoard
        'metric_curve': [{'epoch': m['epoch'], **_scalars(m['metrics'])} for m in output.all_metrics],
        'peak_mem_gb': (torch.cuda.max_memory_allocated(config.device) / 2**30
                        if str(config.device).startswith('cuda') else None),
    }
    if config.save_res == 'full':
        res.update(_common(config, inputs, eval_inputs))
        res['vel'] = _cpu(mo.rel_vel)
        res['moved_img_space'] = _cpu(output.loss_outputs.moved_imspace)
    return res


def save_init_results(config, inputs: Inputs, eval_inputs: EvalInputs, metrics: dict) -> None:
    torch.save(init_res(config, inputs, eval_inputs, metrics),
               os.path.join(config.log_path, 'res.pt'))


def save_results(config, output: RegistrationResult, inputs: Inputs, eval_inputs: EvalInputs,
                 final: dict) -> None:
    torch.save(final_res(config, output, inputs, eval_inputs, final),
               os.path.join(config.log_path, 'res.pt'))
    if config.debug:
        torch.save(output.all_metrics, os.path.join(config.log_path, 'metrics.pt'))
    if final['images']:
        img_dir = os.path.join(config.log_path, 'imgs')
        os.makedirs(img_dir, exist_ok=True)
        for k, v in final['images'].items():
            Image.fromarray(v.numpy()).save(os.path.join(img_dir, f"{k.split('/')[1]}.png"))
