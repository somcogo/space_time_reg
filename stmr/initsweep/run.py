"""Run the initial reconstruction (nmAPG) alone, with full logging and figures.

Reuses the pipeline's own data path (``prepare_data``) and its logging components
(``InitTBLogger``, ``log_metrics``, ``plot_loss_curves``, ``generate_tb_gifs``) so nothing here
is sweep-specific beyond the orchestration -- the same logging lands in a full run once
``prepare_inputs(config, logger, writer)`` is given a writer.
"""

from __future__ import annotations

import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from stmr.config import Config
from stmr.data.data_load import fold_slices, prepare_data, unfold_slices
from stmr.data.fft_utils import SenseFT
from stmr.data.recon_init import init_using_nmAPG
from stmr.metrics.init_logger import InitTBLogger
from stmr.metrics.init_metrics import init_quality_metrics, init_scalar_metrics
from stmr.utils.logging import get_logger
from stmr.utils.seed import set_seed
from stmr.viz.post_run import generate_tb_gifs

from .figures import make_init_figures


def run_init(config: Config) -> dict:
    """Solve the init for one config; write res.pt + figures + gifs; return a summary row."""
    config.log_path = os.path.join(config.log_path, config.exp_name)
    os.makedirs(config.log_path, exist_ok=True)
    logger = get_logger(config.log_level)
    logger.info(f"init run: {config.exp_name} "
                f"(lambda_recon={config.lambda_recon}, recon_scale={config.recon_scale})")
    writer = SummaryWriter(os.path.join(config.log_path, "tensorboard"))

    # As pipeline.run, so the k-space / init noise (and an init='rand' start) match a full run's.
    set_seed(config.seed)
    data = prepare_data(config)
    # The init is a 2D solve per (frame, slice): fold the slices into the batch, exactly as
    # prepare_inputs does, so this runner solves the same problem as the pipeline.
    n_slices = data.fixed.shape[2]
    fixed, gt_im = fold_slices(data.fixed), fold_slices(data.gt_im)
    mask = fold_slices(data.kspace_mask).to(config.device)
    maps = fold_slices(data.full_forw.maps).to(fixed)
    # nmAPG subsets the batch as frames converge, so the mask and the coil maps ride along inside
    # y (see prepare_inputs for the same packing).
    packed = torch.cat([fixed, mask.to(fixed), maps], dim=1)
    forw = SenseFT(maps)   # the folded batch's unmasked operator, for the k-space metrics

    # save_visuals=False (sweeps): no TB image grids, figures, gifs or heavy res.pt tensors
    cb = InitTBLogger(writer, gt_im, mask, fixed, config,
                      log_every=config.log_cadence, log_images=config.save_visuals, forw=forw)
    t0 = time.time()
    # detached as in prepare_inputs: init is an nn.Parameter, and nmAPG's in-place iterate
    # updates would otherwise grow an autograd graph every iteration.
    recon, _ = init_using_nmAPG(config, fold_slices(data.init).detach(), packed, data.full_forw,
                                data.full_adj, logger, callback=cb)
    wall = time.time() - t0
    logger.info(f"init solved in {wall:.1f}s over {len(cb.steps)} logged iterations")

    # final metrics (full quality set, regardless of the logging cadence)
    with torch.no_grad():
        final = init_scalar_metrics(recon.detach(), {"data_fit": cb.history["energy/data_fit"][-1],
                                                     "reg": cb.history["energy/reg"][-1],
                                                     "res": cb.history["conv/residual"][-1],
                                                     "L": cb.history["conv/L"][-1],
                                                     "n_active": cb.history["conv/n_active"][-1]},
                                    fixed, mask, forw)
        # unfolded [T, 2, D, H, W], so the official SSIM picks frames 0-2 also when D > 1
        final.update(init_quality_metrics(unfold_slices(recon.detach(), n_slices), data.gt_im))

    # res.pt keeps the pipeline's [T, 2, D, H, W] layout. Without save_visuals only the recon and
    # mask (init / gt_im / fixed are rebuilt from the config by prepare_data).
    heavy = ({"init": data.init.detach().cpu(), "gt_im": data.gt_im.detach().cpu(),
              "fixed": data.fixed.detach().cpu()} if config.save_visuals else {})
    torch.save({
        "recon": unfold_slices(recon.detach(), n_slices).cpu(), **heavy,
        "mask": data.kspace_mask[:, :2].detach().cpu(),   # the same for every coil
        "history": cb.history, "steps": cb.steps, "final": final,
        "wall_time": wall, "config": config.to_dict(),
    }, os.path.join(config.log_path, "res.pt"))

    if config.save_visuals:
        make_init_figures(cb.history, cb.steps, recon.detach(), gt_im, fixed, mask,
                          os.path.join(config.log_path, "figs"))
        try:
            generate_tb_gifs(config.log_path, os.path.join(config.log_path, "gifs"), logger=logger)
        except Exception:
            logger.exception("tb gif generation failed (non-fatal)")

    row = {"exp_name": config.exp_name, "lambda_recon": config.lambda_recon,
           "recon_scale": config.recon_scale, "iters": len(cb.steps), "wall_time": wall}
    row.update({k: float(v) for k, v in final.items()})
    return row
