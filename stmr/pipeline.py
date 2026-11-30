"""End-to-end pipeline: data -> nmAPG init -> joint recon + motion -> eval -> save."""

import os

import torch
from torch.utils.tensorboard import SummaryWriter

from stmr.config import Config
from stmr.data.data_load import prepare_inputs
from stmr.eval import evaluate
from stmr.metrics.calc_metrics import calc_init_metrics
from stmr.models.siren import build_velocity_net
from stmr.registration import registration
from stmr.utils.log_and_save import save_init_results, save_results
from stmr.utils.logging import get_logger, log_metrics
from stmr.utils.seed import set_seed


def run(config: Config):
    torch.set_num_threads(8)
    set_seed(config.seed)

    config.log_path = os.path.join(config.log_path, config.exp_name)
    os.makedirs(config.log_path, exist_ok=True)

    logger = get_logger(config.log_level)
    logger.info(f"Starting experiment with name {config.exp_name}")
    writer = SummaryWriter(os.path.join(config.log_path, "tensorboard"))

    inputs, eval_inputs = prepare_inputs(config, logger)
    init_metrics, init_imgs = calc_init_metrics(inputs, eval_inputs)
    log_metrics(config, init_metrics, writer, 0, init_imgs if config.save_visuals else None,
                last_val=True)
    for k in ('cmr evals official/ssim', 'zero-filled official/ssim',
              'cmr evals official/psnr', 'zero-filled official/psnr',
              'cmr evals all/cropped psnr', 'zero-filled all/cropped psnr'):
        logger.info(f"init: {k:<30} {init_metrics[k]:.4f}")
    if config.init_only:
        save_init_results(config, inputs, eval_inputs, init_metrics)
        writer.close()
        return None

    func = build_velocity_net(config).to(config.device)
    output = registration(config, writer, logger, inputs, eval_inputs, func)
    imgs_to_save = evaluate(config, writer, logger, output, inputs, eval_inputs)
    save_results(config, output, inputs, eval_inputs, imgs_to_save)
    writer.close()
    return output
