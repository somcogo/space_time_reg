"""The initial per-frame reconstruction: nmAPG on

    E(x) = lambda_st * 0.5 * ||M F x - y||^2 + lambda_recon * (R(Re x) + R(Im x))

for every frame independently, with the closed-form gradient
    grad E = lambda_st * F^H M (M F x - y) + lambda_recon * grad R.
R is the pretrained CRR, applied to the real and the imaginary channel as two separate images.
"""

import logging
import time

import torch
from torch import nn

from stmr.data.fft_utils import fft2c, ifft2c
from stmr.data.nmapg import nmAPG
from stmr.losses.recon_reg import get_recon_regularizer


def pack_measurements(kdata: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """y = [k-space | mask], [T, 4, H, W]. nmAPG drops converged frames by indexing x[idx] and
    y[idx] (never the operator), so each frame's mask travels with its measurements."""
    return torch.cat([kdata, mask.to(kdata)], dim=1)


def unpack_measurements(y_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return y_in.chunk(2, dim=1)


def get_functions(config, regularizer: nn.Module):
    """data_fit, reg_eval, energy, energy_grad, energy_and_grad of E, each per frame [B]."""

    def data_fit(val: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
        kdata, mask = unpack_measurements(y_in)
        diff = mask * fft2c(val) - kdata
        return 0.5 * (diff ** 2).sum((1, 2, 3))

    def reg_eval(val: torch.Tensor) -> torch.Tensor:
        # [B, 2, H, W] -> [2B, 1, H, W]: real and imaginary channel as two images
        reg = regularizer.g(val.flatten(0, 1).unsqueeze(1))
        return config.lambda_recon * reg.reshape(val.shape[0], -1).sum(1)

    def energy(val: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return (config.lambda_st * data_fit(val, y_in) + reg_eval(val)).reshape(-1)

    def energy_and_grad(val: torch.Tensor, y_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # One forward-operator call and one regularizer pass give both. The energy is assembled
        # in the same order as energy(), so nmAPG's line search compares identical values.
        with torch.no_grad():
            kdata, mask = unpack_measurements(y_in)
            diff = mask * fft2c(val) - kdata
            df = 0.5 * (diff ** 2).sum((1, 2, 3))
            reg, reg_grad = regularizer.grad(val.flatten(0, 1).unsqueeze(1), get_energy=True)
            reg = (config.lambda_recon * reg).reshape(val.shape[0], -1).sum(1)
            fun = config.lambda_st * df.reshape(-1) + reg.reshape(-1)
            grad = (config.lambda_st * ifft2c(mask * diff)
                    + config.lambda_recon * reg_grad.reshape(val.shape))
        return fun, grad

    def energy_grad(val: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
        return energy_and_grad(val, y_in)[1]

    return data_fit, reg_eval, energy, energy_grad, energy_and_grad


def init_using_nmAPG(config, recon_init: torch.Tensor, kdata: torch.Tensor, mask: torch.Tensor,
                     logger: logging.Logger) -> torch.Tensor:
    """Solve E for every frame of recon_init [T, 2, H, W] (zero-filled start) -> [T, 2, H, W]."""
    reg = get_recon_regularizer(config)
    data_fit, reg_eval, energy, energy_grad, energy_and_grad = get_functions(config, reg)
    t0 = time.time()
    x, *_ = nmAPG(x0=recon_init, y=pack_measurements(kdata, mask), f=energy, nabla=energy_grad,
                  f_and_nabla=energy_and_grad, max_iter=config.recon_epochs,
                  L_init=config.L_init, verbose=config.debug, tol=config.tol,
                  data_fit=lambda v, y: config.lambda_st * data_fit(v, y), reg=reg_eval,
                  debug=config.debug, logger=logger)
    logger.info(f'Finished initial reconstruction in {time.time() - t0:.4f} seconds')
    return x
