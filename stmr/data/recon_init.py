import argparse
import logging
import time
from collections.abc import Callable

import numpy as np
import torch
from torch import nn

from stmr.losses.recon_reg import get_recon_regularizer
from stmr.losses.tv import get_tv

from .data_utils import complex_abs, real_abs
from .nmapg import nmAPG


def init_using_nmAPG(config: argparse.Namespace,
                     recon_init: torch.Tensor,
                     fixed: torch.Tensor,
                     forw: nn.Module,
                     adj: nn.Module,
                     logger: logging.Logger,
                     callback: Callable = None) -> tuple[torch.Tensor, np.ndarray]:
    """Solve the initial reconstruction with nmAPG.

    ``forw`` must be the *unmasked* forward operator (full_forw). The per-frame mask travels
    inside ``fixed`` (packed ``[kspace, mask]``, see unpack_measurements) and the data-fit
    functions apply it themselves: nmAPG drops converged frames by indexing x[idx]/y[idx] but
    never the operator, so a mask stored in a MaskedFT buffer would broadcast against the wrong
    frames. ``adj`` must be the *unmasked* adjoint of ``forw`` (full_adj) for the same reason; it is
    only used when config.init_grad == 'analytic'.
    """
    reg = get_reg(config)
    data_fit, reg_eval, energy, energy_grad, energy_and_grad = get_functions(config, reg, forw, adj)

    weighted_data_fit = lambda val, y_in: config.lambda_st * data_fit(val, y_in)
    # getattr with a default so notebooks that build their own config Namespace keep nmAPG's default.
    L_init = getattr(config, 'L_init', 1.0)

    t0 = time.time()
    x, L, i, converged, metrics = nmAPG(x0=recon_init,
                               y=fixed,
                               f=energy,
                               nabla=energy_grad,
                               f_and_nabla=energy_and_grad,
                               max_iter=config.recon_epochs,
                               L_init=L_init,
                               verbose=config.debug,
                               tol=config.tol,
                               data_fit=weighted_data_fit,
                               reg=reg_eval,
                               debug=config.debug,
                               logger=logger,
                               callback=callback)
    t1 = time.time()
    if logger is None:
        print(f'Finished initial reconstruction in {t1-t0:.4f} seconds')
    else:
        logger.info(f'Finished initial reconstruction in {t1-t0:.4f} seconds')
    return x, metrics

def get_reg(config: argparse.Namespace) -> nn.Module:
    if config.reg == 'learned':
        reg = get_recon_regularizer(config)
    elif config.reg == 'tv':
        reg = get_tv(config)
    return reg

def unpack_measurements(y_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # y_in packs the zero-filled measured k-space, together with the
    # per-frame k-space mask  and estimated sensitivity maps, so that nmAPG's batch
    # subsetting y[idx] keeps each frame's mask and maps aligned with its measurements
    # (see prepare_inverse_case).
    return y_in.chunk(3, dim=1)

def complex_l2(val: torch.Tensor, y_in: torch.Tensor, forw: nn.Module, config: argparse.Namespace) -> torch.Tensor:
    kdata, mask, maps = unpack_measurements(y_in)
    diff = mask * forw(val, maps) - kdata
    df = 0.5 * (diff.abs() ** 2).sum((1,2,3))
    return df.reshape(-1)

def magnitude_l1(val: torch.Tensor, y_in: torch.Tensor, forw: nn.Module, config: argparse.Namespace) -> torch.Tensor:
    kdata, mask, maps = unpack_measurements(y_in)
    val_abs = complex_abs(mask * forw(val, maps))
    y_abs = complex_abs(kdata)
    df = real_abs(val_abs - y_abs).sum((1,2,3))
    return df.reshape(-1)

def log_magnitude(val: torch.Tensor, y_in: torch.Tensor, forw: nn.Module, config: argparse.Namespace) -> torch.Tensor:
    kdata, mask, maps = unpack_measurements(y_in)
    val_abs = complex_abs(mask * forw(val, maps))
    y_abs = complex_abs(kdata)
    diff = torch.log(val_abs + 1e-8) - torch.log(y_abs + 1e-8)
    df = 0.5 * (diff ** 2).sum((1,2,3))
    return df.reshape(-1)

def reg_on_abs(config: argparse.Namespace, val: torch.Tensor, regularizer: nn.Module) -> torch.Tensor:
    val_abs = complex_abs(val)
    reg = config.lambda_recon * regularizer.g(val_abs)
    return reg.reshape(-1)

def reg_without_abs(config: argparse.Namespace, val: torch.Tensor, regularizer: nn.Module) -> torch.Tensor:
    reg = config.lambda_recon * regularizer.g(
        val.flatten(0,1).unsqueeze(1)
    ).reshape(val.shape[0], -1).sum(1)
    return reg.reshape(-1)

                  
def get_functions(config: argparse.Namespace, regularizer: nn.Module, forw: nn.Module, adj: nn.Module) -> list[Callable]:
    # getattr with a default so notebooks that build their own config Namespace keep the autograd path.
    analytic = getattr(config, 'init_grad', 'autograd') == 'analytic'
    if analytic and (config.init_loss != 'l2' or config.reg != 'learned'):
        raise ValueError("init_grad='analytic' is only implemented for init_loss='l2' with reg='learned', "
                         f"got init_loss={config.init_loss!r}, reg={config.reg!r}")

    def data_fit(val: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
        if config.init_loss == 'mag_l1':
            df = magnitude_l1(val, y_in, forw, config)
        elif config.init_loss == 'log_mag':
            df = log_magnitude(val, y_in, forw, config)
        elif config.init_loss == 'l2':
            df = complex_l2(val, y_in, forw, config)
        return df
    
    def reg_eval(val: torch.Tensor) -> torch.Tensor:
        if config.init_reg_abs:
            reg = reg_on_abs(config, val, regularizer)
        else:
            reg = reg_without_abs(config, val, regularizer)
        return reg
    
    def energy(val: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
        df = config.lambda_st * data_fit(val, y_in)
        reg = reg_eval(val)
        fun = df + reg
        if config.detach_grads:
            fun = fun.detach()
        return fun.reshape(-1)

    def analytic_energy_and_grad(val: torch.Tensor, y_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Closed-form counterpart of energy() + autograd: one forward operator call and one regularizer
        # pass give both. The energy is assembled in the same order as energy(), so nmAPG's line search
        # compares identical values whichever function produced them.
        with torch.no_grad():
            kdata, mask, maps = unpack_measurements(y_in)
            diff = mask * forw(val, maps) - kdata
            df = 0.5 * (diff.abs() ** 2).sum((1,2,3))
            if config.init_reg_abs:
                val_abs = complex_abs(val)
                reg, reg_grad = regularizer.grad(val_abs, get_energy=True)
                reg = config.lambda_recon * reg
                reg_grad = reg_grad * val / val_abs  # chain rule through complex_abs (including its eps)
            else:
                reg, reg_grad = regularizer.grad(val.flatten(0,1).unsqueeze(1), get_energy=True)
                reg = (config.lambda_recon * reg).reshape(val.shape[0], -1).sum(1)
                reg_grad = reg_grad.reshape(val.shape)
            fun = config.lambda_st * df.reshape(-1) + reg.reshape(-1)
            grad = config.lambda_st * adj(mask * diff, maps) + config.lambda_recon * reg_grad
        return fun.reshape(-1), grad

    def energy_grad(val: torch.Tensor, y_in: torch.Tensor) -> torch.Tensor:
        if analytic:
            return analytic_energy_and_grad(val, y_in)[1]
        val_req = val.detach().clone().requires_grad_(True)
        df = config.lambda_st * data_fit(val_req, y_in)
        reg = reg_eval(val_req)

        energy = df + reg
        energy.sum().backward()
        return val_req.grad

    def energy_and_grad(val: torch.Tensor, y_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if analytic:
            return analytic_energy_and_grad(val, y_in)
        return energy(val, y_in), energy_grad(val, y_in)

    return data_fit, reg_eval, energy, energy_grad, energy_and_grad

def init_with_grad_desc(config: argparse.Namespace,
                        recon: nn.Parameter,
                        gt: torch.Tensor,
                        forw: nn.Module,
                        sim_use_abs: bool = False,
                        reg_use_abs: bool = False):
    optimizer = torch.optim.Adam([recon], lr=config.init_lr)
    gt = gt.to(config.device)
    loss_fn = nn.MSELoss(reduction='mean')
    regularizer = get_recon_regularizer(config)

    metrics = np.zeros((config.recon_epochs+1, 2)) if config.debug else None

    if sim_use_abs:
        gt = complex_abs(gt)
    if config.debug:
        if sim_use_abs:
            pred = complex_abs(forw(recon))
        else:
            pred = forw(recon)
        sim_loss = config.lambda_st * loss_fn(pred, gt).detach().cpu()
        if reg_use_abs:
            pred = complex_abs(recon)
        else:
            pred = recon.flatten(0,1).unsqueeze(1)
        reg_loss = config.lambda_recon * regularizer.g(pred).mean().detach().cpu()
        metrics[0] = [sim_loss, reg_loss]
        print(f'Before opt energy {sim_loss+reg_loss}, data fit {sim_loss}, reg {reg_loss}')

    best_loss = 1e8
    t0 = time.time()
    for epoch in range(1, config.recon_epochs + 1):
        optimizer.zero_grad()
        
        if sim_use_abs:
            pred = complex_abs(forw(recon))
        else:
            pred = forw(recon)
        sim_loss = config.lambda_st * loss_fn(pred, gt)
        
        if reg_use_abs:
            pred = complex_abs(recon)
        else:
            pred = recon.flatten(0,1).unsqueeze(1)
        reg_loss = config.lambda_recon * regularizer.g(pred).mean()
        
        loss_sum = sim_loss + reg_loss
        loss_sum.backward()
        optimizer.step()
        if loss_sum <= best_loss:
            best_recon = recon.detach().clone()
            best_loss = loss_sum.detach().clone()
        if config.debug:
            sim_loss = sim_loss.detach().cpu().clone()
            reg_loss = reg_loss.detach().cpu().clone()
            metrics[epoch] = [sim_loss, reg_loss]
            print(f'Iter {epoch}/{config.recon_epochs} energy {sim_loss+reg_loss}, data fit {sim_loss}, reg {reg_loss}')
    t1 = time.time()
    print(f'Finished initial reconstruction in {t1-t0:.4f} seconds')
    return best_recon, metrics