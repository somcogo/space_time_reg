"""Data path: k-space -> mask -> (known motion) -> zero-filled -> nmAPG init."""

from logging import Logger

import torch
from torch import nn

from stmr.config import Config
from stmr.data.data_utils import apply_kspace_transfer, get_kspace_mask, load_kspace, magnitude
from stmr.data.fft_utils import MaskedFT, fft2c, ifft2c
from stmr.data.known_motion import synthesize
from stmr.data.recon_init import init_using_nmAPG
from stmr.state import EvalInputs, Inputs
from stmr.utils.spatial_utils import phi_shape


def prepare_inputs(config: Config, logger: Logger) -> tuple[Inputs, EvalInputs]:
    """Load k-space, build the forward operator, and solve the initial reconstruction.

    All tensors [T, 2, H, W]. The data are prepared on the CPU, then moved to config.device.
    """
    gt_kspace = load_kspace(config).to(torch.get_default_dtype())
    mask = get_kspace_mask(config, gt_kspace.shape)

    # One scale for all loaded frames, the maximum of the GT magnitude image, so the relative
    # brightness between frames is kept (the FFT is linear: scaling k-space scales the image).
    if config.normalize_data:
        gt_kspace = gt_kspace / magnitude(ifft2c(gt_kspace)).max()

    # Known-motion test: replace the frames by frame 0 carried along a known motion, and
    # re-measure them with the same mask.
    gt_phi = None
    if config.synth_flow:
        frames, gt_phi = synthesize(config, ifft2c(gt_kspace))
        gt_kspace = fft2c(frames)

    # Diagnostic: the frames filtered by a stored k-space transfer (e.g. the init's resolution
    # loss without its aliasing); they are then the GT that the run sees and is scored against.
    if config.synth_blur:
        transfer = torch.load(config.synth_blur, map_location="cpu", weights_only=False)["transfer"]
        gt_kspace = apply_kspace_transfer(gt_kspace, transfer)

    # The measurements: the GT k-space on the sampled rows, zeros elsewhere.
    fixed = torch.where(mask, gt_kspace, torch.zeros_like(gt_kspace)).to(config.device)
    gt_im = ifft2c(gt_kspace).to(config.device)
    mask = mask.to(config.device)
    forward = MaskedFT(mask).to(config.device)
    zero_filled = ifft2c(mask * fixed)  # = F^H M y, the adjoint applied to the data

    # nmAPG from the zero-filled image; .detach() as nmAPG updates its iterate in place.
    if config.recon_epochs > 0:
        recon = init_using_nmAPG(config, zero_filled.detach().clone(), fixed, mask, logger)
    else:  # no init solve (with mask='full' the zero-filled image is the GT)
        recon = zero_filled.detach().clone()
    moving = nn.Parameter(recon.detach().clone())

    H, W = gt_im.shape[-2:]
    inputs = Inputs(moving=moving, fixed=fixed, forward=forward, phi_shape=phi_shape(H, W))
    eval_inputs = EvalInputs(init_recon=recon.detach(), zero_filled=zero_filled, gt_im=gt_im,
                             gt_phi=gt_phi)
    return inputs, eval_inputs
