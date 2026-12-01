"""End to end: the joint-stage loop (GroupedSiren -> Euler ODE -> grid_sample warp -> imdiff ->
backprop -> Adam) must recover a known motion on fully sampled synthetic frames.

A smooth random texture is carried along the analytic known motion (1.5 px, data/known_motion.py),
the recon is frozen at the true frames (learn_recon=false), and only the motion is learned.
If any part of the motion path had the wrong sign, axis order or scaling, the learned phi would
not approach the known one: endpoint error relative to the true motion would stay near 1 (or
exceed it). ~5 s on a GPU, a few minutes on a busy CPU.
"""
import logging

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from stmr.config import Config
from stmr.data.fft_utils import MaskedFT, fft2c
from stmr.data.known_motion import synthesize
from stmr.metrics.motion_metrics import endpoint_error, warp_residual
from stmr.models.siren import build_velocity_net
from stmr.registration import registration
from stmr.state import EvalInputs, Inputs
from stmr.utils.seed import set_seed

H, W, T = 32, 48, 3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _texture():
    g = torch.Generator().manual_seed(0)
    noise = torch.randn(1, 1, H + 16, W + 16, generator=g)
    k = torch.exp(-torch.arange(-6, 7.) ** 2 / (2 * 2.0 ** 2))
    k = k / k.sum()
    tex = F.conv2d(F.conv2d(noise, k.view(1, 1, 1, -1)), k.view(1, 1, -1, 1))[..., 2:2 + H, 2:2 + W]
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    return torch.cat([tex, torch.zeros_like(tex)], 1).expand(T, 2, H, W).contiguous()


# The default motion model, the LDDMM-style one (isotropic coordinates, a velocity norm and the
# Sobolev gradient; the known motion is smooth, so neither may cost accuracy), and the temporal
# term compared against the next frame's measured k-space (motion_data='kspace').
MOTION_MODELS = {"default": {},
                 "lddmm": dict(vel_coords="isotropic", lambda_v=1e-2, vgrad_sigma=2.0),
                 "kspace": dict(motion_data="kspace"),
                 "kspace_acs": dict(motion_data="kspace", kspace_phase="acs", acs_lines=8),
                 "hybrid": dict(motion_data="hybrid", kspace_phase="acs", acs_lines=8)}


@pytest.fixture(scope="module", params=list(MOTION_MODELS))
def recovered(request, tmp_path_factory):
    set_seed(0)
    cfg = Config(device=DEVICE, time_points=T, synth_flow="analytic", synth_flow_amp=1.5,
                 synth_noise=0.0, siren_depth=2, siren_dim=64, siren_omega=30, epochs=300,
                 lr=1e-3, lr_min=1e-4, learn_recon=False, lambda_recon=0.0, lambda_grad_phi=1e-3,
                 lambda_rl2=1.0, metric_cadence=300, log_cadence=300, mask="full",
                 **MOTION_MODELS[request.param]).finalize()
    frames, phi = synthesize(cfg, _texture())
    frames, phi = frames.to(DEVICE), phi.to(DEVICE)
    mask = torch.ones_like(frames, dtype=torch.bool)
    inputs = Inputs(moving=nn.Parameter(frames.clone()), fixed=fft2c(frames),
                    forward=MaskedFT(mask).to(DEVICE), phi_shape=[-1, H, W, 2])
    ev = EvalInputs(init_recon=frames, zero_filled=frames, gt_im=frames, gt_phi=phi)
    writer = SummaryWriter(str(tmp_path_factory.mktemp("tb")))
    out = registration(cfg, writer, logging.getLogger("test"), inputs, ev,
                       build_velocity_net(cfg).to(DEVICE))
    writer.close()
    return out, frames, phi


def test_learned_motion_matches_the_known_motion(recovered):
    out, frames, phi = recovered
    epe = endpoint_error(out.model_outputs.abs_phi, phi, frames)
    assert epe["gt_motion_crop"] == pytest.approx(1.62, abs=0.05)
    assert epe["epe_rel_crop"] < 0.15, epe       # measured 0.087
    assert epe["epe_tissue"] < 0.3, epe          # px


def test_frozen_recon_is_untouched(recovered):
    out, frames, _ = recovered
    assert torch.equal(out.best_moving, frames)


def test_learned_motion_explains_the_frames(recovered):
    out, frames, _ = recovered
    assert warp_residual(frames, out.model_outputs.abs_phi)["warp_residual_ratio"] < 0.05
