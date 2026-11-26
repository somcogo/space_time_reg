"""Code that consumes multi-coil k-space [T, 2C, ...] outside the operators: the init metrics, the
ktavg init guard, the similarity / mcdc losses and the tune runner's zero-filled baseline.
Synthetic, CPU-only. Single-coil must stay exactly what it was (plain FFT path)."""
from argparse import Namespace
from types import SimpleNamespace

import fastmri
import pytest
import torch

from stmr.data.data_utils import generate_kt_mask, get_init
from stmr.data.fft_utils import FastmriIFT, SenseFT, fft2c_new, ifft2c_new
from stmr.losses.losses import motion_comp_dc_loss, similarity_loss
from stmr.metrics.init_metrics import init_images, init_scalar_metrics
from stmr.state import Inputs
from stmr.tune.runner import zero_filled

T, C, D, H, W = 3, 4, 1, 32, 24
_STATS = {"data_fit": 1.0, "reg": 2.0, "res": 0.1, "L": 3.0, "n_active": T}


def _unit_maps(t=T, d=D):
    maps = torch.zeros(t, 2, d, H, W)
    maps[:, 0] = 1
    return maps


def _maps(t=T, c=C, d=D, seed=0):
    """Random normalised per-frame maps in the k-space layout [t, 2c, d, H, W]."""
    g = torch.Generator().manual_seed(seed)
    z = torch.complex(torch.randn(t, c, d, H, W, generator=g), torch.randn(t, c, d, H, W, generator=g))
    z = z / (z.abs() ** 2).sum(1, keepdim=True).sqrt()
    return torch.view_as_real(z).movedim(-1, 2).flatten(1, 2)


def _mask(channels, t=T, d=D):
    return generate_kt_mask(torch.Size((t, channels, d, H, W)), factor=3, acs=8)


def _fft(x):
    return fft2c_new(x.movedim(1, -1)).movedim(-1, 1)


# ---------------------------------------------------------------- init metrics (InitTBLogger)

def test_init_metrics_single_coil_unchanged_by_the_operator_argument():
    # The init runs on folded [T*D, 2, H, W] batches; forw=None is the old plain-FFT path.
    x = torch.randn(T, 2, H, W)
    mask = _mask(2)[:, :, 0].float()
    fixed = mask * _fft(torch.randn(T, 2, H, W))
    old = init_scalar_metrics(x, _STATS, fixed, mask)
    new = init_scalar_metrics(x, _STATS, fixed, mask, SenseFT(_unit_maps()[:, :, 0]))
    assert old.keys() == new.keys()
    for k in old:
        assert old[k] == pytest.approx(new[k], rel=1e-6), k


def test_init_metrics_multi_coil_use_the_coil_operator():
    maps = _maps()[:, :, 0]                                            # folded [T, 2C, H, W]
    forw = SenseFT(maps)
    x, mask = torch.randn(T, 2, H, W), _mask(2 * C)[:, :, 0].float()
    fixed = mask * forw(x)                                             # x fits the data exactly
    m = init_scalar_metrics(x, _STATS, fixed, mask, forw)
    assert m["dc/measured_residual"] == pytest.approx(0.0, abs=1e-8)
    assert m["dc/unmeasured_energy"] == pytest.approx(float((((1 - mask) * forw(x)) ** 2).sum()), rel=1e-5)
    imgs = init_images(x, x, fixed, mask, forw)
    assert imgs["imgs/kspace_residual"].shape[:2] == imgs["imgs/kspace_filled"].shape[:2]


# ---------------------------------------------------------------- ktavg init guard

def test_ktavg_init_is_single_coil_only():
    cfg = Namespace(init="ktavg", device="cpu")
    mask = _mask(2 * C)
    kspace = mask * torch.randn(T, 2 * C, D, H, W)
    gt_im = torch.randn(T, 2, D, H, W)
    with pytest.raises(ValueError, match="single-coil only"):
        get_init(cfg, kspace, gt_im, gt_im, mask)
    mask1 = _mask(2)
    init = get_init(cfg, mask1 * torch.randn(T, 2, D, H, W), gt_im, gt_im, mask1)
    assert init.shape == gt_im.shape


# ---------------------------------------------------------------- similarity loss

@pytest.mark.parametrize("domain", ["image", "image_mag"])
def test_image_domain_similarity_is_single_coil_only(domain):
    maps, mask = _maps(), _mask(2 * C)
    forw = SenseFT(maps, mask)
    moving = torch.randn(T, 2, D, H, W)
    inputs = Inputs(moving=moving, moving_inr=None, fixed=forw(moving), forward=forw, phi_shape=[])
    with pytest.raises(ValueError, match="single-coil only"):
        similarity_loss(Namespace(sim_domain=domain), inputs)


def test_fourier_mag_single_coil_matches_the_old_formula():
    mask = _mask(2)
    forw = SenseFT(_unit_maps(), mask)
    moving, fixed = torch.randn(T, 2, D, H, W), mask * torch.randn(T, 2, D, H, W)
    loss, _ = similarity_loss(Namespace(sim_domain="fourier_mag"),
                              Inputs(moving=moving, moving_inr=None, fixed=fixed, forward=forw, phi_shape=[]))
    rm = ((_fft(moving) * mask).pow(2).sum(1, keepdim=True) + 1e-12).sqrt()
    fm = (fixed.pow(2).sum(1, keepdim=True) + 1e-12).sqrt()
    assert torch.equal(loss, 0.5 * (rm - fm) ** 2)


def test_fourier_mag_multi_coil_is_per_coil():
    maps, mask = _maps(), _mask(2 * C)
    forw = SenseFT(maps, mask)
    moving = torch.randn(T, 2, D, H, W)
    phase = torch.randn(T, 1, D, H, W)                                  # per-entry phase change
    k = forw(moving).unflatten(1, (-1, 2))
    rot = torch.stack([k[:, :, 0] * phase.cos() - k[:, :, 1] * phase.sin(),
                       k[:, :, 0] * phase.sin() + k[:, :, 1] * phase.cos()], dim=2).flatten(1, 2)
    loss, _ = similarity_loss(Namespace(sim_domain="fourier_mag"),
                              Inputs(moving=moving, moving_inr=None, fixed=rot, forward=forw, phi_shape=[]))
    assert loss.shape == (T, C, D, H, W)
    assert loss.abs().max() < 1e-8                                      # blind to each coil's phase


# ---------------------------------------------------------------- mcdc loss

def _identity_motion():
    return SimpleNamespace(transformer=SimpleNamespace(apply=lambda x: x))


def test_mcdc_single_coil_matches_the_old_formula():
    mask = _mask(2)
    forw = SenseFT(_unit_maps(), mask)
    moving, fixed = torch.randn(T, 2, D, H, W), mask * torch.randn(T, 2, D, H, W)
    inputs = Inputs(moving=moving, moving_inr=None, fixed=fixed, forward=forw, phi_shape=[])
    loss, _ = motion_comp_dc_loss(None, inputs, _identity_motion())
    mag = (fastmri.complex_abs_sq(moving.movedim(1, -1)).unsqueeze(1) + 1e-12).sqrt()
    pred = mag[:-1] * moving[1:] / mag[1:]
    expected = (_fft(pred) * mask[1:] - fixed[1:]) ** 2
    assert torch.equal(loss, expected)


def test_mcdc_multi_coil_measures_each_frame_with_its_own_maps():
    # All frames share one magnitude, so under identity motion pred = moving[1:], and the loss is
    # zero only if frames 1..T-1 are measured with their own (per-frame) maps and mask.
    maps, mask = _maps(), _mask(2 * C)
    forw = SenseFT(maps, mask)
    mag = torch.rand(1, 1, D, H, W) + 0.5
    phase = torch.randn(T, 1, D, H, W)
    moving = torch.cat([mag * phase.cos(), mag * phase.sin()], dim=1)
    inputs = Inputs(moving=moving, moving_inr=None, fixed=forw(moving), forward=forw, phi_shape=[])
    loss, _ = motion_comp_dc_loss(None, inputs, _identity_motion())
    assert loss.shape == (T - 1, 2 * C, D, H, W)
    assert loss.max() < 1e-10


# ---------------------------------------------------------------- tune zero-filled baseline

def test_zero_filled_single_coil_is_the_inverse_fft():
    fixed = torch.randn(T, 2, D, H, W)
    assert torch.equal(zero_filled(fixed), FastmriIFT()(fixed))


def test_zero_filled_multi_coil_is_the_rss():
    fixed = torch.randn(T, 2 * C, D, H, W)
    zf = zero_filled(fixed)
    rss = fastmri.rss_complex(ifft2c_new(fixed.unflatten(1, (-1, 2)).movedim(2, -1)), dim=1)
    assert zf.shape == (T, 2, D, H, W)
    assert torch.equal(zf[:, 0], rss) and torch.equal(zf[:, 1], torch.zeros_like(rss))
