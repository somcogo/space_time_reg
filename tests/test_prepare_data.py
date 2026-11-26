"""prepare_inputs end to end on P001 SAX slice 0 from the challenge .mat (skipped without it)."""
import h5py
import numpy as np
import pytest
import torch

from stmr.config import Config
from stmr.data.data_load import prepare_inputs
from stmr.data.data_utils import cmr_path, load_kspace, magnitude
from stmr.data.fft_utils import fft2c, ifft2c
from stmr.utils.logging import get_logger

needs_data = pytest.mark.skipif(not cmr_path("001").exists(), reason="challenge data not on disk")
T, H, W = 2, 204, 512


def _config(**kw) -> Config:
    cfg = Config.from_yaml("configs/cmr_tuned_v1.yaml")
    for k, v in {"device": "cpu", "time_points": T, "recon_epochs": 3, **kw}.items():
        setattr(cfg, k, v)
    return cfg.finalize()


@needs_data
def test_load_kspace_reads_the_requested_slice_and_frames():
    k = load_kspace(_config(slice=3, start_frame=2))
    with h5py.File(cmr_path("001"), "r") as f:
        raw = f["kspace_single_full"][2:2 + T, 3]
    assert k.shape == (T, 2, H, W) and k.dtype == torch.float32
    assert np.array_equal(k[:, 0].numpy(), raw["real"]) and np.array_equal(k[:, 1].numpy(), raw["imag"])


@needs_data
@pytest.mark.parametrize("mask", ["st", "full"])
def test_prepare_inputs(mask):
    inputs, ev = prepare_inputs(_config(mask=mask), get_logger("info"))
    m = inputs.forward.mask
    assert inputs.moving.shape == ev.gt_im.shape == ev.zero_filled.shape == (T, 2, H, W)
    assert inputs.moving.requires_grad and torch.isfinite(inputs.moving).all()
    assert magnitude(ev.gt_im).max() == pytest.approx(1.0, abs=1e-6)      # normalize_data
    # the measurements are the GT k-space on the sampled rows and zero elsewhere
    assert torch.allclose(inputs.fixed, m * fft2c(ev.gt_im), atol=1e-6)
    assert (inputs.fixed[~m] == 0).all()
    assert torch.allclose(ev.zero_filled, ifft2c(inputs.fixed), atol=1e-7)
    if mask == "full":
        assert m.all()
        assert torch.allclose(ev.zero_filled, ev.gt_im, atol=1e-6)        # nothing missing
    else:
        assert m[0, 0, :, 0].sum() == 69                                 # the AccFactor04 mask


@needs_data
def test_synth_flow_replaces_the_frames():
    inputs, ev = prepare_inputs(_config(synth_flow="analytic", synth_noise=0.0), get_logger("info"))
    assert ev.gt_phi.shape == (T - 1, H * W, 2)
    from stmr.metrics.motion_metrics import warp_residual
    assert warp_residual(ev.gt_im, ev.gt_phi)["warp_residual_ratio"] < 1e-8
