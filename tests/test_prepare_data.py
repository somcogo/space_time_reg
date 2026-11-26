"""prepare_data / prepare_inputs end to end on P001 SAX slice 0 from the challenge .mat, single- and
multi-coil, plus the multi-coil config checks in _cmr_load (those need no data)."""
from pathlib import Path

import fastmri
import pytest
import torch
from torch.utils.tensorboard import SummaryWriter

from stmr.config import Config
from stmr.data.data_load import prepare_data, prepare_inputs
from stmr.data.data_utils import _DATA_ROOT, _cmr_load
from stmr.data.fft_utils import FastmriIFT, ifft2c_new
from stmr.utils.logging import get_logger

_P001 = Path(_DATA_ROOT) / "raw" / "cmrxrecon" / "ChallengeData"
_FILES = [_P001 / c / "Cine" / "TrainingSet" / "FullSample" / "P001" / "cine_sax.mat"
          for c in ("SingleCoil", "MultiCoil")]
needs_data = pytest.mark.skipif(not all(f.exists() for f in _FILES),
                                reason="challenge single- and multi-coil data not on disk")
T, H, W = 3, 204, 512


def _config(**kw) -> Config:
    base = dict(dataset="cmr_P001", cmr_raw=True, slices=[0], time_points=T, device="cpu")
    return Config.from_dict({**base, **kw}).finalize()


def _mag(x: torch.Tensor) -> torch.Tensor:
    """[T, 2, ...] -> [T, 1, ...] complex magnitude."""
    return x.pow(2).sum(1, keepdim=True).sqrt()


def _rss(kspace: torch.Tensor) -> torch.Tensor:
    """RSS of the per-coil images of [T, 2C, ...] k-space, [T, 1, ...], computed independently
    of the pipeline's operators."""
    coil_imgs = ifft2c_new(kspace.unflatten(1, (-1, 2)).movedim(2, -1))
    return fastmri.rss_complex(coil_imgs, dim=1).unsqueeze(1)


@pytest.fixture(scope="module")
def single():
    return prepare_data(_config())


@pytest.fixture(scope="module")
def multi():
    return prepare_data(_config(multicoil=True))


# ---------------------------------------------------------------- single-coil = the old path

@needs_data
def test_single_coil_reproduces_the_plain_fft_data_path(single):
    d = single
    maps = d.full_forw.maps
    assert torch.equal(maps[:, 0], torch.ones_like(maps[:, 0]))      # unit maps: complex 1
    assert torch.equal(maps[:, 1], torch.zeros_like(maps[:, 1]))
    assert torch.equal(d.fixed.cpu(), d.raw_kspace_data)             # no noise configured
    # gt_im as the committed code built it (plain inverse FFT), and normalised to max 1.
    old_gt = FastmriIFT()(d.gt_kspace_data)
    assert torch.allclose(d.gt_im.cpu(), old_gt, atol=1e-6 * old_gt.abs().max())
    assert torch.isclose(_mag(d.gt_im).max(), torch.tensor(1.0), atol=1e-5)
    # init='adj' (default): the zero-filled image
    assert torch.allclose(d.init.detach().cpu(), FastmriIFT()(d.fixed.cpu()), atol=1e-6)


# ---------------------------------------------------------------- multi-coil

@needs_data
def test_multi_coil_shapes(multi):
    d = multi
    k_shape, im_shape = (T, 20, 1, H, W), (T, 2, 1, H, W)
    for name in ("raw_kspace_data", "gt_kspace_data", "fixed", "kspace_mask"):
        assert getattr(d, name).shape == k_shape, name
    assert d.full_forw.maps.shape == k_shape
    assert d.gt_im.shape == d.init.shape == im_shape
    mask = d.kspace_mask
    assert torch.equal(mask, mask[:, :1].expand_as(mask))            # one mask for every coil


@needs_data
def test_multi_coil_gt_has_the_rss_magnitude(multi):
    # The challenge's multi-coil ground truth: RSS of the fully sampled coil images. Normalised
    # (normalize_data, the default) to max 1.
    d = multi
    rss = _rss(d.gt_kspace_data)
    assert torch.allclose(_mag(d.gt_im).cpu(), rss, atol=1e-5 * rss.max())
    assert torch.isclose(rss.max(), torch.tensor(1.0), atol=1e-5)


@needs_data
def test_multi_coil_maps_are_normalised(multi):
    # Default map_threshold 0: normalised everywhere, no zeroed background. The estimator's eps
    # (rss + 1e-8 * max) costs up to 5e-5 of power in the darkest pixels (low-res RSS ~1e-4 max).
    s = multi.full_forw.maps.unflatten(1, (-1, 2))
    power = s.pow(2).sum((1, 2))                                      # sum_c |S_c|^2, [T, D, H, W]
    assert torch.allclose(power, torch.ones_like(power), atol=1e-4)


@needs_data
def test_multi_coil_map_threshold_zeroes_the_background():
    s = prepare_data(_config(multicoil=True, map_threshold=0.05)).full_forw.maps.unflatten(1, (-1, 2))
    power = s.pow(2).sum((1, 2))
    kept = power > 0.5
    assert torch.allclose(power[kept], torch.ones_like(power[kept]), atol=1e-5)
    assert (power[~kept] < 1e-6).all()                                # thresholded background
    assert 0.1 < kept.float().mean() < 0.9


@needs_data
@pytest.mark.parametrize("multicoil", [False, True], ids=["single-coil", "multi-coil"])
def test_prepare_inputs_runs_the_tuned_init(multicoil, tmp_path):
    # cmr_tuned_v1 = nmAPG with the analytic gradient; the writer turns on InitTBLogger, whose
    # k-space metrics must use the multi-coil operator.
    cfg = Config.from_yaml("configs/cmr_tuned_v1.yaml")
    cfg.multicoil, cfg.cmr_raw, cfg.device = multicoil, True, "cpu"
    cfg.time_points, cfg.recon_epochs, cfg.slices = 2, 3, [0]
    cfg = cfg.finalize()
    writer = SummaryWriter(str(tmp_path))
    inputs, eval_inputs = prepare_inputs(cfg, get_logger("info"), writer)
    writer.close()
    assert inputs.moving.shape == eval_inputs.gt_im.shape == (2, 2, 1, H, W)
    assert inputs.fixed.shape == (2, 20 if multicoil else 2, 1, H, W)
    assert torch.isfinite(inputs.moving).all()
    assert any(tmp_path.iterdir())                                    # the init logger wrote


# ---------------------------------------------------------------- config checks (no data needed)

@pytest.mark.parametrize("kw, match", [
    (dict(cmr_raw=False), "cmr_raw=true"),
    (dict(dataset="cmr_test2"), "cmr_raw=true"),
    (dict(kspace_noise_sigma=0.1), "kspace_noise_sigma"),
], ids=["processed-file", "cmr_test2", "kspace-noise"])
def test_multi_coil_rejects_unsupported_configs(kw, match):
    with pytest.raises(ValueError, match=match):
        _cmr_load(_config(multicoil=True, **kw))
