"""cmrx_official_ssim / cmrx_official_psnr against a literal re-implementation of the CMRxRecon 2023
scorer: CMRxReconDemo/run4Ranking.m (slices, frames, crop.m) + Evaluation/Evaluation.py (calmetric),
written in MATLAB's [sx, sy, sz, t] layout (sx = readout = our W, sy = phase = our H)."""
import math

import numpy as np
import pytest
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from stmr.metrics.metric_utils import cmrx_official_images, cmrx_official_psnr, cmrx_official_ssim


def matlab_round(x):
    return int(math.floor(x + 0.5))  # positive x: half away from zero


def official_reference(pred, gt):
    """pred, gt: [T, 2, D, H, W] real/imag tensors -> (mean PSNR, mean SSIM) as the challenge scores."""
    def to_matlab(x):  # |x| as [sx, sy, sz, t] = [W, H, D, T], single precision
        m = torch.sqrt(x[:, 0] ** 2 + x[:, 1] ** 2).numpy().astype(np.float32)  # [T, D, H, W]
        return m.transpose(3, 2, 1, 0)

    p, g = to_matlab(pred), to_matlab(gt)
    sx, sy, sz, _ = g.shape
    # run4Ranking.m: central 2 slices (1-based round(sz/2)-1 : round(sz/2)), all if sz < 3; frames 1:3
    z = list(range(sz)) if sz < 3 else [matlab_round(sz / 2) - 2, matlab_round(sz / 2) - 1]
    p, g = p[:, :, z, :3], g[:, :, z, :3]

    # crop.m: 1-based floor(s/2)+1+ceil(-c/2) : floor(s/2)+ceil(c/2), sizes [round(sx/3), round(sy/2)]
    def crop(a):
        for ax, (s, c) in enumerate([(sx, matlab_round(sx / 3)), (sy, matlab_round(sy / 2))]):
            start = s // 2 + math.ceil(-c / 2)
            a = np.take(a, range(start, start + c), axis=ax)
        return a

    p, g = crop(p), crop(g)
    psnrs, ssims = [], []
    for i in range(g.shape[-2]):  # Evaluation.py calmetric
        for j in range(g.shape[-1]):
            pi, gi = p[:, :, i, j], g[:, :, i, j]
            gn, pn = gi / gi.max(), pi / pi.max()
            psnrs.append(peak_signal_noise_ratio(gn, pn, data_range=gn.max()))
            ssims.append(structural_similarity(gn, pn, data_range=gn.max()))
    return float(np.mean(psnrs)), float(np.mean(ssims))


def make_pair(T, D, H, W, noise=0.1, seed=0):
    gen = torch.Generator().manual_seed(seed)
    gt = torch.rand(T, 2, D, H, W, generator=gen)
    pred = gt + noise * torch.randn(T, 2, D, H, W, generator=gen)
    return pred, gt


# odd H, W and D exercise MATLAB round (H/2 = 18.5 -> 19, D/2 = 2.5 -> 3) and crop.m's offsets
@pytest.mark.parametrize("T,D,H,W", [(12, 1, 37, 50), (12, 1, 38, 51), (5, 2, 37, 50),
                                     (4, 4, 36, 49), (4, 5, 37, 50), (3, 10, 24, 33)])
def test_matches_challenge_scorer(T, D, H, W):
    pred, gt = make_pair(T, D, H, W)
    ref_psnr, ref_ssim = official_reference(pred, gt)
    assert cmrx_official_psnr(pred, gt) == pytest.approx(ref_psnr, rel=1e-6)
    assert cmrx_official_ssim(pred, gt) == pytest.approx(ref_ssim, rel=1e-6)


def test_cmr_shape_crop_box():
    """204 x 512 (SAX) -> the 102 x 171 box at rows 51:153, cols 171:342; 3 frames x 1 slice."""
    pred, gt = make_pair(12, 1, 204, 512)
    imgs = cmrx_official_images(pred, gt)
    assert len(imgs) == 3 and imgs[0][0].shape == (102, 171)
    mag = torch.sqrt(gt[0, 0, 0] ** 2 + gt[0, 1, 0] ** 2).numpy().astype(np.float32)[51:153, 171:342]
    np.testing.assert_array_equal(imgs[0][1], mag / mag.max())


def test_psnr_ignores_global_scale_and_later_frames():
    """pred is self-normalised (a global gain is invisible) and only frames 0-2 count."""
    pred, gt = make_pair(12, 1, 37, 50)
    base = cmrx_official_psnr(pred, gt)
    assert cmrx_official_psnr(3.7 * pred, gt) == pytest.approx(base, rel=1e-5)
    later = pred.clone()
    later[3:] = torch.rand_like(later[3:])
    assert cmrx_official_psnr(later, gt) == base


def test_psnr_orders_noise_levels():
    vals = [cmrx_official_psnr(*make_pair(4, 1, 37, 50, noise=n)) for n in (0.01, 0.05, 0.2)]
    assert vals[0] > vals[1] > vals[2]


def test_image_metrics_reports_official_psnr():
    from stmr.tune.runner import image_metrics

    pred, gt = make_pair(12, 1, 37, 50)
    m = image_metrics(pred, gt)
    assert m["official_psnr"] == cmrx_official_psnr(pred, gt)
    assert m["official_ssim"] == cmrx_official_ssim(pred, gt)
