"""Known-motion frames and the motion / DC metrics (CPU, no data files)."""
import numpy as np
import pytest
import torch
from _phantom import moving_phantom
from flow_vis import flow_to_color

from stmr.config import Config
from stmr.data.fft_utils import fft2c, ifft2c
from stmr.data.known_motion import synthesize
from stmr.metrics.calc_metrics import dc_metrics
from stmr.metrics.motion_metrics import displacement_px, endpoint_error, fold_stats, warp_residual
from stmr.metrics.prep_visuals import prep_flow_vis
from stmr.registration import get_fixed_motion_outputs
from stmr.state import EvalInputs, Inputs
from stmr.utils.spatial_transformer import GridSampleTransformer
from stmr.utils.spatial_utils import generate_coord_tensor

H, W = 24, 40


def _cfg(**over):
    return Config(**{"device": "cpu", "time_points": 3, "synth_flow": "analytic",
                     "synth_flow_amp": 1.0, "synth_noise": 0.0, **over}).finalize()


def _frames(T=3):
    torch.manual_seed(0)
    gt, _ = moving_phantom(T=T, H=H, W=W, shift_px=1.0)
    return gt + 1e-3 * torch.randn_like(gt)  # some background noise so the air estimate is finite


def test_synthesized_frames_follow_the_known_motion():
    gt = _frames()
    frames, phi = synthesize(_cfg(), gt)
    assert phi.shape == (2, H * W, 2)
    assert torch.equal(frames[0], gt[0])
    for k in range(2):  # frame_{k+1} = warp(frame_k, phi_k): phi is the exact frame-to-frame motion
        warped = GridSampleTransformer(phi[k:k + 1], [-1, H, W, 2]).apply(frames[k:k + 1])
        assert torch.allclose(frames[k + 1:k + 2], warped, atol=1e-6)


def test_analytic_flow_amplitude_is_in_pixels():
    _, phi = synthesize(_cfg(synth_flow_amp=2.0), _frames())
    u = displacement_px(phi, H, W)
    assert u.abs().max().item() == pytest.approx(2.0, rel=1e-2)
    assert torch.allclose(u[0], -u[1], atol=1e-5)  # the sign flips every interval


def test_synth_noise_is_reproducible():
    gt = _frames()
    a, _ = synthesize(_cfg(synth_noise=1.0), gt)
    b, _ = synthesize(_cfg(synth_noise=1.0), gt)
    c, _ = synthesize(_cfg(synth_noise=0.0), gt)
    assert torch.equal(a, b) and not torch.equal(a, c)


def test_endpoint_error_is_zero_for_the_truth_and_the_motion_for_zero_flow():
    gt = _frames()
    _, phi = synthesize(_cfg(synth_flow_amp=2.0), gt)
    coord = generate_coord_tensor((H, W), "cpu")
    exact = endpoint_error(phi, phi, gt)
    assert exact["epe_crop"] == pytest.approx(0.0, abs=1e-6)
    zero = endpoint_error(coord.expand(2, -1, -1), phi, gt)
    assert zero["epe_crop"] == pytest.approx(zero["gt_motion_crop"], rel=1e-5)
    assert zero["epe_rel_crop"] == pytest.approx(1.0, rel=1e-5)


def test_warp_residual_is_zero_with_the_true_motion_and_one_without():
    gt = _frames()
    frames, phi = synthesize(_cfg(synth_flow_amp=2.0), gt)
    coord = generate_coord_tensor((H, W), "cpu")
    assert warp_residual(frames, phi)["warp_residual_ratio"] < 1e-8
    ident = warp_residual(frames, coord.expand(2, -1, -1))
    assert ident["warp_residual_ratio"] == pytest.approx(1.0, abs=1e-5)


def test_fold_stats():
    coord = generate_coord_tensor((H, W), "cpu")
    ident = fold_stats(coord[None], H, W)
    assert ident["detJ_min"] == pytest.approx(1.0, abs=1e-4) and ident["fold_frac"] == 0
    flipped = coord.clone()
    flipped[:, 1] = -flipped[:, 1]  # mirror x: det = -1 everywhere
    assert fold_stats(flipped[None], H, W)["fold_frac"] == 1


def test_dc_metrics_of_zero_filled_and_gt():
    gt = _frames()
    mask = torch.zeros_like(gt, dtype=torch.bool)
    mask[:, :, ::3] = True
    fixed = mask * fft2c(gt)
    zf = dc_metrics(ifft2c(fixed), fixed, mask, gt)
    assert zf["dc/measured residual"] < 1e-10
    assert zf["dc/unmeasured energy"] < 1e-10 and zf["dc/unmeasured error"] == pytest.approx(1.0)
    exact = dc_metrics(gt, fixed, mask, gt)
    assert exact["dc/unmeasured error"] < 1e-10 and exact["dc/unmeasured energy"] == pytest.approx(1.0)
    full = dc_metrics(gt, fft2c(gt), torch.ones_like(mask), gt)
    assert "dc/unmeasured error" not in full  # nothing unmeasured


def test_flow_colours_use_horizontal_channel_as_u():
    """A purely horizontal displacement (channel 1 of phi) must get flow_vis' colour for u."""
    rel_phi = torch.zeros(1, 8, 12, 2)
    rel_phi[..., 1] = 0.1
    uv = np.zeros((8, 12, 2), dtype=np.float32)
    uv[..., 0] = 1.0
    img = prep_flow_vis(rel_phi)
    assert torch.equal(img[2, 2], torch.from_numpy(flow_to_color(uv)[0, 0]))


def test_fixed_motion_outputs():
    gt = _frames()
    _, phi = synthesize(_cfg(), gt)
    inputs = Inputs(moving=gt.clone(), fixed=None, forward=None, phi_shape=[-1, H, W, 2])
    known = EvalInputs(init_recon=gt, zero_filled=gt, gt_im=gt, gt_phi=phi)
    coord = generate_coord_tensor((H, W), "cpu")

    ident = get_fixed_motion_outputs(_cfg(fixed_motion="identity"), inputs, known)
    assert torch.equal(ident.abs_phi, coord.expand(2, -1, -1))
    assert torch.allclose(ident.transformer.apply(gt[:-1]), gt[:-1], atol=1e-5)
    oracle = get_fixed_motion_outputs(_cfg(fixed_motion="gt"), inputs, known)
    assert torch.equal(oracle.abs_phi, phi)
    assert torch.allclose(oracle.rel_vel, phi - coord)
    with pytest.raises(ValueError, match="synth_flow"):
        get_fixed_motion_outputs(_cfg(fixed_motion="gt"), inputs,
                                 EvalInputs(init_recon=gt, zero_filled=gt, gt_im=gt))


def test_fixed_motion_from_a_saved_phi(tmp_path):
    gt = _frames()
    _, phi = synthesize(_cfg(), gt)
    inputs = Inputs(moving=gt.clone(), fixed=None, forward=None, phi_shape=[-1, H, W, 2])
    ev = EvalInputs(init_recon=gt, zero_filled=gt, gt_im=gt)
    torch.save({"phi": phi, "other": 1}, tmp_path / "res.pt")   # a res.pt
    torch.save(phi, tmp_path / "phi.pt")                           # a bare tensor
    for name in ("res.pt", "phi.pt"):
        cfg = _cfg(synth_flow="", fixed_motion=str(tmp_path / name))
        assert torch.equal(get_fixed_motion_outputs(cfg, inputs, ev).abs_phi, phi)
    torch.save(phi[:1], tmp_path / "short.pt")
    with pytest.raises(ValueError, match="shape"):
        get_fixed_motion_outputs(_cfg(synth_flow="", fixed_motion=str(tmp_path / "short.pt")), inputs, ev)


def test_synth_phase_gives_each_frame_the_real_phase_and_keeps_the_motion():
    # Magnitudes follow the known motion exactly; each frame carries the real frame's phase.
    from stmr.data.data_utils import magnitude
    gt = _frames()
    flip = torch.tensor([1., -1., 1.]).view(3, 1, 1, 1)                # a 180 deg flip at frame 1
    gt = gt * flip
    frames, phi = synthesize(_cfg(synth_phase=True), gt)
    mag = magnitude(frames)
    assert torch.allclose(mag[0], magnitude(gt[:1])[0], atol=1e-6)
    for k in range(2):
        warped = GridSampleTransformer(phi[k:k + 1], [-1, H, W, 2]).apply(mag[k:k + 1, None])[:, 0]
        assert torch.allclose(mag[k + 1:k + 2], warped, atol=1e-6)
    m = magnitude(gt) > 0.1 * magnitude(gt).max()
    unit_f, unit_g = frames / mag.unsqueeze(1).clamp_min(1e-12), gt / magnitude(gt).unsqueeze(1)
    assert torch.allclose(unit_f.permute(1, 0, 2, 3)[:, m], unit_g.permute(1, 0, 2, 3)[:, m], atol=1e-5)
    with pytest.raises(ValueError, match="synth_phase"):
        Config(synth_phase=True).finalize()
