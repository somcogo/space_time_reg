"""The motion-model options: isotropic velocity coordinates, the velocity norms, the Sobolev
gradient, the imdiff noise debias and Charbonnier penalty, and the cardiac known motion (CPU, no
data files)."""
import math

import pytest
import torch
from torch import nn

from stmr.config import Config
from stmr.data.known_motion import cardiac_flow
from stmr.losses.losses import (
    _velocity_px,
    calculate_losses,
    get_loss_specs,
    im_space_l2_loss,
    velocity_norm,
)
from stmr.metrics.motion_metrics import displacement_px
from stmr.registration import IsotropicField, get_model_outputs
from stmr.state import Inputs, ModelOutputs
from stmr.utils.spatial_transformer import GridSampleTransformer
from stmr.utils.spatial_utils import generate_coord_tensor

H, W = 12, 30
SHAPE = [-1, H, W, 2]


def _field_px(fn, dtype=torch.float64):
    """A velocity given as a function of pixel coordinates (row, col) -> (v_row, v_col) in px,
    as the pipeline's normalised [1, H*W, 2] rel_vel."""
    coord = generate_coord_tensor((H, W), "cpu", dtype=dtype)
    span = torch.tensor([(H - 1) / 2, (W - 1) / 2], dtype=dtype)
    return (fn(coord * span) / span)[None]


class _Net(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.dummy = nn.Parameter(torch.zeros(()))

    def forward(self, t, x):
        return self.fn(x) + 0 * self.dummy


def test_velocity_px_round_trips_pixels():
    v = _field_px(lambda p: torch.stack([0 * p[:, 0] + 1.5, 0 * p[:, 1] - 2.0], -1))
    px = _velocity_px(v, SHAPE)
    assert px.shape == (1, 2, H, W)
    assert torch.allclose(px[:, 0], torch.full((1, H, W), 1.5, dtype=px.dtype))
    assert torch.allclose(px[:, 1], torch.full((1, H, W), -2.0, dtype=px.dtype))


@pytest.mark.parametrize("kind", ["h1", "bending", "lddmm"])
def test_velocity_norms_vanish_for_zero_and_only_h1_lddmm_see_translation(kind):
    zero = _field_px(lambda p: 0 * p)
    assert velocity_norm(zero, SHAPE, kind).abs().max() < 1e-20
    trans = _field_px(lambda p: 0 * p + torch.tensor([0.7, -0.3], dtype=p.dtype))
    val = velocity_norm(trans, SHAPE, kind, alpha=4.0)
    if kind == "lddmm":  # |v|^2: a translation costs its squared length
        assert torch.allclose(val, torch.full_like(val, 0.7 ** 2 + 0.3 ** 2))
    else:  # derivatives of a constant vanish
        assert val.abs().max() < 1e-20


def test_h1_is_the_squared_gradient_in_pixels_and_isotropic():
    # v = (a * col, 0) in px: |Dv|^2 = a^2, the same for v = (a * row, 0) on a non-square grid.
    a = 0.05
    by_col = velocity_norm(_field_px(lambda p: torch.stack([a * p[:, 1], 0 * p[:, 1]], -1)), SHAPE, "h1")
    by_row = velocity_norm(_field_px(lambda p: torch.stack([a * p[:, 0], 0 * p[:, 0]], -1)), SHAPE, "h1")
    assert torch.allclose(by_col, torch.full_like(by_col, a ** 2))
    assert torch.allclose(by_row, torch.full_like(by_row, a ** 2))


def test_bending_ignores_affine_and_sees_curvature():
    affine = _field_px(lambda p: p @ torch.tensor([[0.02, -0.01], [0.03, 0.01]], dtype=p.dtype).T + 0.5)
    assert velocity_norm(affine, SHAPE, "bending").abs().max() < 1e-20
    b = 0.01  # v_row = b * col^2: d_xx v_row = 2b, the rest 0
    quad = _field_px(lambda p: torch.stack([b * p[:, 1] ** 2, 0 * p[:, 1]], -1))
    val = velocity_norm(quad, SHAPE, "bending")
    assert torch.allclose(val, torch.full_like(val, (2 * b) ** 2))


def test_lddmm_norm_is_l_squared():
    # v_row = b * col^2: Lap v_row = 2b, so (v - alpha Lap v)_row = b col^2 - 2 alpha b
    b, alpha = 0.01, 3.0
    quad = _field_px(lambda p: torch.stack([b * p[:, 1] ** 2, 0 * p[:, 1]], -1))
    val = velocity_norm(quad, SHAPE, "lddmm", alpha=alpha)
    col = torch.arange(W, dtype=torch.float64) - (W - 1) / 2
    expect = (b * col[1:-1] ** 2 - 2 * alpha * b) ** 2
    assert torch.allclose(val[0], expect.expand(H - 2, -1))


def test_isotropic_field_is_isotropic_in_pixels():
    # The net returns a constant (1, 1) in isotropic units: the pixel displacement is the same on
    # both axes, (W - 1) / 2 px per unit, where 'normalised' would give (H-1)/2 and (W-1)/2.
    net = _Net(lambda x: torch.ones_like(x))
    coord = generate_coord_tensor((H, W), "cpu", dtype=torch.float64)
    v = IsotropicField(net, SHAPE)(None, coord[None])
    px = _velocity_px(v, SHAPE)
    assert torch.allclose(px, torch.full_like(px, (W - 1) / 2))
    # and the net sees coordinates with the same pixel spacing on both axes
    seen = []
    IsotropicField(_Net(lambda x: seen.append(x) or 0 * x), SHAPE)(None, coord[None])
    step_row = (seen[0][0, W, 0] - seen[0][0, 0, 0]).item()
    step_col = (seen[0][0, 1, 1] - seen[0][0, 0, 1]).item()
    assert step_row == pytest.approx(step_col) and seen[0][..., 1].abs().max() == pytest.approx(1.0)


def test_isotropic_flow_of_a_rotation_field_is_a_rotation_in_pixels():
    # v = omega * (-x, y) in isotropic coordinates is a rigid rotation in pixels; its exact flow
    # over unit time rotates by omega rad. Euler with a small step must get close in both axes.
    om = 0.02
    net = _Net(lambda x: om * torch.stack([x[..., 1], -x[..., 0]], -1))
    cfg = Config(device="cpu", time_points=2, vel_coords="isotropic", step_size=0.01).finalize()
    coord = generate_coord_tensor((H, W), "cpu", dtype=torch.float64)
    phi = get_model_outputs(cfg, net.double(), coord, SHAPE).abs_phi
    u = displacement_px(phi, H, W)[0]
    span = torch.tensor([(H - 1) / 2, (W - 1) / 2], dtype=torch.float64)
    p = (coord * span).reshape(H, W, 2)
    c, s = math.cos(om), math.sin(om)
    rot = torch.stack([c * p[..., 0] + s * p[..., 1], -s * p[..., 0] + c * p[..., 1]], -1)
    assert torch.allclose(u, rot - p, atol=1e-3)


def test_velocity_norm_gets_gradient_through_rel_vel():
    cfg = Config(device="cpu", time_points=3, vel_coords="isotropic", lambda_v=1.0,
                 lambda_grad_phi=0, lambda_recon=0, lambda_rl2=1.0, siren_depth=1,
                 siren_dim=8).finalize()
    from stmr.models.siren import build_velocity_net
    net = build_velocity_net(cfg).double()
    for p in net.parameters():
        nn.init.normal_(p, std=0.1)
    coord = generate_coord_tensor((H, W), "cpu", dtype=torch.float64)
    mo = get_model_outputs(cfg, net, coord, SHAPE)
    assert mo.rel_vel is not None and mo.rel_vel.requires_grad
    moving = torch.randn(3, 2, H, W, dtype=torch.float64)
    inputs = Inputs(moving=moving, fixed=None, forward=None, phi_shape=SHAPE)
    losses = {k: v for k, v in get_loss_specs(cfg).items() if k != 'sim'}
    assert set(losses) == {'imdiff', 'vnorm'}
    loss, out = calculate_losses(inputs, mo, coord, losses, None, cfg)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    assert out.losses['vnorm']['loss'].shape == (2, H - 1, W - 1)


def test_cardiac_flow():
    T, centre = 12, (6.0, 20.0)
    phi = cardiac_flow(2.0, T, H, W, centre, sigma=3.0)
    u = displacement_px(phi, H, W)
    # peak amp * max_k |sin(2 pi (k + 1/2) / (T - 1))|, within 2% of amp at T = 12
    assert u.norm(dim=-1).max().item() == pytest.approx(2.0, rel=0.02)
    assert u.sum(0).abs().max() < 1e-4                       # the cycle closes
    assert u[:, :, :3].norm(dim=-1).max() < 1e-3             # still far from the heart
    # systole contracts: at the first interval u points away from the centre (pull-back)
    r = torch.tensor([0., 2.])                               # 2 px right of the centre
    assert u[1, 6, 22] @ r > 0 and u[7, 6, 22] @ r < 0


def test_config_rejects_bad_motion_options():
    for kw in (dict(vel_coords="pixel"), dict(v_reg="l2"), dict(vgrad_sigma=-1.0),
               dict(imdiff_penalty="l1"), dict(imdiff_penalty="charbonnier", imdiff_eps=0.0),
               dict(imdiff_penalty="charbonnier", imdiff_debias=True)):
        with pytest.raises(ValueError):
            Config(**kw).finalize()


def test_sobolev_grad_is_identity_forward_and_smooths_the_gradient():
    from stmr.registration import gaussian_smooth, sobolev_grad
    torch.manual_seed(0)
    phi = torch.randn(2, H * W, 2, dtype=torch.float64, requires_grad=True)
    out = sobolev_grad(phi, SHAPE, 1.5)
    assert torch.equal(out, phi)
    g = torch.zeros(2, H * W, 2, dtype=torch.float64)
    g[0, (H // 2) * W + W // 2, 1] = 1.0                    # a point gradient on one component
    out.backward(g)
    grad = phi.grad.reshape(2, H, W, 2)
    assert torch.allclose(phi.grad, gaussian_smooth(g, SHAPE, 1.5))
    assert grad[0, ..., 1].sum().item() == pytest.approx(1.0)  # mass kept away from the border
    assert grad[0, ..., 0].abs().max() == 0 and grad[1].abs().max() == 0
    assert grad[0, H // 2, W // 2, 1] < 0.2 and grad[0, H // 2, W // 2 + 2, 1] > 0.01  # spread
    assert sobolev_grad(phi, SHAPE, 0.0) is phi


def test_imdiff_debias_removes_the_interpolation_noise_reward():
    # Two frames of pure white noise (std sigma, no motion): the raw imdiff at a sub-pixel shift
    # s has expectation sigma^2 (1 + a(s)) < 2 sigma^2, so it rewards moving; minus
    # sigma^2 a(s) it is sigma^2 at every shift. Real channel only, so |.| is the plain value.
    from stmr.losses.losses import interp_noise_factor
    torch.manual_seed(0)
    h, w, sigma = 200, 202, 0.1
    shape = [-1, h, w, 2]
    coord = generate_coord_tensor((h, w), "cpu", dtype=torch.float64)
    span = torch.tensor([(h - 1) / 2, (w - 1) / 2], dtype=torch.float64)
    noise = 1.0 + sigma * torch.randn(2, 1, h, w, dtype=torch.float64)  # positive: |.| = value
    moving = torch.cat([noise, torch.zeros_like(noise)], 1)
    inputs = Inputs(moving=moving, fixed=None, forward=None, phi_shape=shape)
    inner = (..., slice(2, -2), slice(2, -2))
    for s, a in ((0.0, 1.0), (0.5, 0.5), ((0.5, 0.5), 0.25), (0.3, 0.58)):
        d = torch.tensor(s if isinstance(s, tuple) else (0.0, s), dtype=torch.float64)
        phi = (coord + d / span)[None]
        tr = GridSampleTransformer(phi, shape)
        assert interp_noise_factor(tr.grid)[inner].mean().item() == pytest.approx(a, abs=1e-6)
        mo = ModelOutputs(None, phi, tr)
        raw, _ = im_space_l2_loss(inputs, mo)
        deb, _ = im_space_l2_loss(inputs, mo, noise_var=sigma ** 2)
        assert raw[inner].mean().item() == pytest.approx(sigma ** 2 * (1 + a), rel=0.03)
        assert deb[inner].mean().item() == pytest.approx(sigma ** 2, rel=0.03)


def test_charbonnier_imdiff_is_l2_for_small_and_linear_for_large_residuals():
    # frame 1 = frame 0 + a residual r, identity motion: the per-pixel loss is rho(r)
    eps = 0.02
    r = torch.tensor([1e-4, 2e-3, 0.02, 0.2, 2.0], dtype=torch.float64).view(1, 1, 1, 5)
    base = torch.full((1, 1, 1, 5), 3.0, dtype=torch.float64)
    mag = torch.cat([base, base + r])
    moving = torch.cat([mag, torch.zeros_like(mag)], 1)
    shape = [-1, 1, 5, 2]
    coord = generate_coord_tensor((1, 5), "cpu", dtype=torch.float64)
    mo = ModelOutputs(None, coord[None], GridSampleTransformer(coord[None], shape))
    inputs = Inputs(moving=moving, fixed=None, forward=None, phi_shape=shape)
    l2, _ = im_space_l2_loss(inputs, mo)
    ch, _ = im_space_l2_loss(inputs, mo, penalty="charbonnier", eps=eps)
    assert torch.allclose(l2.flatten(), r.flatten() ** 2)
    assert ch.flatten()[:2] == pytest.approx(r.flatten()[:2] ** 2, rel=0.01)  # |r| << eps: r^2
    assert ch.flatten()[-1].item() == pytest.approx(2 * eps * 2.0, rel=0.02)  # |r| >> eps: 2 eps |r|
    assert (ch <= l2 + 1e-15).all()
