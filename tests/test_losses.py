import math
from types import SimpleNamespace

import torch

from stmr.config import Config
from stmr.data.fft_utils import MaskedFT, fft2c
from stmr.data.recon_init import get_functions, pack_measurements
from stmr.losses.losses import (
    _pixel_phi_Jacobian,
    calculate_losses,
    get_loss_specs,
    grad_phi_loss,
    im_space_l2_loss,
    similarity_loss,
)
from stmr.losses.recon_reg import get_recon_regularizer
from stmr.state import Inputs, ModelOutputs
from stmr.utils.spatial_transformer import GridSampleTransformer
from stmr.utils.spatial_utils import generate_coord_tensor


def _affine_px(A, h, w):
    """Deformation X -> A X in pixel coordinates (about the centre), as normalised abs_phi."""
    coord = generate_coord_tensor((h, w), "cpu", dtype=torch.float64)
    span = torch.tensor([(h - 1) / 2, (w - 1) / 2], dtype=torch.float64)
    return coord, (((coord * span) @ torch.tensor(A, dtype=torch.float64).T) / span)[None]


def test_pixel_jacobian_of_an_affine_map_is_its_matrix():
    h, w = 12, 30
    A = [[1.02, 0.03], [-0.01, 0.97]]
    coord, phi = _affine_px(A, h, w)
    J = _pixel_phi_Jacobian(phi, coord, [-1, h, w, 2])
    assert torch.allclose(J, torch.tensor(A, dtype=torch.float64).expand_as(J), atol=1e-12)


def test_grad_phi_is_zero_for_identity_and_translation():
    h, w = 8, 11
    coord = generate_coord_tensor((h, w), "cpu")
    for phi in (coord[None], coord[None] + torch.tensor([0.1, -0.05])):
        loss = grad_phi_loss(ModelOutputs(None, phi, None), coord, [-1, h, w, 2])
        assert loss.shape == (1, h, w) and loss.abs().max() < 1e-5


def test_grad_phi_is_isotropic_on_non_square_grid():
    """The same pixel-space stretch / shear costs the same along either axis, and the loss is
    invariant to rotating the deformation, even when H != W."""
    h, w, e = 12, 30, 0.01

    def loss(A):
        coord, phi = _affine_px(A, h, w)
        return grad_phi_loss(ModelOutputs(None, phi, None), coord, [-1, h, w, 2])

    assert torch.allclose(loss([[1 + e, 0], [0, 1]]), loss([[1, 0], [0, 1 + e]]))
    assert torch.allclose(loss([[1, e], [0, 1]]), loss([[1, 0], [e, 1]]))
    th = math.radians(30)
    R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=torch.float64)
    B = torch.tensor([[1.02, 0.01], [-0.005, 0.99]], dtype=torch.float64)
    assert torch.allclose(loss(B.tolist()), loss((R @ B @ R.T).tolist()))
    # the same value at the (replicate-padded) border as in the interior for an affine map
    assert torch.allclose(loss(B.tolist()), loss(B.tolist())[0, h // 2, w // 2].expand(1, h, w))


def test_imdiff_is_zero_when_the_warp_explains_the_frames():
    # frame 1 = frame 0 pulled back by a 2 px shift; imdiff with that shift is ~0 away from the
    # border, and not without it.
    h, w = 16, 24
    coord = generate_coord_tensor((h, w), "cpu", dtype=torch.float64)
    span = torch.tensor([(h - 1) / 2, (w - 1) / 2], dtype=torch.float64)
    phi = (coord + torch.tensor([0., 2.], dtype=torch.float64) / span)[None]
    f0 = torch.randn(1, 2, h, w, dtype=torch.float64)
    f1 = GridSampleTransformer(phi, [-1, h, w, 2]).apply(f0)
    moving = torch.cat([f0, f1])
    inputs = Inputs(moving=moving, fixed=None, forward=None, phi_shape=[-1, h, w, 2])
    loss, moved = im_space_l2_loss(inputs, ModelOutputs(None, phi, GridSampleTransformer(phi, [-1, h, w, 2])))
    assert loss.shape == (1, 1, h, w) and loss.max() < 1e-20
    ident = coord[None]
    loss_id, _ = im_space_l2_loss(inputs, ModelOutputs(None, ident, GridSampleTransformer(ident, [-1, h, w, 2])))
    assert loss_id.mean() > 0.1


def test_data_fidelity_is_zero_for_consistent_data_and_ignores_unmeasured_rows():
    h, w = 8, 10
    mask = torch.zeros(3, 2, h, w, dtype=torch.bool)
    mask[:, :, ::2] = True
    x = torch.randn(3, 2, h, w, dtype=torch.float64)
    fixed = mask * fft2c(x)
    inputs = Inputs(moving=x, fixed=fixed, forward=MaskedFT(mask), phi_shape=[-1, h, w, 2])
    assert similarity_loss(inputs).abs().max() < 1e-20
    # changing x only in unmeasured k-space rows leaves the loss at 0
    k = fft2c(x)
    k[:, :, 1::2] += 1.0
    from stmr.data.fft_utils import ifft2c
    inputs.moving = ifft2c(k)
    assert similarity_loss(inputs).abs().max() < 1e-20


def test_joint_recon_loss_is_the_init_energy():
    # sim + recon_reg must be exactly the nmAPG init's per-frame energy averaged over the T frames,
    # with the gradient the init's analytic path uses.
    config = Config(device="cpu", time_points=2, lambda_recon=0.04).finalize()
    g = torch.Generator().manual_seed(0)
    T, h, w = 2, 32, 48
    x = 0.05 * torch.randn(T, 2, h, w, generator=g, dtype=torch.float64)
    mask = torch.zeros(T, 2, h, w, dtype=torch.bool)
    mask[:, :, ::3] = True
    kdata = mask * fft2c(0.05 * torch.randn(T, 2, h, w, generator=g, dtype=torch.float64))
    reg = get_recon_regularizer(SimpleNamespace(device="cpu", recon_scale=3.55, reg_alpha=1.0,
                                                reg_beta=3.0)).double()
    *_, energy_and_grad = get_functions(config, reg)
    energy, grad = energy_and_grad(x, pack_measurements(kdata, mask))

    moving = x.clone().requires_grad_(True)
    inputs = Inputs(moving=moving, fixed=kdata, forward=MaskedFT(mask), phi_shape=[-1, h, w, 2])
    losses = {k: v for k, v in get_loss_specs(config).items() if k in ("sim", "recon_reg")}
    loss_sum, _ = calculate_losses(inputs, None, None, losses, reg)
    loss_sum.backward()
    assert torch.allclose(loss_sum.detach(), energy.mean(), rtol=1e-10)
    assert (moving.grad - grad / T).norm() / grad.norm() < 1e-8


def test_loss_specs_follow_the_lambdas():
    assert list(get_loss_specs(Config())) == ["sim", "grad_phi", "recon_reg", "imdiff"]
    specs = get_loss_specs(Config(lambda_grad_phi=0, lambda_recon=0, lambda_rl2=0))
    assert list(specs) == ["sim"]
