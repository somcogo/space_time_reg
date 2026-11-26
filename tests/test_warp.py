"""The warp convention, checked against plain array indexing (no grid_sample involved):

  phi = x + u (normalised, channels (y, x)), u = (dy, dx) px  =>  warp(I, phi)[i, j] = I[i+dy, j+dx]

i.e. a pull-back. With warp(I_t, phi_t) = I_{t+1} this means the content of frame t+1 at pixel p
came from p + u in frame t: the anatomy moved by -u. Non-square images and different dy, dx catch a
swapped (y, x) order or a span of H where W was meant."""
import pytest
import torch

from stmr.utils.spatial_transformer import GridSampleTransformer
from stmr.utils.spatial_utils import generate_coord_tensor

H, W = 20, 33


def _phi(dy, dx, h=H, w=W, dtype=torch.float64):
    coord = generate_coord_tensor((h, w), "cpu", dtype=dtype)
    span = torch.tensor([(h - 1) / 2, (w - 1) / 2], dtype=dtype)
    return (coord + torch.tensor([dy, dx], dtype=dtype) / span)[None]


def test_coord_tensor_layout():
    c = generate_coord_tensor((H, W), "cpu").reshape(H, W, 2)
    assert torch.allclose(c[:, 0, 0], torch.linspace(-1, 1, H))   # channel 0 = row (y)
    assert torch.allclose(c[0, :, 1], torch.linspace(-1, 1, W))   # channel 1 = column (x)
    assert (c[:, :, 0] == c[:, :1, 0]).all() and (c[:, :, 1] == c[:1, :, 1]).all()


def test_identity_warp_is_exact():
    img = torch.randn(2, 3, H, W, dtype=torch.float64)
    phi = _phi(0, 0).expand(2, -1, -1)
    assert torch.allclose(GridSampleTransformer(phi, [-1, H, W, 2]).apply(img), img, atol=1e-12)
    # float32 (the pipeline's precision): the float32 grid is exact to a few 1e-6
    phi32 = generate_coord_tensor((H, W), "cpu")[None]
    out32 = GridSampleTransformer(phi32, [-1, H, W, 2]).apply(img.float()[:1])
    assert (out32 - img.float()[:1]).abs().max() < 1e-5


@pytest.mark.parametrize("dy, dx", [(2, 0), (0, 3), (-1, 4), (3, -2)])
def test_integer_shift_is_pull_back_indexing(dy, dx):
    img = torch.randn(1, 2, H, W, dtype=torch.float64)
    out = GridSampleTransformer(_phi(dy, dx), [-1, H, W, 2]).apply(img)[0]
    ys, xs = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    src_y, src_x = ys + dy, xs + dx
    inside = (src_y >= 0) & (src_y < H) & (src_x >= 0) & (src_x < W)
    expected = torch.zeros_like(out)
    expected[:, inside] = img[0][:, src_y[inside], src_x[inside]]
    assert torch.allclose(out, expected, atol=1e-10)  # zeros outside the image


def test_subpixel_shift_is_linear_interpolation():
    img = torch.randn(1, 1, H, W, dtype=torch.float64)
    out = GridSampleTransformer(_phi(0, 0.25), [-1, H, W, 2]).apply(img)[0, 0]
    expected = 0.75 * img[0, 0, :, :-1] + 0.25 * img[0, 0, :, 1:]
    assert torch.allclose(out[:, :-1], expected, atol=1e-10)


def test_warp_moves_a_blob_against_the_displacement():
    # A blob at (10, 12); warping with u = (0, +3) px samples from 3 px to the right, so the blob
    # appears 3 px to the left, at column 9.
    img = torch.zeros(1, 1, H, W, dtype=torch.float64)
    img[0, 0, 10, 12] = 1
    out = GridSampleTransformer(_phi(0, 3), [-1, H, W, 2]).apply(img)[0, 0]
    assert out[10, 9] == pytest.approx(1.0) and out.sum() == pytest.approx(1.0)
