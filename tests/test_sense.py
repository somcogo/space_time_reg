"""Multi-coil (SENSE) operators, coil-map estimation and the multi-coil loader.

Layout conventions these tests pin down:
  image    [T, 2, D, H, W]    or [B, 2, H, W] (nmAPG's folded batches)
  k-space  [T, 2C, D, H, W]   coil-major: channels 2c, 2c+1 = real, imag of coil c
  maps     the k-space layout [T, 2C, D, H, W] (per frame), or [1, 2C, ...] to share one set
           over all frames; folded with fold_slices exactly like the k-space
  mask     the k-space shape (what get_kspace_mask builds from multi-coil k-space)
Single-coil is the special case C = 1 with maps = complex 1, i.e. (re 1, im 0).
"""
from pathlib import Path

import numpy as np
import pytest
import torch

from stmr.data.data_load import fold_slices
from stmr.data.data_utils import (
    _DATA_ROOT,
    _acs_rows,
    _cmr_challenge_slice,
    estimate_maps_acs,
    generate_kt_mask,
)
from stmr.data.fft_utils import (
    FastmriFT,
    FastmriIFT,
    MaskedFT,
    MaskedIFT,
    SenseFT,
    SenseIFT,
    ifft2c_new,
)

_MC = (Path(_DATA_ROOT) / "raw" / "cmrxrecon" / "ChallengeData" / "MultiCoil" / "Cine"
       / "TrainingSet" / "FullSample" / "P001" / "cine_sax.mat")
needs_data = pytest.mark.skipif(not _MC.exists(), reason="multi-coil challenge data not on disk")

T, C, D, H, W = 3, 4, 2, 48, 40
F64 = torch.float64


def _to_complex(x: torch.Tensor, dim: int) -> torch.Tensor:
    """The (real, imag) pair at `dim` -> a complex tensor without that dim."""
    return torch.view_as_complex(x.movedim(dim, -1).contiguous())


def _from_complex(z: torch.Tensor, dim: int) -> torch.Tensor:
    """Inverse of _to_complex: put (real, imag) back at `dim`."""
    return torch.view_as_real(z).movedim(-1, dim)


def _coils_complex(k: torch.Tensor) -> torch.Tensor:
    """[B, 2C, ...] coil-major -> complex [B, C, ...]."""
    return _to_complex(k.unflatten(1, (-1, 2)), 2)


def _coils_real(z: torch.Tensor) -> torch.Tensor:
    """Inverse of _coils_complex: complex [B, C, ...] -> [B, 2C, ...]."""
    return _from_complex(z, 2).flatten(1, 2)


def _rand(*shape):
    return torch.randn(*shape, dtype=F64)


def _normalised_maps(t=T):
    """Random complex maps with sum_c |S_c|^2 = 1 at every pixel and frame, [t, 2C, D, H, W]."""
    z = torch.randn(t, C, D, H, W, dtype=torch.complex128)
    return _coils_real(z / (z.abs() ** 2).sum(1, keepdim=True).sqrt())


def _kt_mask():
    return generate_kt_mask(torch.Size((T, 2 * C, D, H, W)), factor=3, acs=8)


def _centred_fft2(z: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(z, dim=(-2, -1)), norm="ortho"),
                              dim=(-2, -1))


# ---------------------------------------------------------------- operators (synthetic)

@pytest.mark.parametrize("map_frames", [T, 1], ids=["per-frame", "shared"])
def test_sense_forward_is_coil_major_and_matches_per_coil_fft(map_frames):
    # Channels 2c, 2c+1 of A(x)[t] must be the centred FFT of S_c[t] * x[t]. The adjoint test
    # alone does not catch a wrong channel order (forward and adjoint can agree on the same wrong
    # layout), and the order must match the loader's. map_frames = 1 broadcasts one set of maps.
    maps, x = _rand(map_frames, 2 * C, D, H, W), _rand(T, 2, D, H, W)
    y = SenseFT(maps)(x)
    assert y.shape == (T, 2 * C, D, H, W)
    expected = _centred_fft2(_coils_complex(maps) * _to_complex(x, 1)[:, None])   # [T, C, D, H, W]
    assert torch.allclose(y, _coils_real(expected), atol=1e-10)


def test_sense_mask_zeroes_unmeasured_entries():
    maps, x, mask = _rand(T, 2 * C, D, H, W), _rand(T, 2, D, H, W), _kt_mask()
    assert torch.allclose(SenseFT(maps, mask)(x), SenseFT(maps)(x) * mask)


@pytest.mark.parametrize("masked", [False, True], ids=["full", "masked"])
@pytest.mark.parametrize("map_frames", [T, 1], ids=["per-frame", "shared"])
def test_sense_adjoint_dot_product(masked, map_frames):
    # <A x, y> == <x, A^H y> (real inner product on the 2-channel tensors), which is the
    # adjoint that gradients and the analytic nmAPG gradient need.
    maps = _rand(map_frames, 2 * C, D, H, W)
    mask = _kt_mask() if masked else None
    A, AH = SenseFT(maps, mask), SenseIFT(maps, mask)
    x, y = _rand(T, 2, D, H, W), _rand(T, 2 * C, D, H, W)
    Ax, AHy = A(x), AH(y)
    assert Ax.shape == y.shape and AHy.shape == x.shape
    assert torch.allclose((Ax * y).sum(), (x * AHy).sum(), rtol=1e-10)


def test_sense_normal_operator_is_identity_with_normalised_maps():
    # sum_c |S_c|^2 = 1 and full sampling  ->  A^H A = I.
    maps, x = _normalised_maps(), _rand(T, 2, D, H, W)
    assert torch.allclose(SenseIFT(maps)(SenseFT(maps)(x)), x, atol=1e-10)


def test_sense_on_folded_4d_batches_matches_5d():
    # nmAPG works on fold_slices'd [T*D, 2, H, W] batches; the maps folded the same way must give
    # the folded 5D result, each batch item with its own (frame, slice) maps.
    maps = _rand(T, 2 * C, D, H, W)
    x, y = _rand(T, 2, D, H, W), _rand(T, 2 * C, D, H, W)
    fmaps = fold_slices(maps)
    assert torch.allclose(SenseFT(fmaps)(fold_slices(x)), fold_slices(SenseFT(maps)(x)))
    assert torch.allclose(SenseIFT(fmaps)(fold_slices(y)), fold_slices(SenseIFT(maps)(y)))


def test_maps_argument_overrides_the_stored_maps():
    # nmAPG's data fit passes each batch's maps (unpacked from y) instead of the operator's own.
    maps, other = _rand(T, 2 * C, D, H, W), _rand(T, 2 * C, D, H, W)
    x, y, mask = _rand(T, 2, D, H, W), _rand(T, 2 * C, D, H, W), _kt_mask()
    assert torch.equal(SenseFT(other, mask)(x, maps), SenseFT(maps, mask)(x))
    assert torch.equal(SenseIFT(other, mask)(y, maps), SenseIFT(maps, mask)(y))


def test_unit_maps_reproduce_the_single_coil_operators_exactly():
    # C = 1 with maps = complex 1 (re 1, im 0) is the single-coil model y = M F x, bit for bit.
    # (torch.ones would be 1 + 1i: a factor sqrt(2) and a 45 degree phase rotation.)
    x, y = torch.randn(T, 2, D, H, W), torch.randn(T, 2, D, H, W)
    mask = generate_kt_mask(torch.Size((T, 2, D, H, W)), factor=4, acs=8)
    unit = torch.zeros(1, 2, 1, 1, 1)
    unit[:, 0] = 1
    assert torch.equal(SenseFT(unit)(x), FastmriFT()(x))
    assert torch.equal(SenseIFT(unit)(y), FastmriIFT()(y))
    assert torch.equal(SenseFT(unit, mask)(x), MaskedFT(mask)(x))
    assert torch.equal(SenseIFT(unit, mask)(y), MaskedIFT(mask)(y))


# ---------------------------------------------------------------- map estimation (synthetic)

def _smooth_scene(h=96, w=80, c=6, t=3):
    """A real, positive, smooth image that decays to ~0 at the edges, smooth complex maps with
    sum_c |S|^2 = 1, and the full k-space [t, 2c, 1, h, w] of t identical frames."""
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h, dtype=F64),
                            torch.linspace(-1, 1, w, dtype=F64), indexing="ij")
    img = torch.exp(-(xs ** 2 / 0.3 + ys ** 2 / 0.2))
    ang = torch.arange(c, dtype=F64) * 2 * torch.pi / c
    s = torch.stack([torch.exp(-((xs - 1.2 * torch.cos(a)) ** 2 + (ys - 1.2 * torch.sin(a)) ** 2) / 0.8)
                     * torch.exp(1j * (0.8 * torch.cos(a) * xs + 0.5 * torch.sin(a) * ys)) for a in ang])
    s = s / (s.abs() ** 2).sum(0).sqrt()                                      # [c, h, w]
    x = _from_complex(img.to(torch.complex128)[None, None].expand(t, 1, h, w), 1)  # [t, 2, 1, h, w]
    kspace = SenseFT(_coils_real(s[None, :, None]))(x)                         # [t, 2c, 1, h, w]
    return img, s, kspace


def test_estimated_maps_recover_smooth_true_maps():
    # For a real positive image and smooth maps, ACS / RSS recovers the maps themselves, in
    # every frame, normalised and thresholded.
    img, s_true, kspace = _smooth_scene()
    maps = estimate_maps_acs(kspace, sorted(_acs_rows(kspace.shape[-2], 24)), 0.05)
    assert maps.shape == kspace.shape                                          # [T, 2C, 1, h, w]
    s = _coils_complex(maps)[:, :, 0]                                          # [T, C, h, w]
    inside, outside = img > 0.3 * img.max(), img < 0.005 * img.max()
    power = (s.abs() ** 2).sum(1)                                              # [T, h, w]
    assert torch.allclose(power[:, inside], torch.ones_like(power[:, inside]), atol=1e-6)
    assert (power[:, outside] == 0).all()
    err = (s - s_true)[:, :, inside].norm() / s_true[:, inside].norm() / len(s) ** 0.5
    assert err < 1e-2, f"relative map error inside the object {err:.2e}"


def test_estimated_maps_use_only_the_acs_rows():
    # Undersampling outside the ACS must not change the maps: they come from the centre rows.
    _, _, kspace = _smooth_scene()
    rows = sorted(_acs_rows(kspace.shape[-2], 24))
    mask = generate_kt_mask(kspace.shape, factor=4, acs=24)
    assert torch.allclose(estimate_maps_acs(kspace, rows, 0.05),
                          estimate_maps_acs(kspace * mask, rows, 0.05), atol=1e-12)


def test_estimated_maps_are_per_frame():
    # Each frame's maps come from that frame alone (no averaging over T): flipping one frame's
    # sign, as the challenge data does for P001 frames 1, 2, 4, 5, flips only that frame's maps.
    _, _, kspace = _smooth_scene()
    rows = sorted(_acs_rows(kspace.shape[-2], 24))
    flipped = kspace.clone()
    flipped[1] = -flipped[1]
    maps, maps_flipped = estimate_maps_acs(kspace, rows, 0.05), estimate_maps_acs(flipped, rows, 0.05)
    assert torch.allclose(maps_flipped[1], -maps[1], atol=1e-12)
    assert torch.allclose(maps_flipped[[0, 2]], maps[[0, 2]], atol=1e-12)


# ---------------------------------------------------------------- real data (P001 SAX)

@needs_data
def test_multicoil_loader_layout():
    import h5py
    k = _cmr_challenge_slice("001", [0, 3], "sax", "MultiCoil")
    assert k.shape == (12, 20, 2, 204, 512)                        # [T, 2C, D, H, W]
    with h5py.File(_MC, "r") as f:
        raw = f["kspace_full"][:, 3]                                # [T, C, H, W] records
    for c in (0, 7):
        assert np.array_equal(k[:, 2 * c, 1].numpy(), raw["real"][:, c])
        assert np.array_equal(k[:, 2 * c + 1, 1].numpy(), raw["imag"][:, c])


@pytest.fixture(scope="module")
def p001_slice0():
    """P001 SAX slice 0, frames 0-3: full k-space [4, 20, 1, 204, 512] (float64), the coil
    images [4, C, 1, 204, 512] (complex) and their RSS [4, 1, 1, 204, 512]."""
    k = _cmr_challenge_slice("001", [0], "sax", "MultiCoil")[:4].double()
    coil_imgs = _to_complex(ifft2c_new(k.unflatten(1, (-1, 2)).movedim(2, -1)), -1)
    return k, coil_imgs, (coil_imgs.abs() ** 2).sum(1, keepdim=True).sqrt()


@needs_data
def test_sense_with_exact_maps_reproduces_rss(p001_slice0):
    # Maps = full-resolution coil images / RSS, per frame (cheating: built from the full data),
    # make the model exact: A^H y = RSS with zero phase and y = A A^H y. Checks that loader and
    # operators agree on real data, independently of the map estimator.
    y, coil_imgs, rss = p001_slice0
    x = SenseIFT(_coils_real(coil_imgs / rss))(y)
    assert torch.allclose(x[:, 0], rss[:, 0], atol=1e-6 * rss.max())
    assert x[:, 1].abs().max() < 1e-6 * rss.max()
    assert (y - SenseFT(_coils_real(coil_imgs / rss))(x)).norm() / y.norm() < 1e-6


@needs_data
def test_acs_maps_fit_each_frame(p001_slice0):
    # Per-frame maps from the 24 ACS rows. Even so, the ACS / RSS model misses part of the data at
    # full sampling (reference implementation at threshold 0.05: residual 0.163, |A^H y| vs RSS
    # error 0.083 per frame; 0.130 residual unthresholded). Shared maps fit 2-3x worse on this
    # data (frames 1, 2, 4, 5 are sign-flipped; each virtual coil changes phase between frames).
    y, _, rss = p001_slice0
    maps = estimate_maps_acs(y, sorted(_acs_rows(204, 24)), 0.05)
    x = SenseIFT(maps)(y)
    support = rss[:, 0] > 0.05 * rss.amax(dim=(-2, -1), keepdim=True)[:, 0]
    mag = x.pow(2).sum(1).sqrt()
    for t in range(len(y)):
        resid = ((y[t] - SenseFT(maps)(x)[t]).norm() / y[t].norm()).item()
        mag_err = ((mag[t] - rss[t, 0])[support[t]].norm() / rss[t, 0][support[t]].norm()).item()
        assert resid < 0.18, f"frame {t}: full-sampling map residual {resid:.3f}"
        assert mag_err < 0.10, f"frame {t}: |A^H y| vs RSS relative error on the support {mag_err:.3f}"
