"""ESPIRiT sensitivity maps (data_utils.estimate_maps_espirit / _espirit_frame): synthetic maps
recovered up to a phase, normalisation, the phase reference, only the ACS rows used, the top
eigenvalue as a support, the crop, the fit on real data against the ACS / RSS maps, devices, and
the map_method dispatch in _cmr_operators."""
from types import SimpleNamespace

import pytest
import torch

from stmr.config import Config
from stmr.data.data_utils import (_acs_rows, _cmr_challenge_slice, _cmr_operators, _espirit_frame,
                                  _to_cplx, estimate_maps_acs, estimate_maps_espirit)
from stmr.data.fft_utils import SenseFT, SenseIFT
from test_sense import _coils_complex, _smooth_scene, needs_data

ACS = 24
CPU = SimpleNamespace(device="cpu")
FAST = SimpleNamespace(device="cuda:0" if torch.cuda.is_available() else "cpu")
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def scene():
    """The smooth synthetic scene of test_sense (real positive image, smooth complex maps, 6 coils,
    float64), one frame, with its ESPIRiT maps (crop 0) and the top eigenvalue."""
    img, s_true, k = _smooth_scene(t=1)
    rows = _acs_rows(k.shape[-2], ACS)
    _, ev = _espirit_frame(_to_cplx(k)[0, 0][:, sorted(rows), :], k.shape[-2], k.shape[-1])
    return SimpleNamespace(img=img, s_true=s_true, k=k, rows=rows, ev=ev,
                           maps=estimate_maps_espirit(CPU, k, rows),
                           inside=img > 0.3 * img.max(), outside=img < 0.005 * img.max())


def _power(maps: torch.Tensor) -> torch.Tensor:
    """sum_c |S_c|^2 of [T, 2C, D, H, W] maps -> [T, D, H, W]."""
    return maps.unflatten(1, (-1, 2)).pow(2).sum((1, 2))


# ---------------------------------------------------------------- synthetic

def test_espirit_recovers_smooth_true_maps_up_to_a_phase(scene):
    # |<S_true(r), S(r)>| = 1 means the same unit vector up to a phase at pixel r.
    s = _coils_complex(scene.maps)[:, :, 0]                                   # [T, C, h, w]
    inner = (scene.s_true.conj()[None] * s).sum(1).abs()
    assert inner[:, scene.inside].min() > 0.9995


def test_espirit_maps_are_normalised_and_in_the_kspace_layout(scene):
    assert scene.maps.shape == scene.k.shape and scene.maps.dtype == scene.k.dtype
    power = _power(scene.maps)
    assert torch.allclose(power, torch.ones_like(power), atol=1e-8)          # crop 0: everywhere


def test_espirit_phase_follows_the_acs_reference(scene):
    # The per-pixel eigenvector phase is arbitrary; it is rotated so <S_acs, S> is real and >= 0.
    # The ACS / RSS maps recover this scene's maps, so the aligned ESPIRiT maps are the true ones.
    s = _coils_complex(scene.maps)[:, :, 0]
    ref = _coils_complex(estimate_maps_acs(scene.k, scene.rows, 0.0))[:, :, 0]
    z = (ref.conj() * s).sum(1)
    assert z.imag.abs().max() < 1e-10 and (z.real >= 0).all()
    err = (s - scene.s_true[None])[:, :, scene.inside].norm() / scene.s_true[:, scene.inside].norm()
    assert err < 1e-2, f"relative map error inside the object {err:.2e}"


def test_espirit_uses_only_the_acs_rows(scene):
    only_acs = torch.zeros_like(scene.k)
    rows = sorted(scene.rows)
    only_acs[..., rows, :] = scene.k[..., rows, :]
    assert torch.allclose(estimate_maps_espirit(CPU, only_acs, scene.rows), scene.maps, atol=1e-10)


def test_espirit_top_eigenvalue_marks_the_object(scene):
    # G(r) S(r) = S(r) where there is signal; the top eigenvalue falls off where there is none.
    assert scene.ev[scene.inside].min() > 0.999
    assert scene.ev[scene.outside].median() < 0.5


def test_espirit_crop_zeroes_exactly_the_low_eigenvalue_pixels(scene):
    maps = estimate_maps_espirit(CPU, scene.k, scene.rows, crop=0.9)
    power = _power(maps)[0, 0]
    kept = power > 0.5
    assert torch.equal(kept, scene.ev > 0.9)
    assert torch.allclose(power[kept], torch.ones_like(power[kept]), atol=1e-8)
    assert (power[~kept] == 0).all()
    assert kept[scene.inside].all()


@needs_cuda
def test_espirit_on_the_gpu_returns_the_same_maps_on_the_kspace_device(scene):
    maps = estimate_maps_espirit(SimpleNamespace(device="cuda:0"), scene.k, scene.rows)
    assert maps.device == scene.k.device                                      # CPU, like 'acs'
    assert torch.allclose(maps, scene.maps, atol=1e-8)


# ---------------------------------------------------------------- dispatch

@pytest.mark.parametrize("method", ["acs", "espirit"])
def test_map_method_selects_the_estimator(scene, method):
    cfg = Config.from_dict(dict(dataset="cmr_P001", multicoil=True, map_method=method, device="cpu"))
    mask = torch.ones_like(scene.k, dtype=torch.bool)
    full_forw, *_ = _cmr_operators(cfg, scene.k, mask)
    expected = (estimate_maps_acs(scene.k, scene.rows, 0.0) if method == "acs" else scene.maps)
    assert torch.allclose(full_forw.maps, expected, atol=1e-10)


def test_unknown_map_method_raises():
    cfg = Config.from_dict(dict(dataset="cmr_P001", multicoil=True, map_method="espirt", device="cpu"))
    k = torch.zeros(1, 4, 1, 32, 8)
    with pytest.raises(ValueError, match="unknown map_method='espirt'"):
        _cmr_operators(cfg, k, torch.ones_like(k, dtype=torch.bool))


# ---------------------------------------------------------------- real data

@pytest.fixture(scope="module")
def p001():
    """P001 SAX slice 0, frames 0-1 (frame 1 is sign-flipped against frame 0): full multi-coil
    k-space [2, 20, 1, 204, 512] and its ESPIRiT (GPU if available) and ACS / RSS maps."""
    y = _cmr_challenge_slice("001", [0], "sax", "MultiCoil")[:2]
    rows = _acs_rows(y.shape[-2], ACS)
    return SimpleNamespace(y=y, rows=rows, espirit=estimate_maps_espirit(FAST, y, rows),
                           acs=estimate_maps_acs(y, rows, 0.0))


def _residual(y: torch.Tensor, maps: torch.Tensor) -> float:
    """Full-sampling misfit of the SENSE model, ||y - A A^H y|| / ||y||."""
    return float((y - SenseFT(maps)(SenseIFT(maps)(y))).norm() / y.norm())


@needs_data
def test_espirit_fits_p001_better_than_the_acs_maps_in_every_frame(p001):
    # 2026-11-24: 0.101 vs 0.130 per frame (ACS / RSS maps miss the object's edges).
    for t in range(len(p001.y)):
        sl = slice(t, t + 1)
        r_esp, r_acs = _residual(p001.y[sl], p001.espirit[sl]), _residual(p001.y[sl], p001.acs[sl])
        assert r_esp < 0.11 and r_esp < 0.85 * r_acs, f"frame {t}: espirit {r_esp:.3f}, acs {r_acs:.3f}"


@needs_data
def test_espirit_top_eigenvalue_on_p001(p001):
    # ~1 in the body, low in the air (2026-11-24: body median 0.999, air median 0.36).
    y = p001.y
    _, ev = _espirit_frame(_to_cplx(y.to(FAST.device))[0, 0][:, sorted(p001.rows), :], *y.shape[-2:])
    rss = SenseIFT(p001.acs[:1])(y[:1]).pow(2).sum(1).sqrt()[0, 0].to(ev.device)
    body, air = rss > 0.1 * rss.max(), rss < 0.01 * rss.max()
    assert ev[body].median() > 0.99 and ev[body].quantile(0.01) > 0.95
    assert ev[air].median() < 0.6


@needs_data
def test_espirit_maps_on_p001_are_normalised(p001):
    power = _power(p001.espirit)
    assert torch.allclose(power, torch.ones_like(power), atol=1e-4)
