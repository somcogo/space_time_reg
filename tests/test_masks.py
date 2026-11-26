from types import SimpleNamespace

import pytest
import torch

from stmr.data.data_utils import get_kspace_mask

_SHAPE = (12, 2, 204, 8)  # [T, 2, H, W], H = the challenge's 204 phase-encode rows


def _mask(**kw):
    cfg = SimpleNamespace(**{"mask": "st", "factor": 4, "acs_lines": 24, **kw})
    return get_kspace_mask(cfg, _SHAPE)


def _rows(mask, t=0):
    return set(torch.nonzero(mask[t, 0, :, 0]).flatten().tolist())


@pytest.mark.parametrize("factor, n_rows", [(4, 69), (8, 47), (10, 42)])
def test_standard_mask_matches_the_challenge_masks(factor, n_rows):
    # The AccFactor04/08/10 cine masks of P001 sample 69 / 47 / 42 of 204 rows: rows 0, f, 2f, ...
    # and the 24 ACS rows 90..113.
    rows = _rows(_mask(factor=factor))
    assert len(rows) == n_rows
    assert set(range(90, 114)) <= rows and set(range(0, 204, factor)) <= rows


def test_mask_is_static_full_rows_and_bool():
    m = _mask()
    assert m.dtype == torch.bool and m.shape == _SHAPE
    assert all(torch.equal(m[0], m[t]) for t in range(_SHAPE[0]))     # same rows every frame
    assert torch.equal(m, m[..., :1].expand_as(m))                    # full rows along W
    assert torch.equal(m[:, 0], m[:, 1])                              # both complex channels


def test_full_mask_samples_everything():
    assert _mask(mask="full").all()
    assert torch.equal(_mask(mask="full"), _mask(factor=1))           # factor 1 is also full


def test_unknown_mask_raises():
    with pytest.raises(ValueError, match="Unknown mask"):
        _mask(mask="kt")
