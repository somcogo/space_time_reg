import pytest

from stmr.config import Config
from stmr.registration import velocity_lr_factor


def test_cosine_decays_from_lr_to_lr_min_by_last_epoch():
    config = Config(lr=1e-4, lr_min=1e-6, epochs=101)
    lrs = [config.lr * velocity_lr_factor(config, s) for s in range(config.epochs)]
    assert lrs[0] == pytest.approx(1e-4)
    assert lrs[50] == pytest.approx(0.5 * (1e-4 + 1e-6))
    assert lrs[-1] == pytest.approx(1e-6)
    assert all(a >= b for a, b in zip(lrs, lrs[1:], strict=False))
