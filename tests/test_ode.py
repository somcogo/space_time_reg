import torch
from torch import nn

from stmr.config import Config
from stmr.registration import get_model_outputs
from stmr.utils.spatial_utils import generate_coord_tensor

PHI_SHAPE = [-1, 8, 10, 2]


class _ConstVelocity(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(c))

    def forward(self, t, x):
        return self.c.expand_as(x)


class _LinearVelocity(nn.Module):
    """v(x) = a * x per component: the exact flow over unit time is x * exp(a)."""

    def __init__(self, a):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(a))

    def forward(self, t, x):
        return self.a * x


def _config(step_size=0.1):
    return Config(device="cpu", time_points=3, solver="euler", step_size=step_size).finalize()


def test_zero_velocity_flow_is_identity():
    coord = generate_coord_tensor((8, 10), "cpu")
    abs_phi = get_model_outputs(_config(), _ConstVelocity([0.0, 0.0]), coord, PHI_SHAPE).abs_phi
    assert torch.equal(abs_phi, coord.expand(2, -1, -1))


def test_constant_velocity_translates_grid_by_v():
    coord = generate_coord_tensor((8, 10), "cpu")
    shift = [0.1, -0.2]
    abs_phi = get_model_outputs(_config(), _ConstVelocity(shift), coord, PHI_SHAPE).abs_phi
    assert torch.allclose(abs_phi, coord.expand(2, -1, -1) + torch.tensor(shift), atol=1e-6)


def test_flow_integrates_over_unit_time():
    # Euler with step h on x' = a x gives x (1 + a h)^(1/h) -> x exp(a): a check that the solve
    # spans t in [0, 1] with the configured step, and that the velocity is evaluated along the path.
    coord = generate_coord_tensor((8, 10), "cpu", dtype=torch.float64)
    a = 0.3
    for h in (0.5, 0.1):
        phi = get_model_outputs(_config(step_size=h), _LinearVelocity(a).double(), coord,
                                PHI_SHAPE).abs_phi
        assert torch.allclose(phi, coord * (1 + a * h) ** round(1 / h), atol=1e-12)
