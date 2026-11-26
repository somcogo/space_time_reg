import torch

from stmr.config import Config
from stmr.models.siren import GroupedSiren, build_velocity_net


def test_last_init_std_gives_random_but_tiny_velocity():
    torch.manual_seed(0)
    net = GroupedSiren(groups=3, layers=[2, 64, 64, 2], last_init_std=1e-6)
    w = net.layers[-1].weight
    assert (w != 0).all() and abs(w.std().item() - 1e-6) < 2e-7
    assert (net.layers[-1].bias == 0).all()
    with torch.no_grad():
        v = net(0., torch.rand(3, 500, 2) * 2 - 1)
    assert v.abs().max() < 1e-4  # ~1e-3 px on a 204 x 512 grid


def test_build_velocity_net_shapes():
    net = build_velocity_net(Config(time_points=5, siren_depth=2, siren_dim=16))
    assert net.groups == 4 and [l.weight.shape for l in net.layers] == [
        (4, 16, 2), (4, 16, 16), (4, 2, 16)]


def test_grouped_siren_matches_per_group_reference():
    # GroupedLinear chunks the points and fuses omega/bias into one baddbmm for speed; output and
    # gradients must equal independent per-group SIRENs, sin(omega * (x @ W^T + b)).
    torch.manual_seed(0)
    net = GroupedSiren(groups=3, layers=[2, 16, 16, 2], omega=30).double()
    for p in net.parameters():
        p.data.normal_(0, 0.1)
    x = (torch.rand(3, 512, 2, dtype=torch.float64) * 2 - 1).requires_grad_()

    def reference(x):
        out = []
        for g in range(3):
            h = x[g]
            for i, layer in enumerate(net.layers):
                h = h @ layer.weight[g].T + layer.bias[g]
                if i < len(net.layers) - 1:
                    h = torch.sin(net.omega * h)
            out.append(h)
        return torch.stack(out)

    out, ref = net(0., x), reference(x)
    assert torch.allclose(out, ref, rtol=1e-12, atol=1e-12)
    grads = torch.autograd.grad(out.square().sum(), [x, *net.parameters()])
    ref_grads = torch.autograd.grad(ref.square().sum(), [x, *net.parameters()])
    for g, r in zip(grads, ref_grads, strict=True):
        assert torch.allclose(g, r, rtol=1e-10, atol=1e-12)
