import torch
import torch.nn.functional as F


def fin_diff_gradient(f: torch.Tensor, axis: int) -> torch.Tensor:
    """Unscaled central difference f[i+1] - f[i-1] along spatial axis `axis` (0 = rows/H,
    1 = cols/W) of f [B, H, W, C], replicate-padded, so one-sided f[1] - f[0] at the borders.
    Not divided by the spacing: callers normalise by the identity map's own difference
    (see losses._pixel_phi_Jacobian)."""
    x = f.permute(0, 3, 1, 2)                                    # [B, C, H, W]
    pad = (0, 0, 1, 1) if axis == 0 else (1, 1, 0, 0)            # (W_l, W_r, H_t, H_b)
    x = F.pad(x, pad, mode='replicate')
    if axis == 0:
        d = x[:, :, 2:, :] - x[:, :, :-2, :]
    else:
        d = x[:, :, :, 2:] - x[:, :, :, :-2]
    return d.permute(0, 2, 3, 1)                                 # [B, H, W, C]


def get_Jacobian(field: torch.Tensor, shape: list) -> torch.Tensor:
    """Finite-difference Jacobian of field [B, H*W, C] on the grid `shape` [-1, H, W, C]:
    [B, H, W, C (component), 2 (d/dy, d/dx)]."""
    f = field.reshape(shape)
    return torch.stack([fin_diff_gradient(f, axis) for axis in range(2)], dim=-1)
