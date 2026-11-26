"""TensorBoard image grids (HWC uint8)."""

import io
import math

import matplotlib.pyplot as plt
import numpy as np
import torch
from flow_vis import flow_to_color
from matplotlib.axes import Axes
from PIL import Image
from torchvision.utils import make_grid

from stmr.data.data_utils import magnitude


def _to_uint8(grid: torch.Tensor) -> torch.Tensor:
    return (grid * 255).cpu().to(torch.uint8).permute(1, 2, 0)


def _to_flow_uv(field: torch.Tensor) -> torch.Tensor:
    # Fields here are [..., H, W, 2] in normalised [-1, 1] units, channels in (row/y, col/x)
    # order. flow_vis reads channel 0 as horizontal u and channel 1 as vertical v, so swap them,
    # and convert to pixels: on a non-square image one normalised unit is a different number of
    # pixels per axis, which would otherwise skew the hue (direction) of the colour wheel.
    H, W = field.shape[-3:-1]
    return torch.stack([field[..., 1] * (W - 1) / 2, field[..., 0] * (H - 1) / 2], dim=-1)


def _flow_colors(field: torch.Tensor) -> torch.Tensor:
    uv = _to_flow_uv(field).numpy()
    cols = [torch.from_numpy(flow_to_color(f, convert_to_bgr=False)).permute(2, 0, 1) for f in uv]
    return make_grid(cols, nrow=5).permute(1, 2, 0)


def prep_flow_vis(rel_phi: torch.Tensor) -> torch.Tensor:
    """Colour-wheel displacement phi - x, [T-1, H, W, 2]."""
    return _flow_colors(rel_phi)


def prep_vel_vis(rel_vel: torch.Tensor) -> list[torch.Tensor]:
    """Colour-wheel velocity and its norm, [T-1, H, W, 2]."""
    vel_norm = make_grid([torch.linalg.norm(v, dim=-1).unsqueeze(0) for v in rel_vel], nrow=5,
                         normalize=True)
    return _flow_colors(rel_vel), _to_uint8(vel_norm)


def prep_sim_meas_vis(sim_meas: torch.Tensor) -> list[torch.Tensor]:
    """The per-entry k-space residual [T, 2, H, W], linear and log."""
    sim_meas = sim_meas.sum(dim=1, keepdim=True)
    sim_grid = make_grid(list(sim_meas), nrow=5, normalize=True)
    log_sim_grid = make_grid(list(torch.log(sim_meas)), nrow=5, normalize=True)
    return _to_uint8(sim_grid), _to_uint8(log_sim_grid)


def prep_map_vis(maps: torch.Tensor) -> torch.Tensor:
    """[B, H, W] or [B, 1, H, W] scalar maps (imdiff energy, grad_phi)."""
    if maps.dim() == 4:
        maps = maps.sum(dim=1)
    return _to_uint8(make_grid(maps.unsqueeze(1), nrow=5, normalize=True, pad_value=1))


def prep_moved_img_vis(moved_mag: torch.Tensor, moving: torch.Tensor) -> list[torch.Tensor]:
    """|warp(x_t)| [T-1, 1, H, W] next to |x_{t+1}| (red = target, green/blue = warped)."""
    target = magnitude(moving.detach().cpu()[1:])
    moved = moved_mag.squeeze(1)
    reg_last = make_grid([torch.stack([target[-1], moved[-1], moved[-1]])], nrow=2, normalize=True)
    reg_all = make_grid([torch.stack([im, m, m]) for im, m in zip(target, moved, strict=True)],
                        nrow=6, normalize=True)
    reg_imspace = make_grid(moved.unsqueeze(1), nrow=6, normalize=True)
    moving_im = make_grid(target.unsqueeze(1), nrow=6, normalize=True)
    return _to_uint8(reg_last), _to_uint8(reg_all), _to_uint8(reg_imspace), _to_uint8(moving_im)


def prep_image_space_comp(moving: torch.Tensor, gt_im: torch.Tensor) -> torch.Tensor:
    """|gt| (red) vs |x| (green/blue) per frame."""
    gt, x = magnitude(gt_im.detach().cpu()), magnitude(moving.detach().cpu())
    grid = make_grid([torch.stack([g, m, m]) for g, m in zip(gt, x, strict=True)], nrow=5,
                     normalize=True)
    return _to_uint8(grid)


def prep_recon(recon: torch.Tensor) -> torch.Tensor:
    """|x| per frame."""
    return _to_uint8(make_grid(magnitude(recon.detach().cpu()).unsqueeze(1), nrow=5, normalize=True))


def draw_deformed_grid(phi: torch.Tensor, ax: Axes) -> None:
    """phi [H, W, 2] (y, x) as a deformed grid, every ~H/32-th line."""
    for i in range(0, phi.shape[0], math.ceil(phi.shape[0] / 32)):
        ax.plot(phi[i, :, 1], -phi[i, :, 0], 'r-', linewidth=0.5)
    for i in range(0, phi.shape[1], math.ceil(phi.shape[1] / 32)):
        ax.plot(phi[:, i, 1], -phi[:, i, 0], 'r-', linewidth=0.5)
    ax.grid(True)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_frame_on(False)
    ax.tick_params(tick1On=False)


def prep_grid_def_vis(last_phi: torch.Tensor) -> torch.Tensor:
    fig, ax = plt.subplots()
    draw_deformed_grid(last_phi, ax)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return torch.from_numpy(np.array(Image.open(buf)))
