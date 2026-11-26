"""Motion metrics, in pixels and per image region.

``phi`` is the pipeline's deformation [T-1, H*W, 2] in normalised [-1, 1] coordinates, channels
(row/y, col/x), applied as a pull-back: warp(I_t, phi_t) ~ I_{t+1}. Displacements u = phi - x are
reported in pixels. Images are complex [T, 2, H, W].

- endpoint_error: against a known motion (synth_flow frames only) -- the direct check.
- fold_stats: det(D phi) <= 0 marks a fold (a non-invertible, non-physical deformation).
- warp_residual: how much warping with phi lowers the frame-to-frame difference. Not a proof
  that the motion is right (noise, non-motion intensity change and motion along edges or in flat
  regions decouple the two), but on the GT frames it shows whether phi explains the true frames,
  not just the recon it was trained with.
"""

import torch

from stmr.data.data_utils import magnitude
from stmr.losses.losses import _pixel_phi_Jacobian
from stmr.metrics.metric_utils import cmrx_crop
from stmr.utils.spatial_transformer import GridSampleTransformer
from stmr.utils.spatial_utils import generate_coord_tensor


def heart_crop(H: int, W: int, device=None) -> torch.Tensor:
    """[H, W] bool: the CMRxRecon ranking crop (metric_utils.cmrx_crop)."""
    h_from, h_to, w_from, w_to = cmrx_crop(H, W)
    m = torch.zeros(H, W, dtype=torch.bool, device=device)
    m[h_from:h_to, w_from:w_to] = True
    return m


def regions(gt_im: torch.Tensor) -> dict:
    """[H, W] masks: heart crop, tissue (mean magnitude > 10% of the max) and air (below 3% of
    the max in every frame, i.e. nothing to track)."""
    mag = magnitude(gt_im)
    return {
        "crop": heart_crop(*mag.shape[-2:], device=mag.device),
        "tissue": mag.mean(0) > 0.10 * mag.max(),
        "air": mag.max(0).values < 0.03 * mag.max(),
    }


def displacement_px(phi: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """[B, H*W, 2] normalised deformation -> [B, H, W, 2] displacement (dy, dx) in pixels."""
    coord = generate_coord_tensor((H, W), phi.device).to(phi.dtype)
    span = torch.tensor([(H - 1) / 2, (W - 1) / 2], device=phi.device, dtype=phi.dtype)
    return ((phi - coord) * span).reshape(-1, H, W, 2)


def endpoint_error(phi: torch.Tensor, gt_phi: torch.Tensor, gt_im: torch.Tensor) -> dict:
    """Mean |u - u*| in pixels per region, next to the mean true motion |u*| (= the error of
    predicting no motion). epe_rel_crop = epe_crop / gt_motion_crop: 0 is perfect, 1 is no better
    than zero motion."""
    H, W = gt_im.shape[-2:]
    u, u_gt = displacement_px(phi, H, W), displacement_px(gt_phi.to(phi), H, W)
    err, motion = (u - u_gt).norm(dim=-1), u_gt.norm(dim=-1)
    out = {}
    for name, m in regions(gt_im.to(phi.device)).items():
        out[f"epe_{name}"] = err[:, m].mean().item()
        out[f"gt_motion_{name}"] = motion[:, m].mean().item()
    out["epe_rel_crop"] = out["epe_crop"] / max(out["gt_motion_crop"], 1e-12)
    return out


def fold_stats(phi: torch.Tensor, H: int, W: int) -> dict:
    """Smallest det(D phi) and the fraction of folded pixels (det <= 0)."""
    coord = generate_coord_tensor((H, W), phi.device).to(phi.dtype)
    detJ = torch.linalg.det(_pixel_phi_Jacobian(phi, coord, [-1, H, W, 2]))
    return {"detJ_min": detJ.min().item(), "fold_frac": (detJ <= 0).float().mean().item()}


def warp_residual(images: torch.Tensor, phi: torch.Tensor) -> dict:
    """sum_t || |I_{t+1}| - |warp(I_t, phi_t)| ||^2 / sum_t || |I_{t+1}| - |I_t| ||^2, over the
    whole image and the heart crop (the complex frame is warped, as in the imdiff loss).
    1 = no better than no motion, < 1 = phi explains part of the frame-to-frame change."""
    H, W = images.shape[-2:]
    phi = phi.to(images)
    warped = GridSampleTransformer(phi, [-1, H, W, 2]).apply(images[:-1])
    target = magnitude(images[1:])
    res = (target - magnitude(warped)) ** 2
    base = (target - magnitude(images[:-1])) ** 2
    crop = heart_crop(H, W, device=images.device)
    return {"warp_residual_ratio": (res.sum() / base.sum()).item(),
            "warp_residual_ratio_crop": (res[:, crop].sum() / base[:, crop].sum()).item()}
