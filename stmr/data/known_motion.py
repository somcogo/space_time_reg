"""Known-motion test frames: the real first frame carried along a known deformation.

The motion learned on real frames has no ground truth. Here the frames are replaced by frame 0
warped, frame after frame, by a *known* motion, so the learned motion can be scored against it
(stmr.metrics.motion_metrics.endpoint_error). Fresh noise at the level measured in the real
frames is added. Enabled by ``Config.synth_flow``.
"""

import torch

from stmr.data.data_utils import magnitude
from stmr.utils.spatial_transformer import GridSampleTransformer
from stmr.utils.spatial_utils import generate_coord_tensor


def noise_sigma(gt_im: torch.Tensor) -> torch.Tensor:
    """Per-channel noise std from frame-to-frame differences in air (pixels below 3% of the max
    in every frame). Approximate: selecting pixels by darkness biases it slightly low."""
    mag = magnitude(gt_im)
    air = mag.max(0).values < 0.03 * mag.max()
    diff = gt_im[1:] - gt_im[:-1]
    return (diff[:, :, air].pow(2).mean() / 2).sqrt()


def known_flow(config, T: int, H: int, W: int, device=None) -> torch.Tensor:
    """The known deformation phi [T-1, H*W, 2], in the pipeline's convention
    (warp(I_t, phi_t) = I_{t+1})."""
    coord = generate_coord_tensor((H, W), device)
    if config.synth_flow == "analytic":
        # Smooth field with synth_flow_amp px per component; the sign flips every interval so
        # the frames oscillate instead of drifting out of the field of view.
        span = torch.tensor([(H - 1) / 2, (W - 1) / 2], device=device)
        y, x = coord.unbind(-1)
        u = config.synth_flow_amp * torch.stack([torch.cos(3 * x), torch.sin(3 * y)], -1) / span
        return coord + torch.stack([u if k % 2 == 0 else -u for k in range(T - 1)])
    phi = torch.load(config.synth_flow, map_location=device, weights_only=False)["phi"]
    if phi.shape[0] < T - 1 or phi.shape[1] != H * W:
        raise ValueError(f"synth_flow {config.synth_flow!r} holds phi of shape {tuple(phi.shape)}; "
                         f"need at least {T - 1} intervals on a {H}x{W} grid")
    return coord + (phi[:T - 1].to(coord) - coord) * config.synth_flow_amp


def synthesize(config, gt_im: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace the [T, 2, H, W] frames by frame 0 carried along the known motion.

    Returns (frames, phi). Frames are chained, frame_{t+1} = warp(frame_t, phi_t), so phi is
    exactly the frame-to-frame motion the pipeline estimates. Noise is added after the motion.
    """
    T, _, H, W = gt_im.shape
    sigma = noise_sigma(gt_im)  # measured on the real frames, before they are replaced
    phi = known_flow(config, T, H, W, gt_im.device).to(gt_im.dtype)

    frames = [gt_im[:1]]
    for k in range(T - 1):
        frames.append(GridSampleTransformer(phi[k:k + 1], [-1, H, W, 2]).apply(frames[-1]))
    frames = torch.cat(frames)

    if config.synth_noise:
        gen = torch.Generator(device=gt_im.device).manual_seed(config.seed)
        frames = frames + config.synth_noise * sigma * torch.randn(
            frames.shape, generator=gen, device=gt_im.device, dtype=gt_im.dtype)
    return frames, phi
