"""Known-motion test frames: the real first frame carried along a known deformation.

The motion learned on real frames has no ground truth. Here the frames are replaced by frame 0
warped, frame after frame, by a *known* motion, so the learned motion can be scored against it
(stmr.metrics.motion_metrics.endpoint_error). Fresh noise at the level measured in the real
frames is added. Enabled by ``Config.synth_flow``.
"""

import math

import torch
import torch.nn.functional as F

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


def heart_centre(gt_im: torch.Tensor) -> tuple[float, float]:
    """(row, col) of the heart: the peak of the temporal std of |I|, smoothed at ~12 px, inside
    the CMRxRecon crop (the moving anatomy of a cine is the heart)."""
    from stmr.metrics.metric_utils import cmrx_crop
    sd = magnitude(gt_im).std(0)
    H, W = sd.shape
    r = torch.arange(-36, 37., device=sd.device)
    k = torch.exp(-r ** 2 / (2 * 12. ** 2))
    k = (k / k.sum()).to(sd)
    sm = F.conv2d(F.conv2d(sd[None, None], k.view(1, 1, 1, -1), padding=(0, 36)),
                  k.view(1, 1, -1, 1), padding=(36, 0))[0, 0]
    h0, h1, w0, w1 = cmrx_crop(H, W)
    crop = sm[h0:h1, w0:w1]
    i = int(crop.argmax())
    return float(h0 + i // crop.shape[1]), float(w0 + i % crop.shape[1])


def cardiac_flow(amp: float, T: int, H: int, W: int, centre: tuple[float, float],
                 sigma: float = 18., twist: float = 0.3, device=None) -> torch.Tensor:
    """A cardiac-like known motion [T-1, H*W, 2]: radial contraction (systole, the first half of
    the intervals) then expansion (diastole) about `centre` (px), with a twist of `twist` times
    the radial part, both under a Gaussian envelope of width `sigma` px, zero far from the heart.
    Peak displacement `amp` px (times max_k |sin|, ~0.99 at T = 12); the per-interval amplitudes
    sum to ~0 (the cycle closes)."""
    coord = generate_coord_tensor((H, W), device)
    span = torch.tensor([(H - 1) / 2, (W - 1) / 2], device=device)
    px = (coord + 1) * span                                       # (row, col) in px
    d = px - torch.tensor(centre, device=device)
    g = torch.exp(-(d ** 2).sum(-1, keepdim=True) / (2 * sigma ** 2))
    rot = torch.stack([-d[..., 1], d[..., 0]], -1)
    shape = (d + twist * rot) * g                                  # peak |.| ~ sigma e^-1/2
    shape = shape / shape.norm(dim=-1).max()
    n = T - 1
    a = [amp * math.sin(2 * math.pi * (k + 0.5) / n) for k in range(n)]
    # pull-back: phi(x) = x + u(x) samples frame t at x + u, so a > 0 (u outward) contracts
    return coord + torch.stack([a_k * shape / span for a_k in a])


def known_flow(config, T: int, H: int, W: int, device=None,
               gt_im: torch.Tensor | None = None) -> torch.Tensor:
    """The known deformation phi [T-1, H*W, 2], in the pipeline's convention
    (warp(I_t, phi_t) = I_{t+1}). gt_im (the real frames) locates the heart for 'cardiac'."""
    coord = generate_coord_tensor((H, W), device)
    if config.synth_flow == "cardiac":
        if gt_im is None:
            raise ValueError("synth_flow='cardiac' needs the real frames to locate the heart")
        return cardiac_flow(config.synth_flow_amp, T, H, W, heart_centre(gt_im), device=device)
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
    phi = known_flow(config, T, H, W, gt_im.device, gt_im).to(gt_im.dtype)

    real_phase = getattr(config, "synth_phase", False)
    # synth_phase: carry |frame 0| along the motion and give frame t the real frame t's phase
    # (real cine frames change phase between frames: global 180 deg flips, flow); otherwise the
    # complex frame 0 is carried, so every frame has frame 0's (moving) phase.
    start = magnitude(gt_im[:1]).unsqueeze(1) if real_phase else gt_im[:1]
    frames = [start]
    for k in range(T - 1):
        frames.append(GridSampleTransformer(phi[k:k + 1], [-1, H, W, 2]).apply(frames[-1]))
    frames = torch.cat(frames)
    if real_phase:  # [T, 1, H, W] magnitudes x [T, 2, H, W] unit phases
        frames = frames * (gt_im / magnitude(gt_im).unsqueeze(1).clamp_min(1e-12))

    if config.synth_noise:
        gen = torch.Generator(device=gt_im.device).manual_seed(config.seed)
        frames = frames + config.synth_noise * sigma * torch.randn(
            frames.shape, generator=gen, device=gt_im.device, dtype=gt_im.dtype)
    return frames, phi
