"""CMRxRecon single-coil cine SAX loading and the k-space sampling mask."""

from pathlib import Path

import numpy as np
import torch

# Anchor data paths to the repo root (this file is <root>/stmr/data/data_utils.py).
DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def cmr_path(patient: str) -> Path:
    return (DATA_ROOT / "raw" / "cmrxrecon" / "ChallengeData" / "SingleCoil" / "Cine"
            / "TrainingSet" / "FullSample" / f"P{patient}" / "cine_sax.mat")


def load_kspace(config) -> torch.Tensor:
    """Fully sampled k-space of one SAX slice from the challenge release, [T, 2, H, W] float32
    (frames start_frame .. start_frame + time_points - 1). P001: 204 (phase) x 512 (readout)."""
    import h5py
    if not config.dataset.startswith("cmr_P"):
        raise ValueError(f"dataset must be cmr_P<patient>, got {config.dataset!r}")
    patient = config.dataset.split("_")[1][1:]
    with h5py.File(cmr_path(patient), "r") as f:
        k = f["kspace_single_full"][:, config.slice]  # [T, H, W] of (real, imag) records
    k = torch.from_numpy(np.stack([k["real"], k["imag"]], axis=1))
    k = k[config.start_frame:config.start_frame + config.time_points]
    if k.shape[0] != config.time_points:
        raise ValueError(f"asked for {config.time_points} frames from {config.start_frame}, "
                         f"the file has {k.shape[0] + config.start_frame}")
    return k


def complex_abs(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """|x| of [B, 2, ...] as [B, 1, ...], with eps inside the root (differentiable at 0)."""
    return ((x ** 2).sum(dim=1, keepdim=True) + eps).sqrt()


def magnitude(x: torch.Tensor) -> torch.Tensor:
    """|x| of [B, 2, ...] as [B, ...], no eps (metrics and visuals)."""
    return x.pow(2).sum(1).sqrt()


def acs_rows(h: int, acs: int) -> set[int]:
    """The `acs` fully-sampled centre rows around k = 0 (row h//2): acs=24 is rows
    h//2-12 .. h//2+11, the challenge's ACS block."""
    start = h // 2 - acs // 2
    return set(range(start, start + acs))


def get_kspace_mask(config, shape: torch.Size) -> torch.Tensor:
    """Bool [T, 2, H, W] mask; rows = H = phase encode, every sampled row full along W, the same
    rows in every frame and both complex channels.

    'st': rows 0, f, 2f, ... plus the ACS. At acs=24 this is the challenge's AccFactor04/08/10
    mask (69 / 47 / 42 of 204 rows, so the effective acceleration is 2.96 / 4.34 / 4.86).
    'full': every row (fully sampled).

    config.mask_shift (diagnostic, default 0 = the static challenge mask): frame t samples the
    equispaced rows offset by (t * mask_shift) mod f, plus the same ACS, so the aliasing moves
    from frame to frame at the same acceleration.
    """
    T, h = shape[0], shape[-2]
    shift = getattr(config, "mask_shift", 0)
    if config.mask == "full":
        frame_rows = [set(range(h))] * T
    elif config.mask == "st":
        acs = acs_rows(h, config.acs_lines)
        frame_rows = [acs | set(range((t * shift) % config.factor, h, config.factor))
                      for t in range(T)]
    else:
        raise ValueError(f"Unknown mask {config.mask!r}; 'st' or 'full'")
    mask = torch.zeros(shape, dtype=torch.bool)
    for t, rows in enumerate(frame_rows):
        mask[t, ..., sorted(rows), :] = True
    return mask


def apply_kspace_transfer(kspace: torch.Tensor, transfer: torch.Tensor) -> torch.Tensor:
    """k-space [T, 2, H, W] times a real transfer function [H, W] (the same for every frame and
    both complex channels): a linear, shift-invariant filter of the image (synth_blur)."""
    if transfer.shape != kspace.shape[-2:]:
        raise ValueError(f"transfer of shape {tuple(transfer.shape)} for k-space of shape "
                         f"{tuple(kspace.shape)}")
    return kspace * transfer.to(kspace)
