"""Typed containers for the data threaded through the pipeline.

Images and k-space are [T, 2, H, W] (channel 1 = real / imaginary; one slice, single-coil).
Deformations and velocities are [T-1, H*W, 2] on the image grid, channels (row/y, col/x) in
normalised [-1, 1] coordinates.
"""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class Inputs:
    """Everything the optimisation reads each epoch."""

    moving: torch.Tensor          # recon parameter [T, 2, H, W]
    fixed: torch.Tensor           # measured k-space [T, 2, H, W], zero-filled
    forward: nn.Module            # forward operator M F (exposes .mask)
    phi_shape: list               # [-1, H, W, 2]


@dataclass
class EvalInputs:
    """Reference tensors used only for metrics / visualisation."""

    init_recon: torch.Tensor      # nmAPG init [T, 2, H, W]
    zero_filled: torch.Tensor     # F^H y [T, 2, H, W]
    gt_im: torch.Tensor           # fully sampled [T, 2, H, W]
    gt_phi: torch.Tensor | None = None  # known motion [T-1, H*W, 2] (synth_flow only)


@dataclass
class ModelOutputs:
    """Output of the velocity network + ODE flow for one epoch."""

    rel_vel: torch.Tensor | None  # velocity on the identity grid [T-1, N, 2]
    abs_phi: torch.Tensor         # deformation phi_t: warp(I_t, phi_t) ~ I_{t+1}, [T-1, N, 2]
    transformer: object | None    # GridSampleTransformer warping images with abs_phi


@dataclass
class LossOutputs:
    """Per-loss bookkeeping dict plus the last warped image magnitude (for visualisation)."""

    losses: dict
    moved_imspace: torch.Tensor | None


@dataclass
class RegistrationResult:
    """Best-epoch snapshot returned by :func:`registration`."""

    model_outputs: ModelOutputs
    loss_outputs: LossOutputs
    best_moving: torch.Tensor
    st_dict: dict
    epoch: int
    all_metrics: list
