"""Typed experiment configuration.

A run is fully described by a ``Config``; experiments live as YAML files under ``configs/`` and
override only the fields they care about. Stripped to the single-coil, single-slice (2D) CMR
pipeline: nmAPG init with the CRR prior, then joint recon + grouped-SIREN motion.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields

import yaml


@dataclass
class Config:
    # --- experiment / logging ---
    exp_name: str = "test/test"
    log_path: str = "log"
    seed: int = 0
    device: str = "cuda"
    log_level: str = "info"
    log_cadence: int = 10
    metric_cadence: int = 1  # eval metrics + TensorBoard scalars every N epochs (plus first and last)
    debug: bool = False  # TensorBoard image grids during training, nmAPG per-iteration prints
    save_visuals: bool = False  # TensorBoard images (init + final), imgs/*.png and the summary pdfs
    save_res: str = "lean"  # res.pt: 'lean' only what the run produced (phi, moving, st_dict,
    #                        metrics; recon_init for init_only), ~1/4 the size | 'full' also the
    #                        inputs (gt_im, zero_filled, recon_init, gt_phi, fixed, mask) and vel /
    #                        moved_img_space, all reproducible from the config: heart_vis needs these
    init_only: bool = False  # stop after the nmAPG init (metrics + res.pt), no motion stage

    # --- data: CMRxRecon single-coil cine SAX, one slice ---
    dataset: str = "cmr_P001"  # cmr_P<patient>, read from the challenge's FullSample .mat
    slice: int = 0
    time_points: int = 12
    start_frame: int = 0
    mask: str = "st"  # 'st' equispaced rows 0, f, 2f, ... + ACS (= the challenge AccFactor masks)
    #                   | 'full' every row (no undersampling)
    factor: int = 4
    acs_lines: int = 24  # fully sampled centre rows in the 'st' mask (the challenge's 24)
    mask_shift: int = 0  # diagnostic: 'st' rows of frame t offset by t * mask_shift (mod factor);
    #                      0 = the static challenge mask
    normalize_data: bool = True  # divide k-space by the max GT magnitude over the loaded frames

    # --- known-motion test (data/known_motion.py; off while synth_flow is '') ---
    # The GT frames are replaced by frame 0 warped by a known motion, so the learned motion can
    # be scored against it (metrics/motion_metrics.endpoint_error).
    synth_flow: str = ""  # '' off | 'analytic' (global cos/sin) | 'cardiac' (heart contraction +
    #                       twist, synth_flow_amp = peak px) | path to a res.pt whose 'phi' is the motion
    synth_flow_amp: float = 1.0  # analytic: displacement amplitude in px; res.pt: multiplier
    synth_noise: float = 1.0  # fresh noise per frame, in units of the noise std measured in the data
    synth_phase: bool = False  # diagnostic: synthetic frames = |frame 0| carried along the motion
    #                            x the real frame t's phase (default: complex frame 0 carried)
    synth_blur: str = ""  # diagnostic: .pt with a real k-space 'transfer' [H, W] that filters the
    #                       (synthetic) frames before they are measured; '' off

    # --- initial reconstruction (nmAPG, analytic gradient) ---
    recon_epochs: int = 300  # nmAPG iterations; 0 = no init solve, start from the zero-filled image
    tol: float = 0.0  # nmAPG stop on relative change; 0 = always run recon_epochs iterations
    L_init: float = 1.0  # nmAPG's initial Lipschitz estimate (first step = 1/L_init)

    # --- reconstruction regularizer (pretrained CRR) ---
    reg_alpha: float = 1.0
    reg_beta: float = 3.0
    recon_scale: float = 3.55

    # --- velocity network (GroupedSiren: one SIREN per frame interval) ---
    siren_depth: int = 3
    siren_dim: int = 256
    siren_omega: float = 30
    last_init_std: float = 1e-6  # last layer ~ N(0, std^2), bias 0: ~1e-3 px initial motion

    # Coordinates the velocity net sees and outputs. 'normalised': [-1, 1] on both axes, so on a
    # non-square image one unit is a different number of pixels per axis (the net's smoothness
    # and Adam's step size are then anisotropic in pixels). 'isotropic': the longest axis spans
    # [-1, 1] and the other one keeps the same pixel spacing, for input and output alike.
    vel_coords: str = "normalised"

    # --- ODE solver (torchdiffeq, fixed step, direct backprop) ---
    solver: str = "euler"
    step_size: float = 0.5

    # --- optimisation ---
    epochs: int = 100
    lr: float = 0.01  # velocity net, cosine-decayed to lr_min over the epochs
    lr_min: float = 0.0
    recon_lr: float = 0.1  # recon, constant
    learn_recon: bool = True  # False: the recon stays at its initial value, only the motion is learned
    recon_eps: float = 1e-4
    weight_decay: float = 0.0  # velocity net only
    fixed_motion: str = ""  # '' learn the motion | 'identity' (no motion, control)
    #                         | 'gt' the known motion of synth_flow frames (oracle)
    #                         | path to a .pt with phi (res.pt of a learn_recon=false run)

    # --- losses ---
    lambda_st: float = 1.0  # k-space data consistency
    lambda_grad_phi: float = 1e-2  # ||D phi - Id||_F in pixel units
    lambda_recon: float = 0.2  # CRR prior weight, in the nmAPG init and the joint loop alike
    lambda_rl2: float = 1.0  # |I_{t+1}| vs |warp(I_t)| image-space consistency
    # Velocity norm ||v||_V^2 (the LDDMM / metamorphosis deformation cost), on v_t at the
    # identity grid, in pixel units, mean over pixels and intervals (losses.velocity_norm):
    #   'h1'      |D v|^2                     (membrane / diffusion)
    #   'bending' |D^2 v|^2                   (thin plate: affine motion is free)
    #   'lddmm'   |v - alpha Lap v|^2         (L = Id - alpha Lap, alpha = v_reg_alpha in px^2)
    lambda_v: float = 0.0
    v_reg: str = "h1"
    v_reg_alpha: float = 4.0
    # Sobolev (V-) gradient: the gradient of the image term w.r.t. phi is Gaussian-smoothed with
    # this std (px) before it reaches the velocity net, as LDDMM / metamorphosis descend in the V
    # metric (K * L2 gradient). 0 = the plain L2 gradient.
    vgrad_sigma: float = 0.0
    # Bilinear interpolation at a sub-pixel position s averages the noise: its variance drops by
    # a(s) = prod_axes ((1 - s)^2 + s^2) <= 1, linearly in s near the grid, so the noisy imdiff
    # rewards sub-pixel motion even where nothing moves (most where the image is flat).
    # imdiff_debias subtracts sigma^2 a(s) of every interpolated frame (sigma = the noise std
    # measured on the frames at the start, known_motion.noise_sigma): an unbiased estimate of
    # the noise-free residual (white noise; the recon's noise is correlated, so less exact).
    imdiff_debias: bool = False
    # Penalty on the imdiff residual r = the intensity change the motion does not explain (the
    # metamorphosis source term). 'l2' r^2: Gaussian, so a large local change (inflow,
    # through-plane) is expensive and gets absorbed by the motion or blurred across frames.
    # 'charbonnier' 2 eps^2 (sqrt(1 + (r / eps)^2) - 1): ~r^2 below imdiff_eps (lambda_rl2 means
    # the same there), ~2 eps |r| above it, so large local changes are cheap to keep.
    imdiff_penalty: str = "l2"
    imdiff_eps: float = 0.02  # in normalised intensity (the data max is 1; noise std ~0.005)
    # What the temporal term compares the warped frame with (losses.kspace_diff_loss):
    # 'image'  |x_{t+1}| vs |warp(x_t)|, the default imdiff
    # 'kspace' M_{t+1} F warp(x_t) vs the measured y_{t+1}: the next frame enters only through
    #          its measurements, so its recon artefacts (aliasing) cannot drive the motion.
    #          Complex, per measured sample (lambda_rl2 keeps its per-pixel scale). l2 only.
    # 'hybrid' the 'kspace' term with the recon detached (drives only the motion) plus the image
    #          imdiff with phi detached (drives only the recon). l2 only.
    motion_data: str = "image"
    # motion_data='kspace' / 'hybrid': 'acs' aligns the frames' phase before comparing them, with
    # each frame's low-resolution phase from its measured ACS rows (losses.acs_phase); real
    # frames change phase between frames (often by 180 deg). 'none' compares raw complex values.
    # 'recon': only magnitudes cross frames (warp(|x_t|)), given frame t+1's own recon phase.
    kspace_phase: str = "none"

    @classmethod
    def field_names(cls):
        return {f.name for f in fields(cls)}

    @classmethod
    def from_yaml(cls, path):
        with open(path) as fh:
            data = yaml.safe_load(fh) or {}
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data):
        known = {f.name: f for f in fields(cls)}
        unknown = set(data) - set(known)
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        # Coerce to the annotated type: PyYAML loads an unsigned exponent like "1.0e4" as a str.
        return cls(**{k: _coerce(v, known[k].type) for k, v in data.items()})

    def finalize(self):
        if self.save_res not in ("lean", "full"):
            raise ValueError(f"save_res must be 'lean' or 'full', got {self.save_res!r}")
        if self.mask not in ("st", "full"):
            raise ValueError(f"mask must be 'st' or 'full', got {self.mask!r}")
        if self.fixed_motion not in ("", "identity", "gt") and not self.fixed_motion.endswith(".pt"):
            raise ValueError(f"fixed_motion must be '', 'identity', 'gt' or a .pt path, got {self.fixed_motion!r}")
        if self.fixed_motion == "gt" and not self.synth_flow:
            raise ValueError("fixed_motion='gt' needs frames with a known motion (set synth_flow)")
        if self.synth_phase and not self.synth_flow:
            raise ValueError("synth_phase needs synth_flow")
        if self.mask_shift < 0:
            raise ValueError(f"mask_shift must be >= 0, got {self.mask_shift}")
        if self.synth_blur and not self.synth_blur.endswith(".pt"):
            raise ValueError(f"synth_blur must be a .pt path, got {self.synth_blur!r}")
        if self.recon_epochs < 0:
            raise ValueError(f"recon_epochs must be >= 0, got {self.recon_epochs}")
        if not self.learn_recon and self.fixed_motion:
            raise ValueError("learn_recon=false with a fixed motion leaves nothing to learn")
        if self.vel_coords not in ("normalised", "isotropic"):
            raise ValueError(f"vel_coords must be 'normalised' or 'isotropic', got {self.vel_coords!r}")
        if self.v_reg not in ("h1", "bending", "lddmm"):
            raise ValueError(f"v_reg must be 'h1', 'bending' or 'lddmm', got {self.v_reg!r}")
        if self.imdiff_penalty not in ("l2", "charbonnier"):
            raise ValueError(f"imdiff_penalty must be 'l2' or 'charbonnier', got {self.imdiff_penalty!r}")
        if self.imdiff_penalty == "charbonnier" and self.imdiff_eps <= 0:
            raise ValueError(f"imdiff_eps must be > 0, got {self.imdiff_eps}")
        if self.imdiff_penalty != "l2" and self.imdiff_debias:
            raise ValueError("imdiff_debias corrects the l2 penalty's noise term; use imdiff_penalty='l2'")
        if self.motion_data not in ("image", "kspace", "hybrid"):
            raise ValueError(f"motion_data must be 'image', 'kspace' or 'hybrid', got {self.motion_data!r}")
        if self.motion_data != "image" and (self.imdiff_penalty != "l2" or self.imdiff_debias):
            raise ValueError(f"motion_data={self.motion_data!r} supports only the plain l2 penalty "
                             "(imdiff_penalty='l2', imdiff_debias=false)")
        if self.kspace_phase not in ("none", "acs", "recon"):
            raise ValueError(f"kspace_phase must be 'none', 'acs' or 'recon', got {self.kspace_phase!r}")
        if self.kspace_phase != "none" and self.motion_data == "image":
            raise ValueError("kspace_phase needs motion_data='kspace' or 'hybrid'")
        if self.vgrad_sigma < 0:
            raise ValueError(f"vgrad_sigma must be >= 0, got {self.vgrad_sigma}")
        if self.time_points < 2:
            raise ValueError("the motion model needs at least 2 frames")
        return self

    def to_dict(self):
        return asdict(self)


def parse_cli(argv=None) -> Config:
    """Load a Config from ``--config file.yaml`` plus optional ``--set key=value`` overrides."""
    parser = argparse.ArgumentParser(description="space-time motion reconstruction")
    parser.add_argument("--config", type=str, default=None, help="path to a YAML config")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override config fields, e.g. --set epochs=5 lr=1e-4")
    args = parser.parse_args(argv)

    config = Config.from_yaml(args.config) if args.config else Config()
    types = {f.name: f.type for f in fields(Config)}
    for override in args.set:
        key, _, raw = override.partition("=")
        if key not in types:
            raise ValueError(f"Unknown override key: {key!r}")
        setattr(config, key, _coerce(raw, types[key]))
    return config.finalize()


def _coerce(value, type_annotation):
    """Coerce a YAML / CLI value to the dataclass field's declared type ('bool', 'int', ...)."""
    ann = str(type_annotation)
    if ann == "bool":
        if isinstance(value, str):
            return value.lower() in ("1", "true", "yes")
        return bool(value)
    if ann == "int":
        return int(float(value))
    if ann == "float":
        return float(value)
    return str(value) if value is not None else ""
