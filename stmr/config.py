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
    save_visuals: bool = True  # final TensorBoard images, imgs/*.png and the summary pdfs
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
    normalize_data: bool = True  # divide k-space by the max GT magnitude over the loaded frames

    # --- known-motion test (data/known_motion.py; off while synth_flow is '') ---
    # The GT frames are replaced by frame 0 warped by a known motion, so the learned motion can
    # be scored against it (metrics/motion_metrics.endpoint_error).
    synth_flow: str = ""  # '' off | 'analytic' | path to a res.pt whose 'phi' is the known motion
    synth_flow_amp: float = 1.0  # analytic: displacement amplitude in px; res.pt: multiplier
    synth_noise: float = 1.0  # fresh noise per frame, in units of the noise std measured in the data

    # --- initial reconstruction (nmAPG, analytic gradient) ---
    recon_epochs: int = 300  # nmAPG iterations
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

    # --- ODE solver (torchdiffeq, fixed step, direct backprop) ---
    solver: str = "euler"
    step_size: float = 0.5

    # --- optimisation ---
    epochs: int = 100
    lr: float = 0.01  # velocity net, cosine-decayed to lr_min over the epochs
    lr_min: float = 0.0
    recon_lr: float = 0.1  # recon, constant
    recon_eps: float = 1e-4
    weight_decay: float = 0.0  # velocity net only
    fixed_motion: str = ""  # '' learn the motion | 'identity' (no motion, control)
    #                         | 'gt' the known motion of synth_flow frames (oracle)

    # --- losses ---
    lambda_st: float = 1.0  # k-space data consistency
    lambda_grad_phi: float = 1e-2  # ||D phi - Id||_F in pixel units
    lambda_recon: float = 0.2  # CRR prior weight, in the nmAPG init and the joint loop alike
    lambda_rl2: float = 1.0  # |I_{t+1}| vs |warp(I_t)| image-space consistency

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
        if self.mask not in ("st", "full"):
            raise ValueError(f"mask must be 'st' or 'full', got {self.mask!r}")
        if self.fixed_motion not in ("", "identity", "gt"):
            raise ValueError(f"fixed_motion must be '', 'identity' or 'gt', got {self.fixed_motion!r}")
        if self.fixed_motion == "gt" and not self.synth_flow:
            raise ValueError("fixed_motion='gt' needs frames with a known motion (set synth_flow)")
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
