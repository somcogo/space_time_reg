# Space-time reconstruction (stmr), `motion_audit` branch

Motion-regularised reconstruction of cine MRI from undersampled k-space, stripped to the one path
that `configs/cmr_tuned_v1.yaml` runs, so that the motion model can be audited:

1. **Data**: CMRxRecon single-coil cine SAX, one slice, from the challenge's FullSample `.mat`
   (`data/raw/cmrxrecon/ChallengeData/SingleCoil/Cine/TrainingSet/FullSample/P*/cine_sax.mat`).
   Mask `st` (equispaced rows + 24 ACS rows, = the challenge AccFactor masks) or `full`.
2. **Init**: nmAPG per frame on `lambda_st/2 ||M F x - y||^2 + lambda_recon CRR(x)` with the
   pretrained CRR (`weights/bilevel_CT/CRR_bilevel_JFB_for_CT.pt`) and the closed-form gradient.
3. **Joint stage**: recon x and a GroupedSiren velocity net (one SIREN per frame interval), the
   deformation phi_t from an Euler ODE solve, losses `sim` (k-space DC), `recon_reg` (CRR),
   `imdiff` (`|x_{t+1}|` vs `|warp(x_t, phi_t)|`) and `grad_phi` (`||D phi - Id||` in px).

Everything else (multi-coil, 3D / multi-slice, LAX, other masks / inits / losses, sweeps, tuning,
ablations, CBCT) is on `soft_con`. The theory is in [main.tex](main.tex).

## Run

```bash
pip install -e ".[dev]"
stmr-run --config configs/cmr_tuned_v1.yaml                               # full pipeline
stmr-run --config configs/cmr_tuned_v1.yaml --set init_only=true          # nmAPG init only
stmr-run --config configs/cmr_tuned_v1.yaml --set mask=full               # no undersampling
```

Output in `log/<exp_name>/`: `res.pt` and TensorBoard scalars. Logging is lean by default:
`res.pt` holds only what the run produced (`phi`, `moving`, `st_dict`, final metrics and the
metric curve; the init for `init_only`), ~22 MB instead of ~75 MB. For everything:

```bash
stmr-run --config configs/cmr_tuned_v1.yaml --set save_visuals=true save_res=full
```

`save_visuals` adds TensorBoard images, `imgs/*.png` and `pdfs/` (per-frame images, deformation,
velocity, loss curves). `save_res=full` adds the inputs (`gt_im`, `zero_filled`, `recon_init`,
`gt_phi`, `fixed`, `mask`) and `vel`, `moved_img_space`. `stmr.metrics.heart_vis` needs it;
`fixed_motion=<res.pt>` and `synth_flow=<res.pt>` work on a lean one.

## Checking the motion

| run | `--set` | what it tells |
|---|---|---|
| known motion | `synth_flow=analytic` (`synth_flow_amp=1.5`) | frames = frame 0 warped by a known phi: `known motion/epe_*` is the learned motion's error in px, `epe_rel_crop` 0 = perfect, 1 = no better than no motion |
| cardiac known motion | `synth_flow=cardiac synth_flow_amp=2.5` | the same with a heart-like motion: contraction + twist about the heart (found from the temporal std), systole then diastole, static elsewhere |
| replayed motion | `synth_flow=log/<run>/res.pt` | the same with a previously learned motion (careful: it inherits that run's errors) |
| motion only | `learn_recon=false` | the recon is frozen at the init (or the GT with `mask=full recon_epochs=0`); only the motion is fitted |
| two-stage | `fixed_motion=log/<run>/res.pt` | the recon with the motion of an earlier (e.g. `learn_recon=false`) run held fixed |
| no-motion control | `fixed_motion=identity` | the recon without motion: the gain of the learned motion is the difference |
| oracle | `synth_flow=analytic fixed_motion=gt` | the recon with the true motion: an upper bound |
| fully sampled | `mask=full` | recon = GT up to the prior; the motion is fitted to the true frames |

Metrics logged every `metric_cadence` epochs (TensorBoard tags; the final best-epoch values under
`final/` and in `res.pt['final_metrics']`):

- `cmr evals all/...`: PSNR / SSIM / NMSE (full and CMRxRecon crop, all frames) and
  `cmr evals official/{ssim,psnr}`: the challenge's SSIM and PSNR (frames 0-2, crop, each image
  self-normalised, so blind to a global intensity error). Step 0 holds the nmAPG init;
  `zero-filled .../` the zero-filled baseline.
- `dc/measured residual` `||M F x - y||^2 / ||y||^2`; `dc/unmeasured energy` and
  `dc/unmeasured error` (zero-filled = 1; < 1 = the missing k-space is partly recovered).
- `motion/detJ_min`, `motion/fold_frac`: folds of phi.
- `motion/{recon,gt} warp_residual_ratio[_crop]`: `|| |I_{t+1}| - |warp(I_t)| ||^2 / || |I_{t+1}| - |I_t| ||^2`
  on the recon and on the fully sampled GT frames (1 = no better than no motion).
- `known motion/*` (synth_flow runs): endpoint error per region.
- `velocity/{L2,grad,H1} norm sum`: the size of the learned velocity (not an error).

## Motion model options

All off by default (the defaults reproduce `cmr_tuned_v1`):

| option | what |
|---|---|
| `vgrad_sigma` (px) | Sobolev (V-) gradient: the gradient of `imdiff` w.r.t. phi is Gaussian-smoothed before it reaches the net, as LDDMM / metamorphosis descend in the V metric (K * L2 gradient). Without it, motion is driven only where the image has edges and must diffuse into flat regions through the net. |
| `lambda_v`, `v_reg`, `v_reg_alpha` | velocity norm `||v||_V^2` in px: `h1` `|Dv|^2`, `bending` `|D^2 v|^2`, `lddmm` `|v - alpha Lap v|^2` |
| `vel_coords=isotropic` | the net sees / returns coordinates with the same pixel spacing on both axes (in `normalised`, a 204 x 512 image is 2.5x stiffer and 2.5x slower to optimise along columns) |
| `imdiff_debias=true` | `imdiff` minus `sigma^2 a(s)` per interpolated frame, `a(s) = prod ((1-s)^2 + s^2)` the factor by which bilinear sampling at fractional position `s` shrinks the noise variance (`sigma` measured on the frames at the start): an unbiased estimate of the noise-free residual, so the noise no longer rewards sub-pixel motion |
| `imdiff_penalty=charbonnier`, `imdiff_eps` | robust penalty on the `imdiff` residual (the intensity change the motion does not explain, the metamorphosis source term): `2 eps^2 (sqrt(1 + (r/eps)^2) - 1)`, = `r^2` below `eps` (so `lambda_rl2` keeps its meaning), linear above it, so large local intensity changes (inflow, through-plane) no longer have to be absorbed by the motion or blurred across frames |

### Motion audit (2026-11, frozen recon, 4 patients P001-P004, 12 frames, AF4 `st`)

† = option removed from the code after the audit (it did not help): `warp_interp`,
`warp_magnitude`, `sym_warp`, `lambda_vt`, `vel_net` / `siren_t_scale`. The results are kept as
a record.

Motion-only benchmark (`learn_recon=false`): EPE / true motion where the motion moves (> 0.25 px)
on `synth_flow=cardiac` frames (2.5 px peak), the motion fitted on the GT frames (full) or on the
nmAPG init (AF4); on the real frames, folds and how much of the GT frame change the motion explains.

| | cardiac full | cardiac AF4 | real full folds | real AF4 folds |
|---|---|---|---|---|
| `cmr_tuned_v1` | 0.140 | 0.443 | 0.073% | 0.061% |
| `lambda_v=1` (h1) | 0.138 | 0.376 | 0.002% | 0.005% |
| `vgrad_sigma=4` | 0.115 | 0.388 | 0.014% | 0.013% |
| `vgrad_sigma=8` | **0.100** | **0.333** | **0** | **0** |
| `vel_coords=isotropic` | 0.106 | 0.405 | 0.025% | 0.038% |
| `warp_interp=bicubic`, `warp_magnitude=true` † | 0.16 | 0.45-0.48 | 0.08-0.10% | 0.07-0.09% |

- On real AF4 data the `cmr_tuned_v1` motion is as far (0.42 px in the heart crop) from the same
  method's motion on the fully sampled frames as zero motion is (0.40 px).
- The motion is set by implementation details rather than the data: on the fully sampled frames,
  switching coordinates / interpolation / magnitude warp changes it by 0.26 px on average (65% of
  its size). With `vgrad_sigma=8`: 0.13 px (42%).
- Joint stage (`cmr_tuned_v1` + `vgrad_sigma`, motion and recon learned together): on the cardiac
  known motion the EPE falls 0.295 -> 0.276 / 0.246 / 0.202 at sigma 2 / 4 / 8 and the official
  SSIM rises (+0.001 / +0.002 / +0.003); on the real frames the official SSIM falls (-0.001 /
  -0.003 / -0.009, every patient), i.e. the recon's gain from the motion is not from the motion
  being right: the less regularised motion also absorbs intensity change (inflow, through-plane)
  and/or follows sliding boundaries that a smooth field blurs. Lowering `lambda_rl2` (the
  metamorphosis intensity weight) to 400 / 150 hurts every motion model, including identity.

Second round (same benchmark): the error on the frozen GT frames is set by the noise, not by the
optimisation (noise-free 0.03 vs 0.14 EPE/m; 3x lr or a weaker `lambda_grad_phi` do not help).
EPE in px on the cardiac known motion, whole heart crop / moving pixels only (> 0.25 px):

| | full: crop | full: moving | AF4: crop | AF4: moving | real folds |
|---|---|---|---|---|---|
| `cmr_tuned_v1` | 0.143 | 0.141 | 0.215 | 0.447 | 0.06-0.07% |
| `vgrad_sigma=8` | 0.109 | **0.101** | 0.161 | 0.337 | 0 |
| `imdiff_debias=true` | 0.073 | 0.148 | 0.185 | 0.476 | 0.05-0.06% |
| `imdiff_debias=true vgrad_sigma=8` | **0.049** | 0.110 | **0.133** | 0.355 | 0 |
| `vel_net=spacetime siren_t_scale=0.3 vgrad_sigma=8` † | 0.109 | 0.117 | 0.153 | **0.324** | 0 |
| `sym_warp=true` † | 0.25 (EPE/m) | | 0.40 (EPE/m) | | 0.14% |
| `lambda_vt=0.1` † | 0.26 (EPE/m) | | 0.51 (EPE/m) | | 0.01% |

- The noisy imdiff rewards sub-pixel motion where nothing moves (bilinear sampling averages the
  noise, linearly in the shift): the min of `g^2 s^2 - 2 sigma^2 s` is at s = sigma^2 / g^2, so
  the flattest tissue moves most. `imdiff_debias` removes this, cutting the error on static tissue
  5x (0.079 -> 0.015 px with `vgrad_sigma=8`); on moving tissue it costs a little, since the
  noise reward had offset the smoothness prior's shrinkage there (recovered fraction of the true
  motion 0.96 -> 0.955).
- `sym_warp` † doubles that noise reward (both frames interpolated) and is worse even debiased.
- `lambda_vt` † (first differences) fights the cycle: the velocity reverses between systole and
  diastole. Sharing one net across intervals (`spacetime` †) helps at AF4 only.
- At AF4 the motion recovers ~75% of the true motion whatever the model: the rest is lost in the
  recon.
- Downstream (recon with the motion held fixed, real AF4, official SSIM): `imdiff_debias` gains
  +0.002 on every patient (0.8224 -> 0.8241 with `cmr_tuned_v1`, 0.8180 -> 0.8201 with
  `vgrad_sigma=8`); `spacetime` † loses (0.8167). On the cardiac frames all are within 0.001.
- Joint stage (motion and recon learned together, AF4, paired vs `cmr_tuned_v1`): `imdiff_debias`
  does not carry over. Real official SSIM -0.001 alone, -0.010 with `vgrad_sigma=8` (vs -0.009
  for `vgrad_sigma=8` alone); cardiac SSIM -0.001 / +0.002 (vs +0.003), and the cardiac motion
  gets worse (EPE on moving pixels 0.36 / 0.26 vs 0.30 / 0.20 without it). sigma is measured once
  on the nmAPG init, whose noise is CRR-denoised and spatially correlated, and the recon keeps
  changing under it: the white-noise correction then over-pulls phi onto the pixel grid.

### Intensity change: robust `imdiff` (joint stage, AF4, paired vs `cmr_tuned_v1`, 4 patients)

Learning the recon already lets the intensity change (the `imdiff` residual is the metamorphosis
source term, `lambda_rl2` = 1 / sigma^2), but `r^2` prices it as small Gaussian noise. On the real
frames it is heavy-tailed and local: after the `vgrad_sigma=8` motion on the GT frames, half the
residual energy in the heart crop is in 1.4-3.5% of the pixels, 68-84% of it above 4x the noise
std (~0.005). Under `r^2` those pixels make the optimiser bend the motion (`cmr_tuned_v1`) or
blur the recon towards the warped neighbour (a regularised motion), which is why every motion
regulariser lost on real data above.

| | real SSIM | real PSNR | cardiac SSIM | cardiac EPE moving (px) |
|---|---|---|---|---|
| `cmr_tuned_v1` | 0.8225 | 29.34 | 0.8152 | 0.298 |
| `vgrad_sigma=8` | -0.0085 | -0.41 | +0.0026 | 0.204 |
| `imdiff_penalty=charbonnier imdiff_eps=0.04` | +0.0007 | +0.05 | +0.0001 | 0.295 |
| `... imdiff_eps=0.015` | +0.0027 | +0.14 | -0.0001 | 0.296 |
| `... imdiff_eps=0.0075` | +0.0045 | **+0.23** | -0.0014 | 0.308 |
| `... imdiff_eps=0.04 vgrad_sigma=8` | -0.0049 | -0.24 | **+0.0028** | **0.202** |
| `... imdiff_eps=0.015 vgrad_sigma=4` | +0.0028 | +0.09 | +0.0013 | 0.247 |
| `... imdiff_eps=0.015 vgrad_sigma=8` | +0.0020 | +0.05 | +0.0022 | 0.203 |
| `... imdiff_eps=0.0075 vgrad_sigma=8` | **+0.0047** | +0.22 | +0.0005 | 0.216 |

`imdiff_eps=0.0075 vgrad_sigma=8`: SSIM and PSNR up on all 4 real patients, smooth motion (no
folds, |Du| 0.026 vs 0.086), cardiac motion as accurate as `vgrad_sigma=8`. Smaller `eps` keeps
helping the real recon but weakens the temporal coupling on the cardiac frames (which have no
intensity change), and 0.0075 is already ~1.5 noise std. `lambda_rl2` was tuned for `r^2`; not
retuned here.

So: for motion estimation (`learn_recon=false`, or a two-stage `fixed_motion=<res.pt>` run) use
`--set vgrad_sigma=8 imdiff_debias=true`; for the joint stage
`--set imdiff_penalty=charbonnier imdiff_eps=0.0075 vgrad_sigma=8`.

## Tests

```bash
ruff check .
pytest          # the data tests skip without the challenge data
```

`tests/test_warp.py` pins the warp convention against plain indexing (pull-back, (y, x) order,
pixel scaling on a non-square grid); `tests/test_motion_recovery.py` runs the training loop on
synthetic frames with a known motion and checks that it is recovered (default motion model and
isotropic + velocity norm + Sobolev gradient); `tests/test_motion_model.py` pins the velocity
norms, the isotropic coordinates, the Sobolev gradient, the imdiff noise debias, the Charbonnier
imdiff and the cardiac motion.
