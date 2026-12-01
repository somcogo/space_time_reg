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

Branch `motion_audit_diag` adds the opt-in diagnostics and k-space motion terms of the 2026-12
audit ([below](#motion-audit-phase-1-2026-11-30--2026-12-01-why-the-joint-stage-gains-so-little)).
Their defaults are off, so the defaults still reproduce `cmr_tuned_v1`.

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
| replayed motion | `synth_flow=log/<run>/res.pt` | the same with a previously learned motion (careful: it inherits that run's errors). The audit's replay frames use the motion fitted on the fully sampled real frames: `mask=full recon_epochs=0 learn_recon=false` |
| real phase | `synth_flow=... synth_phase=true` | \|frame 0\| carried along the motion, frame t given the real frame t's phase (real cine frames change phase between frames) |
| init blur only | `synth_flow=... synth_blur=<transfer.pt>` | the frames' k-space multiplied by a transfer `[H, W]` (the audit used the init's linear transfer averaged over the sampling period): blur without aliasing |
| rotating mask | `mask_shift=1` | frame t's equispaced rows offset by t (mod `factor`): the aliasing changes from frame to frame |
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
| `motion_data=kspace` | `imdiff` replaced by `\|M_{t+1} F warp(x_t) - y_{t+1}\|^2` per measured sample: frame t+1 enters only through its measured k-space, so its recon artefacts cannot drive the motion. Gradients reach both phi and the recon. Needs `imdiff_penalty=l2`. |
| `motion_data=hybrid` | that k-space term with the recon detached (drives phi only) plus the image `imdiff` with phi detached (drives the recon only) |
| `kspace_phase` | phase handling of the k-space term: `none` (raw complex), `acs` (each frame's low-res phase from its 24 ACS rows, Hann-windowed, removed before the warp and frame t+1's put back), `recon` (only \|x_t\| is warped, then given frame t+1's current recon phase, detached) |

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

### Motion audit, phase 1 (2026-11-30 → 2026-12-01): why the joint stage gains so little

**Question.** On real AF4 data the nmAPG init beats zero-filled by about +0.2 official SSIM, but the
joint stage adds only about +0.02 on top. Is the method limited, or is the motion wrong, and why?

**Conventions.**
- **Init and gains.** Every variant starts from the bit-identical nmAPG init (spread across
  variants < 6e-5). Numbers are **full − init** unless marked full − zf or absolute.
- **Seeds.** One seed per run.
- **Slices.** The "8 slices" are the scored slices of P001–P004 (P001 s3/s4, P002 s4/s5, P003
  s3/s4, P004 s3/s4). The "20 holdout" slices are the scored slices of P005–P014.
- **Paired comparisons.** "vs tuned_v1" and "vs learned" are the paired per-slice differences of
  the final score, followed by the number of slices where the variant is better.
- **Metrics.** "off" means the official SSIM/PSNR. "crop" means the CMRxRecon crop over all 12
  frames; this was the main metric on synthetic frames, where the official one only sees frames
  0–2.
- **Motion error.** "rec." is the recovered fraction ⟨u, u*⟩ / |u*|². EPE is in px. Both are
  binned by the size of the true motion. 64% of the crop moves < 0.25 px, so crop-averaged EPE
  mostly measures static tissue.

**Test frames.** Each one adds one property of real data, so that the next experiment can be judged
against a known answer:

| frames | how | true motion | phase | intensity change |
|---|---|---|---|---|
| cardiac | `synth_flow=cardiac synth_flow_amp=4` (4 px peak, ≤ 13 px cumulative) | analytic | frame 0's | none |
| replay | `synth_flow=<res.pt>`, the motion `tuned_v1` fits on the fully sampled real frames, applied to the real frame 0 | from the model itself | frame 0's | none |
| replay + real phase | as replay, `synth_phase=true` | from the model itself | real, per frame | none |
| real | | unknown | real | real |

All synthetic frames get fresh noise at the measured level and the AF4 `st` mask. "True motion"
means `fixed_motion=gt`: the recon with the known motion held fixed. It is an upper bound for what
the motion can give.

#### Conclusions

1. **With the right motion the method gains ≥ 1 dB.** The coupling does not cap the gain. With
   the true motion held fixed, crop PSNR f−i is:
   - cardiac: +1.01 dB at the tuned `lambda_rl2`, peaking at +1.32 dB at λ×10;
   - replay: +1.02 dB, and +1.71 at λ×10;
   - replay + real phase: +1.90 dB.

   The gain rises steadily with motion accuracy. On replay, blending the learned and the true
   motion gives +0.18 / +0.40 / +0.65 / +0.86 / +1.02 dB at 0 / 25 / 50 / 75 / 100% true motion.
2. **On frames with consistent phase, the learned motion is wrong mainly because of the AF4
   aliasing.** The other candidates are ruled out: the init's blur, the smoothness weight, the
   joint dynamics and the ACS resolution (table below).
   - Fitting the motion to the next frame's measured k-space instead of its recon
     (`motion_data=kspace`) recovers 0.85 of the 1–2 px motion instead of 0.62.
   - On replay that doubles the recon gain: +0.45 vs +0.22 dB crop PSNR, 8/8 slices better.
3. **On real data the k-space term loses on 8/8 slices in every variant tried.** Real frames
   change phase between frames: ~180° global flips in 7 of 8 slices, plus a local per-pixel
   spread of 7–14°.
   - Correcting only the flips (estimated from the ACS rows) removes nearly all of the global
     mismatch, about as much as the full ACS phase map.
   - Even so, the ACS variant loses, and the real-phase synthetic reproduces the failure. So the
     local phase alone is enough to put spurious motion on static tissue.
   - P004 s3 has no flips and the k-space variants still lose there. Phase is therefore one reason
     for the failure, probably not the only one.
4. **On replay + real phase the default pipeline gains +1.17 dB crop PSNR; on real data only
   +0.08 dB.** The two inits are similar: 29.54 vs 29.25 dB crop PSNR. Two things are still missing
   from the synthetic frames, and they are the prime suspects for the real-data shortfall:
   - **intensity change**: inflow and through-plane motion;
   - **motion the model cannot represent**: the replayed motion was produced by the same model.
5. **No pipeline change is recommended yet.** The one positive real-data hint (two-stage: +0.16 dB
   official PSNR, 7/8) did not replicate on the 20 holdout slices (−0.02 dB, 4/20).
6. **`tuned_v1` makes P007 s3/s4 worse than their init:** official PSNR −1.13 and −2.12 dB,
   official SSIM −0.013 and −0.015. This has not been investigated yet.

#### Real data: the baseline (`tuned_v1`)

| | 8 slices | 20 holdout slices |
|---|---|---|
| official SSIM: init / f−i / f−zf | 0.814 / +0.017 / +0.226 | 0.813 / +0.019 / +0.191 |
| official PSNR: init / f−i / f−zf | 29.05 / +0.06 / +6.39 dB | 29.16 / +0.24 / +5.61 dB |
| crop PSNR: init / f−i / f−zf | 29.25 / +0.08 / +4.91 dB | 29.75 / +0.27 / +4.24 dB |

Per-slice official PSNR f−i on the 8 slices: −0.40, +0.31, +0.12, −0.37, +0.56, +0.31, −0.42, +0.35.

#### Stage 1a: cardiac frames (crop PSNR f−i, 8 slices)

| variant | crop PSNR | off SSIM | off PSNR | vs learned |
|---|---|---|---|---|
| learned (`tuned_v1`) | +0.72 | +0.025 | +0.76 | — |
| learned, `lambda_rl2` ×3 / ×10 | +0.73 / +0.15 | +0.026 / +0.004 | +0.75 / +0.01 | +0.01, 4/8 / −0.57, 0/8 |
| true motion, `lambda_rl2` ×1 / ×3 / ×10 / ×30 / ×100 | +1.01 / +1.22 / **+1.32** / +1.30 / +1.19 | +0.033 → +0.044 | +1.10 → +1.44 | 8/8 at every λ |
| learned, `motion_data=kspace` | +0.86 | +0.034 | +1.28 | +0.14, 6/8 |

- 500 and 1500 epochs give the same results.
- A stronger coupling makes the learned motion collapse. Its error relative to the true motion is
  0.29–0.49 at ×1 and 0.54–0.89 at ×10.

#### Stage 1b: replay frames (crop PSNR f−i, 8 slices, init 30.34 dB)

| variant | crop PSNR | off SSIM | off PSNR | vs learned |
|---|---|---|---|---|
| learned (joint, `tuned_v1`) | +0.22 | +0.014 | +0.24 | — |
| two-stage (image motion, `learn_recon=false` then `fixed_motion=`), λ×1 / ×10 | +0.18 / +0.25 | +0.012 / +0.015 | +0.20 / +0.27 | 1/8 / 4/8 |
| AF4 motion scaled ×1.3 / ×1.6, held fixed | −0.07 / −0.50 | | −0.08 / −0.63 | 1/8 / 0/8 |
| **k-space, joint** | **+0.45** | +0.022 | **+0.61** | **+0.23, 8/8** |
| k-space, joint, λ×3 | −0.09 | −0.006 | +0.05 | 3/8 |
| k-space motion, two-stage ×1 / ×10 | +0.30 / +0.43 | +0.013 / +0.018 | +0.15 / +0.19 | 6/8 / 6/8 |
| k-space + ACS phase, joint | +0.29 | +0.014 | +0.36 | 5/8 |
| hybrid, ACS / recon phase | +0.19 / +0.22 | +0.011 / +0.014 | −0.00 / +0.18 | 1/8 / 3/8 |
| true motion ×1 / ×10 | +1.02 / **+1.71** | +0.029 / +0.046 | +0.87 / +1.43 | 8/8 |

Scaling up the AF4 motion hurts, so the learned motion is wrong, not merely too small.

**What misleads the motion estimator.** Motion only (`learn_recon=false`, the recon frozen), replay
frames:

| motion fitted on … | < 0.25 px: EPE | 1–2 px: rec. / EPE | 2–4 px: rec. / EPE | > 4 px: rec. / EPE |
|---|---|---|---|---|
| clean, fully sampled frames | 0.19 | 0.85 / 0.37 | 0.79 / 0.75 | 0.68 / 2.02 |
| **AF4 init (default)** | 0.16 | **0.62 / 0.71** | 0.60 / 1.31 | 0.51 / 3.17 |
| AF4, joint stage | 0.10 | 0.66 / 0.66 | 0.58 / 1.30 | 0.33 / 3.98 |
| AF4, `lambda_grad_phi` ×0.1 | 0.22 | 0.68 / 0.73 | 0.67 / 1.28 | 0.58 / 2.91 |
| (B) init's blur only, no aliasing (`synth_blur`) | 0.15 | 0.80 / 0.45 | 0.75 / 0.87 | 0.63 / 2.25 |
| (A) rotating mask (`mask_shift=1`) | **0.73** | 0.82 / 1.13 | 0.71 / 1.57 | 0.53 / 3.35 |
| init with `lambda_recon` ×3 | 0.15 | 0.63 / 0.71 | 0.60 / 1.31 | 0.50 / 3.24 |
| ACS rows only (no aliasing, low-res; `factor=1000 recon_epochs=0`) | 0.14 | 0.65 / 0.79 | 0.60 / 1.48 | 0.52 / 3.55 |
| **k-space term** | 0.23 | **0.85 / 0.56** | **0.84 / 0.92** | **0.77 / 1.91** |
| k-space term, recon phase | 0.23 | 0.75 / 0.66 | 0.70 / 1.21 | 0.63 / 2.75 |

- **(B), the init's blur only.** The frames get the init's linear k-space transfer, averaged over
  the 4-row sampling period. That carries half of the init's error energy and leaves no aliasing.
  The motion is almost as good as on clean frames, so blur is not the cause.
- **(A), rotating mask.** At the same acceleration, the estimator turns the frame-to-frame change
  in aliasing into motion on static tissue. It follows the artefacts.
- **ACS rows only.** Images 6–9 dB below the init carry about as much usable motion information.
- **`lambda_recon` ×3.** This changes the init very little (−0.02 to −0.39 dB crop PSNR), so it is
  a weak test.

#### Real data: k-space motion terms (8 slices, paired vs `tuned_v1`)

| variant | off SSIM f−i | vs tuned_v1 | off PSNR f−i | vs tuned_v1 | crop PSNR f−i | off SSIM f−zf |
|---|---|---|---|---|---|---|
| `tuned_v1` | +0.0169 | — | +0.06 | — | +0.08 | +0.226 |
| k-space, raw complex, joint | −0.206 | −0.223, 0/8 | −4.60 | −4.66, 0/8 | −4.79 | +0.003 |
| k-space + ACS phase, joint | −0.068 | −0.085, 0/8 | −1.67 | −1.73, 0/8 | −1.66 | +0.141 |
| two-stage, image motion | +0.0151 | −0.002, 2/8 | +0.22 | +0.16, 7/8 | +0.13 | +0.224 |
| two-stage, k-space + ACS motion | +0.0004 | −0.016, 0/8 | −0.40 | −0.46, 0/8 | −0.25 | +0.209 |
| hybrid, ACS phase | −0.0060 | −0.023, 0/8 | −0.63 | −0.69, 0/8 | −0.41 | +0.203 |
| hybrid, recon phase | +0.0083 | −0.009, 0/8 | −0.18 | −0.24, 0/8 | −0.12 | +0.217 |

- **Two-stage.**
  1. Motion only from the init (`learn_recon=false`, with the given motion term).
  2. The default recon with that motion held fixed (`fixed_motion=<res.pt>`).

  Stage 2 is identical across the two-stage variants, so their difference isolates the motion
  itself. The k-space + ACS motion is worse than the image motion.
- **Hybrid.** The k-space term drives only the motion, and the image term drives only the recon.
  So the recon sees exactly what it sees in `tuned_v1`.
  - With the recon phase, only magnitudes cross frames, so no phase has to match between frames.
    It is the closest any variant got, but it is still worse on 8/8 slices.
- **Holdout (20 slices).** Two-stage with the image motion vs `tuned_v1`: official SSIM −0.003
  (2/20 better), official PSNR −0.02 dB (4/20), crop PSNR −0.03 dB (10/20). The 8-slice hint is
  not real. On P007 two-stage hurts less than `tuned_v1`: −0.29 / −0.81 dB vs −1.13 / −2.12 dB
  official PSNR f−i.

**Phase of the real frames.** Measured on the fully sampled frames of the 8 slices, cropped. The
ratio is complex / magnitude frame-difference energy: 1 means all frame change is in the
magnitude, and about 2 is the noise floor. The corrections are estimated from the ACS rows only.

| slice | raw | flip only (×−1 where the global step > 90°) | global constant phase | ACS phase map |
|---|---|---|---|---|
| P001 s3 | 16.9 | 4.2 | 4.2 | 4.2 |
| P001 s4 | 30.3 | 6.4 | 6.3 | 6.4 |
| P002 s4 | 113.3 | 3.1 | 2.7 | 2.5 |
| P002 s5 | 127.1 | 3.3 | 3.2 | 3.1 |
| P003 s3 | 31.3 | 2.5 | 2.2 | 2.1 |
| P003 s4 | 35.4 | 2.6 | 2.2 | 2.1 |
| P004 s3 | 2.5 | 2.5 | 2.2 | 1.9 |
| P004 s4 | 146.8 | 2.5 | 2.3 | 2.1 |

- **After the flip correction.** Most remaining global steps are < 10°, the largest 24–30°
  (P003 s4).
- **P001 s3/s4.** Nothing global corrects these two, which points to local phase change (flow).
- **Limits of the ratio.** It is a global measure. The 7–14° local spread left in every slice is
  small in energy, yet enough to break the k-space term on the real-phase synthetic (next
  section).

#### Replay + real phase (crop PSNR f−i, 8 slices, init 29.54 dB)

| variant | crop PSNR | off SSIM | off PSNR | vs learned |
|---|---|---|---|---|
| learned (`tuned_v1`) | **+1.17** | +0.036 | +0.79 | — |
| hybrid, recon phase | +0.89 | +0.029 | +0.53 | −0.29, 0/8 |
| k-space + ACS phase, joint | −1.37 | −0.049 | −1.25 | −2.54, 0/8 |
| true motion | +1.90 | +0.052 | +1.50 | +0.73, 8/8 |

| motion | < 0.25 px: EPE | 1–2 px: rec. / EPE | 2–4 px: rec. / EPE | > 4 px: rec. / EPE |
|---|---|---|---|---|
| image term, motion only | 0.30 | 0.62 / 0.76 | 0.55 / 1.43 | 0.32 / 4.00 |
| learned (joint) | 0.11 | 0.60 / 0.74 | 0.50 / 1.49 | 0.24 / 4.48 |
| k-space + ACS phase, motion only | 0.61 | 0.73 / 1.00 | 0.63 / 1.64 | 0.40 / 3.95 |
| k-space + recon phase, motion only | 0.45 | 0.73 / 0.79 | 0.65 / 1.39 | 0.43 / 3.69 |
| k-space + ACS phase, joint | 0.60 | 0.74 / 0.91 | 0.56 / 1.58 | 0.26 / 4.42 |
| hybrid, recon phase, joint | 0.25 | 0.75 / 0.67 | 0.65 / 1.25 | 0.39 / 3.73 |

- **The k-space variants.** They track the moving tissue better, but put 0.25–0.61 px of spurious
  motion on static tissue, and that costs more in the recon than the better heart motion gains.
- **Untested explanation for the spurious motion.** Any leftover phase mismatch leaves a residual
  of about |x|·Δθ everywhere (10° ≈ 0.17 |x|), and the motion bends to absorb it. With the recon
  phase, the phase of the AF4 recon itself carries aliasing.
- **The default pipeline.** It does better here than without the phase: absolute 30.71 vs
  30.56 dB. Part of the larger gain comes from the weaker init.

#### Hypotheses

| hypothesis | status | evidence |
|---|---|---|
| The image coupling caps the gain | refuted | true motion +1.0 to +1.9 dB |
| The AF4 motion is right but too small | refuted | scaling it ×1.3 / ×1.6 hurts |
| The smoothness weight causes the error | refuted | `lambda_grad_phi` ×0.1: rec. 0.68 vs 0.62 |
| The joint dynamics cause it | not at the tuned λ | joint +0.22 ≈ two-stage +0.18; they do block a stronger coupling (learned at λ×10 collapses) |
| The init's blur causes it | refuted | (B) rec. 0.80 |
| The init's aliasing causes it | supported | (A) follows the artefacts; the k-space term, which bypasses the next frame's artefacts, recovers 0.85 |
| Fitting the motion to measured data fixes real data | refuted for raw / ACS / recon phase, joint / two-stage / hybrid | 0/8 in every variant |
| Frame-to-frame phase is why the k-space term fails on real data | partly | flips are fixed by ACS and the variant still loses; the real-phase synthetic reproduces the failure (local phase suffices); P004 s3 has no flips and still loses |
| Intensity change limits real data | **prime suspect, untested** | real-phase synthetic +1.17 dB vs real +0.08 dB from similar inits |
| Real motion outside the model's family | untested | the replayed motion comes from the same model |
| The open frame chain (no 11→0 interval) | untested | |

#### Next steps

1. **Add intensity change to the replay benchmark** (an opt-in option). For example, add each real
   frame's residual after the fully-sampled-fitted motion: the part of each frame change that no
   deformation explains.
   - If the default's +1.17 dB collapses towards the real data's +0.1 dB, intensity change is the
     limit. The robust / metamorphosis-style coupling then becomes the main line; Charbonnier
     already gave +0.0045 official SSIM above.
   - If it does not collapse, look at motion the model cannot represent.
2. **Look at P007 s3/s4**, where the joint stage loses up to 2.1 dB official PSNR.
3. **Global vs local phase.** Rerun the replay + real phase frames with only the global part of
   the real phase (flips and constant steps): 3 variants (default, k-space + ACS, hybrid recon) ×
   8 slices = 24 runs.
   - If the k-space term then works, the local phase is what breaks it.
4. **A phase model for the k-space term** (e.g. a smooth per-frame phase field learned with the
   motion), only if (1) does not explain the gap.

#### Reproducing

- **Commands and run notes.** Every run went through `stmr-run` / `python -m stmr.cli`. The
  commands are in `jobs.txt`, and the notes in `runs.md`, of each study folder:
  - `log/cmr/synth_oracle_2026-11-30/` (stage 1a; also the job queue `worker.sh`);
  - `log/cmr/synth_replay_2026-11-30/` (stage 1b, the motion diagnostics, the blend / scaled /
    blur helpers);
  - `log/cmr/real_kspace_2026-12-01/` (real data, the phase checks);
  - `log/cmr/real_holdout_2026-12-01/`;
  - `log/cmr/synth_replay_phase_2026-12-01/`.
- **Full report.** `log/cmr/motion_audit_phase1/report_2026-12-01.md`.
- **Availability.** `log/` is gitignored, so these exist only on the machine that ran them.
- **Run count.** 526 runs, none failed.
- **Caveats.**
  - The synthetic frames are made by chained bilinear warps, so they are slightly smoother than
    real ones.
  - One seed.
  - The 8 slices are 4 patients.
  - The holdout patients may overlap the 2026-11 tuning set, which would favour `tuned_v1`.

## Tests

```bash
ruff check .
pytest          # the data tests skip without the challenge data
```

`tests/test_warp.py` pins the warp convention against plain indexing (pull-back, (y, x) order,
pixel scaling on a non-square grid); `tests/test_motion_recovery.py` runs the training loop on
synthetic frames with a known motion and checks that it is recovered (default motion model and
isotropic + velocity norm + Sobolev gradient, and the k-space, k-space + ACS phase and hybrid
motion terms); `tests/test_motion_model.py` pins the velocity norms, the isotropic coordinates,
the Sobolev gradient, the imdiff noise debias, the Charbonnier imdiff, the cardiac motion and the
k-space motion term (zero at the true motion, = the complex image residual when fully sampled,
ACS phase removes a 180° flip, recon phase needs no phase match, hybrid gradient split);
`tests/test_masks.py` and `tests/test_known_motion.py` cover `mask_shift`, `synth_blur` and
`synth_phase`.
