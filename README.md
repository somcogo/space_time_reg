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

Output in `log/<exp_name>/`: `res.pt`, TensorBoard, and with `save_visuals` `imgs/*.png` and
`pdfs/` (per-frame images, deformation, velocity, loss curves).

## Checking the motion

| run | `--set` | what it tells |
|---|---|---|
| known motion | `synth_flow=analytic` (`synth_flow_amp=1.5`) | frames = frame 0 warped by a known phi: `known motion/epe_*` is the learned motion's error in px, `epe_rel_crop` 0 = perfect, 1 = no better than no motion |
| replayed motion | `synth_flow=log/<run>/res.pt` | the same with a realistic (previously learned) motion |
| no-motion control | `fixed_motion=identity` | the recon without motion: the gain of the learned motion is the difference |
| oracle | `synth_flow=analytic fixed_motion=gt` | the recon with the true motion: an upper bound |
| fully sampled | `mask=full` | recon = GT up to the prior; the motion is fitted to the true frames |

Metrics logged every `metric_cadence` epochs (TensorBoard tags; the final best-epoch values under
`final/` and in `res.pt['final_metrics']`):

- `cmr evals {all,first,official}/...`: PSNR / SSIM / NMSE (full and CMRxRecon crop) and the
  official challenge SSIM. Step 0 holds the nmAPG init; `zero-filled .../` the zero-filled baseline.
- `dc/measured residual` `||M F x - y||^2 / ||y||^2`; `dc/unmeasured energy` and
  `dc/unmeasured error` (zero-filled = 1; < 1 = the missing k-space is partly recovered).
- `motion/detJ_min`, `motion/fold_frac`: folds of phi.
- `motion/{recon,gt} warp_residual_ratio[_crop]`: `|| |I_{t+1}| - |warp(I_t)| ||^2 / || |I_{t+1}| - |I_t| ||^2`
  on the recon and on the fully sampled GT frames (1 = no better than no motion).
- `known motion/*` (synth_flow runs): endpoint error per region.
- `velocity/{L2,grad,H1} norm sum`: the size of the learned velocity (not an error).

## Tests

```bash
ruff check .
pytest          # the data tests skip without the challenge data
```

`tests/test_warp.py` pins the warp convention against plain indexing (pull-back, (y, x) order,
pixel scaling on a non-square grid); `tests/test_motion_recovery.py` runs the training loop on
synthetic frames with a known motion and checks that it is recovered.
