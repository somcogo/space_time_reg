# Study: motion audit

Why does the joint stage (the motion) add so little over the nmAPG init, and how do we fix it?
On real AF4 data, the init beats zero-filled by about +0.2 official SSIM, but the joint stage adds
only about +0.02. The supervisor expects at least +1 dB full − init when everything is correct.

- **Full numbers and tables:** [README, "Motion audit, phase 1"](../../README.md#motion-audit-phase-1-2026-11-30--2026-12-01-why-the-joint-stage-gains-so-little).
  This plan keeps only the headlines.
- **Code:** branch `motion_audit_diag`. Every option defaults to off, so the defaults still
  reproduce `cmr_tuned_v1`.
- **Rules:** CLAUDE.md, especially "Staged motion work", "Claims" and "Study plans".

## Current stage

**Stage 1 (synthetic), still open.** No motion variant has passed the gate on the most realistic
synthetic yet, which is replay + real phase.

| benchmark | `tuned_v1` crop PSNR f−i | true motion | best other variant |
|---|---|---|---|
| cardiac | +0.72 | +1.01 (+1.32 at λ×10) | k-space joint +0.86 (6/8) |
| replay | +0.22 | +1.02 (+1.71 at λ×10) | k-space joint +0.45 (**8/8**) |
| replay + real phase | +1.17 | +1.90 | hybrid recon phase +0.89 (0/8) |
| real AF4 (stage 3, official PSNR f−i) | +0.06 | — | none: every k-space variant 0/8 |

All rows are the 8 scored slices of P001–P004, from the identical init. Synthetic rows are crop
PSNR f−i in dB. Counts are slices better than `tuned_v1`, paired.

The k-space joint passed the gate on replay, went to real data, and lost there on 8/8. The
benchmark it passed was missing the real phase. **Proposed:** replay + real phase is now the stage-1
benchmark, and later "+ intensity change" replaces it (open question 3).

## Headline findings

| # | finding | label |
|---|---|---|
| F1 | With exact motion the method gains +1.0 to +1.9 dB crop PSNR f−i on synthetic. The coupling doesn't cap the gain, and the gain grows smoothly with motion accuracy (blend of learned and true motion: +0.18 → +1.02 dB). | measured, 8 slices, 8/8 |
| F2 | On phase-consistent synthetic, the AF4 aliasing is what misleads the motion estimator. The blur, the smoothness weight, capture range and the joint dynamics (at the tuned λ) are ruled out. | inferred, by elimination plus the rotating-mask test |
| F3 | Fitting the motion to the next frame's measured k-space fixes most of the motion error on phase-consistent synthetic: recovered fraction 0.62 → 0.85 on 1–2 px motion. | measured |
| F4 | Every k-space variant loses on real data (0/8). Frame-to-frame phase is one cause: the real-phase synthetic reproduces the failure, and local phase is enough to cause it. It isn't the only cause: P004 s3 has no flips and still loses. | measured (losses); inferred (cause) |
| F5 | On synthetic with real phase the default gains +1.17 dB; on real data only +0.08 dB, from similar inits (29.5 vs 29.3 dB). Prime suspect: intensity change (inflow, through-plane). Second: real motion outside the model's family. | measured (gap); speculation (cause) |
| F6 | Two-stage with the image motion looked positive on 8 slices (+0.16 dB official PSNR, 7/8) but didn't replicate on 20 holdout slices (−0.02 dB, 4/20). | measured; **withdrawn** as a candidate |
| F7 | `tuned_v1` makes P007 s3/s4 worse than their init: official PSNR −1.13 / −2.12 dB. | measured, not investigated |

Withdrawn during the audit: "the coupling caps the gain at ~+0.025 SSIM" (from untuned settings
and a 2.5 px synthetic); "the AF4 motion is right but too small" (scaling it up hurts); "phase is
the main reason the k-space term fails on real data" (see F4).

## Hypotheses

| hypothesis | status | evidence |
|---|---|---|
| The image coupling caps the gain | refuted | F1 |
| The AF4 motion is right but too small | refuted | scaling it ×1.3 / ×1.6: −0.07 / −0.50 dB |
| The smoothness weight (`lambda_grad_phi`) | refuted | ×0.1: recovered 0.68 vs 0.62 |
| The joint dynamics | not at the tuned λ | joint +0.22 ≈ two-stage +0.18; but the learned motion collapses at λ×10 |
| The init's blur | refuted | blur-only frames: recovered 0.80 |
| The init's aliasing | supported | rotating mask follows the artefacts; the k-space term recovers 0.85 |
| Measured-data motion fixes real data | refuted for raw / ACS / recon phase × joint / two-stage / hybrid | 0/8 each |
| Frame-to-frame phase breaks the k-space term | partly | F4 |
| **Intensity change limits real data** | **prime suspect, untested** | F5 |
| Real motion outside the model's family | untested | the replayed motion comes from the same model |
| Open frame chain (no 11→0 interval) | untested | frame 0 gains less than frames 1–2 (4 slices, hint) |

## Next steps (not started, waiting for a pick)

1. **Add intensity change to replay + real phase** (new opt-in option, e.g. add each real frame's
   residual after the fully-sampled-fitted motion).
   - If `tuned_v1`'s +1.17 dB collapses towards +0.1, intensity change is the limit, and robust or
     metamorphosis-style coupling becomes the main line.
   - If it doesn't, look at motion outside the model's family.
2. **Look at P007 s3/s4.**
3. **Global vs local phase:** replay + real phase with only the global part (flips and constant
   steps). 3 variants × 8 slices = 24 runs.
4. **A phase model for the k-space term**, only if 1 doesn't explain the gap.

## Decisions

| date | decision |
|---|---|
| 2026-11-30 | Code baseline: commit `2f8cbf1`. Trust the earlier README's numbers but not its reasoning. 831f7c7 / 16ca828 came from earlier sessions; the audit still used their `learn_recon`, `fixed_motion` and lean logging. |
| 2026-11-30 | Motion fitted on the fully sampled real frames is **not** ground truth. Don't use it as a ceiling. |
| 2026-11-30 | Supervisor's prior: correct motion gives ≥ 1 dB full − init. Supported on synthetic (F1). |
| 2026-11-30 | Stage order: synthetic, then fully sampled real, then undersampled real. |
| 2026-11-30 | On synthetic frames the main metric is crop PSNR "for now". Always also report crop SSIM and official SSIM / PSNR. Final reporting is official. |
| 2026-11-30 | A fully sampled nmAPG recon is not a "same smoothing, no aliasing" control, because the data term changes the smoothing. It was replaced by the rotating-mask (A) and blur-only (B) tests. |
| 2026-11-30 | Autonomy for one night ("run the obvious next experiment"). It doesn't carry over to other nights. |
| 2026-12-01 | Staged-motion rules, claim labels, experiment cards and this plan file added to CLAUDE.md. |
| 2026-12-01 | Work moves to another GPU server. |

## Open questions

1. **Stage 2 (fully sampled real):** what is the headline metric, and what is the gate? It's a
   TODO in CLAUDE.md.
2. **Stage-1 gate:** keep "better than `tuned_v1` on ≥ 7/8 slices"?
3. **Stage-1 benchmark:** is it replay + real phase now, and "+ intensity change" once that's built?
4. **Next step:** which of 1–4 above?
5. **Results on the new server:** `log/` is gitignored, so the result folders below exist only on the
   old machine. Copy them over (e.g. `rsync`) if the new server needs them for two-stage or replay
   runs; replay needs the `gtmotion/<slice>/res.pt` files.

## Glossary

| term | meaning |
|---|---|
| f−i / f−zf | full − init / full − zero-filled |
| 8 slices | the scored slices of P001–P004: P001 s3/s4, P002 s4/s5, P003 s3/s4, P004 s3/s4 |
| holdout | the scored slices of P005–P014 (20 slices) |
| learned | the normal `tuned_v1` joint stage: motion and recon trained together |
| true motion / oracle | `fixed_motion=gt` on synthetic frames: the motion that generated the frames, held fixed; only the recon trains |
| motion only | `learn_recon=false`: the recon frozen at the init, only the motion trains |
| two-stage | motion only first, then the default recon with that motion fixed (`fixed_motion=<res.pt>`) |
| cardiac frames | the real frame 0 warped by an analytic heart-like motion (`synth_flow=cardiac`, 4 px peak), plus noise, AF4 |
| replay frames | the real frame 0 warped along the motion `tuned_v1` fits on that slice's fully sampled real frames (`synth_flow=<res.pt>`), plus noise, AF4; no intensity change |
| real phase | `synth_phase=true`: \|frame 0\| carried along the motion, frame t given the real frame t's phase |
| blur only (B) | `synth_blur`: frames filtered by the init's k-space transfer, with no aliasing |
| rotating mask (A) | `mask_shift=1`: the sampled rows shift by one per frame |
| k-space term | `motion_data=kspace`: `‖M F warp(x_t) − y_{t+1}‖²`, so motion is fitted to frame t+1's measurements instead of its recon |
| hybrid | `motion_data=hybrid`: the k-space term drives only φ, the image term drives only the recon |
| ACS / recon phase | `kspace_phase=acs`: per-frame low-res phase from the 24 ACS rows; `=recon`: frame t+1's current recon phase |
| rec. / EPE | recovered fraction ⟨u, u*⟩/\|u*\|², endpoint error in px, binned by the size of the true motion |

## Result folders (on the original machine only)

- `log/cmr/synth_oracle_2026-11-30/`: stage 1a, cardiac
- `log/cmr/synth_replay_2026-11-30/`: stage 1b, replay, motion diagnostics, A / B
- `log/cmr/synth_replay_phase_2026-12-01/`: replay + real phase
- `log/cmr/real_kspace_2026-12-01/`: real data, k-space variants, phase checks
- `log/cmr/real_holdout_2026-12-01/`: 20 holdout slices
- `log/cmr/motion_audit_phase1/`: `findings_2026-11-30.md`, `report_2026-12-01.md`

Each run folder has `jobs.txt` (exact commands) and `runs.md`. Together they take about 12 GB,
5.6 GB of it in `synth_replay`.
