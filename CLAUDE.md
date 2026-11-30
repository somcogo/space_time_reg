# CLAUDE.md

Motion-regularised reconstruction of CMRxRecon single-coil cine (nmAPG init + joint recon/SIREN
motion). What the pipeline does, its options and the 2026-11 motion-audit results: [README.md](README.md).
Theory: [main.tex](main.tex).

## What "better" means

All scores use the **official CMRxRecon metrics** (`cmr evals official/{ssim,psnr}`) on **scored
slices**.

- **Overall goal: full − zf.** The final reconstruction must beat the zero-filled one. The tuning
  ranked on this too.
- **Motion work is judged on full − init.** That's the gain the joint stage (the motion) adds over
  the nmAPG init it starts from. Compare it as a paired difference against `cmr_tuned_v1`'s
  full − init.
- **Never improve full − init by degrading the init.** A weaker init makes full − init look better
  while the final reconstruction is no better, or worse. So in any motion comparison:
  - Hold the init fixed: `cmr_tuned_v1`'s init settings, ideally the same cached init for every
    variant.
  - Don't change init settings (`recon_epochs`, `lambda_recon`, the prior, nmAPG parameters).
  - Always report full − zf (or the absolute final score) next to full − init. A motion change
    counts only if full − zf doesn't drop.

Everything else is a diagnostic. That includes motion-only runs (`learn_recon=false`),
known-motion EPE, folds and crop PSNR. A diagnostic can explain a result, but it can't be the
headline.

- **Scored slices.** The official score uses frames 0–2 of the central 2 slices of each stack:
  0-based `round(sz/2)-2` and `round(sz/2)-1`, with MATLAB rounding. The rule is in
  `cmrx_official_images` on `soft_con`, tested against the literal scorer.

  | patient | slices | scored | H×W |
  |---|---|---|---|
  | P001 | 10 | s3, s4 | 204×512 |
  | P002 | 11 | s4, s5 | 246×512 |
  | P003 | 10 | s3, s4 | 246×512 |
  | P004 | 10 | s3, s4 | 162×512 |
- **Significance.** The tuning needed 20 held-out slices to call +0.003 SSIM real. A gain on 3–4
  slices is a hint, not a result. Report per-slice signs, not only means.
- **Every reported number** states whether it's full − init, full − zf or absolute, which slices
  it covers, and whether it's paired against `cmr_tuned_v1`.
- If a task's success criterion doesn't fit the above, or is unclear, **ask before building a
  benchmark**.

## How to work

- **Open-ended tasks** ("look into X and fix it"): first report the diagnosis, a ranked list of
  candidate fixes, and the experiment that would confirm each one. Make no code changes until I pick.
- **New model options are opt-in.** Defaults must keep reproducing `cmr_tuned_v1`. Add a test
  for anything that touches the motion path. `tests/test_warp.py` pins the warp convention:
  pull-back, (y, x) order.
- **Checks:** `ruff check .` and `pytest`. The data tests skip without the challenge data.

## Experiments

- **Before launching**, state the run matrix (variants × scenarios × patients/slices), the run
  count and an ETA. If it's more than ~10 runs, wait for my OK.
- **Run through the normal pipeline** (`stmr-run --config configs/cmr_tuned_v1.yaml --set ...`)
  so each run writes a standard `res.pt`, TensorBoard, `imgs/` and `pdfs/`. If a scratchpad
  script is unavoidable, its results must still land in the repo.
- **Results go to `log/cmr/<study>/<variant>/<scenario>/`**, never only the scratchpad, which
  gets wiped. Put the exact command next to each run, plus a `runs.md` or `jobs.txt` in the
  study folder. `results/` is for curated copies and is gitignored.
- **Lean logging by default.** Runs use the config defaults, which save no visuals and a lean
  `res.pt`. Only when I ask for full logging, add `--set save_visuals=true save_res=full`. To
  get full output for an earlier run, rerun it from its saved command; don't patch the old
  outputs.

## GPUs (8× A40, 46 GB, shared machine)

- **Which GPUs:** none are dedicated to us, and we may use any of them. Only launch a run on a GPU
  that nobody else is using: no other user's processes in `nvidia-smi`. Check right before each
  launch, because usage changes.
- **Two of our runs per GPU, at most.** A 500-epoch joint or motion run takes 11–20 GB (more at
  246×512), and three per GPU OOM. Each run takes ~4–7 min at 2 per GPU.
- **Killing processes:** never `pkill -f <pattern>` when the pattern also appears in your own
  shell's command line, because it kills the shell (exit 144). Kill by exact PID, or use
  `pgrep -f "^python ..."`.
- **Before a new round of a job queue**, check for leftover workers: re-exec'd workers show up
  as `/full/path/python jobq.py work N`.

## Git

- **Branches:**
  - `motion_audit`: the stripped 2D single-coil path (this README).
  - `soft_con`: the full code base (multi-coil, 3D, LAX, tuning). `origin/soft_con` can be ahead
    of the local branch, so `git fetch` before reading it.
  - `main`.
- **Commits:** don't commit unless asked.
- **Parallel sessions:** several Claude sessions often run on this repo at once. A long or
  code-changing session gets its own `git worktree`, so uncommitted edits don't mix. If files
  change under you, assume another session or I made the change; build on it, don't overwrite it.
