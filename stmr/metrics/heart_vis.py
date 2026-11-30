"""Eye checks of a learned motion in the heart, from finished runs' res.pt.

    python -m stmr.metrics.heart_vis log/cmr/motion_only/A_amp3px [more runs ...] \
        [--out DIR] [--centre ROW,COL] [--half 48] [--zoom 5] [--frames gt|recon]

The heart centre is found per patient: each run is matched (by image size and frame-0 anatomy)
to a run on real frames, whose temporal change locates the heart; known-motion frames alone
would put it wherever the synthetic motion is.

Per run, into <out>/<run>/ (default out: <parent of the first run>/heart_vis):

- mmode.png   M-mode: the intensity along lines through the heart, stacked over time (frame t =
              one column). Left: the raw cine, with points of the last frame traced back through
              the learned motion (cyan) and, for known-motion runs, the true motion (orange
              dashed): they should ride the wall bands. Middle / right: the cine sampled at the
              traced points (motion compensated) -- flat horizontal bands where the motion is
              right; left-over waviness is the motion error, accumulated over the cycle. Even the
              true motion leaves some (noise, and the blur of the chained bilinear warps that
              made the known-motion frames): compare learned against true, not against flat.
- overlay.gif Per interval t -> t+1, zoomed heart crop: I_{t+1} in magenta over the warped I_t in
              green (grey where they agree, coloured fringes where not), for no motion, the
              learned and the true motion; below, |I_{t+1}| - |warp(I_t)| on one scale per run.
- arrows.gif  Per interval: learned (cyan) vs true (orange) displacement, magnified; the
              endpoint error |u - u*| over the image; the error vectors u - u*, magnified more.
              Without a known motion: learned arrows and |u|.
- epe_grid.png |u - u*| (or |u|) for every interval on one scale.

The motion convention is the pipeline's: I_{t+1}(x) ~ I_t(phi_t(x)) (pull-back), so the point x
of frame t+1 came from phi_t(x) in frame t. Tracks therefore start in the last frame and are
traced back by composition (exact; carrying frame-0 points forward would need phi^{-1}, which
does not exist where the motion folds).
"""

import argparse
import os

import imageio.v2 as imageio
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stmr.data.data_utils import magnitude  # noqa: E402
from stmr.metrics.metric_utils import cmrx_crop  # noqa: E402
from stmr.metrics.motion_metrics import displacement_px  # noqa: E402
from stmr.utils.spatial_transformer import GridSampleTransformer  # noqa: E402

LEARNED, TRUE = "#22d3ee", "#fb923c"  # cyan, orange: both read on a grey image


# ---------------------------------------------------------------- geometry

def load(run: str) -> dict:
    path = run if run.endswith(".pt") else os.path.join(run, "res.pt")
    r = torch.load(path, weights_only=False, map_location="cpu")
    if "gt_im" not in r:
        raise ValueError(f"{path} is a lean res.pt (no gt_im); rerun the run with "
                         "--set save_res=full")
    r["name"] = os.path.basename(os.path.dirname(os.path.abspath(path)))
    return r


def anatomical_centre(frames: torch.Tensor) -> tuple[float, float]:
    """(row, col): centroid of the strongest temporal change of |I| inside the CMRxRecon crop,
    smoothed at ~6 px -- the middle of the moving heart (not just its brightest edge)."""
    sd = magnitude(frames).std(0)
    r = torch.arange(-18, 19.)
    k = torch.exp(-r ** 2 / (2 * 6. ** 2))
    k = k / k.sum()
    sm = F.conv2d(F.conv2d(sd[None, None], k.view(1, 1, 1, -1), padding=(0, 18)),
                  k.view(1, 1, -1, 1), padding=(18, 0))[0, 0]
    h0, h1, w0, w1 = cmrx_crop(*sd.shape)
    w = torch.zeros_like(sm)
    w[h0:h1, w0:w1] = sm[h0:h1, w0:w1]
    w = torch.where(w > 0.3 * w.max(), w, torch.zeros_like(w))
    rr, cc = torch.meshgrid(torch.arange(sd.shape[0]), torch.arange(sd.shape[1]), indexing="ij")
    return float((w * rr).sum() / w.sum()), float((w * cc).sum() / w.sum())


def sample(field: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Bilinear sample of field [C, H, W] at pixel points [N, 2] (row, col) -> [N, C]."""
    H, W = field.shape[-2:]
    g = torch.stack([pts[:, 1] / ((W - 1) / 2) - 1, pts[:, 0] / ((H - 1) / 2) - 1], -1)
    out = F.grid_sample(field[None].to(pts.dtype), g[None, None], align_corners=True)
    return out[0, :, 0].T


def trace_back(u: torch.Tensor, p_last: torch.Tensor) -> torch.Tensor:
    """Points of the last frame [N, 2] traced back through the cine: [T, N, 2] (pixels).
    With the pull-back phi_t(x) = x + u_t(x), the point x of frame t+1 came from phi_t(x) in
    frame t, so composing needs only sampling, no inverse (an inverse does not exist where the
    motion folds)."""
    out = [p_last]
    for t in range(u.shape[0] - 1, -1, -1):
        out.append(out[-1] + sample(u[t].permute(2, 0, 1), out[-1]))
    return torch.stack(out[::-1])


# ---------------------------------------------------------------- helpers

def fig_to_array(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def save_gif(frames: list, path: str, duration: float = 0.8) -> None:
    h = min(f.shape[0] for f in frames)
    w = min(f.shape[1] for f in frames)
    imageio.mimsave(path, [f[:h, :w] for f in frames], duration=duration, loop=0)


def fusion(target: np.ndarray, moved: np.ndarray, vmax: float) -> np.ndarray:
    """Magenta = target, green = moved: grey where equal."""
    a, b = np.clip(target / vmax, 0, 1), np.clip(moved / vmax, 0, 1)
    return np.stack([a, b, a], -1)


class Run:
    def __init__(self, r: dict, centre: tuple[float, float], half: int, frames: str = "gt"):
        self.name = r["name"]
        # gt: the fully sampled frames (a motion error is not hidden by recon artefacts);
        # recon: the (frozen) frames the motion was fit on. Identical for mask=full.
        self.which = frames
        self.frames = (r["gt_im"] if frames == "gt" else r["moving"]).float()
        self.T, _, self.H, self.W = self.frames.shape
        self.mag = magnitude(self.frames).numpy()
        self.u = displacement_px(r["phi"].float(), self.H, self.W)            # [T-1, H, W, 2]
        self.u_gt = (displacement_px(r["gt_phi"].float(), self.H, self.W)
                     if r.get("gt_phi") is not None else None)
        self.phi, self.gt_phi = r["phi"].float(), r.get("gt_phi")
        c = (int(round(centre[0])), int(round(centre[1])))
        self.centre = c
        self.box = (max(c[0] - half, 0), min(c[0] + half, self.H),
                    max(c[1] - half, 0), min(c[1] + half, self.W))
        r0, r1, c0, c1 = self.box
        self.vmax = float(np.percentile(self.mag[:, r0:r1, c0:c1], 99.5))
        self.cfg = r["config"]

    def crop(self, a: np.ndarray) -> np.ndarray:
        r0, r1, c0, c1 = self.box
        return a[..., r0:r1, c0:c1] if a.ndim == 2 or a.shape[-1] != 2 else a[r0:r1, c0:c1]

    @property
    def extent(self):
        r0, r1, c0, c1 = self.box
        return (c0 - .5, c1 - .5, r1 - .5, r0 - .5)

    def title(self) -> str:
        c = self.cfg
        kind = (f"known motion: {os.path.basename(str(c.get('synth_flow')))} x{c.get('synth_flow_amp')}"
                if self.u_gt is not None else "real frames (no true motion)")
        return (f"{self.name}  |  {kind}, noise {c.get('synth_noise')}, mask {c.get('mask')}"
                f"  |  shown on the {'GT' if self.which == 'gt' else 'recon'} frames")

    def warp(self, phi) -> np.ndarray:
        """|warp(I_t, phi_t)| for t < T-1 (complex frames warped, as in imdiff)."""
        w = GridSampleTransformer(phi.float(), [-1, self.H, self.W, 2]).apply(self.frames[:-1])
        return magnitude(w).numpy()


# ---------------------------------------------------------------- 1. M-mode

def default_lines(centre, half_len: float = 40.) -> list:
    """Three lines through the centre: vertical, horizontal, diagonal."""
    out = []
    for ang in (90., 0., 45.):
        d = np.array([np.sin(np.radians(ang)), np.cos(np.radians(ang))])  # (row, col), s 0 top/left
        c = np.array(centre, dtype=float)
        out.append((c - half_len * d, c + half_len * d))
    return out


def mmode(run: Run, lines: list, path: str, step: float = 0.5, track_every: float = 4.) -> None:
    has_gt = run.u_gt is not None
    ncol = 3 if has_gt else 2
    mag = torch.from_numpy(run.mag)
    T = run.T
    fig, axes = plt.subplots(len(lines), ncol + 1, figsize=(3.2 + 4.2 * ncol, 3.6 * len(lines)),
                             gridspec_kw={"width_ratios": [1.15] + [1] * ncol}, squeeze=False)
    fig.suptitle(run.title() + "\nM-mode along each line; tracks: points of the last frame traced back "
                 "through the motion", fontsize=11)
    for i, (a, b) in enumerate(lines):
        a, b = np.asarray(a, float), np.asarray(b, float)
        L = np.linalg.norm(b - a)
        d = (b - a) / L
        s = np.arange(0, L + 1e-6, step)
        p0 = torch.from_numpy(a[None] + s[:, None] * d[None]).float()
        # where the line is: on the last frame (where the tracks start), zoomed
        ax = axes[i, 0]
        ax.imshow(run.crop(run.mag[-1]), cmap="gray", vmin=0, vmax=run.vmax, extent=run.extent)
        ax.plot([a[1], b[1]], [a[0], b[0]], color="#facc15", lw=1.5)
        ax.plot(a[1], a[0], "o", color="#facc15", ms=5)
        ax.set_title(f"line {i + 1} (dot = s 0)", fontsize=9)
        ax.axis("off")

        raw = np.stack([sample(mag[t:t + 1], p0)[:, 0].numpy() for t in range(T)], 1)  # [S, T]
        motions = [("learned", run.u, LEARNED, "-")]
        if has_gt:
            motions.append(("true", run.u_gt, TRUE, "--"))
        ext = (-.5, T - .5, s[-1], s[0])
        ax = axes[i, 1]
        ax.imshow(raw, cmap="gray", vmin=0, vmax=run.vmax, aspect="auto", extent=ext,
                  interpolation="nearest")
        sel = np.arange(0, len(s), int(round(track_every / step)))
        flat_dev = {}
        for j, (lbl, u, col, ls) in enumerate(motions):
            pts = trace_back(u, p0)                                     # [T, S, 2]
            proj = ((pts.numpy() - a) @ d)                              # along-line coordinate
            for k in sel:
                ax.plot(np.arange(T), proj[:, k], ls, color=col, lw=1.1,
                        label=lbl if k == sel[0] else None)
            comp = np.stack([sample(mag[t:t + 1], pts[t])[:, 0].numpy() for t in range(T)], 1)
            flat_dev[lbl] = np.abs(comp - comp[:, -1:]).mean() / run.vmax
            cax = axes[i, 2 + j]
            cax.imshow(comp, cmap="gray", vmin=0, vmax=run.vmax, aspect="auto", extent=ext,
                       interpolation="nearest")
            cax.set_title(f"compensated with {lbl} motion: should be flat\n"
                          f"mean |I_t(p_t) - I_last(p)| = {100 * flat_dev[lbl]:.1f}% of max",
                          fontsize=9)
            cax.set_xlabel("frame")
        ax.set_ylim(s[-1], s[0])
        ax.set_title("raw cine + tracked points", fontsize=9)
        ax.set_xlabel("frame")
        ax.set_ylabel("position along line (px)")
        ax.legend(loc="lower right", fontsize=7, framealpha=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- 2. overlay

def overlay(run: Run, path: str, zoom: int) -> None:
    has_gt = run.u_gt is not None
    tgt = run.mag[1:]
    cols = [("no motion", run.mag[:-1]), ("learned motion", run.warp(run.phi))]
    if has_gt:
        cols.append(("true motion", run.warp(run.gt_phi)))
    res = [np.abs(tgt - m) for _, m in cols]
    ref = res[2] if has_gt else res[1]
    rvmax = 2 * float(np.percentile(run.crop(ref), 99))  # noise = dim speckle; errors light up
    r0, r1, c0, c1 = run.box
    crop_res = [r[:, r0:r1, c0:c1] for r in res]
    frames = []
    for t in range(run.T - 1):
        fig, axes = plt.subplots(2, len(cols), figsize=(0.8 + 3.3 * len(cols) * zoom / 5,
                                                         6.6 * zoom / 5), squeeze=False)
        fig.suptitle(f"{run.name}: frame {t} -> {t + 1}   magenta = |I_{t + 1}|, green = "
                     f"warped |I_{t}|  (grey = aligned)", fontsize=10)
        for j, (lbl, moved) in enumerate(cols):
            axes[0, j].imshow(fusion(run.crop(tgt[t]), run.crop(moved[t]), run.vmax),
                              extent=run.extent, interpolation="bicubic")
            axes[0, j].set_title(lbl, fontsize=10)
            rm = crop_res[j][t]
            axes[1, j].imshow(rm, cmap="inferno", vmin=0, vmax=rvmax, extent=run.extent,
                              interpolation="bicubic")
            rms = np.sqrt((rm ** 2).mean()) / run.vmax
            axes[1, j].set_title(f"| |I_{t + 1}| - warped |  rms {100 * rms:.2f}%", fontsize=9)
            for k in range(2):
                axes[k, j].axis("off")
        fig.tight_layout()
        frames.append(fig_to_array(fig))
        plt.close(fig)
    save_gif(frames, path)


# ---------------------------------------------------------------- 4. arrows

def arrows(run: Run, path_gif: str, path_grid: str, every: int = 4) -> None:
    has_gt = run.u_gt is not None
    r0, r1, c0, c1 = run.box
    u = run.u[:, r0:r1, c0:c1].numpy()
    ug = run.u_gt[:, r0:r1, c0:c1].numpy() if has_gt else None
    e = u - ug if has_gt else None
    rr, cc = np.mgrid[r0:r1:every, c0:c1:every]
    sub = (slice(0, None, every), slice(0, None, every))
    # one scale per run: the 99th percentile arrow (not the max: folds give 20 px outliers)
    # is drawn 1.5 grid spacings long
    p99 = float(np.percentile(np.linalg.norm(ug if has_gt else u, axis=-1), 99))
    k = 1.5 * every / max(p99, 1e-6)
    err = np.linalg.norm(e, axis=-1) if has_gt else np.linalg.norm(u, axis=-1)
    evmax = float(np.percentile(err, 99))
    ek = 1.5 * every / max(evmax, 1e-6)
    level = 0.3 * run.vmax                             # anatomy outline on the error maps

    def quiv(ax, f, col, scale, lbl, width=0.004):
        f = f[sub]
        keep = np.linalg.norm(f, axis=-1) * scale > 0.4  # no dots for ~zero vectors
        ax.quiver(cc[keep], rr[keep], f[..., 1][keep] * scale, f[..., 0][keep] * scale,
                  color=col, angles="xy", scale_units="xy", scale=1, width=width,
                  headwidth=3.5, label=lbl)

    def err_map(ax, img, m):
        im = ax.imshow(m, cmap="magma", vmin=0, vmax=evmax, extent=run.extent,
                       interpolation="nearest")
        rows, cols = np.arange(r0, r1), np.arange(c0, c1)
        ax.contour(cols, rows, img, levels=[level], colors="white", linewidths=0.6, alpha=0.8)
        return im

    frames = []
    for t in range(run.T - 1):
        n = 3 if has_gt else 2
        fig, axes = plt.subplots(1, n, figsize=(4.8 * n, 5.0), layout="constrained")
        fig.suptitle(f"{run.name}: interval {t} -> {t + 1}", fontsize=10)
        img = run.crop(run.mag[t])
        ax = axes[0]
        ax.imshow(img, cmap="gray", vmin=0, vmax=run.vmax, extent=run.extent)
        if has_gt:
            quiv(ax, ug[t], TRUE, k, "true", width=0.006)
        quiv(ax, u[t], LEARNED, k, "learned")
        ax.set_title(f"displacement, arrows x{k:.1f}", fontsize=9)
        ax.legend(loc="lower right", fontsize=7, framealpha=0.6)
        im = err_map(axes[1], img, err[t])
        axes[1].set_title(("|u - u*| endpoint error" if has_gt else "|u| learned") +
                          f" (px), mean {err[t].mean():.3f}", fontsize=9)
        fig.colorbar(im, ax=axes[1], shrink=0.7)
        if has_gt:
            ax = axes[2]
            ax.imshow(img, cmap="gray", vmin=0, vmax=run.vmax, extent=run.extent)
            quiv(ax, e[t], "#f472b6", ek, "error")
            ax.set_title(f"error vectors u - u*, arrows x{ek:.1f}", fontsize=9)
        for ax in axes:
            ax.set_xlim(c0 - .5, c1 - .5)
            ax.set_ylim(r1 - .5, r0 - .5)
            ax.axis("off")
        frames.append(fig_to_array(fig))
        plt.close(fig)
    save_gif(frames, path_gif)

    n = run.T - 1
    ncol = 6
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.7 * ncol, 2.8 * nrow + 0.6), squeeze=False,
                             layout="constrained")
    fig.suptitle(f"{run.name}: " + ("|u - u*| endpoint error" if has_gt else "|u| learned")
                 + " per interval (px); white = anatomy outline", fontsize=10)
    for t in range(nrow * ncol):
        ax = axes.flat[t]
        ax.axis("off")
        if t < n:
            im = err_map(ax, run.crop(run.mag[t]), err[t])
            ax.set_title(f"{t}->{t + 1}  mean {err[t].mean():.3f}", fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.6)
    fig.savefig(path_grid, dpi=100)
    plt.close(fig)


# ---------------------------------------------------------------- main

def match_real(r: dict, runs: list) -> dict:
    """The run on real frames (no known motion) of the same patient and slice as r: same image
    size and frame-0 magnitudes correlated > 0.9 (known-motion frames start from the real frame
    0). r itself if there is none."""
    a = magnitude(r["gt_im"][:1]).flatten()
    best, best_c = r, 0.9
    for q in runs:
        if q.get("gt_phi") is not None or q["gt_im"].shape != r["gt_im"].shape:
            continue
        c = float(torch.corrcoef(torch.stack([a, magnitude(q["gt_im"][:1]).flatten()]))[0, 1])
        if c > best_c:
            best, best_c = q, c
    return best


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories (or res.pt files)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--centre", default=None, help="ROW,COL of the heart, for all runs (default: "
                    "per patient, from its run on real frames)")
    ap.add_argument("--half", type=int, default=48, help="half-size of the heart crop (px)")
    ap.add_argument("--line-len", type=float, default=40., help="half-length of the M-mode lines")
    ap.add_argument("--lines", default=None, help="r0,c0,r1,c1;... (overrides the default lines)")
    ap.add_argument("--zoom", type=int, default=5)
    ap.add_argument("--frames", choices=["gt", "recon"], default="gt",
                    help="draw on the GT frames (default) or the frozen recon the motion was fit on")
    args = ap.parse_args(argv)

    runs = [load(p) for p in args.runs]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.runs[0].rstrip("/"))),
                                   "heart_vis")
    print(f"writing to {out}")
    for r in runs:
        if args.centre:
            centre = tuple(float(v) for v in args.centre.split(","))
        else:
            ref = match_real(r, runs)
            centre = anatomical_centre(ref["gt_im"].float())
        lines = ([(tuple(map(float, s.split(",")[:2])), tuple(map(float, s.split(",")[2:])))
                  for s in args.lines.split(";")] if args.lines
                 else default_lines(centre, args.line_len))
        run = Run(r, centre, args.half, args.frames)
        d = os.path.join(out, run.name)
        os.makedirs(d, exist_ok=True)
        mmode(run, lines, os.path.join(d, "mmode.png"))
        overlay(run, os.path.join(d, "overlay.gif"), args.zoom)
        arrows(run, os.path.join(d, "arrows.gif"), os.path.join(d, "epe_grid.png"))
        print(f"  {run.name}: centre ({centre[0]:.1f}, {centre[1]:.1f}) from {ref['name'] if not args.centre else '--centre'}")


if __name__ == "__main__":
    main()
