"""Image-quality metrics (CMRxRecon conventions), loss bookkeeping, recon error and velocity
norms. Complex images are [T, 2, H, W]."""

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from stmr.data.data_utils import complex_abs, magnitude
from stmr.losses.grad_calc import get_Jacobian


def add_losses(losses: dict, metrics: dict) -> dict:
    total = 0.
    for loss_dict in losses.values():
        metrics[f"losses/{loss_dict['name']}"] = loss_dict['lambda'] * loss_dict['mean']
        metrics[f"debug_losses/{loss_dict['name']}"] = loss_dict['mean']
        total += loss_dict['lambda'] * loss_dict['mean']
    metrics['losses/total_loss'] = total
    return metrics


def add_gt_error(moving: torch.Tensor, gt_im: torch.Tensor, init_recon: torch.Tensor,
                 metrics: dict) -> dict:
    """| |x| - |gt| |: per frame sum and max (recon and init, both / the GT's range; the summary
    pdf plots these), and the total sum."""
    moving_abs = complex_abs(moving)
    gt_abs = complex_abs(gt_im).cpu()
    in_abs = complex_abs(init_recon).cpu()
    mx, mn = gt_abs.max(), gt_abs.min()
    scale = 1 if (mx - mn) < 1e-10 else mx - mn
    err = ((moving_abs - gt_abs) / scale).abs()
    in_err = ((in_abs - gt_abs) / scale).abs()
    for t in range(err.shape[0]):
        metrics[f'GT error sum/frame moved {t}'] = err[t].sum()
        metrics[f'GT error max/frame moved {t}'] = err[t].max()
        metrics[f'GT error sum/frame init {t}'] = in_err[t].sum()
        metrics[f'GT error max/frame init {t}'] = in_err[t].max()
    metrics['recon/abs error sum'] = (moving_abs - gt_abs).abs().sum()
    return metrics


def add_velocity_norms(rel_vel: torch.Tensor, metrics: dict) -> dict:
    """Size of the learned velocity (normalised units, no ground truth involved): sums over
    frames and pixels of |v|, of |Dv| and of their sum (the H1-type norm)."""
    vel_norm = torch.linalg.vector_norm(rel_vel, dim=-1)
    grad_norm = torch.linalg.vector_norm(get_Jacobian(rel_vel, rel_vel.shape), dim=(-2, -1))
    metrics['velocity/L2 norm sum'] = vel_norm.sum()
    metrics['velocity/grad norm sum'] = grad_norm.sum()
    metrics['velocity/H1 norm sum'] = (vel_norm + grad_norm).sum()
    return metrics


# psnr, ssim, nmse and add_cmr_eval_metrics follow the official CMRxRecon evaluation code
# https://github.com/CmrxRecon/CMRxRecon/blob/main/Evaluation/Evaluation.py
def psnr(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return peak_signal_noise_ratio(gt, pred, data_range=gt.max())


def ssim(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return structural_similarity(gt, pred, data_range=gt.max())


def nmse(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.array(np.linalg.norm(gt - pred) ** 2 / np.linalg.norm(gt) ** 2)


def cmrx_crop(H: int, W: int) -> tuple[int, int, int, int]:
    """(h_from, h_to, w_from, w_to) of the CMRxRecon ranking crop. run4Ranking.m takes
    crop(img, [round(sx/3), round(sy/2)]) with MATLAB sx = readout = our W and sy = phase = our H,
    i.e. a centred round(H/2) x round(W/3) box placed like crop.m (0-based start
    floor(m/2) + ceil(-s/2)): rows 51:153, cols 171:342 for 204 x 512."""
    h, w = int(np.floor(H / 2 + 0.5)), int(np.floor(W / 3 + 0.5))  # MATLAB round
    h_from, w_from = H // 2 + int(np.ceil(-h / 2)), W // 2 + int(np.ceil(-w / 2))
    return h_from, h_from + h, w_from, w_from + w


def calc_cmr_eval_metrics(pred: torch.Tensor, gt: torch.Tensor) -> list[np.ndarray]:
    """Per-frame PSNR / SSIM / NMSE of magnitude images [T, H, W], data range gt.max() of each
    frame (no self-normalisation of pred: global scale errors count)."""
    gt, pred = gt.cpu().numpy(), pred.cpu().numpy()
    out = np.zeros((3, gt.shape[0]))
    for t in range(gt.shape[0]):
        out[:, t] = psnr(gt[t], pred[t]), ssim(gt[t], pred[t]), nmse(gt[t], pred[t])
    return out


def add_cmr_eval_metrics(moving: torch.Tensor, gt_im: torch.Tensor, metrics: dict,
                         prefix: str = 'cmr evals') -> dict:
    pred, gt = magnitude(moving.detach().cpu()), magnitude(gt_im.detach().cpu())
    H, W = gt.shape[-2:]
    h_from, h_to, w_from, w_to = cmrx_crop(H, W)
    for region, (p, g) in {'full': (pred, gt),
                           'cropped': (pred[..., h_from:h_to, w_from:w_to],
                                       gt[..., h_from:h_to, w_from:w_to])}.items():
        vals = calc_cmr_eval_metrics(p, g)
        for name, v in zip(('psnr', 'ssim', 'nmse'), vals, strict=True):
            metrics[f'{prefix} all/{region} {name}'] = v.mean()
    metrics[f'{prefix} official/ssim'] = cmrx_official_ssim(moving, gt_im)
    metrics[f'{prefix} official/psnr'] = cmrx_official_psnr(moving, gt_im)
    return metrics


def cmrx_official_images(pred_recon: torch.Tensor,
                         gt_recon: torch.Tensor) -> list[tuple[np.ndarray, np.ndarray]]:
    """The 2D images the CMRxRecon 2023 challenge ranks on (CMRxReconDemo/run4Ranking.m and
    Evaluation/Evaluation.py calmetric), as (pred, gt) pairs: magnitude, first 3 frames, centre
    crop round(H/2) x round(W/3), float32, each image divided by its own max (gt AND pred).
    Inputs [T, 2, H, W]. The official score also takes the central 2 slices of the stack; a
    single-slice run is scored on its slice (average the runs of the central slices). MATLAB's sx
    (readout) is our W and sy (phase) our H; our images are its transpose, which leaves SSIM and
    PSNR unchanged."""
    def mag(x):
        return magnitude(x[:3].detach()).cpu().numpy().astype(np.float32)

    pred, gt = mag(pred_recon), mag(gt_recon)
    h_from, h_to, w_from, w_to = cmrx_crop(*gt.shape[-2:])
    pred, gt = pred[..., h_from:h_to, w_from:w_to], gt[..., h_from:h_to, w_from:w_to]
    return [(p / p.max(), g / g.max()) for p, g in zip(pred, gt, strict=True)]


def cmrx_official_ssim(pred_recon: torch.Tensor, gt_recon: torch.Tensor) -> float:
    """SSIM as ranked in the CMRxRecon 2023 challenge: SSIM with data range 1 (gt.max() of the
    self-normalised gt) on cmrx_official_images, mean over the images."""
    return float(np.mean([ssim(g, p) for p, g in cmrx_official_images(pred_recon, gt_recon)]))


def cmrx_official_psnr(pred_recon: torch.Tensor, gt_recon: torch.Tensor) -> float:
    """PSNR as computed by the CMRxRecon 2023 challenge: PSNR with data range 1 (gt.max() of the
    self-normalised gt) on cmrx_official_images, mean of the per-image dB values. Unlike the
    'cropped psnr' of add_cmr_eval_metrics (all frames, pred not rescaled), the pred/pred.max()
    normalisation makes it blind to a global intensity error."""
    return float(np.mean([psnr(g, p) for p, g in cmrx_official_images(pred_recon, gt_recon)]))
