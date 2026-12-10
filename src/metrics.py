import warnings

import numpy as np
import torch


def _np(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().float().numpy()
    return np.asarray(x, dtype=np.float32)


def _check(pred, gt):
    pred, gt = _np(pred), _np(gt)
    assert pred.ndim == 5 and gt.ndim == 5, f"Expected 5D tensors, got {pred.shape} and {gt.shape}"
    assert pred.shape == gt.shape, f"Shape mismatch: pred {pred.shape}, gt {gt.shape}"
    return pred, gt


def psnr(pred, gt, max_val=1.0):
    pred, gt = _check(pred, gt)
    mse = np.mean((pred - gt) ** 2)
    return float(20 * np.log10(max_val / np.sqrt(mse + 1e-12)))


def sam(pred, gt):
    p, g = _check(pred, gt)
    s = p.shape[2]
    p = p[:, 0].transpose(0, 2, 3, 1).reshape(-1, s)
    g = g[:, 0].transpose(0, 2, 3, 1).reshape(-1, s)
    dot = np.sum(p * g, axis=1)
    den = np.linalg.norm(p, axis=1) * np.linalg.norm(g, axis=1) + 1e-8
    return float(np.mean(np.arccos(np.clip(dot / den, -1 + 1e-6, 1 - 1e-6))))


def ergas(pred, gt, scale_factor=6):
    p, g = _check(pred, gt)
    rmse = np.sqrt(np.mean((p - g) ** 2, axis=(0, 1, 3, 4)))
    mean = np.mean(g, axis=(0, 1, 3, 4)) + 1e-8
    return float(100.0 / scale_factor * np.sqrt(np.mean((rmse / mean) ** 2)))


def cc(pred, gt):
    p, g = _check(pred, gt)
    vals = []
    for b in range(p.shape[2]):
        x = p[:, 0, b].reshape(-1)
        y = g[:, 0, b].reshape(-1)
        vals.append(np.corrcoef(x, y)[0, 1])
    return float(np.nanmean(vals))


def ssim(pred, gt):
    try:
        from skimage.metrics import structural_similarity
    except Exception:
        warnings.warn("skimage is not available; SSIM skipped")
        return None
    p, g = _check(pred, gt)
    vals = []
    for n in range(p.shape[0]):
        for b in range(p.shape[2]):
            vals.append(structural_similarity(g[n, 0, b], p[n, 0, b], data_range=1.0))
    return float(np.mean(vals))


def compute_all(pred, gt, scale_factor=6):
    out = {"PSNR": psnr(pred, gt), "SAM": sam(pred, gt), "ERGAS": ergas(pred, gt, scale_factor), "CC": cc(pred, gt)}
    s = ssim(pred, gt)
    if s is not None:
        out["SSIM"] = s
    return out
