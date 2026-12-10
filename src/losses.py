import torch
import torch.nn.functional as F
from .downn import generate_lr_hsi

def _as_4d(img):
    if img.ndim == 5:
        b, c1, c2, h, w = img.shape
        assert c1 == 1 and c2 == 1
        return img.view(b, 1, h, w), True
    assert img.ndim == 4 and img.shape[1] == 1
    return img, False


def sobel_grad_mag(img: torch.Tensor) -> torch.Tensor:
    x, was5 = _as_4d(img)
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    g = torch.sqrt(gx * gx + gy * gy + 1e-8)
    return g.view(img.shape) if was5 else g


def laplacian2d(img: torch.Tensor) -> torch.Tensor:
    """Second-order spatial derivative used by the SAPD-Net objective."""
    x, was5 = _as_4d(img)
    kernel = torch.tensor(
        [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)
    y = F.conv2d(x, kernel, padding=1)
    return y.view(img.shape) if was5 else y


def gaussian_blur2d(img: torch.Tensor, sigma: float = 1.0, kernel_size: int = None) -> torch.Tensor:
    x, was5 = _as_4d(img)
    if kernel_size is None:
        kernel_size = int(2 * round(3 * sigma) + 1)
    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - kernel_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kx = g.view(1, 1, 1, kernel_size)
    ky = g.view(1, 1, kernel_size, 1)
    y = F.conv2d(F.conv2d(x, kx, padding=(0, kernel_size // 2)), ky, padding=(kernel_size // 2, 0))
    return y.view(img.shape) if was5 else y


def compute_pan_hat(X, f_pan, chunk_batch: int = 1):
    assert X.ndim == 5 and X.shape[1] == 1
    assert int(chunk_batch) >= 1

    # Evaluate F_pan sample-by-sample along N/B dimension to reduce memory.
    # This preserves the original [1, 1, S, H, W] spatial structure for each sample.
    if X.shape[0] <= int(chunk_batch):
        P_hat = f_pan(X)
        assert P_hat.ndim == 5 and P_hat.shape[2] == 1
        return P_hat

    outs = []
    for start in range(0, X.shape[0], int(chunk_batch)):
        out = f_pan(X[start:start + int(chunk_batch)])
        assert out.ndim == 5 and out.shape[2] == 1
        outs.append(out)
    return torch.cat(outs, dim=0)


def lr_consistency_loss(
    X,
    LR,
    sigma_norm,
    scale_factor: int,
    blur_kernel_size: int = 5,
    blur_sigma: float = 1.0,
):
    assert X.ndim == 5 and LR.ndim == 5 and X.shape[2] == LR.shape[2]

    b, _, s, h, w = X.shape

    # [B, 1, S, H, W] -> [B, S, H, W]
    x4 = X.view(b, s, h, w)

    # Must match preprocessing generate_lr_hsi
    y4 = generate_lr_hsi(
        x4,
        scale_factor=scale_factor,
        blur_kernel_size=blur_kernel_size,
        blur_sigma=blur_sigma,
        add_noise=False,
        crop_to_multiple=False,
    )

    # [B, S, H_lr, W_lr] -> [B, 1, S, H_lr, W_lr]
    y = y4.view_as(LR)

    # band-wise inverse-noise weighting
    wb = 1.0 / (sigma_norm.to(X.device).float() ** 2 + 1e-8)
    wb = torch.clamp(wb / wb.mean(), 0.5, 2.0).view(1, 1, s, 1, 1)

    return (wb * (y - LR).abs()).mean()


def highpass(img: torch.Tensor, sigma: float = 2.0) -> torch.Tensor:
    return img - gaussian_blur2d(img, sigma=float(sigma))


def pan_low_consistency_from_hat(P_hat, PAN_pre, sigma: float = 0.0):
    """
    Low-frequency/radiometric PAN constraint.

    PAN_pre is the preprocessed low-frequency PAN target. If sigma > 0,
    both P_hat and PAN_pre are blurred once more before comparison.
    """
    if float(sigma) > 0:
        P_hat = gaussian_blur2d(P_hat, sigma=float(sigma))
        PAN_pre = gaussian_blur2d(PAN_pre, sigma=float(sigma))
    return (P_hat - PAN_pre).abs().mean()


def pan_low_consistency_loss(X, PAN_pre, f_pan, sigma: float = 0.0):
    return pan_low_consistency_from_hat(
        compute_pan_hat(X, f_pan), PAN_pre, sigma=sigma
    )


def edge_magnitude_loss(X, PAN, W_struct, f_pan):
    return (W_struct * (sobel_grad_mag(compute_pan_hat(X, f_pan)) - sobel_grad_mag(PAN)).abs()).mean()


def highpass_edge_magnitude_from_hat(
    P_hat, PAN_raw, W_struct, sigma: float = 2.0
):
    """
    Reliable high-frequency structure guidance from raw PAN.

    This compares high-pass gradient magnitudes instead of raw PAN intensity,
    so raw PAN high-frequency structures guide X without forcing absolute
    grayscale equality to noisy/sharpened PAN.
    """
    P_high = highpass(P_hat, sigma=float(sigma))
    Q_high = highpass(PAN_raw, sigma=float(sigma))
    return (W_struct * (sobel_grad_mag(P_high) - sobel_grad_mag(Q_high)).abs()).mean()


def highpass_edge_magnitude_loss(X, PAN_raw, W_struct, f_pan, sigma: float = 2.0):
    return highpass_edge_magnitude_from_hat(
        compute_pan_hat(X, f_pan), PAN_raw, W_struct, sigma=sigma
    )


def _local_abs_corr_between(P, Q, W_struct, window: int = 7):
    P = P.view(P.shape[0], 1, P.shape[-2], P.shape[-1])
    Q = Q.view_as(P)
    pad = window // 2
    mean_p = F.avg_pool2d(P, window, stride=1, padding=pad)
    mean_q = F.avg_pool2d(Q, window, stride=1, padding=pad)
    pc, qc = P - mean_p, Q - mean_q
    cov = F.avg_pool2d(pc * qc, window, stride=1, padding=pad)
    vp = F.avg_pool2d(pc * pc, window, stride=1, padding=pad)
    vq = F.avg_pool2d(qc * qc, window, stride=1, padding=pad)
    rho = cov / torch.sqrt(vp * vq + 1e-8)
    loss = 1.0 - rho.abs().clamp(0, 1)
    return (W_struct.view_as(loss) * loss).mean()


def local_abs_corr_loss(X, PAN, W_struct, f_pan, window: int = 7):
    P = compute_pan_hat(X, f_pan)
    return _local_abs_corr_between(P, PAN, W_struct, window=window)


def highpass_local_abs_corr_from_hat(
    P_hat, PAN_raw, W_struct, sigma: float = 2.0, window: int = 7
):
    P_high = highpass(P_hat, sigma=float(sigma))
    Q_high = highpass(PAN_raw, sigma=float(sigma))
    return _local_abs_corr_between(P_high, Q_high, W_struct, window=window)


def highpass_local_abs_corr_loss(
    X, PAN_raw, W_struct, f_pan, sigma: float = 2.0, window: int = 7
):
    return highpass_local_abs_corr_from_hat(
        compute_pan_hat(X, f_pan),
        PAN_raw,
        W_struct,
        sigma=sigma,
        window=window,
    )


def residual_noise_from_hat(P_hat, W_struct, sigma: float = 1.0):
    high = highpass(P_hat, sigma=float(sigma))
    return ((1.0 - W_struct) * high.abs()).mean()


def residual_noise_loss(X, PAN, W_struct, f_pan, sigma: float = 1.0):
    del PAN
    return residual_noise_from_hat(
        compute_pan_hat(X, f_pan), W_struct, sigma=sigma
    )


def spectral_smoothness_loss(X):
    assert X.ndim == 5
    return (X[:, :, 2:] - 2 * X[:, :, 1:-1] + X[:, :, :-2]).abs().mean()



def diffusion_prior_loss(X, diffusion_model, sigma_norm, t_min=30, t_max=100, n_pixels=2048, chunk_size=256):
    assert X.ndim == 5
    b, _, s, h, w = X.shape
    flat = X.permute(0, 3, 4, 1, 2).reshape(-1, 1, s)
    n = min(n_pixels, flat.shape[0])
    idx = torch.randint(0, flat.shape[0], (n,), device=X.device)
    x0_all = flat[idx]
    t_all = torch.randint(t_min, t_max + 1, (n,), device=X.device).clamp(0, diffusion_model.timesteps - 1)
    sigma_norm = sigma_norm.to(X.device)

    total = x0_all.new_tensor(0.0)
    count = 0
    chunk_size = max(1, int(chunk_size))
    for start in range(0, n, chunk_size):
        x0 = x0_all[start:start + chunk_size]
        t = t_all[start:start + chunk_size]
        q_out = diffusion_model.q_sample(x0=x0, t=t, sigma_norm=sigma_norm)
        if len(q_out) == 4:
            x_t, _, _, sigma_prepared = q_out
            pred_noise = diffusion_model(x_t, t, sigma_prepared)
            if hasattr(diffusion_model, "predict_x0_from_noise"):
                x0_pred = diffusion_model.predict_x0_from_noise(x_t=x_t, t=t, pred_noise=pred_noise)
            else:
                x0_pred = diffusion_model.predict_x0_from_eps(x_t, t, pred_noise, sigma_norm)
        else:
            x_t, _ = q_out
            pred_eps = diffusion_model(x_t, t, sigma_norm)
            x0_pred = diffusion_model.predict_x0_from_eps(x_t, t, pred_eps, sigma_norm)
        total = total + F.l1_loss(x0_pred.clamp(0, 1), x0, reduction="sum")
        count += x0.numel()

    return total / max(count, 1)
