import torch
import torch.nn.functional as F
from typing import Optional, Sequence, Tuple


def _build_gaussian_kernel2d(
    kernel_size: int,
    sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Returns:
        kernel: (1, 1, K, K)
    """
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size should be odd for symmetric padding.")

    coords = torch.arange(kernel_size, device=device, dtype=dtype) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g1d = g1d / g1d.sum()

    kernel2d = torch.outer(g1d, g1d)
    kernel2d = kernel2d / kernel2d.sum()
    return kernel2d.unsqueeze(0).unsqueeze(0)  # (1, 1, K, K)


def gaussian_blur(
    input_tensor: torch.Tensor,
    kernel_size: int = 15,
    sigma: float = 3.4,
) -> torch.Tensor:
    """
    Depthwise Gaussian blur for HSI.

    Args:
        input_tensor: (B, C, H, W)
    Returns:
        blurred_tensor: (B, C, H, W)
    """
    if input_tensor.dim() != 4:
        raise ValueError("input_tensor must be 4D: (B, C, H, W)")

    b, c, h, w = input_tensor.shape
    kernel = _build_gaussian_kernel2d(
        kernel_size=kernel_size,
        sigma=sigma,
        device=input_tensor.device,
        dtype=input_tensor.dtype,
    )

    # Depthwise convolution: one kernel per band
    weight = kernel.repeat(c, 1, 1, 1)  # (C, 1, K, K)
    x = F.pad(input_tensor, (kernel_size // 2, kernel_size // 2,
                             kernel_size // 2, kernel_size // 2), mode="reflect")
    blurred = F.conv2d(x, weight, groups=c)
    return blurred


def _center_crop_to_multiple(
    input_tensor: torch.Tensor,
    factor: int,
) -> torch.Tensor:
    """
    Center-crop H and W so they are divisible by factor.
    """
    if input_tensor.dim() != 4:
        raise ValueError("input_tensor must be 4D: (B, C, H, W)")

    _, _, h, w = input_tensor.shape
    new_h = (h // factor) * factor
    new_w = (w // factor) * factor

    if new_h == h and new_w == w:
        return input_tensor

    top = (h - new_h) // 2
    left = (w - new_w) // 2
    return input_tensor[:, :, top:top + new_h, left:left + new_w]


def add_gaussian_noise_snr(
    input_tensor: torch.Tensor,
    snr_db: float = 20.0,
) -> torch.Tensor:
    """
    Add Gaussian noise with target SNR (dB).
    """
    signal_power = torch.mean(input_tensor ** 2)
    snr_linear = 10 ** (snr_db / 10.0)
    noise_power = signal_power / snr_linear
    noise = torch.sqrt(noise_power) * torch.randn_like(input_tensor)
    return input_tensor + noise

def generate_lr_hsi(
    hr_hsi: torch.Tensor,
    scale_factor: int = 8,
    blur_kernel_size: int = 11,
    blur_sigma: float = 2.5,
    add_noise: bool = False,
    snr_db: float = 25.0,
    crop_to_multiple: bool = True,
) -> torch.Tensor:
    """
    Generate LR-HSI from HR-HSI using:
        HR -> Blur -> AvgPool -> Noise(optional) -> LR

    Args:
        hr_hsi:
            (B, C, H, W)
        scale_factor:
            Downsampling factor.
        blur_kernel_size:
            Gaussian kernel size.
        blur_sigma:
            Gaussian sigma.
        add_noise:
            Whether to add Gaussian noise after downsampling.
        snr_db:
            SNR for Gaussian noise.
        crop_to_multiple:
            If True, center-crop H/W to be divisible by scale_factor.

    Returns:
        lr_hsi:
            (B, C, H//scale_factor, W//scale_factor)  (after crop if needed)
    """
    if hr_hsi.dim() != 4:
        raise ValueError("hr_hsi must be 4D: (B, C, H, W)")

    x = hr_hsi

    if crop_to_multiple:
        x = _center_crop_to_multiple(x, scale_factor)

    # 1) Blur
    x = gaussian_blur(x, kernel_size=blur_kernel_size, sigma=blur_sigma)

    # 2) AvgPool downsample
    #    This is the physically more appropriate downsampling operator.
    x = F.avg_pool2d(x, kernel_size=scale_factor, stride=scale_factor)

    # 3) Optional noise
    if add_noise:
        x = add_gaussian_noise_snr(x, snr_db=snr_db)

    return x