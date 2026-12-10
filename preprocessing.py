"""Build same-domain RR HSI/PAN observations and a low-rank spectral pool."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F


# 0. Basic utilities


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def print_stats(name: str, x: Any) -> None:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)

    print(
        f"[{name}] shape={arr.shape}, "
        f"min={np.nanmin(arr):.6f}, max={np.nanmax(arr):.6f}, "
        f"mean={np.nanmean(arr):.6f}, std={np.nanstd(arr):.6f}"
    )


def center_crop_to_multiple(hsi: torch.Tensor, factor: int) -> torch.Tensor:
    """Center-crop [N,C,H,W] so H and W are divisible by factor."""
    if hsi.ndim != 4:
        raise ValueError(f"Expected [N,C,H,W], got {tuple(hsi.shape)}")
    if factor <= 0:
        raise ValueError("factor must be positive")

    _, _, height, width = hsi.shape
    new_h = (height // factor) * factor
    new_w = (width // factor) * factor

    if new_h == 0 or new_w == 0:
        raise ValueError(
            f"Image {(height, width)} is smaller than crop factor {factor}."
        )

    top = (height - new_h) // 2
    left = (width - new_w) // 2
    return hsi[:, :, top : top + new_h, left : left + new_w]


def get_patch_indices(length: int, patch_size: int, stride: int) -> List[int]:
    if patch_size <= 0 or stride <= 0:
        raise ValueError("patch_size and stride must be positive")
    if length < patch_size:
        raise ValueError(
            f"length={length} is smaller than patch_size={patch_size}"
        )

    indices = list(range(0, length - patch_size + 1, stride))
    if indices[-1] != length - patch_size:
        indices.append(length - patch_size)
    return indices


def _to_numpy_float32(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


# 1. Load HSI and normalize ONCE with global min-max


def _find_3d_mat_array(data: Dict[str, Any]) -> Tuple[str, np.ndarray]:
    candidates: List[Tuple[str, np.ndarray]] = []
    for key, value in data.items():
        if key.startswith("__"):
            continue
        if isinstance(value, np.ndarray) and value.ndim == 3:
            candidates.append((key, value))

    if not candidates:
        available = [k for k in data.keys() if not k.startswith("__")]
        raise KeyError(
            "No 3-D array was found in the MAT file. "
            f"Available non-metadata keys: {available}"
        )

    # Prefer the largest 3-D array.
    return max(candidates, key=lambda item: item[1].size)


def load_hsi_global_minmax(
    path: str,
    mat_key: Optional[str] = None,
    crop_factor: Optional[int] = None,
    input_layout: str = "HWC",
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    """Load one MAT HSI as [1,C,H,W] and globally normalize it to [0,1]."""
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    data = sio.loadmat(path)

    if mat_key is None:
        selected_key, hsi_np = _find_3d_mat_array(data)
    else:
        if mat_key not in data:
            available = [k for k in data.keys() if not k.startswith("__")]
            raise KeyError(
                f"Key {mat_key!r} was not found. Available keys: {available}"
            )
        selected_key = mat_key
        hsi_np = np.asarray(data[mat_key])
        if hsi_np.ndim != 3:
            raise ValueError(
                f"Expected a 3-D HSI at key {mat_key!r}, got {hsi_np.shape}"
            )

    hsi = torch.from_numpy(np.asarray(hsi_np, dtype=np.float32))

    layout = input_layout.upper()
    if layout == "HWC":
        hsi = hsi.permute(2, 0, 1)
    elif layout == "CHW":
        pass
    else:
        raise ValueError("input_layout must be 'HWC' or 'CHW'")

    hsi = hsi.unsqueeze(0).contiguous()  # [1,C,H,W]

    if crop_factor is not None:
        hsi = center_crop_to_multiple(hsi, int(crop_factor))

    min_val = hsi.min()
    max_val = hsi.max()
    dynamic_range = max_val - min_val

    if float(dynamic_range) < eps:
        raise ValueError("The HSI has an approximately zero global dynamic range.")

    hsi_01 = (hsi - min_val) / (dynamic_range + eps)
    hsi_01 = torch.clamp(hsi_01, 0.0, 1.0).float()

    return hsi_01, min_val, max_val, selected_key


def inverse_global_minmax(
    hsi_01: torch.Tensor | np.ndarray,
    min_val: float | torch.Tensor,
    max_val: float | torch.Tensor,
) -> torch.Tensor | np.ndarray:
    """Invert the one-time global min-max transform."""
    if isinstance(hsi_01, torch.Tensor):
        min_t = torch.as_tensor(min_val, dtype=hsi_01.dtype, device=hsi_01.device)
        max_t = torch.as_tensor(max_val, dtype=hsi_01.dtype, device=hsi_01.device)
        return hsi_01 * (max_t - min_t) + min_t

    arr = np.asarray(hsi_01)
    return arr * (float(max_val) - float(min_val)) + float(min_val)


# 2. Observation generation: PAN / LR-HSI / LR-PAN

def _build_gaussian_kernel2d(
    kernel_size: int,
    sigma: float,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if kernel_size % 2 == 0:
        raise ValueError("kernel_size should be odd for symmetric padding.")

    coords = (
        torch.arange(kernel_size, device=device, dtype=dtype)
        - (kernel_size - 1) / 2.0
    )
    g1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g1d = g1d / g1d.sum()
    kernel2d = torch.outer(g1d, g1d)
    return (kernel2d / kernel2d.sum())[None, None]


def gaussian_blur(
    input_tensor: torch.Tensor,
    kernel_size: int = 15,
    sigma: float = 3.4,
) -> torch.Tensor:
    """Apply the same Gaussian kernel independently to every channel."""
    if input_tensor.dim() != 4:
        raise ValueError("input_tensor must be 4D: (B, C, H, W)")

    channels = input_tensor.shape[1]
    kernel = _build_gaussian_kernel2d(
        kernel_size, sigma, input_tensor.device, input_tensor.dtype
    )
    pad = kernel_size // 2
    padded = F.pad(input_tensor, (pad, pad, pad, pad), mode="reflect")
    return F.conv2d(padded, kernel.repeat(channels, 1, 1, 1), groups=channels)


def _spatially_degrade(
    x: torch.Tensor,
    scale_factor: int,
    blur_kernel_size: int,
    blur_sigma: float,
    crop_to_multiple: bool,
) -> torch.Tensor:
    if crop_to_multiple:
        x = center_crop_to_multiple(x, scale_factor)
    x = gaussian_blur(x, blur_kernel_size, blur_sigma)
    return F.avg_pool2d(x, kernel_size=scale_factor, stride=scale_factor)


def generate_lr_hsi(
    hr_hsi: torch.Tensor,
    scale_factor: int = 8,
    blur_kernel_size: int = 11,
    blur_sigma: float = 2.5,
    crop_to_multiple: bool = True,
) -> torch.Tensor:
    """Generate LR-HSI by Gaussian blur and average-pool downsampling."""
    if hr_hsi.dim() != 4:
        raise ValueError("hr_hsi must be 4D: (B, C, H, W)")
    return _spatially_degrade(
        hr_hsi, scale_factor, blur_kernel_size, blur_sigma,
        crop_to_multiple,
    )


def generate_hr_pci(
    hr_hsi: torch.Tensor,
    vis_start: Optional[int] = None,
    vis_end: Optional[int] = None,
    visible_band_indices: Optional[Sequence[int]] = None,
) -> torch.Tensor:
    """Generate PAN by averaging selected visible HSI bands."""
    if hr_hsi.dim() != 4:
        raise ValueError("hr_hsi must be 4D: (B, C, H, W)")

    if visible_band_indices is not None:
        indices = torch.as_tensor(
            visible_band_indices, device=hr_hsi.device, dtype=torch.long
        )
        visible = hr_hsi.index_select(1, indices)
    else:
        if vis_start is None or vis_end is None:
            raise ValueError(
                "Provide either visible_band_indices or both vis_start and vis_end."
            )
        visible = hr_hsi[:, vis_start:vis_end]

    if visible.shape[1] == 0:
        raise ValueError("Visible band selection is empty.")
    return visible.mean(dim=1, keepdim=True)


def generate_lr_pan(
    hr_pan: torch.Tensor,
    scale_factor: int = 6,
    blur_kernel_size: int = 5,
    blur_sigma: float = 1.0,
    crop_to_multiple: bool = True,
) -> torch.Tensor:
    """Generate LR-PAN with the same spatial degradation as LR-HSI."""
    if hr_pan.dim() != 4:
        raise ValueError("hr_pan must be 4D: (B, 1, H, W)")
    if hr_pan.shape[1] != 1:
        raise ValueError("hr_pan should have one channel: (B, 1, H, W)")
    return _spatially_degrade(
        hr_pan, scale_factor, blur_kernel_size, blur_sigma,
        crop_to_multiple,
    )


# 3. Shape conversion


def to_nshw(hsi: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Convert [S,H,W], [N,S,H,W], or [N,1,S,H,W] to [N,S,H,W]."""
    x = np.asarray(hsi, dtype=np.float32)

    if x.ndim == 3:
        x4 = x[None, ...]
        meta = {"mode": "SHW", "shape": x.shape}
    elif x.ndim == 4:
        x4 = x
        meta = {"mode": "NSHW", "shape": x.shape}
    elif x.ndim == 5:
        if x.shape[1] != 1:
            raise ValueError(f"Expected [N,1,S,H,W], got {x.shape}")
        x4 = x[:, 0]
        meta = {"mode": "N1SHW", "shape": x.shape}
    else:
        raise ValueError(f"Unsupported HSI shape: {x.shape}")

    return x4.astype(np.float32), meta


def from_nshw(x4: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    mode = meta["mode"]
    if mode == "SHW":
        return x4[0].astype(np.float32)
    if mode == "NSHW":
        return x4.astype(np.float32)
    if mode == "N1SHW":
        return x4[:, None].astype(np.float32)
    raise ValueError(f"Unknown mode: {mode}")


def hsi_to_spectral_matrix(
    hsi: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Convert HSI to [N_pixels,S]."""
    x4, meta = to_nshw(hsi)
    n, bands, height, width = x4.shape
    matrix = x4.transpose(0, 2, 3, 1).reshape(n * height * width, bands)
    meta.update({"N": n, "S": bands, "H": height, "W": width})
    return matrix.astype(np.float32), meta


def spectral_matrix_to_hsi(
    matrix: np.ndarray,
    meta: Dict[str, Any],
) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    n, bands, height, width = (
        meta["N"],
        meta["S"],
        meta["H"],
        meta["W"],
    )
    expected = (n * height * width, bands)
    if matrix.shape != expected:
        raise ValueError(f"Expected {expected}, got {matrix.shape}")
    x4 = matrix.reshape(n, height, width, bands).transpose(0, 3, 1, 2)
    return from_nshw(x4, meta)


def patches_to_spectral_matrix(patches: torch.Tensor) -> np.ndarray:
    """Convert [N,1,C,H,W] patches to [N*H*W,C]."""
    if patches.ndim != 5 or patches.shape[1] != 1:
        raise ValueError(f"Expected [N,1,C,H,W], got {tuple(patches.shape)}")
    n, _, channels, height, width = patches.shape
    x = patches[:, 0]
    matrix = x.permute(0, 2, 3, 1).reshape(n * height * width, channels)
    return matrix.detach().cpu().numpy().astype(np.float32)


# 4. Tucker/HOSVD low-rank projection


def unfold(tensor: np.ndarray, mode: int) -> np.ndarray:
    return np.reshape(
        np.moveaxis(tensor, mode, 0),
        (tensor.shape[mode], -1),
    )


def mode_n_product(
    tensor: np.ndarray,
    matrix: np.ndarray,
    mode: int,
) -> np.ndarray:
    result = np.tensordot(matrix, tensor, axes=[1, mode])
    return np.moveaxis(result, 0, mode)


def choose_rank_by_energy(
    singular_values: np.ndarray,
    energy: float = 0.995,
    max_rank: Optional[int] = None,
    min_rank: int = 1,
) -> int:
    if not (0.0 < energy <= 1.0):
        raise ValueError("energy must be in (0,1]")

    s2 = np.square(singular_values)
    cumulative = np.cumsum(s2) / (np.sum(s2) + 1e-12)
    rank = int(np.searchsorted(cumulative, energy) + 1)

    if max_rank is not None:
        rank = min(rank, int(max_rank))
    rank = max(rank, int(min_rank))
    rank = min(rank, singular_values.shape[0])
    return rank


def lowrank_tucker_denoise_single(
    cube: np.ndarray,
    spectral_energy: float = 0.995,
    spatial_energy: float = 0.999,
    max_rank_s: Optional[int] = None,
    max_rank_h: Optional[int] = None,
    max_rank_w: Optional[int] = None,
    min_rank_s: int = 3,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply truncated HOSVD/Tucker projection to one [S,H,W] cube."""
    x = np.asarray(cube, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected [S,H,W], got {x.shape}")

    u_s, sv_s, _ = np.linalg.svd(unfold(x, 0), full_matrices=False)
    u_h, sv_h, _ = np.linalg.svd(unfold(x, 1), full_matrices=False)
    u_w, sv_w, _ = np.linalg.svd(unfold(x, 2), full_matrices=False)

    r_s = choose_rank_by_energy(
        sv_s, spectral_energy, max_rank_s, min_rank_s
    )
    r_h = choose_rank_by_energy(sv_h, spatial_energy, max_rank_h, 1)
    r_w = choose_rank_by_energy(sv_w, spatial_energy, max_rank_w, 1)

    us = u_s[:, :r_s]
    uh = u_h[:, :r_h]
    uw = u_w[:, :r_w]

    core = mode_n_product(x, us.T, 0)
    core = mode_n_product(core, uh.T, 1)
    core = mode_n_product(core, uw.T, 2)

    reconstruction = mode_n_product(core, us, 0)
    reconstruction = mode_n_product(reconstruction, uh, 1)
    reconstruction = mode_n_product(reconstruction, uw, 2)

    outside_ratio = float(
        np.mean((reconstruction < 0.0) | (reconstruction > 1.0))
    )
    reconstruction = np.clip(reconstruction, 0.0, 1.0).astype(np.float32)

    info: Dict[str, Any] = {
        "rank_s": r_s,
        "rank_h": r_h,
        "rank_w": r_w,
        "sv_s": sv_s,
        "sv_h": sv_h,
        "sv_w": sv_w,
        "clip_ratio": outside_ratio,
    }
    return reconstruction, info


def _denoise_each_sample(hsi, label, denoise_one, report, **kwargs):
    x4, meta = to_nshw(hsi)
    out = np.zeros_like(x4, dtype=np.float32)
    infos: List[Dict[str, Any]] = []
    for index in range(x4.shape[0]):
        print(f"[{label}] Processing sample {index + 1}/{x4.shape[0]}")
        rec, info = denoise_one(x4[index], **kwargs)
        print(report(info))
        out[index] = rec
        infos.append(info)
    return from_nshw(out, meta), infos


def lowrank_tucker_denoise_hsi(
    hsi: np.ndarray,
    spectral_energy: float = 0.995,
    spatial_energy: float = 0.999,
    max_rank_s: Optional[int] = None,
    max_rank_h: Optional[int] = None,
    max_rank_w: Optional[int] = None,
    min_rank_s: int = 3,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    return _denoise_each_sample(
        hsi,
        "Tucker",
        lowrank_tucker_denoise_single,
        lambda info: (
            "  ranks: "
            f"spectral={info['rank_s']}, height={info['rank_h']}, "
            f"width={info['rank_w']}; clip_ratio={info['clip_ratio']:.6f}"
        ),
        spectral_energy=spectral_energy,
        spatial_energy=spatial_energy,
        max_rank_s=max_rank_s,
        max_rank_h=max_rank_h,
        max_rank_w=max_rank_w,
        min_rank_s=min_rank_s,
    )


# 5. Nonlocal similar-patch group SVD denoising


def extract_patch(cube: np.ndarray, y: int, x: int, patch_size: int) -> np.ndarray:
    return cube[:, y : y + patch_size, x : x + patch_size]


def aggregate_patch(
    accum: np.ndarray,
    weight: np.ndarray,
    patch: np.ndarray,
    y: int,
    x: int,
) -> None:
    patch_size = patch.shape[1]
    accum[:, y : y + patch_size, x : x + patch_size] += patch
    weight[:, y : y + patch_size, x : x + patch_size] += 1.0


def lowrank_svd_group_denoise(
    group_matrix: np.ndarray,
    energy: float = 0.995,
    max_rank: Optional[int] = None,
    shrink: float = 0.0,
) -> Tuple[np.ndarray, int]:
    group = np.asarray(group_matrix, dtype=np.float32)
    mean = group.mean(axis=0, keepdims=True)
    centered = group - mean

    u, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    rank = choose_rank_by_energy(
        singular_values, energy=energy, max_rank=max_rank, min_rank=1
    )

    kept = singular_values[:rank].copy()
    if shrink > 0:
        kept = np.maximum(kept - float(shrink), 0.0)

    reconstruction = (u[:, :rank] * kept[None, :]) @ vt[:rank]
    reconstruction += mean
    return reconstruction.astype(np.float32), rank


def nonlocal_lowrank_denoise_single(
    cube: np.ndarray,
    patch_size: int = 5,
    stride: int = 5,
    search_window: int = 21,
    num_similar: int = 16,
    group_energy: float = 0.995,
    max_group_rank: Optional[int] = None,
    max_groups: Optional[int] = None,
    shrink: float = 0.0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Apply nonlocal similar-patch SVD denoising to one [S,H,W] cube."""
    x = np.asarray(cube, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"Expected [S,H,W], got {x.shape}")

    bands, height, width = x.shape
    p = int(patch_size)

    if height < p or width < p:
        return x.copy(), {"num_groups": 0, "avg_rank": 0.0, "ranks": np.array([])}

    ys = list(range(0, height - p + 1, stride))
    xs = list(range(0, width - p + 1, stride))
    if ys[-1] != height - p:
        ys.append(height - p)
    if xs[-1] != width - p:
        xs.append(width - p)

    references = [(y, x0) for y in ys for x0 in xs]
    if max_groups is not None:
        references = references[: int(max_groups)]

    accum = np.zeros_like(x, dtype=np.float32)
    weight = np.zeros_like(x, dtype=np.float32)
    ranks: List[int] = []
    half = int(search_window) // 2

    for group_index, (y0, x0) in enumerate(references):
        if (group_index + 1) % 50 == 0:
            print(
                f"[Nonlocal] group {group_index + 1}/{len(references)}"
            )

        reference = extract_patch(x, y0, x0, p).reshape(-1)

        y_min = max(0, y0 - half)
        y_max = min(height - p, y0 + half)
        x_min = max(0, x0 - half)
        x_max = min(width - p, x0 + half)

        candidate_positions: List[Tuple[int, int]] = []
        candidate_vectors: List[np.ndarray] = []

        for yy in range(y_min, y_max + 1, stride):
            for xx in range(x_min, x_max + 1, stride):
                candidate_positions.append((yy, xx))
                candidate_vectors.append(extract_patch(x, yy, xx, p).reshape(-1))

        candidates = np.stack(candidate_vectors, axis=0)
        distances = np.mean((candidates - reference[None]) ** 2, axis=1)
        order = np.argsort(distances)
        selected = order[: min(int(num_similar), len(order))]

        group_positions = [candidate_positions[i] for i in selected]
        group_matrix = candidates[selected]

        reconstructed_group, rank = lowrank_svd_group_denoise(
            group_matrix,
            energy=group_energy,
            max_rank=max_group_rank,
            shrink=shrink,
        )
        ranks.append(rank)

        for vector, (yy, xx) in zip(reconstructed_group, group_positions):
            patch = vector.reshape(bands, p, p)
            aggregate_patch(accum, weight, patch, yy, xx)

    output = np.zeros_like(x, dtype=np.float32)
    valid = weight > 0
    output[valid] = accum[valid] / weight[valid]
    output[~valid] = x[~valid]

    outside_ratio = float(np.mean((output < 0.0) | (output > 1.0)))
    output = np.clip(output, 0.0, 1.0).astype(np.float32)

    info = {
        "num_groups": len(references),
        "avg_rank": float(np.mean(ranks)) if ranks else 0.0,
        "ranks": np.asarray(ranks, dtype=np.int32),
        "clip_ratio": outside_ratio,
    }
    return output, info


def nonlocal_lowrank_denoise_hsi(
    hsi: np.ndarray,
    patch_size: int = 5,
    stride: int = 5,
    search_window: int = 21,
    num_similar: int = 16,
    group_energy: float = 0.995,
    max_group_rank: Optional[int] = None,
    max_groups: Optional[int] = None,
    shrink: float = 0.0,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    return _denoise_each_sample(
        hsi,
        "Nonlocal",
        nonlocal_lowrank_denoise_single,
        lambda info: (
            f"  groups={info['num_groups']}, avg_rank={info['avg_rank']:.2f}, "
            f"clip_ratio={info['clip_ratio']:.6f}"
        ),
        patch_size=patch_size,
        stride=stride,
        search_window=search_window,
        num_similar=num_similar,
        group_energy=group_energy,
        max_group_rank=max_group_rank,
        max_groups=max_groups,
        shrink=shrink,
    )


# 6. Build same-domain low-rank proxy


def build_lowrank_proxy_same_domain(
    hsi: torch.Tensor,
    method: str = "nonlocal",
    # Tucker parameters
    spectral_energy: float = 0.995,
    spatial_energy: float = 0.999,
    max_rank_s: Optional[int] = None,
    max_rank_h: Optional[int] = None,
    max_rank_w: Optional[int] = None,
    min_rank_s: int = 3,
    # Nonlocal parameters
    patch_size: int = 5,
    stride: int = 5,
    search_window: int = 21,
    num_similar: int = 16,
    group_energy: float = 0.995,
    max_group_rank: Optional[int] = None,
    max_groups: Optional[int] = None,
    shrink: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Denoise the globally normalized HSI without changing its domain."""
    if hsi.ndim not in {4, 5}:
        raise ValueError(
            "Expected [N,C,H,W] or [N,1,C,H,W], "
            f"got {tuple(hsi.shape)}"
        )
    if hsi.ndim == 5 and hsi.shape[1] != 1:
        raise ValueError(f"Expected [N,1,C,H,W], got {tuple(hsi.shape)}")

    base = np.clip(_to_numpy_float32(hsi), 0.0, 1.0)
    method_lower = method.lower()
    if method_lower not in {"none", "tucker", "nonlocal", "both"}:
        raise ValueError("method must be 'none', 'tucker', 'nonlocal', or 'both'")

    proxy = base.copy()
    info: Dict[str, Any] = {"method": method_lower}
    if method_lower in {"tucker", "both"}:
        proxy, info["tucker"] = lowrank_tucker_denoise_hsi(
            proxy,
            spectral_energy=spectral_energy,
            spatial_energy=spatial_energy,
            max_rank_s=max_rank_s,
            max_rank_h=max_rank_h,
            max_rank_w=max_rank_w,
            min_rank_s=min_rank_s,
        )
    if method_lower in {"nonlocal", "both"}:
        proxy, info["nonlocal"] = nonlocal_lowrank_denoise_hsi(
            proxy,
            patch_size=patch_size,
            stride=stride,
            search_window=search_window,
            num_similar=num_similar,
            group_energy=group_energy,
            max_group_rank=max_group_rank,
            max_groups=max_groups,
            shrink=shrink,
        )
    proxy = np.clip(proxy, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(proxy).float(), info


# 7. Noise estimation and same-domain clean-like mixing


def estimate_band_noise_from_residual(
    raw_matrix: np.ndarray,
    denoised_matrix: np.ndarray,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.asarray(raw_matrix, dtype=np.float32)
    denoised = np.asarray(denoised_matrix, dtype=np.float32)
    if raw.shape != denoised.shape:
        raise ValueError(f"Shape mismatch: raw={raw.shape}, denoised={denoised.shape}")

    residual = raw - denoised
    bands = raw.shape[1]
    sigma_b = np.zeros(bands, dtype=np.float32)

    for band_index in range(bands):
        values = residual[:, band_index]
        median = np.median(values)
        mad = np.median(np.abs(values - median))
        sigma_b[band_index] = 1.4826 * mad + eps

    sigma_norm = sigma_b / (np.mean(sigma_b) + eps)
    sigma_norm = np.clip(sigma_norm, 0.5, 2.0).astype(np.float32)
    return residual.astype(np.float32), sigma_b, sigma_norm


def build_cleanlike_pool(
    raw_matrix: np.ndarray,
    denoised_matrix: np.ndarray,
    sigma_norm: Optional[np.ndarray] = None,
    rho: float = 0.4,
    use_bandwise_rho: bool = True,
    rho_min: float = 0.2,
    rho_max: float = 0.8,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return M_mix=rho_b*raw+(1-rho_b)*denoised and the band weights."""
    raw = np.asarray(raw_matrix, dtype=np.float32)
    denoised = np.asarray(denoised_matrix, dtype=np.float32)
    if raw.shape != denoised.shape:
        raise ValueError(f"Shape mismatch: raw={raw.shape}, denoised={denoised.shape}")
    if not (0.0 <= rho <= 1.0):
        raise ValueError("rho must be in [0,1]")

    bands = raw.shape[1]
    if sigma_norm is None:
        sigma_norm = np.ones(bands, dtype=np.float32)
    sigma_norm = np.asarray(sigma_norm, dtype=np.float32)

    if sigma_norm.shape != (bands,):
        raise ValueError(f"Expected sigma_norm {(bands,)}, got {sigma_norm.shape}")

    if use_bandwise_rho:
        inverse_noise = 1.0 / (sigma_norm + eps)
        inverse_noise /= np.mean(inverse_noise) + eps
        rho_b = np.clip(rho * inverse_noise, rho_min, rho_max).astype(np.float32)
    else:
        rho_b = np.full(bands, rho, dtype=np.float32)

    mixed = rho_b[None] * raw + (1.0 - rho_b[None]) * denoised
    return np.clip(mixed, 0.0, 1.0).astype(np.float32), rho_b


# 8. Patch extraction, RR observations, and NPZ saving


def _scalar_to_float(value: Any) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    return float(value)


def save_patch_dataset_same_domain(
    save_path: str,
    hr_raw_full: torch.Tensor,
    scale: int = 4,
    patch_size: int = 200,
    stride: int = 200,
    vis_start: int = 0,
    vis_end: Optional[int] = None,
    blur_kernel_size: int = 5,
    blur_sigma: float = 1.0,
    min_val: float | torch.Tensor = 0.0,
    max_val: float | torch.Tensor = 1.0,
    rho: float = 0.4,
    use_bandwise_rho: bool = True,
    denoise_method: str = "nonlocal",
    mat_key: str = "",
    spectral_energy: float = 0.995,
    spatial_energy: float = 0.999,
    max_rank_s: Optional[int] = None,
    max_rank_h: Optional[int] = None,
    max_rank_w: Optional[int] = None,
    min_rank_s: int = 3,
    lowrank_patch_size: int = 5,
    lowrank_stride: int = 5,
    search_window: int = 21,
    num_similar: int = 16,
    group_energy: float = 0.995,
    max_group_rank: Optional[int] = None,
    max_groups: Optional[int] = None,
    shrink: float = 0.0,
) -> None:
    """Extract RR patches, construct the spectral pool, and save one NPZ."""
    ensure_dir(os.path.dirname(save_path))
    if hr_raw_full.ndim != 4 or hr_raw_full.shape[0] != 1:
        raise ValueError("Expected HR tensor with shape [1,C,H,W]")
    if patch_size % scale != 0:
        raise ValueError("patch_size must be divisible by scale")

    _, channels, height, width = hr_raw_full.shape
    i_list = get_patch_indices(height, patch_size, stride)
    j_list = get_patch_indices(width, patch_size, stride)
    patches: Dict[str, List[torch.Tensor]] = {
        name: [] for name in ("HR", "LR", "PAN", "LR_PAN")
    }
    degrade_kwargs = {
        "scale_factor": scale,
        "blur_kernel_size": blur_kernel_size,
        "blur_sigma": blur_sigma,
        "crop_to_multiple": True,
    }
    index = 0
    for i in i_list:
        for j in j_list:
            hr = hr_raw_full[:, :, i : i + patch_size, j : j + patch_size]
            pan = generate_hr_pci(hr, vis_start=vis_start, vis_end=vis_end)
            values = {
                "HR": hr,
                "LR": generate_lr_hsi(hr, **degrade_kwargs),
                "PAN": pan,
                "LR_PAN": generate_lr_pan(pan, **degrade_kwargs),
            }
            for name, value in values.items():
                patches[name].append(value.squeeze(0))
            index += 1
            shapes = ", ".join(
                f"{name}={tuple(values[name].shape[1:])}" for name in patches
            )
            print(f"[{index}] {shapes}")

    observed_stacks = {
        name: torch.stack(values, dim=0).unsqueeze(1)
        for name, values in patches.items()
    }
    lr_proxy, denoise_info = build_lowrank_proxy_same_domain(
        observed_stacks["LR"],
        method=denoise_method,
        spectral_energy=spectral_energy,
        spatial_energy=spatial_energy,
        max_rank_s=max_rank_s,
        max_rank_h=max_rank_h,
        max_rank_w=max_rank_w,
        min_rank_s=min_rank_s,
        patch_size=lowrank_patch_size,
        stride=lowrank_stride,
        search_window=search_window,
        num_similar=num_similar,
        group_energy=group_energy,
        max_group_rank=max_group_rank,
        max_groups=max_groups,
        shrink=shrink,
    )
    stacks = {
        "HR": observed_stacks["HR"],
        "LR": observed_stacks["LR"],
        "LR_": lr_proxy,
        "PAN": observed_stacks["PAN"],
        "LR_PAN": observed_stacks["LR_PAN"],
    }
    print(f"LR denoise method: {denoise_info['method']}")
    for name, value in stacks.items():
        print_stats(name, value)

    lr_matrix = patches_to_spectral_matrix(stacks["LR"])
    lr_proxy_matrix = patches_to_spectral_matrix(stacks["LR_"])
    residual, sigma_b, sigma_norm = estimate_band_noise_from_residual(
        lr_matrix, lr_proxy_matrix
    )
    m_mix, rho_b = build_cleanlike_pool(
        lr_matrix, lr_proxy_matrix, sigma_norm, rho, use_bandwise_rho
    )
    diagnostics = {
        "residual_LR": residual,
        "sigma_b": sigma_b,
        "sigma_norm": sigma_norm,
        "rho_b": rho_b,
        "M_mix": m_mix,
    }
    for name, value in diagnostics.items():
        print_stats(name, value)

    save_dict: Dict[str, Any] = {
        name: value.cpu().numpy().astype(np.float32)
        for name, value in stacks.items()
    }
    save_dict.update({
        "M_raw": lr_matrix.astype(np.float32),
        "M_denoise": lr_proxy_matrix.astype(np.float32),
        "M_mix": m_mix.astype(np.float32),
        "residual_LR": residual.astype(np.float32),
        "sigma_b": sigma_b.astype(np.float32),
        "sigma_norm": sigma_norm.astype(np.float32),
        "rho_b": rho_b.astype(np.float32),
        "scale": np.int32(scale),
        "patch_size": np.int32(patch_size),
        "lr_patch_size": np.int32(patch_size // scale),
        "stride": np.int32(stride),
        "global_min": np.float32(_scalar_to_float(min_val)),
        "global_max": np.float32(_scalar_to_float(max_val)),
        "normalization": np.asarray("global_minmax_once"),
        "denoise_method": np.asarray(denoise_method),
        "mat_key": np.asarray(mat_key),
        "rho": np.float32(rho),
        "use_bandwise_rho": np.bool_(use_bandwise_rho),
        "vis_start": np.int32(vis_start),
        "vis_end": np.int32(channels if vis_end is None else vis_end),
        "blur_kernel_size": np.int32(blur_kernel_size),
        "blur_sigma": np.float32(blur_sigma),
    })
    np.savez_compressed(save_path, **save_dict)
    print(f"\nSaved to: {save_path}")


# 9. End-to-end pipeline


def run_pipeline(
    mat_path: str,
    save_path: str,
    mat_key: Optional[str] = None,
    input_layout: str = "HWC",
    scale: int = 4,
    patch_size: int = 200,
    stride: int = 200,
    denoise_method: str = "nonlocal",
    vis_start: int = 0,
    vis_end: Optional[int] = None,
    blur_kernel_size: int = 5,
    blur_sigma: float = 1.0,
    rho: float = 0.9,
    use_bandwise_rho: bool = True,
    # Tucker
    spectral_energy: float = 0.995,
    spatial_energy: float = 0.999,
    max_rank_s: Optional[int] = None,
    max_rank_h: Optional[int] = None,
    max_rank_w: Optional[int] = None,
    min_rank_s: int = 3,
    # Nonlocal
    lowrank_patch_size: int = 5,
    lowrank_stride: int = 5,
    search_window: int = 21,
    num_similar: int = 16,
    group_energy: float = 0.995,
    max_group_rank: Optional[int] = None,
    max_groups: Optional[int] = None,
    shrink: float = 0.0,
) -> None:
    print("========== 1. Load and globally normalize once ==========")
    hr_raw_full, min_val, max_val, selected_key = load_hsi_global_minmax(
        path=mat_path,
        mat_key=mat_key,
        crop_factor=patch_size,
        input_layout=input_layout,
    )
    print(f"MAT key: {selected_key}")
    print_stats("HR_raw_full", hr_raw_full)

    print("\n========== 2. Build RR observations and LR spectral pool ==========")
    save_patch_dataset_same_domain(
        save_path=save_path,
        hr_raw_full=hr_raw_full,
        scale=scale,
        patch_size=patch_size,
        stride=stride,
        vis_start=vis_start,
        vis_end=vis_end,
        blur_kernel_size=blur_kernel_size,
        blur_sigma=blur_sigma,
        min_val=min_val,
        max_val=max_val,
        rho=rho,
        use_bandwise_rho=use_bandwise_rho,
        denoise_method=denoise_method,
        mat_key=selected_key,
        spectral_energy=spectral_energy,
        spatial_energy=spatial_energy,
        max_rank_s=max_rank_s,
        max_rank_h=max_rank_h,
        max_rank_w=max_rank_w,
        min_rank_s=min_rank_s,
        lowrank_patch_size=lowrank_patch_size,
        lowrank_stride=lowrank_stride,
        search_window=search_window,
        num_similar=num_similar,
        group_energy=group_energy,
        max_group_rank=max_group_rank,
        max_groups=max_groups,
        shrink=shrink,
    )


# 10. Main configuration


if __name__ == "__main__":
    run_pipeline(
        # Paths and MAT layout
        mat_path=r"PaviaU.mat",
        save_path=r"PaviaU_X4.npz",
        mat_key="paviaU",
        input_layout="HWC",
        # RR observations
        scale=4,
        patch_size=196,
        stride=196,
        vis_start=0,
        vis_end=65,
        blur_kernel_size=5,
        blur_sigma=1.0,
        # Low-rank proxy and M_mix
        denoise_method="tucker",
        use_bandwise_rho=False,
        spectral_energy=0.995,
        spatial_energy=0.999,
        min_rank_s=3,
        lowrank_patch_size=5,
        lowrank_stride=5,
        search_window=21,
        num_similar=16,
        group_energy=0.995,
        shrink=0.0,
    )
