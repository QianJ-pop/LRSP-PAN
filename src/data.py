import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import tensor_stats


def _clamp_np(x):
    return np.clip(x.astype(np.float32), 0.0, 1.0)


def _load_optional_hr(data):
    """
    Return the HR reference or None for full-resolution (FR) data.

    FR is recognized only when the HR key is absent. Object arrays are not
    unpickled; an FR NPZ should omit HR instead of storing Python None.
    """
    if "HR" not in data:
        return None

    try:
        value = data["HR"]
    except ValueError as exc:
        raise TypeError(
            "HR must be a numerical array. For FR data, omit the HR key "
            "instead of storing Python None."
        ) from exc
    if value.size == 0:
        raise ValueError("HR is present but empty; omit the HR key for FR data")
    if value.dtype == object:
        raise TypeError("HR object arrays are unsupported; omit HR for FR data")
    return _clamp_np(value)


def load_npz_data(path: str):
    with np.load(path, allow_pickle=False) as data:
        required = {"LR", "PAN", "LR_PAN"}
        missing = required.difference(data.files)
        if missing:
            raise KeyError(f"Missing required NPZ arrays: {sorted(missing)}")
        HR = _load_optional_hr(data)
        LR = _clamp_np(data["LR"])
        PAN = _clamp_np(data["PAN"])
        LR_PAN = _clamp_np(data["LR_PAN"])

    if LR.ndim != 5 or LR.shape[1] != 1:
        raise ValueError(f"LR must have shape [N,1,C,h,w], got {LR.shape}")
    if PAN.ndim != 5 or PAN.shape[1] != 1 or PAN.shape[2] != 1:
        raise ValueError(f"PAN must have shape [N,1,1,H,W], got {PAN.shape}")
    if (
        LR_PAN.ndim != 5
        or LR_PAN.shape[1] != 1
        or LR_PAN.shape[2] != 1
    ):
        raise ValueError(
            f"LR_PAN must have shape [N,1,1,h,w], got {LR_PAN.shape}"
        )
    if not (LR.shape[0] == PAN.shape[0] == LR_PAN.shape[0]):
        raise ValueError(
            "LR, PAN, and LR_PAN must contain the same number of samples"
        )
    if LR.shape[-2:] != LR_PAN.shape[-2:]:
        raise ValueError(
            f"LR spatial size {LR.shape[-2:]} must match "
            f"LR_PAN {LR_PAN.shape[-2:]}"
        )
    if HR is not None:
        if HR.ndim != 5 or HR.shape[1] != 1 or HR.shape[2] != LR.shape[2]:
            raise ValueError(
                f"HR must have shape [N,1,{LR.shape[2]},H,W], got {HR.shape}"
            )
        if HR.shape[0] != LR.shape[0]:
            raise ValueError("HR and LR must contain the same number of samples")
        if HR.shape[-2:] != PAN.shape[-2:]:
            raise ValueError(
                f"HR spatial size {HR.shape[-2:]} must match PAN {PAN.shape[-2:]}"
            )
    mode = "FR" if HR is None else "RR"
    print(f"[Evaluation mode] {mode} (HR is {'absent' if HR is None else 'available'})")
    tensor_stats("HR", HR)
    tensor_stats("LR", LR)
    tensor_stats("PAN", PAN)
    tensor_stats("LR_PAN", LR_PAN)
    return HR, LR, PAN, LR_PAN


def load_spectral_pool(npz_path: str):
    data = np.load(npz_path)

    if "M_mix" not in data:
        raise KeyError(f"M_mix not found in {npz_path}. Available keys: {list(data.keys())}")

    if "sigma_norm" not in data:
        raise KeyError(f"sigma_norm not found in {npz_path}. Available keys: {list(data.keys())}")

    M_mix = data["M_mix"].astype(np.float32)
    sigma_norm = data["sigma_norm"].astype(np.float32)

    assert M_mix.ndim == 2, f"M_mix should be 2D, got {M_mix.shape}"
    assert sigma_norm.ndim == 1, f"sigma_norm should be 1D, got {sigma_norm.shape}"
    assert sigma_norm.shape[0] == M_mix.shape[1], (
        f"sigma_norm length {sigma_norm.shape[0]} does not match M_mix bands {M_mix.shape[1]}"
    )

    print("[Before clip]")
    tensor_stats("M_mix", M_mix)
    tensor_stats("sigma_norm", sigma_norm)

    below = np.mean(M_mix < 0.0)
    above = np.mean(M_mix > 1.0)
    print(f"[M_mix out-of-range] below_0={below:.8f}, above_1={above:.8f}")

    if below > 0 or above > 0:
        print("[Warning] M_mix has values outside [0,1]. Clipping to [0,1].")
        M_mix = np.clip(M_mix, 0.0, 1.0)

    print("[After clip]")
    tensor_stats("M_mix", M_mix)

    return torch.from_numpy(M_mix), torch.from_numpy(sigma_norm)


class HsPanDataset(Dataset):
    def __init__(self, LR, LR_PAN):
        self.LR = torch.from_numpy(LR).float()
        self.LR_PAN = torch.from_numpy(LR_PAN).float()
        assert self.LR.ndim == 5 and self.LR_PAN.ndim == 5

    def __len__(self):
        return self.LR.shape[0]

    def __getitem__(self, idx):
        return self.LR[idx], self.LR_PAN[idx]


class SpectralPoolDataset(Dataset):
    def __init__(self, M_mix):
        assert M_mix.ndim == 2
        self.x = M_mix.float().unsqueeze(1)

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        return self.x[idx]
