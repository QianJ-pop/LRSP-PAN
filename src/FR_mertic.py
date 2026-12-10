"""Compute no-reference full-resolution metrics for HSI pansharpening.

The script evaluates D_lambda, D_s, D_rho, and their QNR-like combinations.
All input and output locations are supplied through command-line arguments;
the source file contains no machine-specific or user-specific paths.

Example:
    python src/FR_mertic.py \
        --pred outputs/fusion/X_all.npy \
        --data data/scene_FR_HSI.npz \
        --toolbox-root third_party/hyperspectral_pansharpening_toolbox \
        --output-dir outputs/fr_metrics
"""

from __future__ import annotations

import argparse
import csv
import importlib
import sys
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOLBOX_ROOT = (
    PROJECT_ROOT / "third_party" / "hyperspectral_pansharpening_toolbox"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "fr_metrics"
REQUIRED_NPZ_KEYS = ("LR", "PAN", "LR_PAN")
METRIC_KEYS = ("D_lambda", "D_s", "D_rho", "QNR_like", "HQNR_like")


@lru_cache(maxsize=None)
def _load_mtf_tools(
    toolbox_root_string: str,
) -> tuple[Callable, Callable]:
    """Load MTF utilities from a user-supplied toolbox directory."""
    toolbox_root = Path(toolbox_root_string).expanduser()
    if not toolbox_root.is_dir():
        raise FileNotFoundError(
            "The hyperspectral pansharpening toolbox was not found. "
            "Provide its location with --toolbox-root."
        )

    toolbox_path = str(toolbox_root.resolve())
    if toolbox_path not in sys.path:
        sys.path.insert(0, toolbox_path)

    try:
        module = importlib.import_module("Utils.spectral_tools")
    except ImportError as exc:
        raise ImportError(
            "Could not import Utils.spectral_tools from the supplied toolbox."
        ) from exc

    return module.gen_mtf, module.mtf_kernel_to_torch


def extract_hsi_sample(array: np.ndarray, idx: int = 0) -> np.ndarray:
    """Extract one HSI sample and return it in [C, H, W] layout."""
    array = np.asarray(array)
    if array.ndim == 5:
        cube = array[idx, 0]
    elif array.ndim == 4:
        cube = array[idx]
    elif array.ndim == 3:
        if idx != 0:
            raise IndexError("A three-dimensional HSI contains only one sample.")
        cube = array
    else:
        raise ValueError(f"Unsupported HSI shape: {array.shape}")
    return np.asarray(cube, dtype=np.float32)


def extract_pan_sample(array: np.ndarray, idx: int = 0) -> np.ndarray:
    """Extract one PAN sample and return it in [H, W] layout."""
    array = np.asarray(array)
    if array.ndim == 5:
        image = array[idx, 0, 0]
    elif array.ndim == 4:
        image = array[idx, 0]
    elif array.ndim == 3:
        image = array[idx]
    elif array.ndim == 2:
        if idx != 0:
            raise IndexError("A two-dimensional PAN image contains only one sample.")
        image = array
    else:
        raise ValueError(f"Unsupported PAN shape: {array.shape}")
    return np.asarray(image, dtype=np.float32)


def get_hsi_sample_count(array: np.ndarray) -> int:
    """Return the sample count for a supported HSI layout."""
    array = np.asarray(array)
    if array.ndim in (4, 5):
        return int(array.shape[0])
    if array.ndim == 3:
        return 1
    raise ValueError(f"Unsupported HSI shape: {array.shape}")


def get_pan_sample_count(array: np.ndarray) -> int:
    """Return the sample count for a supported PAN layout."""
    array = np.asarray(array)
    if array.ndim in (3, 4, 5):
        return int(array.shape[0])
    if array.ndim == 2:
        return 1
    raise ValueError(f"Unsupported PAN shape: {array.shape}")


def validate_numeric_array(name: str, array: np.ndarray) -> None:
    """Reject empty arrays and non-finite values before metric evaluation."""
    array = np.asarray(array)
    if array.size == 0 or any(dimension <= 0 for dimension in array.shape):
        raise ValueError(f"{name} must not be empty; got shape {array.shape}.")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric values, got {array.dtype}.")
    iterator = np.nditer(
        array,
        flags=("external_loop", "buffered"),
        op_flags=("readonly",),
        buffersize=1_000_000,
    )
    for chunk in iterator:
        if not np.isfinite(chunk).all():
            raise ValueError(f"{name} contains NaN or infinite values.")


def print_array_stats(name: str, array: np.ndarray) -> None:
    """Print compact shape, dtype, and value-range diagnostics."""
    array = np.asarray(array)
    print(
        f"{name}: shape={array.shape}, dtype={array.dtype}, "
        f"min={np.nanmin(array):.6f}, max={np.nanmax(array):.6f}, "
        f"mean={np.nanmean(array):.6f}, std={np.nanstd(array):.6f}"
    )


def _validate_band_indices(
    band_indices: Sequence[int] | None,
    number_of_bands: int,
    minimum_count: int = 1,
) -> list[int]:
    if band_indices is None:
        indices = list(range(number_of_bands))
    else:
        indices = [int(index) for index in band_indices]

    if len(indices) < minimum_count:
        raise ValueError(f"At least {minimum_count} band indices are required.")
    if len(set(indices)) != len(indices):
        raise ValueError("Band indices must not contain duplicates.")
    if not all(0 <= index < number_of_bands for index in indices):
        raise ValueError(
            f"Band indices must be within [0, {number_of_bands - 1}]."
        )
    return indices


def downsample_pred_by_generate_lr_hsi(
    pred_cube: np.ndarray,
    scale_factor: int = 6,
    sensor: str = "PRISMA",
    starting: int = 3,
    device: str = "cpu",
    toolbox_root: str | Path = DEFAULT_TOOLBOX_ROOT,
) -> np.ndarray:
    """Apply the toolbox MTF filter and decimate an HR prediction.

    The function name is retained for compatibility with the original script.
    Its implementation follows the MTF degradation used by the toolbox's
    full-resolution evaluation routine.
    """
    pred_cube = np.asarray(pred_cube, dtype=np.float32)
    if pred_cube.ndim != 3:
        raise ValueError(
            f"pred_cube must have shape [C, H, W], got {pred_cube.shape}."
        )
    if not isinstance(scale_factor, (int, np.integer)) or scale_factor <= 0:
        raise ValueError("scale_factor must be a positive integer.")
    if starting < 0:
        raise ValueError("starting must be non-negative.")

    gen_mtf, mtf_kernel_to_torch = _load_mtf_tools(str(toolbox_root))
    channels = int(pred_cube.shape[0])
    pred_tensor = (
        torch.from_numpy(np.ascontiguousarray(pred_cube))
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
    )

    kernel = mtf_kernel_to_torch(
        gen_mtf(scale_factor, sensor, nbands=channels)
    ).to(device=pred_tensor.device, dtype=pred_tensor.dtype)

    if kernel.ndim != 4 or kernel.shape[:2] != (channels, 1):
        raise ValueError(
            "The MTF kernel must have shape [C, 1, K, K], "
            f"got {tuple(kernel.shape)}."
        )

    mtf_filter = torch.nn.Conv2d(
        in_channels=channels,
        out_channels=channels,
        kernel_size=kernel.shape[-1],
        groups=channels,
        padding="same",
        padding_mode="replicate",
        bias=False,
    ).to(device=pred_tensor.device, dtype=pred_tensor.dtype)

    with torch.no_grad():
        mtf_filter.weight.copy_(kernel)
        pred_lowpass = mtf_filter(pred_tensor)
        pred_lr = pred_lowpass[
            :, :, starting::scale_factor, starting::scale_factor
        ]

    result = pred_lr.squeeze(0).cpu().numpy().astype(np.float32)
    if result.ndim != 3:
        raise ValueError(
            f"The downsampled prediction must have shape [C, H, W], got {result.shape}."
        )
    return result


def uqi_2d(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """Compute the global universal quality index for two 2-D images."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"UQI inputs must have equal shapes: {x.shape} vs {y.shape}.")

    mean_x = x.mean()
    mean_y = y.mean()
    var_x = np.mean((x - mean_x) ** 2)
    var_y = np.mean((y - mean_y) ** 2)
    covariance = np.mean((x - mean_x) * (y - mean_y))
    numerator = 4.0 * covariance * mean_x * mean_y
    denominator = (var_x + var_y) * (mean_x**2 + mean_y**2) + eps
    return float(numerator / denominator)


def pearson_corr_2d(
    x: np.ndarray,
    y: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute the global Pearson correlation for two 2-D images."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(
            f"Correlation inputs must have equal shapes: {x.shape} vs {y.shape}."
        )

    x_centered = x - x.mean()
    y_centered = y - y.mean()
    numerator = np.mean(x_centered * y_centered)
    denominator = np.sqrt(
        np.mean(x_centered**2) * np.mean(y_centered**2)
    ) + eps
    return float(numerator / denominator)


def compute_D_lambda(
    pred_cube: np.ndarray,
    lr_cube: np.ndarray,
    p: float = 1.0,
    band_indices: Sequence[int] | None = None,
    scale_factor: int = 6,
    sensor: str = "PRISMA",
    starting: int = 3,
    device: str = "cpu",
    toolbox_root: str | Path = DEFAULT_TOOLBOX_ROOT,
) -> float:
    """Compute spectral distortion from pairwise inter-band UQI changes."""
    pred_cube = np.asarray(pred_cube, dtype=np.float32)
    lr_cube = np.asarray(lr_cube, dtype=np.float32)
    if pred_cube.ndim != 3 or lr_cube.ndim != 3:
        raise ValueError("pred_cube and lr_cube must both have shape [C, H, W].")
    if pred_cube.shape[0] != lr_cube.shape[0]:
        raise ValueError("Prediction and LR-HSI must have the same band count.")
    if p <= 0:
        raise ValueError("p must be positive.")

    indices = _validate_band_indices(
        band_indices, lr_cube.shape[0], minimum_count=2
    )
    pred_lr = downsample_pred_by_generate_lr_hsi(
        pred_cube,
        scale_factor=scale_factor,
        sensor=sensor,
        starting=starting,
        device=device,
        toolbox_root=toolbox_root,
    )
    if pred_lr.shape != lr_cube.shape:
        raise ValueError(
            f"Downsampled prediction {pred_lr.shape} does not match LR-HSI "
            f"{lr_cube.shape}. Check --scale-factor and --starting."
        )

    differences = []
    for position, first_band in enumerate(indices):
        for second_band in indices[position + 1 :]:
            pred_uqi = uqi_2d(pred_lr[first_band], pred_lr[second_band])
            lr_uqi = uqi_2d(lr_cube[first_band], lr_cube[second_band])
            differences.append(abs(pred_uqi - lr_uqi) ** p)

    return float(np.mean(differences) ** (1.0 / p))


def compute_D_s(
    pred_cube: np.ndarray,
    pan_hr: np.ndarray,
    lr_cube: np.ndarray,
    pan_lr: np.ndarray,
    q: float = 1.0,
    band_indices: Sequence[int] | None = None,
) -> float:
    """Compute spatial distortion from HSI-to-PAN UQI changes."""
    pred_cube = np.asarray(pred_cube, dtype=np.float32)
    lr_cube = np.asarray(lr_cube, dtype=np.float32)
    pan_hr = np.asarray(pan_hr, dtype=np.float32)
    pan_lr = np.asarray(pan_lr, dtype=np.float32)
    if q <= 0:
        raise ValueError("q must be positive.")
    if pred_cube.ndim != 3 or lr_cube.ndim != 3:
        raise ValueError("pred_cube and lr_cube must both have shape [C, H, W].")
    if pred_cube.shape[0] != lr_cube.shape[0]:
        raise ValueError("Prediction and LR-HSI must have the same band count.")
    if pred_cube.shape[-2:] != pan_hr.shape:
        raise ValueError("Prediction and HR-PAN spatial sizes do not match.")
    if lr_cube.shape[-2:] != pan_lr.shape:
        raise ValueError("LR-HSI and LR-PAN spatial sizes do not match.")

    indices = _validate_band_indices(band_indices, pred_cube.shape[0])
    differences = [
        abs(
            uqi_2d(pred_cube[index], pan_hr)
            - uqi_2d(lr_cube[index], pan_lr)
        )
        ** q
        for index in indices
    ]
    return float(np.mean(differences) ** (1.0 / q))


def compute_D_rho(
    pred_cube: np.ndarray,
    pan_hr: np.ndarray,
    lr_cube: np.ndarray,
    pan_lr: np.ndarray,
    r: float = 1.0,
    band_indices: Sequence[int] | None = None,
) -> float:
    """Compute correlation distortion between HSI bands and PAN images."""
    pred_cube = np.asarray(pred_cube, dtype=np.float32)
    lr_cube = np.asarray(lr_cube, dtype=np.float32)
    pan_hr = np.asarray(pan_hr, dtype=np.float32)
    pan_lr = np.asarray(pan_lr, dtype=np.float32)
    if r <= 0:
        raise ValueError("r must be positive.")
    if pred_cube.ndim != 3 or lr_cube.ndim != 3:
        raise ValueError("pred_cube and lr_cube must both have shape [C, H, W].")
    if pred_cube.shape[0] != lr_cube.shape[0]:
        raise ValueError("Prediction and LR-HSI must have the same band count.")
    if pred_cube.shape[-2:] != pan_hr.shape:
        raise ValueError("Prediction and HR-PAN spatial sizes do not match.")
    if lr_cube.shape[-2:] != pan_lr.shape:
        raise ValueError("LR-HSI and LR-PAN spatial sizes do not match.")

    indices = _validate_band_indices(band_indices, pred_cube.shape[0])
    differences = [
        abs(
            pearson_corr_2d(pred_cube[index], pan_hr)
            - pearson_corr_2d(lr_cube[index], pan_lr)
        )
        ** r
        for index in indices
    ]
    return float(np.mean(differences) ** (1.0 / r))


def compute_one_sample_metrics(
    pred: np.ndarray,
    LR: np.ndarray,
    PAN: np.ndarray,
    LR_PAN: np.ndarray,
    idx: int = 0,
    band_indices: Sequence[int] | None = None,
    scale_factor: int = 6,
    p: float = 1.0,
    q: float = 1.0,
    r: float = 1.0,
    sensor: str = "PRISMA",
    starting: int = 3,
    device: str = "cpu",
    toolbox_root: str | Path = DEFAULT_TOOLBOX_ROOT,
    verbose: bool = True,
) -> dict[str, int | float]:
    """Compute all metrics for one sample."""
    pred_cube = extract_hsi_sample(pred, idx=idx)
    lr_cube = extract_hsi_sample(LR, idx=idx)
    pan_hr = extract_pan_sample(PAN, idx=idx)
    pan_lr = extract_pan_sample(LR_PAN, idx=idx)

    if verbose:
        print(
            f"Sample {idx}: pred={pred_cube.shape}, LR={lr_cube.shape}, "
            f"PAN={pan_hr.shape}, LR_PAN={pan_lr.shape}"
        )

    d_lambda = compute_D_lambda(
        pred_cube,
        lr_cube,
        p=p,
        band_indices=band_indices,
        scale_factor=scale_factor,
        sensor=sensor,
        starting=starting,
        device=device,
        toolbox_root=toolbox_root,
    )
    d_s = compute_D_s(
        pred_cube,
        pan_hr,
        lr_cube,
        pan_lr,
        q=q,
        band_indices=band_indices,
    )
    d_rho = compute_D_rho(
        pred_cube,
        pan_hr,
        lr_cube,
        pan_lr,
        r=r,
        band_indices=band_indices,
    )

    metrics: dict[str, int | float] = {
        "idx": idx,
        "D_lambda": d_lambda,
        "D_s": d_s,
        "D_rho": d_rho,
        "QNR_like": (1.0 - d_lambda) * (1.0 - d_s),
        "HQNR_like": (1.0 - d_lambda) * (1.0 - d_s) * (1.0 - d_rho),
    }
    if verbose:
        values = ", ".join(
            f"{key}={float(metrics[key]):.8f}" for key in METRIC_KEYS
        )
        print(values)
    return metrics


def save_metrics_csv(
    rows: Sequence[dict[str, int | float | str]],
    save_path: str | Path,
) -> None:
    """Save metric rows to a UTF-8 CSV file."""
    if not rows:
        raise ValueError("No metric rows were provided.")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with save_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved metrics to {save_path.name}")


def compute_all_samples_metrics(
    pred: np.ndarray,
    LR: np.ndarray,
    PAN: np.ndarray,
    LR_PAN: np.ndarray,
    band_indices: Sequence[int] | None = None,
    scale_factor: int = 6,
    save_dir: str | Path | None = None,
    output_name: str = "FR_Dlambda_Ds_Drho_metrics.csv",
    p: float = 1.0,
    q: float = 1.0,
    r: float = 1.0,
    sensor: str = "PRISMA",
    starting: int = 3,
    device: str = "cpu",
    toolbox_root: str | Path = DEFAULT_TOOLBOX_ROOT,
    verbose: bool = True,
) -> list[dict[str, int | float | str]]:
    """Compute metrics for every sample and append mean/std summaries."""
    for name, array in (
        ("Prediction", pred),
        ("LR-HSI", LR),
        ("PAN", PAN),
        ("LR-PAN", LR_PAN),
    ):
        validate_numeric_array(name, array)

    if verbose:
        print_array_stats("Prediction", pred)
        print_array_stats("LR-HSI", LR)
        print_array_stats("PAN", PAN)
        print_array_stats("LR-PAN", LR_PAN)

    counts = {
        "prediction": get_hsi_sample_count(pred),
        "LR": get_hsi_sample_count(LR),
        "PAN": get_pan_sample_count(PAN),
        "LR_PAN": get_pan_sample_count(LR_PAN),
    }
    if len(set(counts.values())) != 1:
        raise ValueError(f"Sample count mismatch: {counts}")

    rows: list[dict[str, int | float | str]] = []
    for index in range(counts["prediction"]):
        rows.append(
            compute_one_sample_metrics(
                pred,
                LR,
                PAN,
                LR_PAN,
                idx=index,
                band_indices=band_indices,
                scale_factor=scale_factor,
                p=p,
                q=q,
                r=r,
                sensor=sensor,
                starting=starting,
                device=device,
                toolbox_root=toolbox_root,
                verbose=verbose,
            )
        )

    mean_row: dict[str, int | float | str] = {"idx": "mean"}
    std_row: dict[str, int | float | str] = {"idx": "std"}
    for key in METRIC_KEYS:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        mean_row[key] = float(values.mean())
        std_row[key] = float(values.std())

    rows_with_summary = [*rows, mean_row, std_row]
    print("Summary:")
    for key in METRIC_KEYS:
        print(
            f"  {key}: mean={float(mean_row[key]):.8f}, "
            f"std={float(std_row[key]):.8f}"
        )

    if save_dir is not None:
        save_metrics_csv(rows_with_summary, Path(save_dir) / output_name)
    return rows_with_summary


def parse_band_indices(value: str | None) -> list[int] | None:
    """Parse 'all', comma-separated indices, or a Python-style slice."""
    if value is None or value.strip().lower() == "all":
        return None

    value = value.strip()
    if ":" in value:
        parts = value.split(":")
        if not 2 <= len(parts) <= 3:
            raise argparse.ArgumentTypeError(
                "A band slice must use START:STOP or START:STOP:STEP."
            )
        if not parts[0] or not parts[1]:
            raise argparse.ArgumentTypeError(
                "START and STOP are required in a band slice."
            )
        start = int(parts[0])
        stop = int(parts[1])
        step = int(parts[2]) if len(parts) == 3 and parts[2] else 1
        if step == 0:
            raise argparse.ArgumentTypeError("Band slice STEP must not be zero.")
        return list(range(start, stop, step))

    try:
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Band indices must be comma-separated integers."
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute no-reference FR metrics for HSI pansharpening."
    )
    parser.add_argument("--pred", type=Path, required=True, help="Prediction NPY file.")
    parser.add_argument("--data", type=Path, required=True, help="FR observation NPZ file.")
    parser.add_argument(
        "--toolbox-root",
        type=Path,
        default=DEFAULT_TOOLBOX_ROOT,
        help="Root of the hyperspectral pansharpening toolbox.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the output CSV file.",
    )
    parser.add_argument(
        "--output-name",
        default="FR_Dlambda_Ds_Drho_metrics.csv",
        help="Output CSV filename.",
    )
    parser.add_argument(
        "--scale-factor",
        type=int,
        default=None,
        help="Override the scale factor stored in the NPZ file.",
    )
    parser.add_argument("--sensor", default="PRISMA", help="Sensor name for gen_mtf.")
    parser.add_argument("--starting", type=int, default=3, help="MTF decimation offset.")
    parser.add_argument("--device", default="cpu", help="Torch device for MTF filtering.")
    parser.add_argument(
        "--band-indices",
        type=parse_band_indices,
        default=None,
        help="Use 'all', comma-separated indices, or START:STOP[:STEP].",
    )
    parser.add_argument("--p", type=float, default=1.0, help="D_lambda exponent.")
    parser.add_argument("--q", type=float, default=1.0, help="D_s exponent.")
    parser.add_argument("--r", type=float, default=1.0, help="D_rho exponent.")
    parser.add_argument("--quiet", action="store_true", help="Reduce per-sample output.")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if not args.pred.is_file():
        raise FileNotFoundError("The prediction NPY file does not exist.")
    if not args.data.is_file():
        raise FileNotFoundError("The observation NPZ file does not exist.")

    pred = np.load(args.pred, mmap_mode="r", allow_pickle=False)
    with np.load(args.data, allow_pickle=False) as data:
        missing_keys = [key for key in REQUIRED_NPZ_KEYS if key not in data.files]
        if missing_keys:
            raise KeyError(f"Missing NPZ keys: {missing_keys}")

        lr = data["LR"]
        pan = data["PAN"]
        lr_pan = data["LR_PAN"]
        if args.scale_factor is not None:
            scale_factor = args.scale_factor
        elif "scale" in data.files:
            scale_factor = int(np.asarray(data["scale"]).item())
        else:
            scale_factor = 6

        if scale_factor <= 0:
            raise ValueError("scale_factor must be positive.")

        if not args.quiet:
            print(f"Scale factor: {scale_factor}")

        compute_all_samples_metrics(
            pred,
            lr,
            pan,
            lr_pan,
            band_indices=args.band_indices,
            scale_factor=scale_factor,
            save_dir=args.output_dir,
            output_name=args.output_name,
            p=args.p,
            q=args.q,
            r=args.r,
            sensor=args.sensor,
            starting=args.starting,
            device=args.device,
            toolbox_root=args.toolbox_root,
            verbose=not args.quiet,
        )


if __name__ == "__main__":
    main()
