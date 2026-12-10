import csv
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from .interpolator_tool import ideal_interpolator
from .losses import (
    compute_pan_hat,
    diffusion_prior_loss,
    gaussian_blur2d,
    highpass,
    highpass_edge_magnitude_from_hat,
    highpass_local_abs_corr_from_hat,
    lr_consistency_loss,
    pan_low_consistency_from_hat,
    residual_noise_from_hat,
    spectral_smoothness_loss,
)
from .metrics import compute_all
from .reliability import build_pan_reliability
from .utils import ensure_dir, save_csv, save_image

def make_rgb(X: torch.Tensor, rgb_bands):
    x = X[0, 0].detach().cpu()
    bands = [min(max(int(b), 0), x.shape[0] - 1) for b in rgb_bands]
    rgb = x[bands].permute(1, 2, 0).numpy()
    mn, mx = rgb.min(), rgb.max()
    return (rgb - mn) / (mx - mn + 1e-8)


def _shift_image(x, dx, dy):
    """Shift [B,1,1,H,W] image by integer pixels without wrap-around."""
    dx = int(round(float(dx)))
    dy = int(round(float(dy)))
    if dx == 0 and dy == 0:
        return x

    out = torch.zeros_like(x)
    h, w = x.shape[-2:]
    src_y0 = max(-dy, 0)
    src_y1 = min(h - dy, h)
    dst_y0 = max(dy, 0)
    dst_y1 = min(h + dy, h)
    src_x0 = max(-dx, 0)
    src_x1 = min(w - dx, w)
    dst_x0 = max(dx, 0)
    dst_x1 = min(w + dx, w)

    if src_y1 > src_y0 and src_x1 > src_x0:
        out[..., dst_y0:dst_y1, dst_x0:dst_x1] = x[..., src_y0:src_y1, src_x0:src_x1]
    return out


def _anisotropic_gaussian_kernel(sigma_x, sigma_y, theta_deg, device, dtype):
    sigma_x = max(float(sigma_x), 1e-6)
    sigma_y = max(float(sigma_y), 1e-6)
    radius = max(1, int(math.ceil(3.0 * max(sigma_x, sigma_y))))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    theta = math.radians(float(theta_deg))
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    x_rot = cos_t * xx + sin_t * yy
    y_rot = -sin_t * xx + cos_t * yy
    kernel = torch.exp(-0.5 * ((x_rot / sigma_x) ** 2 + (y_rot / sigma_y) ** 2))
    kernel = kernel / kernel.sum().clamp_min(1e-12)
    return kernel.view(1, 1, kernel.shape[0], kernel.shape[1])


def _blur_pan(x, sigma_x, sigma_y, theta_deg):
    kernel = _anisotropic_gaussian_kernel(sigma_x, sigma_y, theta_deg, x.device, x.dtype)
    pad_y = kernel.shape[-2] // 2
    pad_x = kernel.shape[-1] // 2
    flat = x.view(-1, 1, x.shape[-2], x.shape[-1])
    flat = F.pad(flat, (pad_x, pad_x, pad_y, pad_y), mode="reflect")
    return F.conv2d(flat, kernel).view_as(x)


def _load_pan_blur_params(cfg):
    if not bool(cfg.get("stage3_use_pan_blur_params", False)):
        return {}

    path = cfg.get("stage3_pan_blur_params_path")
    if path is None:
        path = os.path.join(
            cfg["output_dir"],
            "hs_to_pan",
            "hr_pan_blur_search",
            "best_blur_params_per_sample.csv",
        )
    if not os.path.exists(path):
        fallback = os.path.join(
            cfg["output_dir"],
            "hs_to_pan",
            "hr_pan_blur_search",
            "best_blur_params.csv",
        )
        if os.path.exists(fallback):
            path = fallback
        else:
            raise FileNotFoundError(f"Stage 3 PAN blur params file not found: {path}")

    params = {}
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sample = int(float(row["sample"]))
            params[sample] = {
                "dx": float(row.get("dx", 0.0)),
                "dy": float(row.get("dy", 0.0)),
                "sigma_x": float(row.get("sigma_x", 0.0)),
                "sigma_y": float(row.get("sigma_y", 0.0)),
                "theta_deg": float(row.get("theta_deg", 0.0)),
                "scale": float(row.get("scale", 1.0)),
                "bias": float(row.get("bias", 0.0)),
            }

    print(f"Loaded Stage 3 PAN blur params from: {path}")
    print(f"Available blur-param samples: {sorted(params.keys())}")
    return params


def _apply_pan_blur_params(PAN, params, cfg):
    if params is None:
        return PAN

    corrected = _shift_image(PAN, params.get("dx", 0.0), params.get("dy", 0.0))
    if bool(cfg.get("stage3_apply_pan_blur", True)):
        corrected = _blur_pan(
            corrected,
            params.get("sigma_x", 0.0),
            params.get("sigma_y", 0.0),
            params.get("theta_deg", 0.0),
        )
    if bool(cfg.get("stage3_apply_pan_affine", True)):
        corrected = params.get("scale", 1.0) * corrected + params.get("bias", 0.0)
    return corrected.clamp(0, 1)


def _get_stage3_lambda_pan(cfg, it):
    base = float(cfg.get("lambda_pan", 0.0))
    warmup_iters = int(cfg.get("lambda_pan_warmup_iters", 0))
    after_warmup = float(cfg.get("lambda_pan_after_warmup", base))
    if warmup_iters > 0 and it > warmup_iters:
        return after_warmup
    return base


def _make_pan_pre(PAN_raw, cfg):
    mode = str(cfg.get("stage3_pan_preprocess", "lowpass")).lower()
    sigma = float(cfg.get("stage3_pan_preprocess_sigma", 1.0e-5))
    if mode == "lowpass":
        return gaussian_blur2d(PAN_raw, sigma=sigma).clamp(0, 1)
    if mode == "none":
        return PAN_raw
    raise ValueError(f"stage3_pan_preprocess must be one of {{'lowpass', 'none'}}, got {mode!r}")


def _optimize_one_sample(LR, PAN, sigma_norm, f_pan, diffusion_model, cfg, out_dir, HR=None, device="cuda", sample_idx=0, pan_blur_params=None):
    LR = torch.from_numpy(LR).float().to(device)
    PAN = torch.from_numpy(PAN).float().to(device)
    HR_t = torch.from_numpy(HR).float().to(device) if HR is not None else None
    sigma_norm = sigma_norm.float().to(device)
    if LR.ndim != 5 or PAN.ndim != 5 or LR.shape[0] != 1 or PAN.shape[0] != 1:
        raise ValueError(
            "Per-sample optimization expects LR and PAN with five dimensions "
            "and batch size 1"
        )

    PAN_raw = PAN
    if pan_blur_params is not None:
        PAN_raw = _apply_pan_blur_params(PAN_raw, pan_blur_params, cfg)
        save_csv(os.path.join(out_dir, "pan_blur_params_used.csv"), [{"sample": sample_idx, **pan_blur_params}])
        print(f"Using corrected raw PAN for Stage 3 sample {sample_idx}: {pan_blur_params}")

    PAN_pre = _make_pan_pre(PAN_raw, cfg)
    pan_high_sigma = float(cfg.get("stage3_pan_high_sigma", 1.0e-5))
    pan_low_sigma = float(cfg.get("stage3_pan_low_sigma", 0.0))
    res_high_sigma = float(cfg.get("stage3_res_high_sigma", 1.0))

    save_image(os.path.join(out_dir, "PAN_raw.png"), PAN_raw[0])
    save_image(os.path.join(out_dir, "PAN_pre.png"), PAN_pre[0])

    H, W = PAN_raw.shape[-2:]
    B, _, S, h_lr, w_lr = LR.shape
    ratio = int(cfg["scale_factor"])
    if ratio <= 0:
        raise ValueError(f"scale_factor must be positive, got {ratio}")
    expected_hw = (h_lr * ratio, w_lr * ratio)
    if (H, W) != expected_hw:
        raise ValueError(
            f"PAN spatial size {(H, W)} does not equal LR size "
            f"{(h_lr, w_lr)} multiplied by scale_factor={ratio}; "
            f"expected {expected_hw}"
        )

    LR_4d = LR.view(B, S, h_lr, w_lr)
    upsample_mode = str(cfg.get("stage3_upsample_mode", "23tap")).lower()
    if upsample_mode == "23tap":
        X0_4d = ideal_interpolator(LR_4d.double(), ratio).float()
    elif upsample_mode == "bilinear":
        X0_4d = F.interpolate(
            LR_4d,
            size=(H, W),
            mode="bilinear",
            align_corners=False,
        )
    else:
        raise ValueError(
            "stage3_upsample_mode must be '23tap' or 'bilinear', "
            f"got {upsample_mode!r}"
        )
    X0 = X0_4d.view(B, 1, S, H, W)

    assert X0.shape[-2:] == (H, W), (
        f"Interpolated LR size {X0.shape[-2:]} does not match PAN size {(H, W)}. "
        f"LR size={(h_lr, w_lr)}, ratio={ratio}"
    )

    X = torch.nn.Parameter(X0.clamp(0, 1))

    W_struct, _ = build_pan_reliability(
        PAN_raw,
        cfg["edge_sigmas"],
        cfg["edge_weights"],
        cfg["edge_cont_kernel"],
        cfg["struct_gamma"],
    )

    opt = torch.optim.Adam([X], lr=float(cfg["stage3_lr"]))
    rows = []
    metrics_rows = []
    total_iters = int(cfg["stage3_iters"])
    save_every = int(cfg["save_every"])
    if total_iters <= 0:
        raise ValueError(f"stage3_iters must be positive, got {total_iters}")
    if save_every <= 0:
        raise ValueError(f"save_every must be positive, got {save_every}")

    for it in range(1, total_iters + 1):
        opt.zero_grad(set_to_none=True)

        lambda_lr = float(cfg.get("lambda_lr", 0.0))
        lambda_pan_low = float(
            cfg.get("lambda_pan_low", cfg.get("lambda_pan", 0.0))
        )
        lambda_edge_high = float(
            cfg.get("lambda_edge_high", cfg.get("lambda_edge", 0.0))
        )
        lambda_corr_high = float(
            cfg.get("lambda_corr_high", cfg.get("lambda_corr", 0.0))
        )
        lambda_res = float(cfg.get("lambda_res", 0.0))
        lambda_diff = float(cfg.get("lambda_diff", 0.0))
        lambda_spec = float(cfg.get("lambda_spec", 0.0))
        lambda_pan_it = _get_stage3_lambda_pan(cfg, it)
        zero = X.new_zeros(())

        l_lr = (
            lr_consistency_loss(X, LR, sigma_norm, int(cfg["scale_factor"]))
            if lambda_lr > 0
            else zero
        )

        need_pan_hat = any(
            weight > 0
            for weight in (
                lambda_pan_low,
                lambda_edge_high,
                lambda_corr_high,
                lambda_res,
                lambda_pan_it,
            )
        )
        P_hat_shared = compute_pan_hat(X, f_pan) if need_pan_hat else None

        l_pan_low = (
            pan_low_consistency_from_hat(
                P_hat_shared, PAN_pre, sigma=pan_low_sigma
            )
            if lambda_pan_low > 0 or lambda_pan_it > 0
            else zero
        )
        l_edge_high = (
            highpass_edge_magnitude_from_hat(
                P_hat_shared, PAN_raw, W_struct, sigma=pan_high_sigma
            )
            if lambda_edge_high > 0
            else zero
        )
        l_corr_high = (
            highpass_local_abs_corr_from_hat(
                P_hat_shared, PAN_raw, W_struct, sigma=pan_high_sigma
            )
            if lambda_corr_high > 0
            else zero
        )
        l_res = (
            residual_noise_from_hat(
                P_hat_shared, W_struct, sigma=res_high_sigma
            )
            if lambda_res > 0
            else zero
        )
        l_diff = (
            diffusion_prior_loss(
                X,
                diffusion_model,
                sigma_norm,
                int(cfg["diff_t_min"]),
                int(cfg["diff_t_max"]),
                int(cfg["diff_n_pixels"]),
                int(cfg.get("diff_chunk_size", 256)),
            )
            if lambda_diff > 0
            else zero
        )
        l_spec = spectral_smoothness_loss(X) if lambda_spec > 0 else zero
        l_pan = l_pan_low if lambda_pan_it > 0 else zero

        loss = (
            lambda_lr * l_lr
            + lambda_pan_low * l_pan_low
            + lambda_edge_high * l_edge_high
            + lambda_corr_high * l_corr_high
            + lambda_res * l_res
            + lambda_diff * l_diff
            + lambda_spec * l_spec
            + lambda_pan_it * l_pan
        )
        if not loss.requires_grad:
            raise ValueError(
                "Stage 3 has no active differentiable loss; enable at least "
                "one positive lambda"
            )
        loss.backward()
        opt.step()

        with torch.no_grad():
            X.clamp_(0, 1)

        row = {
            "sample": sample_idx,
            "iter": it,
            "total": float(loss.item()),
            "lr": float(l_lr.item()),
            "pan_low": float(l_pan_low.item()),
            "edge_high": float(l_edge_high.item()),
            "corr_high": float(l_corr_high.item()),
            "res": float(l_res.item()),
            "diff": float(l_diff.item()),
            "spec": float(l_spec.item()),
            "pan": float(l_pan.item()),
            "lambda_pan": lambda_pan_it,
        }
        rows.append(row)

        if it % save_every == 0 or it == total_iters:
            print(row)
            save_csv(os.path.join(out_dir, "loss.csv"), rows)

            # Save the latest optimization checkpoint for both RR and FR.
            # When optimization completes, this is exactly stage3_iters.
            np.save(os.path.join(out_dir, "X.npy"), X.detach().cpu().numpy())
            save_image(
                os.path.join(out_dir, "RGB_preview.png"),
                make_rgb(X, cfg["rgb_bands"]),
            )

            if HR_t is not None:
                # HR metrics are diagnostic only. A metric failure must not
                # affect optimization, stopping, or output selection.
                try:
                    metrics = compute_all(
                        X.detach(), HR_t.detach(), int(cfg["scale_factor"])
                    )
                    metric_row = {**row, **metrics}
                    metrics_rows.append(metric_row)
                    save_csv(os.path.join(out_dir, "metrics.csv"), metrics_rows)
                except Exception as exc:
                    print(
                        "Warning: skipped diagnostic HR metrics at "
                        f"iteration {it}: {type(exc).__name__}: {exc}"
                    )

    # Always return the pre-specified final iteration. HR is never used to
    # select an intermediate result.
    X_cpu = X.detach().cpu()
    print(
        f"Saved sample {sample_idx} result from the fixed final iteration "
        f"{total_iters}."
    )
    del X, LR, PAN_raw, PAN_pre, HR_t, W_struct, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return X_cpu


def optimize_fusion(LR, PAN, sigma_norm, f_pan, diffusion_model, cfg, HR=None, device="cuda"):
    evaluation_mode = "FR" if HR is None else "RR"
    output_subdir = (
        str(cfg.get("fr_output_subdir", "fusion_FR"))
        if HR is None
        else str(cfg.get("rr_output_subdir", "fusion"))
    )
    root_dir = ensure_dir(os.path.join(cfg["output_dir"], output_subdir))
    if LR.ndim != 5 or PAN.ndim != 5 or LR.shape[0] != PAN.shape[0]:
        raise ValueError(
            "LR and PAN must be five-dimensional arrays with equal sample counts"
        )
    print(f"Fusion evaluation mode: {evaluation_mode}")
    print(f"Fusion output directory: {root_dir}")
    if HR is None:
        print("HR reference is unavailable; full-reference metrics are disabled.")
    if HR is not None:
        if HR.ndim != 5 or HR.shape[0] != LR.shape[0]:
            raise ValueError(
                "HR must be five-dimensional and match the LR sample count"
            )

    f_pan.eval().requires_grad_(False)
    diffusion_model.eval().requires_grad_(False)
    if hasattr(f_pan, "gradient_checkpointing"):
        f_pan.gradient_checkpointing = bool(
            cfg.get("sapd_stage3_gradient_checkpointing", True)
        )
        f_pan.chunk_pixels = int(
            cfg.get(
                "sapd_stage3_chunk_pixels",
                cfg.get("sapd_chunk_pixels", f_pan.chunk_pixels),
            )
        )
        if f_pan.chunk_pixels <= 0:
            raise ValueError("sapd_stage3_chunk_pixels must be positive")
        print(
            "Stage-3 SAPD memory settings: "
            f"gradient_checkpointing={f_pan.gradient_checkpointing}, "
            f"chunk_pixels={f_pan.chunk_pixels}"
        )
    pan_blur_params_by_sample = _load_pan_blur_params(cfg)

    per_sample = bool(cfg.get("stage3_per_sample", True))
    if not per_sample:
        if LR.shape[0] != 1:
            raise ValueError(
                "stage3_per_sample=false currently supports exactly one sample; "
                "use stage3_per_sample=true for multi-sample datasets"
            )
        pan_blur_params = pan_blur_params_by_sample.get(0) if pan_blur_params_by_sample else None
        X_all = _optimize_one_sample(
            LR,
            PAN,
            sigma_norm,
            f_pan,
            diffusion_model,
            cfg,
            root_dir,
            HR=HR,
            device=device,
            sample_idx=0,
            pan_blur_params=pan_blur_params,
        )
        np.save(os.path.join(root_dir, "X_all.npy"), X_all.numpy())
        return X_all

    xs = []
    for i in range(LR.shape[0]):
        sample_dir = ensure_dir(os.path.join(root_dir, f"sample_{i:03d}"))
        print(f"========== Stage 3 sample {i + 1}/{LR.shape[0]} ==========")
        hr_i = HR[i:i + 1] if HR is not None else None
        pan_blur_params = pan_blur_params_by_sample.get(i) if pan_blur_params_by_sample else None
        if pan_blur_params_by_sample and pan_blur_params is None:
            raise KeyError(
                f"Stage 3 PAN blur params are enabled, but sample {i} is missing. "
                "Run blur search for every sample or disable stage3_use_pan_blur_params."
            )
        x_i = _optimize_one_sample(
            LR[i:i + 1],
            PAN[i:i + 1],
            sigma_norm,
            f_pan,
            diffusion_model,
            cfg,
            sample_dir,
            HR=hr_i,
            device=device,
            sample_idx=i,
            pan_blur_params=pan_blur_params,
        )
        xs.append(x_i)

    X_all = torch.cat(xs, dim=0)
    np.save(os.path.join(root_dir, "X_all.npy"), X_all.numpy())
    return X_all
