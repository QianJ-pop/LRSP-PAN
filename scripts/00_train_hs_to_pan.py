import argparse
import os
import sys

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data import HsPanDataset, load_npz_data
from src.hs_to_pan import (
    LearnedSpectralResponse,
    SAPDNet,
    resolve_hs_to_pan_model_type,
)
from src.losses import laplacian2d, sobel_grad_mag
from src.utils import ensure_dir, save_csv, save_image, set_seed


def get_active_weights_for_regularization(model):
    """Return the weights used by the spectral regularizers."""
    if hasattr(model, "get_active_weights"):
        return model.get_active_weights()
    return model.get_weights()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-subdir", default="hs_to_pan")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))

    set_seed()

    # Load data.
    HR, LR, PAN, LR_PAN = load_npz_data(cfg["data_path"])
    evaluation_mode = "FR" if HR is None else "RR"

    # Stage 1 uses the resolution-matched LR/LR_PAN pair.
    TRAIN_X = LR
    TRAIN_Y = LR_PAN

    out_dir = ensure_dir(os.path.join(cfg["output_dir"], args.output_subdir))

    print("[Data]")
    print("Evaluation mode:     ", evaluation_mode)
    print("HR shape:           ", None if HR is None else HR.shape)
    print("PAN raw shape:      ", PAN.shape)
    print("LR shape:           ", LR.shape)
    print("LR_PAN shape:       ", LR_PAN.shape)
    print("Train X shape:      ", TRAIN_X.shape)
    print("Train Y shape:      ", TRAIN_Y.shape)
    print("Training target:    LR_PAN from NPZ")
    print("Output dir:         ", out_dir)
    print("Device:             ", args.device)

    visible_band_indices = cfg.get("visible_band_indices", None)

    print("[Visible bands]")
    if visible_band_indices is None:
        print("visible_band_indices = None")
        print("WARNING: visible_band_indices is unset; all bands will be used.")
    else:
        print("visible_band_indices =", visible_band_indices)
        print("num visible bands    =", len(visible_band_indices))

    # Dataset.
    ds = HsPanDataset(TRAIN_X, TRAIN_Y)

    batch_size = int(cfg.get("hs_to_pan_batch_size", min(8, len(ds))))
    batch_size = min(batch_size, len(ds))

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(cfg.get("hs_to_pan_num_workers", 0)),
        pin_memory=bool(cfg.get("hs_to_pan_pin_memory", False)),
    )

    print("[Loader]")
    print("num samples =", len(ds))
    print("batch size  =", batch_size)
    print("num batches =", len(loader))

    # Model.
    requested_model_type = cfg.get(
        "hs_to_pan_model", "learned_spectral_response"
    )
    model_type = resolve_hs_to_pan_model_type(requested_model_type)
    if model_type == "learned_spectral_response":
        model_kwargs = {
            "num_bands": int(TRAIN_X.shape[2]),
            "visible_band_indices": visible_band_indices,
            "init_gain": float(cfg.get("hs_to_pan_init_gain", 3.0)),
            "init_bias": float(cfg.get("hs_to_pan_init_bias", 0.0)),
            "learn_gain": bool(cfg.get("hs_to_pan_learn_gain", True)),
            "learn_bias": bool(cfg.get("hs_to_pan_learn_bias", True)),
            "output_activation": str(
                cfg.get("hs_to_pan_output_activation", "none")
            ),
        }
        model = LearnedSpectralResponse(**model_kwargs)
    else:
        model_kwargs = {
            "num_bands": int(TRAIN_X.shape[2]),
            "hidden": int(cfg.get("sapd_hidden", 64)),
            "num_stages": int(cfg.get("sapd_num_stages", 2)),
            "scb_per_stage": int(cfg.get("sapd_scb_per_stage", 2)),
            "num_heads": int(cfg.get("sapd_num_heads", 4)),
            "dropout": float(cfg.get("sapd_dropout", 0.0)),
            "chunk_pixels": int(cfg.get("sapd_chunk_pixels", 1024)),
            "visible_band_indices": visible_band_indices,
            "init_gain": float(cfg.get("hs_to_pan_init_gain", 3.0)),
            "init_bias": float(cfg.get("hs_to_pan_init_bias", 0.0)),
            "learn_gain": bool(cfg.get("hs_to_pan_learn_gain", True)),
            "learn_bias": bool(cfg.get("hs_to_pan_learn_bias", True)),
            "affine_prior": bool(cfg.get("sapd_affine_prior", True)),
        }
        model = SAPDNet(**model_kwargs)
    model = model.to(args.device)
    print(
        f"Requested HS-to-PAN model: {requested_model_type!r}; "
        f"resolved model: {model_type}"
    )

    print("[Model]")
    print(model)

    # Optimizer and loss weights.
    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg["hs_to_pan_lr"]),
        weight_decay=float(cfg.get("hs_to_pan_weight_decay", 0.0)),
    )

    lambda_grad = float(cfg.get("lambda_hs2pan_grad", 0.05))
    lambda_smooth = float(cfg.get("lambda_hs2pan_smooth", 0.01))
    lambda_entropy = float(cfg.get("lambda_hs2pan_entropy", 0.001))
    lambda_laplacian = (
        float(cfg.get("lambda_sapd_laplacian", 1.0))
        if model_type == "sapd_net"
        else 0.0
    )

    print("[Loss weights]")
    print("lambda_hs2pan_grad    =", lambda_grad)
    print("lambda_hs2pan_smooth  =", lambda_smooth)
    print("lambda_hs2pan_entropy =", lambda_entropy)
    print("lambda_sapd_laplacian =", lambda_laplacian)

    rows = []
    num_epochs = int(cfg["hs_to_pan_epochs"])
    print_every = int(cfg.get("hs_to_pan_print_every", 50))

    # Training.
    for ep in range(1, num_epochs + 1):
        model.train()

        sums = {
            "loss": 0.0,
            "pan": 0.0,
            "grad": 0.0,
            "smooth": 0.0,
            "entropy": 0.0,
            "laplacian": 0.0,
            "gain": 0.0,
            "bias": 0.0,
        }

        for x, y in loader:
            x = x.to(args.device, non_blocking=True).float()
            y = y.to(args.device, non_blocking=True).float()

            pred = model(x)

            l_pan = F.l1_loss(pred, y)

            if lambda_grad > 0:
                l_grad = F.l1_loss(
                    sobel_grad_mag(pred),
                    sobel_grad_mag(y),
                )
            else:
                l_grad = torch.zeros((), device=args.device)

            if lambda_laplacian > 0:
                l_laplacian = F.l1_loss(laplacian2d(pred), laplacian2d(y))
            else:
                l_laplacian = torch.zeros((), device=args.device)

            # Regularize active visible bands only.
            if hasattr(model, "get_weights"):
                w_active = get_active_weights_for_regularization(model)
            else:
                w_active = None

            if w_active is not None and w_active.numel() > 1:
                l_smooth = (w_active[1:] - w_active[:-1]).abs().mean()
            else:
                l_smooth = torch.zeros((), device=args.device)

            # A positive coefficient favors a higher-entropy response.
            if w_active is not None:
                l_entropy = (w_active * torch.log(w_active + 1e-8)).sum()
            else:
                l_entropy = torch.zeros((), device=args.device)

            loss = (
                l_pan
                + lambda_grad * l_grad
                + lambda_smooth * l_smooth
                + lambda_entropy * l_entropy
                + lambda_laplacian * l_laplacian
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()

            if cfg.get("hs_to_pan_grad_clip", None) is not None:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=float(cfg["hs_to_pan_grad_clip"]),
                )

            opt.step()

            with torch.no_grad():
                if hasattr(model, "get_gain"):
                    gain_value = float(model.get_gain().detach().cpu())
                else:
                    gain_value = 1.0

                if hasattr(model, "get_bias"):
                    bias_value = float(model.get_bias().detach().cpu())
                else:
                    bias_value = 0.0

            for k, v in [
                ("loss", loss),
                ("pan", l_pan),
                ("grad", l_grad),
                ("smooth", l_smooth),
                ("entropy", l_entropy),
                ("laplacian", l_laplacian),
            ]:
                sums[k] += float(v.detach().item())

            sums["gain"] += gain_value
            sums["bias"] += bias_value

        row = {
            "epoch": ep,
            **{k: v / len(loader) for k, v in sums.items()},
        }

        rows.append(row)

        if ep == 1 or ep % print_every == 0 or ep == num_epochs:
            print(row)

    # Save checkpoint and diagnostics.
    ckpt = {
        "state_dict": model.state_dict(),
        "num_bands": TRAIN_X.shape[2],
        "visible_band_indices": visible_band_indices,
        "model_type": model_type,
        "model_class": type(model).__name__,
        "model_kwargs": model_kwargs,
        "training_target": "LR_PAN",
        "lr_pan_source": "npz",
    }

    ckpt_path = os.path.join(out_dir, "checkpoint.pth")
    torch.save(ckpt, ckpt_path)

    print("[Saved checkpoint]")
    print(ckpt_path)

    save_csv(os.path.join(out_dir, "loss.csv"), rows)

    model.eval()

    with torch.no_grad():
        x = torch.from_numpy(TRAIN_X[:1]).float().to(args.device)
        y = torch.from_numpy(TRAIN_Y[:1]).float().to(args.device)
        pred = model(x)

    save_image(os.path.join(out_dir, "pred.png"), pred[0])
    save_image(os.path.join(out_dir, "target_lr_pan.png"), y[0])

    print("[Saved images]")
    print(os.path.join(out_dir, "pred.png"))
    print(os.path.join(out_dir, "target_lr_pan.png"))

    if hasattr(model, "get_gain") and hasattr(model, "get_bias"):
        print("[Final gain/bias]")
        print("gain =", float(model.get_gain().detach().cpu()))
        print("bias =", float(model.get_bias().detach().cpu()))

    print(f"[Done] HS -> PAN {model_type} training finished.")


if __name__ == "__main__":
    main()
