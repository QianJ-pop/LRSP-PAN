import argparse
import os
import sys

import torch
import yaml

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data import load_npz_data, load_spectral_pool
from src.diffusion import DiffusionWrapper
from src.hs_to_pan import (
    LearnedSpectralResponse,
    SAPDNet,
    resolve_hs_to_pan_model_type,
)
from src.optimize import optimize_fusion


def _torch_load(path, map_location):
    """Load checkpoints across supported PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))

    # Load data.
    HR, LR, PAN, _ = load_npz_data(cfg["data_path"])
    evaluation_mode = "FR" if HR is None else "RR"

    _, sigma_norm = load_spectral_pool(
        cfg["data_path"]
    )

    print("Loaded data:")
    print("Evaluation mode:", evaluation_mode)
    print("HR shape:", None if HR is None else HR.shape)
    print("LR shape:", LR.shape)
    print("PAN shape:", PAN.shape)
    print("sigma_norm shape:", sigma_norm.shape)

    if LR is None:
        raise ValueError("LR is required for fusion optimization")
    if PAN is None:
        raise ValueError("PAN is required for fusion optimization")
    if HR is None:
        print(
            "Full-resolution mode: optimization will run without HR, "
            "and full-reference metrics will be skipped."
        )

    # Load HS-to-PAN checkpoint.
    hs_ckpt_path = os.path.join(cfg["output_dir"], "hs_to_pan", "checkpoint.pth")
    hs_ckpt = _torch_load(hs_ckpt_path, map_location=args.device)

    print("HS-to-PAN checkpoint metadata:")
    for k, v in hs_ckpt.items():
        if k != "state_dict":
            print(k, "=", v)

    model_type = resolve_hs_to_pan_model_type(
        hs_ckpt.get("model_type", "learned_spectral_response")
    )
    saved_kwargs = dict(hs_ckpt.get("model_kwargs", {}))
    saved_kwargs["num_bands"] = int(hs_ckpt["num_bands"])

    if model_type == "sapd_net":
        # Restore checkpoints created before the affine-prior variant.
        if "base_logits" not in hs_ckpt["state_dict"]:
            saved_kwargs["affine_prior"] = False
        f_pan = SAPDNet(**saved_kwargs).to(args.device)
    else:
        # Restore checkpoints created before model_kwargs was saved.
        saved_kwargs.setdefault(
            "visible_band_indices",
            hs_ckpt.get("visible_band_indices", cfg.get("visible_band_indices")),
        )
        f_pan = LearnedSpectralResponse(**saved_kwargs).to(args.device)

    f_pan.load_state_dict(hs_ckpt["state_dict"], strict=True)

    f_pan.eval()
    for p in f_pan.parameters():
        p.requires_grad_(False)

    print("HS-to-PAN checkpoint loaded successfully.")

    # Load diffusion checkpoint.
    diff_ckpt_path = os.path.join(
        cfg["output_dir"],
        "diffusion",
        "checkpoint_best.pth"
    )

    diff_ckpt = _torch_load(diff_ckpt_path, map_location=args.device)

    diffusion = DiffusionWrapper(
        diff_ckpt["timesteps"],
        diff_ckpt["condition_on_sigma"],
        diff_ckpt["use_heteroscedastic_noise"],
    ).to(args.device)

    diffusion.load_state_dict(diff_ckpt["state_dict"], strict=True)

    diffusion.eval()
    for p in diffusion.parameters():
        p.requires_grad_(False)

    print("Diffusion checkpoint loaded successfully.")

    # Stage 3 optimization.
    optimize_fusion(
        LR,
        PAN,
        sigma_norm,
        f_pan,
        diffusion,
        cfg,
        HR=HR,
        device=args.device,
    )


if __name__ == "__main__":
    main()
