import argparse
import os
import sys
import math

import torch
import yaml
from torch.utils.data import DataLoader, random_split

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data import SpectralPoolDataset, load_spectral_pool
from src.diffusion import DiffusionWrapper
from src.utils import ensure_dir, save_csv, save_curve, set_seed


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


class DiffusionTrainingModule(torch.nn.Module):
    def __init__(self, diffusion: DiffusionWrapper, sigma_norm: torch.Tensor):
        super().__init__()
        self.diffusion = diffusion
        self.register_buffer("sigma_norm", sigma_norm.float())

    def forward(self, x0, lambda_x0: float, lambda_grad: float, lambda_sam: float):
        b = x0.shape[0]
        t = torch.randint(0, self.diffusion.timesteps, (b,), device=x0.device, dtype=torch.long)
        x_t, target_noise, _, sigma_prepared = self.diffusion.q_sample(x0=x0, t=t, sigma_norm=self.sigma_norm)
        if self.diffusion.condition_on_sigma:
            pred_noise = self.diffusion.model(x_t, t, sigma_prepared)
        else:
            pred_noise = self.diffusion.model(x_t, t, None)
        x0_pred = self.diffusion.predict_x0_from_noise(x_t=x_t, t=t, pred_noise=pred_noise)
        l_noise = torch.nn.functional.mse_loss(pred_noise, target_noise)
        l_x0 = torch.nn.functional.l1_loss(x0_pred, x0)
        l_grad = torch.nn.functional.l1_loss(x0_pred[:, :, 1:] - x0_pred[:, :, :-1], x0[:, :, 1:] - x0[:, :, :-1])
        dot = (x0_pred * x0).sum(dim=2)
        den = torch.linalg.norm(x0_pred, dim=2) * torch.linalg.norm(x0, dim=2) + 1e-8
        l_sam = torch.acos(torch.clamp(dot / den, -1.0 + 1e-6, 1.0 - 1e-6)).mean()
        loss = l_noise + lambda_x0 * l_x0 + lambda_grad * l_grad + lambda_sam * l_sam
        return loss.view(1), l_noise.view(1), l_x0.view(1), l_grad.view(1), l_sam.view(1), x_t, x0_pred


def _cfg_get(cfg, key, default):
    return cfg[key] if key in cfg and cfg[key] is not None else default


def _to_float(cfg, key, default):
    return float(_cfg_get(cfg, key, default))


def _to_int(cfg, key, default):
    return int(_cfg_get(cfg, key, default))


def _to_bool(cfg, key, default):
    return bool(_cfg_get(cfg, key, default))


@torch.no_grad()
def evaluate(train_model, loader, cfg, device):
    train_model.eval()
    acc = {"loss": 0.0, "noise": 0.0, "x0": 0.0, "grad": 0.0, "sam": 0.0}
    n = 0
    last = None
    lambda_x0 = _to_float(cfg, "lambda_x0", 0.05)
    lambda_grad = _to_float(cfg, "lambda_diff_grad", 0.02)
    lambda_sam = _to_float(cfg, "lambda_sam", 0.01)

    for x0 in loader:
        x0 = x0.to(device, non_blocking=True)
        loss, l_noise, l_x0, l_grad, l_sam, x_t, x0_pred = train_model(x0, lambda_x0, lambda_grad, lambda_sam)
        acc["loss"] += float(loss.detach().mean().cpu())
        acc["noise"] += float(l_noise.detach().mean().cpu())
        acc["x0"] += float(l_x0.detach().mean().cpu())
        acc["grad"] += float(l_grad.detach().mean().cpu())
        acc["sam"] += float(l_sam.detach().mean().cpu())
        n += 1
        last = (x0, x_t, x0_pred)

    if n == 0:
        return {k: float("nan") for k in acc}, None

    return {k: v / n for k, v in acc.items()}, last


def save_checkpoint(path, train_model, opt, epoch, cfg, best_val_loss=None):
    base = unwrap_model(train_model).diffusion
    torch.save(
        {
            "epoch": epoch,
            "state_dict": base.state_dict(),
            "optimizer": opt.state_dict(),
            "best_val_loss": best_val_loss,
            "config": cfg,
            "timesteps": cfg["diffusion_timesteps"],
            "condition_on_sigma": cfg["condition_on_sigma"],
            "use_heteroscedastic_noise": cfg["use_heteroscedastic_noise"],
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, "r", encoding="utf-8"))

    seed = _to_int(cfg, "seed", 2026)
    set_seed(seed)

    device = torch.device(args.device)

    # Load spectral pool.
    M_mix, sigma_norm = load_spectral_pool(
        cfg["data_path"]
    )

    if not torch.is_tensor(M_mix):
        M_mix = torch.as_tensor(M_mix).float()

    if not torch.is_tensor(sigma_norm):
        sigma_norm = torch.as_tensor(sigma_norm).float()

    M_mix = M_mix.float()
    sigma_norm = sigma_norm.float().to(device)

    if torch.isnan(M_mix).any() or torch.isinf(M_mix).any():
        raise ValueError("M_mix contains NaN or Inf.")

    if torch.isnan(sigma_norm).any() or torch.isinf(sigma_norm).any():
        raise ValueError("sigma_norm contains NaN or Inf.")

    print("M_mix shape:", tuple(M_mix.shape))
    print("sigma_norm shape:", tuple(sigma_norm.shape))
    print("M_mix min/max:", float(M_mix.min()), float(M_mix.max()))
    print("sigma_norm min/max:", float(sigma_norm.min()), float(sigma_norm.max()))

    out_dir = ensure_dir(os.path.join(cfg["output_dir"], "diffusion"))

    # Dataset split.
    dataset = SpectralPoolDataset(M_mix)

    val_ratio = _to_float(cfg, "diffusion_val_ratio", 0.05)
    val_size = max(1, int(len(dataset) * val_ratio))
    train_size = len(dataset) - val_size

    if train_size <= 0:
        raise ValueError("Training set is empty. Please reduce diffusion_val_ratio.")

    generator = torch.Generator().manual_seed(seed)

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator,
    )

    batch_size = _to_int(cfg, "diffusion_batch_size", 256)
    num_workers = _to_int(cfg, "num_workers", 0)
    pin_memory = device.type == "cuda"

    drop_last = train_size >= batch_size
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    print(f"Train spectra: {train_size}")
    print(f"Val spectra:   {val_size}")
    print(f"Batch size:    {batch_size}")

    # Model.
    diffusion = DiffusionWrapper(
        timesteps=_to_int(cfg, "diffusion_timesteps", 1000),
        condition_on_sigma=_to_bool(cfg, "condition_on_sigma", True),
        use_heteroscedastic_noise=_to_bool(cfg, "use_heteroscedastic_noise", True),
    )
    train_model = DiffusionTrainingModule(diffusion, sigma_norm).to(device)

    use_data_parallel = _to_bool(cfg, "use_data_parallel", True)
    if device.type == "cuda" and torch.cuda.device_count() > 1 and use_data_parallel:
        device_ids = cfg.get("gpu_ids", None)
        if device_ids is not None:
            device_ids = [int(i) for i in device_ids]
        train_model = torch.nn.DataParallel(train_model, device_ids=device_ids)
        print(f"Using DataParallel on {len(train_model.device_ids)} GPUs: {train_model.device_ids}")
    else:
        print(f"Using single device: {device}")

    train_model.train()

    lr = _to_float(cfg, "diffusion_lr", 1e-4)
    weight_decay = _to_float(cfg, "diffusion_weight_decay", 1e-6)

    opt = torch.optim.AdamW(
        train_model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    use_scheduler = _to_bool(cfg, "use_diffusion_scheduler", True)

    if use_scheduler:
        epochs = _to_int(cfg, "diffusion_epochs", 1000)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=epochs,
            eta_min=_to_float(cfg, "diffusion_min_lr", lr * 0.05),
        )
    else:
        scheduler = None

    grad_clip = _to_float(cfg, "diffusion_grad_clip", 1.0)

    rows = []
    best_val_loss = float("inf")

    save_every = _to_int(cfg, "diffusion_save_every", 250)
    curve_every = _to_int(cfg, "diffusion_curve_every", 100)
    print_every = _to_int(cfg, "diffusion_print_every", 100)

    # Training.
    epochs = _to_int(cfg, "diffusion_epochs", 1000)

    for ep in range(1, epochs + 1):
        train_model.train()

        acc = {"loss": 0.0, "noise": 0.0, "x0": 0.0, "grad": 0.0, "sam": 0.0}
        n_train = 0
        last_train = None
        lambda_x0 = _to_float(cfg, "lambda_x0", 0.05)
        lambda_grad = _to_float(cfg, "lambda_diff_grad", 0.02)
        lambda_sam = _to_float(cfg, "lambda_sam", 0.01)

        for x0 in train_loader:
            x0 = x0.to(device, non_blocking=True)

            loss, l_noise, l_x0, l_grad, l_sam, x_t, x0_pred = train_model(x0, lambda_x0, lambda_grad, lambda_sam)
            loss = loss.mean()

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {ep}: {loss.item()}")

            opt.zero_grad(set_to_none=True)
            loss.backward()

            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(train_model.parameters(), grad_clip)

            opt.step()

            acc["loss"] += float(loss.detach().cpu())
            acc["noise"] += float(l_noise.detach().mean().cpu())
            acc["x0"] += float(l_x0.detach().mean().cpu())
            acc["grad"] += float(l_grad.detach().mean().cpu())
            acc["sam"] += float(l_sam.detach().mean().cpu())

            n_train += 1
            last_train = (x0, x_t, x0_pred)

        if scheduler is not None:
            scheduler.step()

        train_logs = {k: v / max(n_train, 1) for k, v in acc.items()}

        # Validation.
        val_logs, last_val = evaluate(
            train_model=train_model,
            loader=val_loader,
            cfg=cfg,
            device=device,
        )

        current_lr = opt.param_groups[0]["lr"]

        row = {
            "epoch": ep,
            "lr": current_lr,
            "train_loss": train_logs["loss"],
            "train_noise": train_logs["noise"],
            "train_x0": train_logs["x0"],
            "train_grad": train_logs["grad"],
            "train_sam": train_logs["sam"],
            "val_loss": val_logs["loss"],
            "val_noise": val_logs["noise"],
            "val_x0": val_logs["x0"],
            "val_grad": val_logs["grad"],
            "val_sam": val_logs["sam"],
        }

        rows.append(row)

        save_csv(os.path.join(out_dir, "loss.csv"), rows)

        if ep == 1 or ep % print_every == 0 or ep == epochs:
            print(row)

        if math.isfinite(val_logs["loss"]) and val_logs["loss"] < best_val_loss:
            best_val_loss = val_logs["loss"]

            save_checkpoint(
                os.path.join(out_dir, "checkpoint_best.pth"),
                train_model=train_model,
                opt=opt,
                epoch=ep,
                cfg=cfg,
                best_val_loss=best_val_loss,
            )

        if ep == 1 or ep % save_every == 0 or ep == epochs:
            save_checkpoint(
                os.path.join(out_dir, "checkpoint_last.pth"),
                train_model=train_model,
                opt=opt,
                epoch=ep,
                cfg=cfg,
                best_val_loss=best_val_loss,
            )

        if ep == 1 or ep % curve_every == 0 or ep == epochs:
            if last_train is not None:
                x0, x_t, x0_pred = last_train

                save_curve(
                    os.path.join(out_dir, f"train_spectra_epoch_{ep}.png"),
                    {
                        "x0": x0[0, 0].detach().cpu(),
                        "xt": x_t[0, 0].detach().cpu(),
                        "x0_pred": x0_pred[0, 0].detach().cpu(),
                    },
                )

            if last_val is not None:
                x0, x_t, x0_pred = last_val

                save_curve(
                    os.path.join(out_dir, f"val_spectra_epoch_{ep}.png"),
                    {
                        "x0": x0[0, 0].detach().cpu(),
                        "xt": x_t[0, 0].detach().cpu(),
                        "x0_pred": x0_pred[0, 0].detach().cpu(),
                    },
                )

    print("Training finished.")
    print("Best val loss:", best_val_loss)
    print("Output dir:", out_dir)


if __name__ == "__main__":
    main()
