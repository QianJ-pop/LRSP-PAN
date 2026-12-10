import torch
import torch.nn as nn
import torch.nn.functional as F

from .spectral_unet1d import SpectralDenoiser1D


class DiffusionWrapper(nn.Module):
    """
    Noise-aware spectral diffusion wrapper.

    This version predicts the effective noise:

        effective_noise = sigma_norm * eps

    instead of predicting the normalized standard noise eps.

    Shapes:
        x0:         [B, 1, bands]
        sigma_norm: [bands], [B, bands], or [B, 1, bands]
        x_t:        [B, 1, bands]
        pred_noise: [B, 1, bands]
    """

    def __init__(
        self,
        timesteps: int = 1000,
        condition_on_sigma: bool = True,
        use_heteroscedastic_noise: bool = True,
        beta_start: float = 1e-4,
        beta_end: float = 2e-2,
    ):
        super().__init__()

        self.timesteps = int(timesteps)
        self.condition_on_sigma = condition_on_sigma
        self.use_heteroscedastic_noise = use_heteroscedastic_noise

        self.model = SpectralDenoiser1D(
            condition_on_sigma=True,
            base_channels=96,
            time_dim=128,
            dilations=(1, 2, 4, 8, 1, 2),
            attention_indices=(2, 4),
            num_heads=4,
            dropout=0.05,
        )

        betas = torch.linspace(beta_start, beta_end, self.timesteps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x: torch.Tensor):
        return a[t].view(x.shape[0], 1, 1)

    def _prepare_sigma(
        self,
        sigma_norm: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Convert sigma_norm to [B, 1, bands].
        """

        if sigma_norm is None:
            raise ValueError("sigma_norm is required when use_heteroscedastic_noise=True or condition_on_sigma=True")

        if sigma_norm.ndim == 1:
            sigma_norm = sigma_norm.view(1, 1, -1).expand(x.shape[0], 1, -1)

        elif sigma_norm.ndim == 2:
            sigma_norm = sigma_norm[:, None, :]

            if sigma_norm.shape[0] == 1 and x.shape[0] > 1:
                sigma_norm = sigma_norm.expand(x.shape[0], 1, -1)

        elif sigma_norm.ndim == 3:
            if sigma_norm.shape[0] == 1 and x.shape[0] > 1:
                sigma_norm = sigma_norm.expand(x.shape[0], -1, -1)

        else:
            raise ValueError(
                f"sigma_norm must be 1D, 2D, or 3D, got shape {sigma_norm.shape}"
            )

        if sigma_norm.shape != x.shape:
            raise ValueError(
                f"sigma_norm shape {sigma_norm.shape} must match x shape {x.shape}"
            )

        return sigma_norm

    def q_sample(
        self,
        x0: torch.Tensor,
        t: torch.Tensor,
        sigma_norm: torch.Tensor,
        eps: torch.Tensor = None,
    ):
        """
        Forward diffusion.

        If use_heteroscedastic_noise=True:

            x_t = sqrt_ab * x0 + sqrt_om * (sigma_norm * eps)

        The returned target_noise is the effective noise:

            target_noise = sigma_norm * eps
        """

        if x0.ndim != 3 or x0.shape[1] != 1:
            raise ValueError(f"x0 must have shape [B, 1, bands], got {x0.shape}")

        eps = torch.randn_like(x0) if eps is None else eps

        sqrt_ab = torch.sqrt(self._extract(self.alpha_bars, t, x0))
        sqrt_om = torch.sqrt(1.0 - self._extract(self.alpha_bars, t, x0))

        if self.use_heteroscedastic_noise:
            sigma_norm = self._prepare_sigma(sigma_norm, x0)
            target_noise = sigma_norm * eps
        else:
            sigma_norm = None
            target_noise = eps

        x_t = sqrt_ab * x0 + sqrt_om * target_noise

        return x_t, target_noise, eps, sigma_norm

    def predict_x0_from_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        pred_noise: torch.Tensor,
    ):
        """
        Reconstruct x0 from predicted effective noise.

        x_t = sqrt_ab * x0 + sqrt_om * effective_noise

        Therefore:

        x0 = (x_t - sqrt_om * effective_noise) / sqrt_ab
        """

        sqrt_ab = torch.sqrt(self._extract(self.alpha_bars, t, x_t))
        sqrt_om = torch.sqrt(1.0 - self._extract(self.alpha_bars, t, x_t))

        x0_pred = (x_t - sqrt_om * pred_noise) / (sqrt_ab + 1e-8)

        return x0_pred

    def training_losses(
        self,
        x0: torch.Tensor,
        sigma_norm: torch.Tensor,
        lambda_x0: float = 0.05,
        lambda_grad: float = 0.02,
        lambda_sam: float = 0.01,
    ):
        """
        Training loss.

        Main loss:
            pred_noise should match effective noise = sigma_norm * eps

        Auxiliary losses:
            x0 L1
            spectral gradient L1
            SAM loss
        """

        if x0.ndim != 3 or x0.shape[1] != 1:
            raise ValueError(f"x0 must have shape [B, 1, bands], got {x0.shape}")

        b = x0.shape[0]

        t = torch.randint(
            0,
            self.timesteps,
            (b,),
            device=x0.device,
            dtype=torch.long,
        )

        x_t, target_noise, eps, sigma_norm_prepared = self.q_sample(
            x0=x0,
            t=t,
            sigma_norm=sigma_norm,
        )

        if self.condition_on_sigma:
            pred_noise = self.model(x_t, t, sigma_norm_prepared)
        else:
            pred_noise = self.model(x_t, t, None)

        x0_pred = self.predict_x0_from_noise(
            x_t=x_t,
            t=t,
            pred_noise=pred_noise,
        )

        # 1. Effective noise prediction loss
        l_noise = F.mse_loss(pred_noise, target_noise)

        # 2. Direct x0 reconstruction loss
        l_x0 = F.l1_loss(x0_pred, x0)

        # 3. Spectral gradient consistency loss
        l_grad = F.l1_loss(
            x0_pred[:, :, 1:] - x0_pred[:, :, :-1],
            x0[:, :, 1:] - x0[:, :, :-1],
        )

        # 4. SAM loss
        dot = (x0_pred * x0).sum(dim=2)
        den = (
            torch.linalg.norm(x0_pred, dim=2)
            * torch.linalg.norm(x0, dim=2)
            + 1e-8
        )

        cos = torch.clamp(dot / den, -1.0 + 1e-6, 1.0 - 1e-6)
        l_sam = torch.acos(cos).mean()

        loss = (
            l_noise
            + lambda_x0 * l_x0
            + lambda_grad * l_grad
            + lambda_sam * l_sam
        )

        logs = {
            "loss": float(loss.detach().cpu()),
            "noise": float(l_noise.detach().cpu()),
            "x0": float(l_x0.detach().cpu()),
            "grad": float(l_grad.detach().cpu()),
            "sam": float(l_sam.detach().cpu()),
        }

        return loss, logs, x_t, x0_pred

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        sigma_norm: torch.Tensor = None,
    ):
        if self.condition_on_sigma:
            sigma_norm = self._prepare_sigma(sigma_norm, x_t)
            return self.model(x_t, t, sigma_norm)

        return self.model(x_t, t, None)