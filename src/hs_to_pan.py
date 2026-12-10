import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .utils import ensure_dir


def resolve_hs_to_pan_model_type(value) -> str:
    """
    Resolve the HS-to-PAN model switch.

    SAPD-Net is opt-in: only the exact value ``sapd_net`` (ignoring case and
    surrounding whitespace) enables it. Every other value falls back to the
    backward-compatible LearnedSpectralResponse.
    """
    if str(value).strip().lower() == "sapd_net":
        return "sapd_net"
    return "learned_spectral_response"


class SAPDSpectralConvBlock(nn.Module):
    """Residual 1D spectral convolution block used by SAPD-Net."""

    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        if channels % groups != 0:
            groups = 4 if channels % 4 == 0 else 1
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class SAPDSpectralAttentionBlock(nn.Module):
    """Self-attention and feed-forward block along the spectral dimension."""

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        groups: int = 8,
        dropout: float = 0.0,
    ):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(
                f"channels={channels} must be divisible by num_heads={num_heads}"
            )
        if channels % groups != 0:
            groups = 4 if channels % 4 == 0 else 1

        self.norm = nn.GroupNorm(groups, channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Linear(channels, channels * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x.transpose(1, 2)
        h = self.norm(x).transpose(1, 2)
        h, _ = self.attn(h, h, h, need_weights=False)
        h = self.ffn(h)
        return (residual + h).transpose(1, 2)


class SAPDNet(nn.Module):
    """
    Spectral-Attention PAN Degradation Network from the LRSP-PAN paper.

    Each spatial pixel is treated as an independent 1D spectral sequence.
    Repeated SCB-SCB-SAB stages extract local and long-range inter-band
    dependencies. Two heads then predict pixel-wise spectral weights A and
    spectral projections V:

        P_hat = sum_c softmax(A)_c * V_c

    No spatial convolution is used, so the learned LR mapping can be applied
    unchanged to an HR-HSI.
    """

    def __init__(
        self,
        num_bands: int,
        hidden: int = 64,
        num_stages: int = 2,
        scb_per_stage: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
        chunk_pixels: int = 1024,
        visible_band_indices=None,
        init_gain: float = 1.0,
        init_bias: float = 0.0,
        learn_gain: bool = True,
        learn_bias: bool = True,
        affine_prior: bool = True,
    ):
        super().__init__()
        self.num_bands = int(num_bands)
        self.hidden = int(hidden)
        self.num_stages = int(num_stages)
        self.scb_per_stage = int(scb_per_stage)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.chunk_pixels = int(chunk_pixels)
        self.affine_prior = bool(affine_prior)
        self.gradient_checkpointing = False

        if self.num_bands <= 0:
            raise ValueError("num_bands must be positive")
        if self.hidden <= 0 or self.num_stages <= 0 or self.scb_per_stage <= 0:
            raise ValueError("hidden, num_stages, and scb_per_stage must be positive")
        if self.chunk_pixels <= 0:
            raise ValueError("chunk_pixels must be positive")

        self.stem = nn.Sequential(
            nn.Conv1d(1, self.hidden, kernel_size=3, padding=1),
            nn.GroupNorm(
                8 if self.hidden % 8 == 0 else (4 if self.hidden % 4 == 0 else 1),
                self.hidden,
            ),
            nn.SiLU(),
        )

        stages = []
        for _ in range(self.num_stages):
            blocks = [
                SAPDSpectralConvBlock(self.hidden)
                for _ in range(self.scb_per_stage)
            ]
            blocks.append(
                SAPDSpectralAttentionBlock(
                    channels=self.hidden,
                    num_heads=self.num_heads,
                    dropout=self.dropout,
                )
            )
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)

        self.weight_head = nn.Conv1d(self.hidden, 1, kernel_size=1)
        self.value_head = nn.Conv1d(self.hidden, 1, kernel_size=1)

        if self.affine_prior:
            if visible_band_indices is None:
                self.visible_band_indices = None
                active_mask = torch.ones(self.num_bands, dtype=torch.bool)
            else:
                self.visible_band_indices = [
                    int(index) for index in visible_band_indices
                ]
                if not self.visible_band_indices:
                    raise ValueError("visible_band_indices cannot be empty")
                if len(set(self.visible_band_indices)) != len(
                    self.visible_band_indices
                ):
                    raise ValueError("visible_band_indices cannot contain duplicates")
                if not all(
                    0 <= index < self.num_bands
                    for index in self.visible_band_indices
                ):
                    raise ValueError(
                        f"visible_band_indices must be in "
                        f"[0, {self.num_bands - 1}]"
                    )
                active_mask = torch.zeros(self.num_bands, dtype=torch.bool)
                active_mask[self.visible_band_indices] = True

            # A global sensor-response prior. The adaptive weight head predicts
            # pixel-wise residual logits around this prior.
            self.base_logits = nn.Parameter(torch.zeros(self.num_bands))
            self.register_buffer(
                "active_band_mask", active_mask, persistent=False
            )

            gain = torch.tensor(float(init_gain), dtype=torch.float32)
            bias = torch.tensor(float(init_bias), dtype=torch.float32)
            if learn_gain:
                self.gain = nn.Parameter(gain)
            else:
                self.register_buffer("gain", gain)
            if learn_bias:
                self.bias = nn.Parameter(bias)
            else:
                self.register_buffer("bias", bias)

            # Start exactly from the affine spectral response. The two heads
            # then learn pixel-adaptive residuals for A and V.
            nn.init.zeros_(self.weight_head.weight)
            nn.init.zeros_(self.weight_head.bias)
            nn.init.zeros_(self.value_head.weight)
            nn.init.zeros_(self.value_head.bias)
        else:
            # Legacy SAPD checkpoints used the two heads without an affine
            # radiometric path or a visible-band mask.
            self.visible_band_indices = None
            self.register_parameter("base_logits", None)
            self.register_buffer("active_band_mask", None, persistent=False)

    def _affine_prior_weights(self, adaptive_logits: torch.Tensor) -> torch.Tensor:
        logits = adaptive_logits + self.base_logits.view(1, 1, -1)
        logits = logits.masked_fill(
            ~self.active_band_mask.view(1, 1, -1),
            torch.finfo(logits.dtype).min,
        )
        return torch.softmax(logits, dim=-1)

    def get_active_weights(self):
        """
        Return the global affine-prior response over active bands.

        Stage 1 uses this response for the same smoothness and entropy
        regularization as LearnedSpectralResponse. Pixel-adaptive residual
        logits remain unconstrained by this global diagnostic.
        """
        if not self.affine_prior:
            return None
        return torch.softmax(self.base_logits[self.active_band_mask], dim=0)

    def get_weights(self):
        """Return the global affine-prior response over all spectral bands."""
        if not self.affine_prior:
            return None
        weights = torch.zeros_like(self.base_logits)
        weights[self.active_band_mask] = self.get_active_weights()
        return weights

    def get_gain(self):
        if self.affine_prior:
            return self.gain
        return self.weight_head.weight.new_tensor(1.0)

    def get_bias(self):
        if self.affine_prior:
            return self.bias
        return self.weight_head.weight.new_tensor(0.0)

    def _forward_spectra(self, spectra: torch.Tensor):
        features = self.stem(spectra)
        for stage in self.stages:
            features = stage(features)
        adaptive_logits = self.weight_head(features)
        adaptive_values = self.value_head(features)
        if self.affine_prior:
            weights = self._affine_prior_weights(adaptive_logits)
            values = self.gain * spectra + self.bias + adaptive_values
        else:
            weights = torch.softmax(adaptive_logits, dim=-1)
            values = adaptive_values
        pan = (weights * values).sum(dim=-1, keepdim=True)
        return pan, weights, values

    def _forward_pan_only(self, spectra: torch.Tensor) -> torch.Tensor:
        pan, _, _ = self._forward_spectra(spectra)
        return pan

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if X.ndim != 5 or X.shape[1] != 1 or X.shape[2] != self.num_bands:
            raise ValueError(
                f"Expected [B,1,{self.num_bands},H,W], got {tuple(X.shape)}"
            )

        b, _, _, h, w = X.shape
        spectra = X[:, 0].permute(0, 2, 3, 1).reshape(-1, 1, self.num_bands)
        outputs = []
        for start in range(0, spectra.shape[0], self.chunk_pixels):
            spectra_chunk = spectra[start:start + self.chunk_pixels]
            if (
                self.gradient_checkpointing
                and torch.is_grad_enabled()
                and spectra_chunk.requires_grad
            ):
                pan = checkpoint(
                    self._forward_pan_only,
                    spectra_chunk,
                    use_reentrant=False,
                )
            else:
                pan = self._forward_pan_only(spectra_chunk)
            outputs.append(pan)
        pan = torch.cat(outputs, dim=0)
        return pan.view(b, h, w, 1).permute(0, 3, 1, 2).unsqueeze(1)


class LearnedSpectralResponse(nn.Module):
    """
    Affine HSI -> PAN spectral response layer.

    输入:
        X: [B, 1, S, H, W]

    输出:
        P_hat: [B, 1, 1, H, W]

    模型形式:
        P_core = sum_b w_b * X_b
        P_hat  = gain * P_core + bias

    约束:
        - w_b >= 0
        - sum_b w_b = 1 over active/visible bands
        - non-visible bands have zero weight

    设计目的:
        该模块只学习可由 HSI 光谱解释的 PAN 低频/辐射响应，
        不学习原始 PAN 的空间高频、噪声或锐化纹理。
    """

    def __init__(
        self,
        num_bands: int,
        visible_band_indices=None,
        init_gain: float = 1.0,
        init_bias: float = 0.0,
        learn_gain: bool = True,
        learn_bias: bool = True,
        output_activation: str = "none",
        hidden: int = None,
        max_alpha: float = None,
    ):
        super().__init__()

        # hidden/max_alpha are accepted for backward compatibility with older
        # checkpoints/scripts, but intentionally unused in the affine model.
        del hidden, max_alpha

        self.num_bands = int(num_bands)
        self.output_activation = str(output_activation).lower()

        if self.output_activation not in {"none", "sigmoid", "clamp"}:
            raise ValueError(
                "output_activation must be one of {'none', 'sigmoid', 'clamp'}, "
                f"got {output_activation!r}"
            )

        if visible_band_indices is None:
            self.visible_band_indices = None
            n_active = self.num_bands
        else:
            self.visible_band_indices = [int(i) for i in visible_band_indices]
            if len(self.visible_band_indices) == 0:
                raise ValueError("visible_band_indices cannot be empty")
            if len(set(self.visible_band_indices)) != len(
                self.visible_band_indices
            ):
                raise ValueError("visible_band_indices cannot contain duplicates")
            if not all(0 <= i < self.num_bands for i in self.visible_band_indices):
                raise ValueError(
                    f"visible_band_indices must be in [0, {self.num_bands - 1}], "
                    f"got {self.visible_band_indices}"
                )
            n_active = len(self.visible_band_indices)

        self.logits = nn.Parameter(torch.zeros(n_active))

        gain = torch.tensor(float(init_gain), dtype=torch.float32)
        bias = torch.tensor(float(init_bias), dtype=torch.float32)

        if learn_gain:
            self.gain = nn.Parameter(gain)
        else:
            self.register_buffer("gain", gain)

        if learn_bias:
            self.bias = nn.Parameter(bias)
        else:
            self.register_buffer("bias", bias)

    def get_active_weights(self) -> torch.Tensor:
        """Return normalized weights over active/visible bands only."""
        return torch.softmax(self.logits, dim=0)

    def get_weights(self) -> torch.Tensor:
        """
        返回长度为 num_bands 的 spectral response 权重。
        若 visible_band_indices 不为空，则非 visible bands 的权重为 0。
        """
        w_active = self.get_active_weights()

        if self.visible_band_indices is None:
            return w_active

        w = torch.zeros(
            self.num_bands,
            device=self.logits.device,
            dtype=self.logits.dtype,
        )
        idx = torch.tensor(self.visible_band_indices, device=self.logits.device)
        w[idx] = w_active
        return w

    def get_gain(self) -> torch.Tensor:
        return self.gain

    def get_bias(self) -> torch.Tensor:
        return self.bias

    def linear_response(self, X: torch.Tensor) -> torch.Tensor:
        """
        受约束线性 HSI -> PAN response.

        输入:
            X: [B, 1, S, H, W]

        输出:
            P_core: [B, 1, 1, H, W]
        """
        assert X.ndim == 5, f"Expected [B,1,S,H,W], got {X.shape}"
        assert X.shape[1] == 1
        assert X.shape[2] == self.num_bands

        w = self.get_weights().view(1, 1, self.num_bands, 1, 1)
        return (X * w).sum(dim=2, keepdim=True)

    def apply_output_activation(self, P: torch.Tensor) -> torch.Tensor:
        if self.output_activation == "none":
            return P
        if self.output_activation == "sigmoid":
            return torch.sigmoid(P)
        if self.output_activation == "clamp":
            return P.clamp(0.0, 1.0)
        raise RuntimeError(f"Unsupported output_activation: {self.output_activation}")

    def forward_components(self, X: torch.Tensor) -> dict:
        """
        Return intermediate components for diagnostics.
        """
        P_core = self.linear_response(X)
        P_linear = self.get_gain() * P_core + self.get_bias()
        P_hat = self.apply_output_activation(P_linear)
        return {
            "P_core": P_core,
            "P_linear": P_linear,
            "P_hat": P_hat,
        }

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        输入:
            X: [B, 1, S, H, W]

        输出:
            P_hat: [B, 1, 1, H, W]
        """
        assert X.ndim == 5 and X.shape[1] == 1 and X.shape[2] == self.num_bands
        return self.forward_components(X)["P_hat"]

    def save_weights_csv_png(self, output_dir: str) -> None:
        ensure_dir(output_dir)

        w = self.get_weights().detach().cpu().numpy()
        w_active = self.get_active_weights().detach().cpu().numpy()
        gain = float(self.get_gain().detach().cpu())
        bias = float(self.get_bias().detach().cpu())

        np.savetxt(os.path.join(output_dir, "weights.csv"), w, delimiter=",")
        np.savetxt(os.path.join(output_dir, "weights_active.csv"), w_active, delimiter=",")

        with open(os.path.join(output_dir, "affine.txt"), "w", encoding="utf-8") as f:
            f.write(f"gain = {gain:.8f}\n")
            f.write(f"bias = {bias:.8f}\n")
            f.write(f"output_activation = {self.output_activation}\n")
            f.write(f"visible_band_indices = {self.visible_band_indices}\n")

        plt.figure(figsize=(8, 3))
        plt.plot(w)
        plt.xlabel("Band")
        plt.ylabel("Weight")
        plt.title(f"Affine spectral response, gain={gain:.4f}, bias={bias:.4f}")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "weights.png"), dpi=150)
        plt.close()
