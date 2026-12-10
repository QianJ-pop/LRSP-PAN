import math
from typing import Sequence

import torch
import torch.nn as nn


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device).float()
        / max(half - 1, 1)
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    if dim % 2 == 1:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)

    return emb


class DilatedResBlock1D(nn.Module):
    def __init__(
        self,
        channels: int,
        time_dim: int,
        dilation: int = 1,
        groups: int = 8,
        dropout: float = 0.05,
    ):
        super().__init__()

        if channels % groups != 0:
            groups = 4 if channels % 4 == 0 else 1

        padding = dilation

        self.norm1 = nn.GroupNorm(groups, channels)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.act = nn.SiLU()

        self.conv1 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
        )

        self.conv2 = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=padding,
            dilation=dilation,
        )

        self.time_proj = nn.Linear(time_dim, channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.time_proj(temb)[:, :, None]
        h = self.conv2(self.dropout(self.act(self.norm2(h))))
        return x + h


class SpectralAttentionBlock(nn.Module):
    """
    沿 bands 维度做 self-attention。
    输入:  [B, C, bands]
    转成:  [B, bands, C]
    输出:  [B, C, bands]
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        groups: int = 8,
        dropout: float = 0.05,
    ):
        super().__init__()

        if channels % groups != 0:
            groups = 4 if channels % 4 == 0 else 1

        if channels % num_heads != 0:
            raise ValueError(
                f"channels={channels} must be divisible by num_heads={num_heads}"
            )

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
        residual = x

        h = self.norm(x)
        h = h.transpose(1, 2)  # [B, bands, C]

        attn_out, _ = self.attn(h, h, h, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(h)

        h = h.transpose(1, 2)  # [B, C, bands]

        return residual + h


class SpectralDenoiser1D(nn.Module):
    """
    Local-global noise-aware spectral denoiser.

    输入:
        x_t:        [B, 1, bands]
        t:          [B]
        sigma_norm: [B, 1, bands] 或 [bands]

    输出:
        pred_noise: [B, 1, bands]

    sigma_norm 使用方式:
        只通过 concat 输入，不使用 FiLM。
    """

    def __init__(
        self,
        condition_on_sigma: bool = True,
        base_channels: int = 96,
        time_dim: int = 128,
        dilations: Sequence[int] = (1, 2, 4, 8, 1, 2),
        attention_indices: Sequence[int] = (2, 4),
        num_heads: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()

        self.condition_on_sigma = condition_on_sigma
        self.time_dim = time_dim

        in_ch = 2 if condition_on_sigma else 1

        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.in_conv = nn.Sequential(
            nn.Conv1d(in_ch, base_channels, kernel_size=5, padding=2),
            nn.SiLU(),
            nn.Conv1d(base_channels, base_channels, kernel_size=3, padding=1),
        )

        blocks = []

        for i, dilation in enumerate(dilations):
            blocks.append(
                DilatedResBlock1D(
                    channels=base_channels,
                    time_dim=time_dim,
                    dilation=dilation,
                    groups=8,
                    dropout=dropout,
                )
            )

            if i in attention_indices:
                blocks.append(
                    SpectralAttentionBlock(
                        channels=base_channels,
                        num_heads=num_heads,
                        groups=8,
                        dropout=dropout,
                    )
                )

        self.blocks = nn.ModuleList(blocks)

        groups = 8 if base_channels % 8 == 0 else 4

        self.out = nn.Sequential(
            nn.GroupNorm(groups, base_channels),
            nn.SiLU(),
            nn.Conv1d(base_channels, base_channels // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(base_channels // 2, 1, kernel_size=3, padding=1),
        )

    def _prepare_sigma(
        self,
        sigma_norm: torch.Tensor,
        x_t: torch.Tensor,
    ) -> torch.Tensor:
        if sigma_norm.ndim == 1:
            sigma_norm = sigma_norm.view(1, 1, -1).expand(x_t.shape[0], 1, -1)
        elif sigma_norm.ndim == 2:
            sigma_norm = sigma_norm[:, None, :]
        elif sigma_norm.ndim == 3:
            pass
        else:
            raise ValueError(
                f"sigma_norm must be 1D, 2D, or 3D, got shape {sigma_norm.shape}"
            )

        if sigma_norm.shape != x_t.shape:
            raise ValueError(
                f"sigma_norm shape {sigma_norm.shape} must match x_t shape {x_t.shape}"
            )

        return sigma_norm

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        sigma_norm: torch.Tensor = None,
    ) -> torch.Tensor:

        if x_t.ndim != 3 or x_t.shape[1] != 1:
            raise ValueError(
                f"x_t must have shape [B, 1, bands], got {x_t.shape}"
            )

        if self.condition_on_sigma:
            if sigma_norm is None:
                raise ValueError("sigma_norm is required when condition_on_sigma=True")

            sigma_norm = self._prepare_sigma(sigma_norm, x_t)
            x = torch.cat([x_t, sigma_norm], dim=1)
        else:
            x = x_t

        temb = timestep_embedding(t, self.time_dim)
        temb = self.time_mlp(temb)

        h = self.in_conv(x)

        for block in self.blocks:
            if isinstance(block, DilatedResBlock1D):
                h = block(h, temb)
            else:
                h = block(h)

        return self.out(h)