import os

import torch
import torch.nn.functional as F

from .losses import gaussian_blur2d, sobel_grad_mag
from .utils import ensure_dir, save_image


def normalize01(x: torch.Tensor) -> torch.Tensor:
    mn = x.amin(dim=(-2, -1), keepdim=True)
    mx = x.amax(dim=(-2, -1), keepdim=True)
    return (x - mn) / (mx - mn + 1e-8)


def build_pan_reliability(PAN: torch.Tensor, edge_sigmas=(1, 2, 4), edge_weights=(0.3, 0.5, 0.2), cont_kernel=5, struct_gamma=0.7):
    assert PAN.ndim == 5 and PAN.shape[1] == 1 and PAN.shape[2] == 1
    P_base = gaussian_blur2d(PAN, sigma=2.0)
    P_high = PAN - P_base
    grads = []
    for sig in edge_sigmas:
        grads.append(sobel_grad_mag(gaussian_blur2d(P_base, sigma=float(sig))))
    W_grad = normalize01(sum(float(w) * g for w, g in zip(edge_weights, grads)))
    W_cont = normalize01(F.avg_pool2d(W_grad.view(PAN.shape[0], 1, PAN.shape[-2], PAN.shape[-1]), cont_kernel, 1, cont_kernel // 2).view_as(PAN))
    W_grad_cont = W_grad * W_cont
    E_high = F.avg_pool2d((P_high.view(PAN.shape[0], 1, PAN.shape[-2], PAN.shape[-1]) ** 2), 5, 1, 2).view_as(PAN)
    high4 = P_high.view(PAN.shape[0], 1, PAN.shape[-2], PAN.shape[-1])
    high_mean = F.avg_pool2d(high4, 5, 1, 2)
    N_high = F.avg_pool2d((high4 - high_mean).abs(), 5, 1, 2).view_as(PAN)
    W_snr = normalize01(E_high / (E_high + N_high ** 2 + 1e-8))
    W_struct = normalize01(W_grad_cont * W_snr).clamp(0, 1) ** float(struct_gamma)
    return W_struct, {"P": PAN, "P_base": P_base, "P_high": P_high, "W_grad": W_grad, "W_cont": W_cont, "W_snr": W_snr, "W_struct": W_struct}


def save_reliability_maps(output_dir: str, maps: dict, index: int = 0) -> None:
    ensure_dir(output_dir)
    for name, value in maps.items():
        save_image(os.path.join(output_dir, f"{name}.png"), value[index])
