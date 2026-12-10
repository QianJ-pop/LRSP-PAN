import csv
import os
import random
from typing import Dict, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def tensor_stats(name: str, x) -> None:
    if x is None:
        print(f"{name}: None")
        return
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().float()
        print(f"{name}: shape={tuple(arr.shape)} min={arr.min():.6f} max={arr.max():.6f} mean={arr.mean():.6f} std={arr.std():.6f}")
    else:
        arr = np.asarray(x)
        print(f"{name}: shape={arr.shape} min={arr.min():.6f} max={arr.max():.6f} mean={arr.mean():.6f} std={arr.std():.6f}")


def _to_numpy_img(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().float().numpy()
    x = np.asarray(x)
    x = np.squeeze(x)
    if x.ndim == 3:
        x = np.moveaxis(x, 0, -1) if x.shape[0] in (1, 3) else x
    x = np.nan_to_num(x)
    mn, mx = x.min(), x.max()
    if mx > mn:
        x = (x - mn) / (mx - mn)
    return x


def save_image(path: str, image, cmap: str = "gray") -> None:
    ensure_dir(os.path.dirname(path))
    img = _to_numpy_img(image)
    plt.figure(figsize=(5, 5))
    if img.ndim == 2:
        plt.imshow(img, cmap=cmap, vmin=0, vmax=1)
    else:
        plt.imshow(np.clip(img, 0, 1))
    plt.axis("off")
    plt.tight_layout(pad=0)
    plt.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()


def save_curve(path: str, curves: Dict[str, Sequence[float]]) -> None:
    ensure_dir(os.path.dirname(path))
    plt.figure(figsize=(7, 4))
    for name, y in curves.items():
        plt.plot(np.asarray(y), label=name)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def save_csv(path: str, rows: Iterable[Dict]) -> None:
    rows = list(rows)
    ensure_dir(os.path.dirname(path))
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


class SimpleLogger:
    def __init__(self, path: str):
        ensure_dir(os.path.dirname(path))
        self.path = path

    def log(self, msg: str) -> None:
        print(msg)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
