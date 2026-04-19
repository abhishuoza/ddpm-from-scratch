"""Utility functions for training, visualization, and experiment management."""

from __future__ import annotations

import copy
import logging
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torchvision.utils import make_grid
from PIL import Image
import numpy as np


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> dict:
    """Load a YAML config file."""
    with open(path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# EMA (Exponential Moving Average)
# ---------------------------------------------------------------------------

class EMA:
    """Exponential Moving Average of model parameters.

    Maintains a shadow copy of the model weights that is updated as:
        shadow = decay * shadow + (1 - decay) * model_params

    EMA weights generally produce better samples than raw trained weights
    because they smooth out training noise.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = copy.deepcopy(model)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for s_param, m_param in zip(self.shadow.parameters(), model.parameters()):
            s_param.data.mul_(self.decay).add_(m_param.data, alpha=1 - self.decay)

    def state_dict(self) -> dict:
        return self.shadow.state_dict()

    def load_state_dict(self, state_dict: dict):
        self.shadow.load_state_dict(state_dict)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def save_sample_grid(
    samples: torch.Tensor,
    path: str | Path,
    nrow: int = 8,
):
    """Save a grid of generated samples as PNG.

    Args:
        samples: (B, C, H, W) tensor in [-1, 1].
        path: Output file path.
        nrow: Number of images per row in the grid.
    """
    # Rescale from [-1, 1] to [0, 1]
    samples = (samples.clamp(-1, 1) + 1) / 2

    grid = make_grid(samples, nrow=nrow, padding=2, normalize=False)
    # Convert to PIL
    grid_np = grid.permute(1, 2, 0).cpu().numpy()
    grid_np = (grid_np * 255).clip(0, 255).astype(np.uint8)

    if grid_np.shape[2] == 1:
        grid_np = grid_np[:, :, 0]

    Image.fromarray(grid_np).save(path)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    ema: EMA,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    loss: float,
    config: dict,
):
    """Save a training checkpoint."""
    torch.save({
        "model": model.state_dict(),
        "ema": ema.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "loss": loss,
        "config": config,
    }, path)


def load_checkpoint(path: str | Path, device: torch.device | str = "cpu") -> dict:
    """Load a training checkpoint."""
    return torch.load(path, map_location=device, weights_only=False)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logger(name: str, log_file: str | Path | None = None) -> logging.Logger:
    """Set up a logger with console and optional file output."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_file is not None:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def get_dataset(cfg: dict):
    """Load dataset based on config.

    Returns:
        (train_dataset, num_classes)
    """
    from torchvision import datasets, transforms

    name = cfg["data"]["dataset"].lower()
    img_size = cfg["data"]["image_size"]

    transform_list = [transforms.Resize(img_size)]
    if name == "cifar10":
        transform_list.append(transforms.RandomHorizontalFlip())
    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),  # Scale to [-1, 1]
    ])
    transform = transforms.Compose(transform_list)

    if name == "mnist":
        dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
        num_classes = 10
    elif name == "cifar10":
        dataset = datasets.CIFAR10(root="./data", train=True, download=True, transform=transform)
        num_classes = 10
    elif name == "fashion_mnist":
        dataset = datasets.FashionMNIST(root="./data", train=True, download=True, transform=transform)
        num_classes = 10
    else:
        raise ValueError(f"Unknown dataset: {name}")

    return dataset, num_classes
