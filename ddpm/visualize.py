"""
Visualization utilities for analysis and README figures.

Generates:
  - Noise schedule comparison (linear vs cosine)
  - Forward diffusion process visualization
  - Training loss curves
  - Sampling process visualization (denoising steps)

Usage:
    python -m ddpm.visualize schedules --output figures/schedules.png
    python -m ddpm.visualize forward --config configs/mnist.yaml --output figures/forward.png
    python -m ddpm.visualize loss --log outputs/mnist/loss_history.json --output figures/loss.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from ddpm.diffusion import GaussianDiffusion, cosine_schedule, linear_schedule


plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.3,
})


def plot_schedules(output: str = "figures/schedules.png"):
    """Compare linear and cosine noise schedules.

    Shows beta_t, alpha_bar_t, and sqrt(alpha_bar_t) for both schedules.
    """
    T = 1000
    betas_lin = linear_schedule(T).numpy()
    betas_cos = cosine_schedule(T).numpy()

    alphas_lin = 1 - betas_lin
    alphas_cos = 1 - betas_cos
    abar_lin = np.cumprod(alphas_lin)
    abar_cos = np.cumprod(alphas_cos)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    t = np.arange(T)

    # Beta schedule
    axes[0].plot(t, betas_lin, label="Linear", alpha=0.8)
    axes[0].plot(t, betas_cos, label="Cosine", alpha=0.8)
    axes[0].set_title(r"Noise Schedule $\beta_t$")
    axes[0].set_xlabel("Timestep $t$")
    axes[0].set_ylabel(r"$\beta_t$")
    axes[0].legend()

    # Alpha bar
    axes[1].plot(t, abar_lin, label="Linear", alpha=0.8)
    axes[1].plot(t, abar_cos, label="Cosine", alpha=0.8)
    axes[1].set_title(r"Cumulative Signal $\bar{\alpha}_t$")
    axes[1].set_xlabel("Timestep $t$")
    axes[1].set_ylabel(r"$\bar{\alpha}_t$")
    axes[1].legend()

    # SNR
    snr_lin = abar_lin / (1 - abar_lin + 1e-10)
    snr_cos = abar_cos / (1 - abar_cos + 1e-10)
    axes[2].semilogy(t, snr_lin, label="Linear", alpha=0.8)
    axes[2].semilogy(t, snr_cos, label="Cosine", alpha=0.8)
    axes[2].set_title(r"Signal-to-Noise Ratio $\bar{\alpha}_t / (1 - \bar{\alpha}_t)$")
    axes[2].set_xlabel("Timestep $t$")
    axes[2].set_ylabel("SNR (log scale)")
    axes[2].legend()

    plt.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved schedule comparison to {output}")


def plot_forward_process(config_path: str, output: str = "figures/forward.png"):
    """Visualize the forward diffusion process on a sample image.

    Shows a single image being progressively noised at different timesteps.
    """
    from ddpm.utils import get_dataset, load_config

    cfg = load_config(config_path)
    dataset, _ = get_dataset(cfg)

    diffusion = GaussianDiffusion.from_config(cfg["diffusion"])

    # Get a sample image
    img, label = dataset[0]
    img = img.unsqueeze(0)  # (1, C, H, W)

    timesteps = [0, 50, 100, 200, 400, 600, 800, 999]
    n = len(timesteps)

    fig, axes = plt.subplots(1, n, figsize=(2 * n, 2.5))

    for i, t_val in enumerate(timesteps):
        t = torch.tensor([t_val])
        x_t, _ = diffusion.q_sample(img, t)

        # Convert to displayable
        img_np = (x_t[0].permute(1, 2, 0).numpy() + 1) / 2
        img_np = np.clip(img_np, 0, 1)
        if img_np.shape[2] == 1:
            img_np = img_np[:, :, 0]
            axes[i].imshow(img_np, cmap="gray", vmin=0, vmax=1)
        else:
            axes[i].imshow(img_np)

        axes[i].set_title(f"$t={t_val}$", fontsize=10)
        axes[i].axis("off")

    fig.suptitle("Forward Diffusion Process $q(x_t | x_0)$", fontsize=13, y=1.02)
    plt.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved forward process visualization to {output}")


def plot_loss_curve(log_path: str, output: str = "figures/loss.png"):
    """Plot training loss curve from saved history."""
    with open(log_path) as f:
        history = json.load(f)

    epochs = [h["epoch"] for h in history]
    losses = [h["loss"] for h in history]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, losses, linewidth=1.5, color="#2196F3")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Training Loss")

    # Add smoothed line
    if len(losses) > 10:
        window = min(10, len(losses) // 5)
        smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
        ax.plot(
            epochs[window - 1:], smoothed,
            linewidth=2, color="#F44336", alpha=0.8, label=f"Smoothed (window={window})"
        )
        ax.legend()

    plt.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved loss curve to {output}")


def main():
    parser = argparse.ArgumentParser(description="DDPM Visualizations")
    subparsers = parser.add_subparsers(dest="command")

    # Schedules
    p_sched = subparsers.add_parser("schedules", help="Plot noise schedules")
    p_sched.add_argument("--output", type=str, default="figures/schedules.png")

    # Forward process
    p_fwd = subparsers.add_parser("forward", help="Visualize forward diffusion")
    p_fwd.add_argument("--config", type=str, required=True)
    p_fwd.add_argument("--output", type=str, default="figures/forward.png")

    # Loss curve
    p_loss = subparsers.add_parser("loss", help="Plot training loss")
    p_loss.add_argument("--log", type=str, required=True)
    p_loss.add_argument("--output", type=str, default="figures/loss.png")

    args = parser.parse_args()

    if args.command == "schedules":
        plot_schedules(args.output)
    elif args.command == "forward":
        plot_forward_process(args.config, args.output)
    elif args.command == "loss":
        plot_loss_curve(args.log, args.output)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
