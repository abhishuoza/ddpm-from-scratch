"""
Training script for DDPM.

Supports:
  - Single GPU and CPU training
  - Exponential Moving Average (EMA)
  - Periodic sample generation and checkpoint saving
  - Classifier-free guidance training (random label dropout)
  - Resuming from checkpoints

Usage:
    python -m ddpm.train --config configs/mnist.yaml
    python -m ddpm.train --config configs/cifar10.yaml --device cuda
    python -m ddpm.train --config configs/mnist.yaml --resume outputs/mnist/checkpoint_latest.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ddpm.diffusion import GaussianDiffusion
from ddpm.model import UNet, UNetConfig
from ddpm.utils import (
    EMA,
    get_dataset,
    load_checkpoint,
    load_config,
    save_checkpoint,
    save_sample_grid,
    setup_logger,
)


def train(cfg: dict, device: str = "auto", resume: str | None = None):
    """Main training loop.

    Args:
        cfg: Full config dict loaded from YAML.
        device: Device string ("auto", "cpu", "cuda", "cuda:0", etc.)
        resume: Path to checkpoint to resume from.
    """
    # --- Setup ---
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "samples").mkdir(exist_ok=True)

    logger = setup_logger("ddpm", out_dir / cfg["output"]["log_file"])
    logger.info(f"Device: {device}")
    logger.info(f"Output: {out_dir}")

    # Save config for reproducibility
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    # Seed
    torch.manual_seed(cfg["training"]["seed"])
    if device != "cpu":
        torch.cuda.manual_seed_all(cfg["training"]["seed"])

    # --- Data ---
    dataset, num_classes = get_dataset(cfg)
    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=(device != "cpu"),
        drop_last=True,
    )
    logger.info(f"Dataset: {cfg['data']['dataset']} ({len(dataset)} samples, {num_classes} classes)")

    # --- Model ---
    model_cfg = UNetConfig.from_dict(cfg["model"])
    model = UNet(model_cfg).to(device)
    logger.info(f"Model parameters: {model.param_count()}")

    # --- Diffusion ---
    diffusion = GaussianDiffusion.from_config(cfg["diffusion"]).to(device)
    logger.info(f"Diffusion: {cfg['diffusion']['num_timesteps']} steps, {cfg['diffusion']['schedule']} schedule")

    # --- Optimizer ---
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )

    # --- EMA ---
    ema = EMA(model, decay=cfg["training"]["ema_decay"])

    # --- Resume ---
    start_epoch = 0
    global_step = 0
    if resume:
        logger.info(f"Resuming from {resume}")
        ckpt = load_checkpoint(resume, device)
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt["global_step"]
        logger.info(f"Resumed at epoch {start_epoch}, step {global_step}")

    # --- Prepare fixed labels for sample generation ---
    num_sample = cfg["training"]["num_sample"]
    sample_shape = (
        num_sample,
        cfg["model"]["in_channels"],
        cfg["data"]["image_size"],
        cfg["data"]["image_size"],
    )
    if model_cfg.num_classes > 0:
        # Generate equal samples per class
        sample_labels = torch.arange(num_classes, device=device).repeat(
            num_sample // num_classes + 1
        )[:num_sample]
    else:
        sample_labels = None

    cfg_dropout = cfg["model"].get("cfg_dropout", 0.0)
    cfg_scale = cfg["sampling"].get("cfg_scale", 1.0)
    grad_clip = cfg["training"].get("grad_clip", 0.0)

    # --- Mixed precision ---
    use_amp = bool(cfg["training"].get("use_amp", False)) and device.startswith("cuda")
    amp_dtype_name = cfg["training"].get("amp_dtype", "bf16")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[amp_dtype_name]
    # bf16 has fp32 dynamic range, so no GradScaler is needed; fp16 would require one.
    if use_amp and amp_dtype is torch.float16:
        raise NotImplementedError("fp16 AMP requires a GradScaler — use bf16 on Ampere+ GPUs.")
    logger.info(f"AMP: {'on (' + amp_dtype_name + ')' if use_amp else 'off'}")

    # --- Training metrics ---
    loss_history = []

    # --- Training loop ---
    logger.info(f"Starting training for {cfg['training']['num_epochs']} epochs")
    for epoch in range(start_epoch, cfg["training"]["num_epochs"]):
        model.train()
        epoch_loss = 0.0
        epoch_start = time.time()
        num_batches = 0

        for batch_idx, (images, labels) in enumerate(loader):
            images = images.to(device)
            labels = labels.to(device) if model_cfg.num_classes > 0 else None

            if use_amp:
                with torch.autocast(device_type="cuda", dtype=amp_dtype):
                    loss = diffusion.training_loss(model, images, labels, cfg_dropout)
            else:
                loss = diffusion.training_loss(model, images, labels, cfg_dropout)

            optimizer.zero_grad()
            loss.backward()

            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            optimizer.step()
            ema.update(model)

            epoch_loss += loss.item()
            num_batches += 1
            global_step += 1

        avg_loss = epoch_loss / max(num_batches, 1)
        elapsed = time.time() - epoch_start
        loss_history.append({"epoch": epoch, "loss": avg_loss, "step": global_step})

        logger.info(
            f"Epoch {epoch:>4d}/{cfg['training']['num_epochs']} | "
            f"Loss: {avg_loss:.6f} | "
            f"Time: {elapsed:.1f}s | "
            f"Step: {global_step}"
        )

        # --- Generate samples ---
        if (epoch + 1) % cfg["training"]["sample_every"] == 0 or epoch == 0:
            logger.info("Generating samples...")
            model.eval()

            method = cfg["sampling"].get("method", "ddpm")
            if method == "ddim":
                samples = diffusion.ddim_sample(
                    ema.shadow, sample_shape, sample_labels,
                    cfg_scale=cfg_scale,
                    num_steps=cfg["sampling"].get("ddim_steps", 50),
                    eta=cfg["sampling"].get("ddim_eta", 0.0),
                    device=device, progress=True,
                )
            else:
                samples = diffusion.ddpm_sample(
                    ema.shadow, sample_shape, sample_labels,
                    cfg_scale=cfg_scale,
                    device=device, progress=True,
                )

            save_sample_grid(
                samples,
                out_dir / "samples" / f"epoch_{epoch:04d}.png",
                nrow=int(num_sample**0.5),
            )
            logger.info(f"Saved samples to {out_dir / 'samples' / f'epoch_{epoch:04d}.png'}")

        # --- Save checkpoint ---
        if (epoch + 1) % cfg["training"]["save_every"] == 0:
            ckpt_path = out_dir / f"checkpoint_epoch_{epoch:04d}.pt"
            save_checkpoint(ckpt_path, model, ema, optimizer, epoch, global_step, avg_loss, cfg)
            logger.info(f"Saved checkpoint: {ckpt_path}")

        # Always save latest
        save_checkpoint(
            out_dir / "checkpoint_latest.pt",
            model, ema, optimizer, epoch, global_step, avg_loss, cfg,
        )

    # --- Save loss history ---
    with open(out_dir / "loss_history.json", "w") as f:
        json.dump(loss_history, f, indent=2)

    logger.info("Training complete!")
    logger.info(f"Final loss: {loss_history[-1]['loss']:.6f}")

    return loss_history


def main():
    parser = argparse.ArgumentParser(description="Train DDPM")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto/cpu/cuda)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg, device=args.device, resume=args.resume)


if __name__ == "__main__":
    main()
