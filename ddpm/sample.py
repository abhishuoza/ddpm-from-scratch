"""
Standalone sampling script — generate images from a trained checkpoint.

Usage:
    python -m ddpm.sample --checkpoint outputs/mnist/checkpoint_latest.pt --num_samples 64
    python -m ddpm.sample --checkpoint outputs/mnist/checkpoint_latest.pt --method ddim --steps 50
    python -m ddpm.sample --checkpoint outputs/cifar10/checkpoint_latest.pt --cfg_scale 5.0 --class_id 3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from ddpm.diffusion import GaussianDiffusion
from ddpm.model import UNet, UNetConfig
from ddpm.utils import load_checkpoint, save_sample_grid


def sample(
    checkpoint_path: str,
    output_path: str = "generated_samples.png",
    num_samples: int = 64,
    method: str = "ddpm",
    ddim_steps: int = 50,
    ddim_eta: float = 0.0,
    cfg_scale: float = 3.0,
    class_id: int | None = None,
    device: str = "auto",
    use_ema: bool = True,
):
    """Generate samples from a trained DDPM checkpoint.

    Args:
        checkpoint_path: Path to saved checkpoint.
        output_path: Where to save the output grid image.
        num_samples: Number of images to generate.
        method: "ddpm" (full 1000 steps) or "ddim" (fast).
        ddim_steps: Number of steps for DDIM.
        ddim_eta: DDIM stochasticity (0=deterministic, 1=DDPM).
        cfg_scale: Classifier-free guidance strength.
        class_id: Generate specific class (None = cycle through all).
        device: Device string.
        use_ema: Whether to use EMA weights (recommended).
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading checkpoint from {checkpoint_path}")
    ckpt = load_checkpoint(checkpoint_path, device)
    cfg = ckpt["config"]

    # Reconstruct model
    model_cfg = UNetConfig.from_dict(cfg["model"])
    model = UNet(model_cfg).to(device)

    if use_ema:
        model.load_state_dict(ckpt["ema"])
        print("Using EMA weights")
    else:
        model.load_state_dict(ckpt["model"])
    model.eval()

    # Reconstruct diffusion
    diffusion = GaussianDiffusion.from_config(cfg["diffusion"]).to(device)

    # Prepare labels
    shape = (
        num_samples,
        cfg["model"]["in_channels"],
        cfg["data"]["image_size"],
        cfg["data"]["image_size"],
    )

    if model_cfg.num_classes > 0:
        if class_id is not None:
            labels = torch.full((num_samples,), class_id, device=device, dtype=torch.long)
            print(f"Generating class {class_id}")
        else:
            labels = torch.arange(model_cfg.num_classes, device=device).repeat(
                num_samples // model_cfg.num_classes + 1
            )[:num_samples]
            print(f"Generating all {model_cfg.num_classes} classes")
    else:
        labels = None
        print("Unconditional generation")

    # Sample
    print(f"Sampling {num_samples} images with {method.upper()}...")
    if method == "ddim":
        samples = diffusion.ddim_sample(
            model, shape, labels,
            cfg_scale=cfg_scale,
            num_steps=ddim_steps,
            eta=ddim_eta,
            device=device,
        )
        print(f"DDIM: {ddim_steps} steps, eta={ddim_eta}, cfg_scale={cfg_scale}")
    else:
        samples = diffusion.ddpm_sample(
            model, shape, labels,
            cfg_scale=cfg_scale,
            device=device,
        )
        print(f"DDPM: {cfg['diffusion']['num_timesteps']} steps, cfg_scale={cfg_scale}")

    # Save
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    save_sample_grid(samples, output_path, nrow=int(num_samples**0.5))
    print(f"Saved {num_samples} samples to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate samples from trained DDPM")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint")
    parser.add_argument("--output", type=str, default="generated_samples.png", help="Output image path")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples")
    parser.add_argument("--method", type=str, default="ddpm", choices=["ddpm", "ddim"])
    parser.add_argument("--ddim_steps", type=int, default=50, help="DDIM steps")
    parser.add_argument("--ddim_eta", type=float, default=0.0, help="DDIM eta")
    parser.add_argument("--cfg_scale", type=float, default=3.0, help="CFG guidance scale")
    parser.add_argument("--class_id", type=int, default=None, help="Class to generate")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no_ema", action="store_true", help="Use raw weights instead of EMA")
    args = parser.parse_args()

    sample(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        num_samples=args.num_samples,
        method=args.method,
        ddim_steps=args.ddim_steps,
        ddim_eta=args.ddim_eta,
        cfg_scale=args.cfg_scale,
        class_id=args.class_id,
        device=args.device,
        use_ema=not args.no_ema,
    )


if __name__ == "__main__":
    main()
