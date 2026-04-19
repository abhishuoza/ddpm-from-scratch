"""
FID (Frechet Inception Distance) evaluation for generated samples.

FID measures the distance between the distribution of generated images and
real images in the feature space of an InceptionV3 network. Lower = better.

Reference: "GANs Trained by a Two Time-Scale Update Rule Converge to a
Local Nash Equilibrium" (Heusel et al., 2017)

Usage:
    python -m ddpm.evaluate --checkpoint outputs/mnist/checkpoint_latest.pt --num_samples 10000
    python -m ddpm.evaluate --checkpoint outputs/cifar10/checkpoint_latest.pt --method ddim --steps 50
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy import linalg
from torch.utils.data import DataLoader
from torchvision import models, transforms

from ddpm.diffusion import GaussianDiffusion
from ddpm.model import UNet, UNetConfig
from ddpm.utils import get_dataset, load_checkpoint


class InceptionFeatureExtractor:
    """Extract features from InceptionV3 for FID computation.

    Uses the pool3 layer (2048-dim) as the feature representation,
    following the standard FID protocol.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
        self.model.fc = torch.nn.Identity()  # Remove final classifier
        self.model.eval()
        self.model.to(device)

        self.preprocess = transforms.Compose([
            transforms.Resize(299),
            transforms.CenterCrop(299),
        ])

    @torch.no_grad()
    def extract(self, images: torch.Tensor) -> np.ndarray:
        """Extract Inception features from a batch of images.

        Args:
            images: (B, C, H, W) images in [-1, 1]. Can be 1-channel or 3-channel.

        Returns:
            (B, 2048) numpy array of features.
        """
        # Convert grayscale to RGB if needed
        if images.shape[1] == 1:
            images = images.repeat(1, 3, 1, 1)

        # Scale to [0, 1] then Inception preprocessing
        images = (images + 1) / 2
        images = torch.stack([self.preprocess(img) for img in images])
        images = images.to(self.device)

        features = self.model(images)
        return features.cpu().numpy()


def compute_fid(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray) -> float:
    """Compute FID between two multivariate Gaussians.

    FID = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1 @ sigma2))
    """
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)

    # Handle numerical instability
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)
    return float(fid)


def compute_statistics(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute mean and covariance of feature vectors."""
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


def evaluate(
    checkpoint_path: str,
    num_samples: int = 10000,
    batch_size: int = 64,
    method: str = "ddim",
    ddim_steps: int = 50,
    cfg_scale: float = 3.0,
    device: str = "auto",
):
    """Compute FID score for a trained model.

    Generates num_samples images and compares their Inception features
    against real training data features.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Device: {device}")
    print(f"Loading checkpoint: {checkpoint_path}")

    ckpt = load_checkpoint(checkpoint_path, device)
    cfg = ckpt["config"]

    # Model
    model_cfg = UNetConfig.from_dict(cfg["model"])
    model = UNet(model_cfg).to(device)
    model.load_state_dict(ckpt["ema"])
    model.eval()

    # Diffusion
    diffusion = GaussianDiffusion.from_config(cfg["diffusion"]).to(device)

    # Inception
    print("Loading InceptionV3...")
    inception = InceptionFeatureExtractor(device)

    # --- Real image features ---
    print("Computing real image statistics...")
    dataset, num_classes = get_dataset(cfg)
    real_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    real_features = []
    n_real = 0
    for images, _ in real_loader:
        if n_real >= num_samples:
            break
        feats = inception.extract(images)
        real_features.append(feats)
        n_real += len(images)
    real_features = np.concatenate(real_features, axis=0)[:num_samples]
    mu_real, sigma_real = compute_statistics(real_features)
    print(f"Real features: {real_features.shape}")

    # --- Generated image features ---
    print(f"Generating {num_samples} samples...")
    gen_features = []
    n_gen = 0

    while n_gen < num_samples:
        remaining = min(batch_size, num_samples - n_gen)
        shape = (
            remaining,
            cfg["model"]["in_channels"],
            cfg["data"]["image_size"],
            cfg["data"]["image_size"],
        )

        if model_cfg.num_classes > 0:
            labels = torch.randint(0, num_classes, (remaining,), device=device)
        else:
            labels = None

        if method == "ddim":
            samples = diffusion.ddim_sample(
                model, shape, labels, cfg_scale=cfg_scale,
                num_steps=ddim_steps, device=device, progress=False,
            )
        else:
            samples = diffusion.ddpm_sample(
                model, shape, labels, cfg_scale=cfg_scale,
                device=device, progress=False,
            )

        feats = inception.extract(samples.cpu())
        gen_features.append(feats)
        n_gen += remaining
        print(f"  Generated {n_gen}/{num_samples}")

    gen_features = np.concatenate(gen_features, axis=0)[:num_samples]
    mu_gen, sigma_gen = compute_statistics(gen_features)
    print(f"Generated features: {gen_features.shape}")

    # --- Compute FID ---
    fid = compute_fid(mu_real, sigma_real, mu_gen, sigma_gen)
    print(f"\n{'='*50}")
    print(f"FID Score: {fid:.2f}")
    print(f"{'='*50}")
    print(f"  Method: {method.upper()}")
    if method == "ddim":
        print(f"  DDIM steps: {ddim_steps}")
    print(f"  CFG scale: {cfg_scale}")
    print(f"  Samples: {num_samples}")

    # Save result
    out_dir = Path(cfg["output"]["dir"])
    result_file = out_dir / "fid_results.txt"
    with open(result_file, "a") as f:
        f.write(f"FID={fid:.2f} | method={method} | steps={ddim_steps} | "
                f"cfg={cfg_scale} | n={num_samples}\n")
    print(f"Result appended to {result_file}")

    return fid


def main():
    parser = argparse.ArgumentParser(description="Evaluate DDPM with FID score")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--method", type=str, default="ddim", choices=["ddpm", "ddim"])
    parser.add_argument("--ddim_steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=3.0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    evaluate(
        checkpoint_path=args.checkpoint,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        method=args.method,
        ddim_steps=args.ddim_steps,
        cfg_scale=args.cfg_scale,
        device=args.device,
    )


if __name__ == "__main__":
    main()
