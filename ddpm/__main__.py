"""Entry point for `python -m ddpm`."""


def main():
    usage = """
DDPM from Scratch — Denoising Diffusion Probabilistic Models in PyTorch

Usage:
    python -m ddpm.train     --config configs/mnist.yaml     Train a model
    python -m ddpm.sample    --checkpoint <path>              Generate samples
    python -m ddpm.evaluate  --checkpoint <path>              Compute FID score
    python -m ddpm.visualize schedules                        Plot noise schedules
    python -m ddpm.visualize forward --config <path>          Visualize forward process
    python -m ddpm.visualize loss --log <path>                Plot training loss

Examples:
    python -m ddpm.train --config configs/mnist.yaml --device auto
    python -m ddpm.sample --checkpoint outputs/mnist/checkpoint_latest.pt --method ddim
    python -m ddpm.sample --checkpoint outputs/mnist/checkpoint_latest.pt --class_id 7 --cfg_scale 5.0
"""
    print(usage)


if __name__ == "__main__":
    main()
