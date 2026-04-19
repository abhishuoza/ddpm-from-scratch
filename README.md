# DDPM from Scratch: Diffusion Models for Image Generation

A from-scratch PyTorch implementation of Denoising Diffusion Probabilistic Models, trained on MNIST with modern extensions: cosine noise schedule (Improved DDPM), DDIM fast sampling, and classifier-free guidance.

DDPM learns to generate images by reversing a gradual noising process. The forward process adds Gaussian noise to an image over T timesteps until it becomes pure noise. A U-Net is trained to predict the noise added at each step, and sampling runs the process backward, starting from pure noise and iteratively denoising to produce a new image. The simplified training loss reduces to MSE between predicted and actual noise at a random timestep, which is well-behaved and stable compared to adversarial or likelihood-based generative objectives.

```
TRAINING:  x_0 --(add noise at random t)--> x_t --[U-Net]--> eps_pred <--MSE--> eps_true
SAMPLING:  x_T ~ N(0, I) --[U-Net]--> eps_pred --(denoise step)--> x_{t-1} --repeat T times--> x_0
```

## Setup

| Component   | Details |
|---|---|
| Model       | U-Net, 15.7M params, GroupNorm + SiLU, self-attention at 7x7 feature maps, sinusoidal time embeddings, learned class embeddings |
| Diffusion   | 200 timesteps, cosine schedule, epsilon parameterization, closed-form forward `q(x_t\|x_0)` for O(1) batch noising |
| Training    | AdamW (lr=2e-4), batch 256, 250 epochs (~58k steps), EMA decay 0.9999, bf16 mixed precision, gradient clipping at 1.0 |
| Sampling    | DDIM 50 steps with eta=0 (deterministic), classifier-free guidance via label dropout p=0.1, guidance scale w=3.0 |
| Hardware    | Single RTX 4060 Laptop (8 GB), ~7 hours wall-clock for the full run |

```bash
pip install -e .
```

## Usage

```bash
make train-mnist                                             # Full 250-epoch run with bf16 AMP
python -m ddpm.sample --checkpoint outputs/mnist_v2/checkpoint_latest.pt --method ddim
python -m ddpm.sample --checkpoint outputs/mnist_v2/checkpoint_latest.pt --class_id 7 --cfg_scale 5.0
python -m ddpm.visualize schedules                           # Compare linear vs cosine
pytest tests/                                                # 29 unit tests
```

## Extensions

Cosine noise schedule (Improved DDPM). The linear schedule from the original paper destroys most of the signal early, wasting capacity on near-pure-noise timesteps. The cosine schedule keeps signal alive longer across timesteps and yields visibly cleaner samples, especially on low-resolution data.

DDIM sampling. DDPM's reverse process is Markovian and requires all T steps at inference. DDIM reformulates it as a non-Markovian process that admits any subset of timesteps, and with eta=0 it becomes a deterministic ODE. The result is near-identical sample quality in 50 steps instead of 1000, a 20x speedup.

Classifier-free guidance. Instead of training a separate classifier, the model is trained to handle both conditional and unconditional generation by randomly dropping class labels with probability 0.1. At inference, the guided prediction is `eps_uncond + w * (eps_cond - eps_uncond)`, where w > 1 trades diversity for fidelity.

## Project Structure

```
├── ddpm/
│   ├── model.py          # U-Net with attention, time + class conditioning
│   ├── diffusion.py      # Forward/reverse process, DDPM and DDIM sampling, CFG
│   ├── train.py          # Training loop with EMA, bf16 AMP, checkpointing
│   ├── sample.py         # Standalone sampling from checkpoints
│   ├── evaluate.py       # FID score computation
│   ├── visualize.py      # Schedule plots, forward-process viz, loss curves
│   └── utils.py          # EMA, dataset loading, logging
├── configs/              # mnist, mnist_v2 (bf16), cifar10, fashion_mnist
├── tests/                # 29 tests covering U-Net and diffusion math
├── tutorial.ipynb        # Interactive walkthrough with math and visualizations
└── README.md
```

## References

1. Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239). NeurIPS.
2. Nichol, A. & Dhariwal, P. (2021). [Improved Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2102.09672). ICML.
3. Song, J., Meng, C., & Ermon, S. (2020). [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502). ICLR.
4. Ho, J. & Salimans, T. (2022). [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
