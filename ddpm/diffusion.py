"""
Diffusion process: forward noising and reverse denoising.

Implements the math from:
  - DDPM: "Denoising Diffusion Probabilistic Models" (Ho et al., 2020)
  - Improved schedule: "Improved Denoising Diffusion Probabilistic Models" (Nichol & Dhariwal, 2021)
  - DDIM: "Denoising Diffusion Implicit Models" (Song et al., 2020)
  - CFG: "Classifier-Free Diffusion Guidance" (Ho & Salimans, 2022)

Key equations:
  Forward:  q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
  Loss:     L_simple = E_{t, x_0, eps} [ || eps - eps_theta(x_t, t) ||^2 ]
  Reverse:  x_{t-1} = (1/sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1-alpha_bar_t)) * eps_theta) + sigma_t * z
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Noise schedules
# ---------------------------------------------------------------------------

def linear_schedule(num_timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    """Linear beta schedule (Ho et al., 2020)."""
    return torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float64)


def cosine_schedule(num_timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cosine beta schedule (Nichol & Dhariwal, 2021).

    Produces a smoother noise schedule that allocates more capacity to
    low-noise timesteps, generally giving better sample quality.

    f(t) = cos((t/T + s) / (1+s) * pi/2)^2
    alpha_bar_t = f(t) / f(0)
    beta_t = 1 - alpha_bar_t / alpha_bar_{t-1}
    """
    steps = torch.arange(num_timesteps + 1, dtype=torch.float64)
    f = torch.cos(((steps / num_timesteps) + s) / (1 + s) * math.pi / 2) ** 2
    alpha_bar = f / f[0]
    betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
    return torch.clamp(betas, min=1e-6, max=0.999)


# ---------------------------------------------------------------------------
# GaussianDiffusion
# ---------------------------------------------------------------------------

class GaussianDiffusion(nn.Module):
    """Manages the full diffusion process: noising, loss computation, and sampling.

    All schedule tensors are registered as buffers so they automatically move
    to the correct device with the model.
    """

    def __init__(
        self,
        num_timesteps: int = 1000,
        schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        prediction_type: str = "epsilon",
    ):
        super().__init__()
        self.num_timesteps = num_timesteps
        self.prediction_type = prediction_type

        # Compute betas and derived quantities
        if schedule == "linear":
            betas = linear_schedule(num_timesteps, beta_start, beta_end)
        elif schedule == "cosine":
            betas = cosine_schedule(num_timesteps)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")

        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])

        # Register as buffers (float32 for computation)
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", alphas.float())
        self.register_buffer("alpha_bar", alpha_bar.float())
        self.register_buffer("alpha_bar_prev", alpha_bar_prev.float())

        # Pre-compute coefficients used in sampling
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar).float())
        self.register_buffer("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar).float())
        self.register_buffer("sqrt_recip_alpha", torch.sqrt(1.0 / alphas).float())

        # Posterior q(x_{t-1} | x_t, x_0) parameters
        posterior_var = betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
        self.register_buffer("posterior_variance", posterior_var.float())
        self.register_buffer(
            "posterior_log_variance",
            torch.log(torch.clamp(posterior_var, min=1e-20)).float(),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            (betas * torch.sqrt(alpha_bar_prev) / (1.0 - alpha_bar)).float(),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            ((1.0 - alpha_bar_prev) * torch.sqrt(alphas) / (1.0 - alpha_bar)).float(),
        )

    # ---- Forward process (noising) ----

    def q_sample(
        self,
        x_0: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample from q(x_t | x_0) = N(sqrt(alpha_bar_t)*x_0, (1-alpha_bar_t)*I).

        Args:
            x_0: (B, C, H, W) clean images in [-1, 1].
            t: (B,) integer timesteps.
            noise: (B, C, H, W) optional pre-sampled noise.

        Returns:
            (x_t, noise) — noisy image and the noise that was added.
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        sqrt_ab = self._extract(self.sqrt_alpha_bar, t, x_0.shape)
        sqrt_omab = self._extract(self.sqrt_one_minus_alpha_bar, t, x_0.shape)

        x_t = sqrt_ab * x_0 + sqrt_omab * noise
        return x_t, noise

    # ---- Loss ----

    def training_loss(
        self,
        model: nn.Module,
        x_0: torch.Tensor,
        y: torch.Tensor | None = None,
        cfg_dropout: float = 0.0,
    ) -> torch.Tensor:
        """Compute the simplified DDPM training loss.

        L = E_{t, eps} [ || eps - eps_theta(x_t, t, y) ||^2 ]

        For classifier-free guidance, randomly drops labels with probability
        cfg_dropout by replacing them with the null class token.

        Args:
            model: The UNet noise prediction model.
            x_0: (B, C, H, W) clean images.
            y: (B,) class labels (optional).
            cfg_dropout: Probability of dropping class labels for CFG training.

        Returns:
            Scalar MSE loss.
        """
        B = x_0.shape[0]
        t = torch.randint(0, self.num_timesteps, (B,), device=x_0.device)
        noise = torch.randn_like(x_0)
        x_t, _ = self.q_sample(x_0, t, noise)

        # Classifier-free guidance: randomly replace labels with null token
        if y is not None and cfg_dropout > 0:
            null_token = model.cfg.num_classes  # null class = num_classes index
            mask = torch.rand(B, device=x_0.device) < cfg_dropout
            y = y.clone()
            y[mask] = null_token

        pred = model(x_t, t, y)

        if self.prediction_type == "epsilon":
            target = noise
        elif self.prediction_type == "x0":
            target = x_0
        else:
            raise ValueError(f"Unknown prediction_type: {self.prediction_type}")

        return nn.functional.mse_loss(pred, target)

    # ---- Reverse process (sampling) ----

    @torch.no_grad()
    def p_sample(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None = None,
        cfg_scale: float = 1.0,
    ) -> torch.Tensor:
        """One step of reverse diffusion: sample x_{t-1} from p_theta(x_{t-1} | x_t).

        When cfg_scale > 1, applies classifier-free guidance:
          eps_guided = eps_uncond + w * (eps_cond - eps_uncond)

        Args:
            model: UNet noise prediction model.
            x_t: (B, C, H, W) current noisy sample.
            t: (B,) current timestep (all same value).
            y: (B,) class labels for conditional generation.
            cfg_scale: Guidance strength (1.0 = no guidance).

        Returns:
            (B, C, H, W) denoised sample x_{t-1}.
        """
        eps = self._predict_eps(model, x_t, t, y, cfg_scale)

        # Compute posterior mean: mu = (1/sqrt(alpha_t)) * (x_t - beta_t/sqrt(1-alpha_bar_t) * eps)
        sqrt_recip_a = self._extract(self.sqrt_recip_alpha, t, x_t.shape)
        beta = self._extract(self.betas, t, x_t.shape)
        sqrt_omab = self._extract(self.sqrt_one_minus_alpha_bar, t, x_t.shape)
        mean = sqrt_recip_a * (x_t - beta / sqrt_omab * eps)

        if t[0] == 0:
            return mean  # No noise at final step

        log_var = self._extract(self.posterior_log_variance, t, x_t.shape)
        noise = torch.randn_like(x_t)
        return mean + torch.exp(0.5 * log_var) * noise

    @torch.no_grad()
    def ddpm_sample(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        y: torch.Tensor | None = None,
        cfg_scale: float = 1.0,
        device: torch.device | str = "cpu",
        progress: bool = True,
    ) -> torch.Tensor:
        """Full DDPM reverse sampling loop: x_T → x_0.

        Args:
            model: UNet model.
            shape: (B, C, H, W) shape of samples to generate.
            y: (B,) class labels.
            cfg_scale: Classifier-free guidance scale.
            device: Device to generate on.
            progress: Whether to show tqdm progress bar.

        Returns:
            (B, C, H, W) generated samples in [-1, 1].
        """
        from tqdm import tqdm

        x = torch.randn(shape, device=device)
        timesteps = range(self.num_timesteps - 1, -1, -1)

        if progress:
            timesteps = tqdm(timesteps, desc="DDPM sampling", total=self.num_timesteps)

        for t_val in timesteps:
            t = torch.full((shape[0],), t_val, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t, y, cfg_scale)

        return x

    @torch.no_grad()
    def ddim_sample(
        self,
        model: nn.Module,
        shape: tuple[int, ...],
        y: torch.Tensor | None = None,
        cfg_scale: float = 1.0,
        num_steps: int = 50,
        eta: float = 0.0,
        device: torch.device | str = "cpu",
        progress: bool = True,
    ) -> torch.Tensor:
        """DDIM sampling (Song et al., 2020).

        Uses a subsequence of timesteps for faster generation.
        eta=0 gives deterministic (ODE) sampling; eta=1 recovers DDPM.

        Args:
            model: UNet model.
            shape: (B, C, H, W) shape.
            y: (B,) class labels.
            cfg_scale: CFG scale.
            num_steps: Number of DDIM steps (< num_timesteps for speedup).
            eta: Stochasticity parameter. 0=deterministic, 1=DDPM-like.
            device: Device.
            progress: Show progress bar.

        Returns:
            (B, C, H, W) generated samples in [-1, 1].
        """
        from tqdm import tqdm

        # Build a uniform subsequence of timesteps (descending, ending at 0)
        step_size = self.num_timesteps // num_steps
        seq = list(range(0, self.num_timesteps, step_size))
        if seq[-1] != self.num_timesteps - 1:
            seq.append(self.num_timesteps - 1)
        seq = list(reversed(seq))  # descending: [T-1, ..., 0]

        x = torch.randn(shape, device=device)

        pairs = list(zip(seq[:-1], seq[1:]))  # (t_now, t_next)

        if progress:
            pairs = tqdm(pairs, desc=f"DDIM sampling ({num_steps} steps)")

        for t_now, t_next in pairs:
            t = torch.full((shape[0],), t_now, device=device, dtype=torch.long)

            eps = self._predict_eps(model, x, t, y, cfg_scale)

            # DDIM update
            ab_now = self._extract(self.alpha_bar, t, x.shape)
            ab_next = self.alpha_bar[t_next] if t_next > 0 else torch.ones_like(ab_now)

            # Predict x_0
            x0_pred = (x - torch.sqrt(1 - ab_now) * eps) / torch.sqrt(ab_now)
            x0_pred = torch.clamp(x0_pred, -1, 1)

            # Direction pointing to x_t
            sigma = eta * torch.sqrt((1 - ab_next) / (1 - ab_now)) * torch.sqrt(1 - ab_now / ab_next)
            dir_xt = torch.sqrt(torch.clamp(1 - ab_next - sigma**2, min=0)) * eps

            noise = torch.randn_like(x) if t_now > 0 and eta > 0 else torch.zeros_like(x)
            x = torch.sqrt(ab_next) * x0_pred + dir_xt + sigma * noise

        return x

    # ---- Helpers ----

    def _predict_eps(
        self,
        model: nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None,
        cfg_scale: float,
    ) -> torch.Tensor:
        """Predict noise, optionally with classifier-free guidance."""
        if cfg_scale == 1.0 or y is None or not hasattr(model, 'class_embed') or model.class_embed is None:
            return model(x_t, t, y)

        # CFG: run model twice — conditional and unconditional
        null_y = torch.full_like(y, model.cfg.num_classes)  # null class token
        eps_uncond = model(x_t, t, null_y)
        eps_cond = model(x_t, t, y)
        return eps_uncond + cfg_scale * (eps_cond - eps_uncond)

    @staticmethod
    def _extract(coeff: torch.Tensor, t: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        """Extract coefficient at timestep t and reshape for broadcasting."""
        val = coeff.gather(0, t)
        return val.view(-1, *([1] * (len(shape) - 1)))

    @classmethod
    def from_config(cls, cfg: dict) -> "GaussianDiffusion":
        return cls(
            num_timesteps=cfg["num_timesteps"],
            schedule=cfg["schedule"],
            beta_start=cfg.get("beta_start", 1e-4),
            beta_end=cfg.get("beta_end", 0.02),
            prediction_type=cfg.get("prediction_type", "epsilon"),
        )
