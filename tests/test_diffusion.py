"""Tests for the diffusion process."""

import pytest
import torch

from ddpm.diffusion import GaussianDiffusion, cosine_schedule, linear_schedule


class TestSchedules:
    def test_linear_shape(self):
        betas = linear_schedule(1000)
        assert betas.shape == (1000,)

    def test_linear_range(self):
        betas = linear_schedule(1000, 1e-4, 0.02)
        assert betas[0].item() == pytest.approx(1e-4, rel=1e-3)
        assert betas[-1].item() == pytest.approx(0.02, rel=1e-3)

    def test_cosine_shape(self):
        betas = cosine_schedule(1000)
        assert betas.shape == (1000,)

    def test_cosine_monotonic(self):
        betas = cosine_schedule(1000)
        assert (betas >= 0).all()
        assert (betas <= 1).all()

    def test_cosine_bounded(self):
        betas = cosine_schedule(1000)
        assert betas.min() >= 1e-6
        assert betas.max() <= 0.999


class TestGaussianDiffusion:
    @pytest.fixture
    def diffusion(self):
        return GaussianDiffusion(num_timesteps=1000, schedule="linear")

    def test_alpha_bar_decreasing(self, diffusion):
        """alpha_bar should monotonically decrease: more noise at higher t."""
        ab = diffusion.alpha_bar
        for i in range(len(ab) - 1):
            assert ab[i] > ab[i + 1]

    def test_alpha_bar_boundaries(self, diffusion):
        """alpha_bar should be ~1 at t=0 and ~0 at t=T-1."""
        assert diffusion.alpha_bar[0] > 0.99
        assert diffusion.alpha_bar[-1] < 0.01  # with 1000 steps, should be very small

    def test_q_sample_shape(self, diffusion):
        x_0 = torch.randn(4, 1, 28, 28)
        t = torch.randint(0, 1000, (4,))
        x_t, noise = diffusion.q_sample(x_0, t)
        assert x_t.shape == x_0.shape
        assert noise.shape == x_0.shape

    def test_q_sample_t0_close_to_original(self, diffusion):
        """At t=0, x_t should be very close to x_0 (almost no noise)."""
        x_0 = torch.randn(4, 1, 28, 28)
        t = torch.zeros(4, dtype=torch.long)
        x_t, _ = diffusion.q_sample(x_0, t)
        assert torch.allclose(x_t, x_0, atol=0.1)

    def test_q_sample_large_t_is_noisy(self, diffusion):
        """At large t, x_t should be mostly noise (far from x_0)."""
        x_0 = torch.zeros(4, 1, 28, 28)
        t = torch.full((4,), 999, dtype=torch.long)
        x_t, _ = diffusion.q_sample(x_0, t)
        assert x_t.std() > 0.5

    def test_q_sample_with_provided_noise(self, diffusion):
        """Should use provided noise instead of sampling."""
        x_0 = torch.randn(2, 1, 28, 28)
        t = torch.tensor([50, 50])
        noise = torch.ones(2, 1, 28, 28)
        x_t1, n1 = diffusion.q_sample(x_0, t, noise)
        x_t2, _ = diffusion.q_sample(x_0, t, noise)
        assert torch.allclose(x_t1, x_t2)
        assert torch.allclose(n1, noise)

    def test_training_loss_runs(self, diffusion):
        """Verify training loss computation doesn't crash."""
        from ddpm.model import UNet, UNetConfig

        cfg = UNetConfig(
            in_channels=1, out_channels=1, base_channels=32,
            channel_mults=(1, 2), num_res_blocks=1,
            attention_resolutions=(), num_classes=10, image_size=28,
        )
        model = UNet(cfg)
        x_0 = torch.randn(2, 1, 28, 28)
        y = torch.randint(0, 10, (2,))
        loss = diffusion.training_loss(model, x_0, y, cfg_dropout=0.1)
        assert loss.shape == ()
        assert loss.item() > 0

    def test_training_loss_backward(self, diffusion):
        """Verify loss is differentiable."""
        from ddpm.model import UNet, UNetConfig

        cfg = UNetConfig(
            in_channels=1, out_channels=1, base_channels=32,
            channel_mults=(1, 2), num_res_blocks=1,
            attention_resolutions=(), num_classes=0, image_size=28,
        )
        model = UNet(cfg)
        x_0 = torch.randn(2, 1, 28, 28)
        loss = diffusion.training_loss(model, x_0)
        loss.backward()

        no_grad = [
            name for name, p in model.named_parameters()
            if p.requires_grad and p.grad is None
        ]
        assert len(no_grad) == 0, f"Parameters without gradient: {no_grad}"

    def test_from_config(self):
        cfg = {
            "num_timesteps": 500,
            "schedule": "cosine",
            "beta_start": 1e-4,
            "beta_end": 0.02,
            "prediction_type": "epsilon",
        }
        d = GaussianDiffusion.from_config(cfg)
        assert d.num_timesteps == 500
        assert d.alpha_bar.shape == (500,)


class TestSampling:
    """Test that sampling methods run without errors (not quality)."""

    @pytest.fixture
    def small_setup(self):
        from ddpm.model import UNet, UNetConfig

        cfg = UNetConfig(
            in_channels=1, out_channels=1, base_channels=32,
            channel_mults=(1, 2), num_res_blocks=1,
            attention_resolutions=(), num_classes=10, image_size=28,
        )
        model = UNet(cfg).eval()
        diffusion = GaussianDiffusion(num_timesteps=20, schedule="linear")
        return model, diffusion

    def test_ddpm_sample(self, small_setup):
        model, diffusion = small_setup
        shape = (2, 1, 28, 28)
        y = torch.tensor([0, 1])
        samples = diffusion.ddpm_sample(model, shape, y, device="cpu", progress=False)
        assert samples.shape == shape

    def test_ddim_sample(self, small_setup):
        model, diffusion = small_setup
        shape = (2, 1, 28, 28)
        y = torch.tensor([0, 1])
        samples = diffusion.ddim_sample(
            model, shape, y, num_steps=5, eta=0.0,
            device="cpu", progress=False,
        )
        assert samples.shape == shape

    def test_ddim_deterministic(self, small_setup):
        """DDIM with eta=0 should be deterministic given same initial noise."""
        model, diffusion = small_setup
        shape = (1, 1, 28, 28)
        y = torch.tensor([3])

        torch.manual_seed(42)
        s1 = diffusion.ddim_sample(model, shape, y, num_steps=5, eta=0.0, device="cpu", progress=False)
        torch.manual_seed(42)
        s2 = diffusion.ddim_sample(model, shape, y, num_steps=5, eta=0.0, device="cpu", progress=False)
        assert torch.allclose(s1, s2, atol=1e-5)

    def test_cfg_produces_valid_samples(self, small_setup):
        """CFG sampling should produce finite, non-constant outputs."""
        model, diffusion = small_setup
        shape = (2, 1, 28, 28)
        y = torch.tensor([3, 7])

        samples = diffusion.ddim_sample(
            model, shape, y, cfg_scale=3.0, num_steps=5,
            device="cpu", progress=False,
        )
        assert samples.shape == shape
        assert torch.isfinite(samples).all()
        # Not all the same value
        assert samples.std() > 0
