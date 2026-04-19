"""Tests for U-Net architecture."""

import pytest
import torch

from ddpm.model import UNet, UNetConfig, sinusoidal_embedding


class TestSinusoidalEmbedding:
    def test_shape(self):
        t = torch.tensor([0, 100, 500, 999])
        emb = sinusoidal_embedding(t, 128)
        assert emb.shape == (4, 128)

    def test_unique_per_timestep(self):
        t = torch.arange(10)
        emb = sinusoidal_embedding(t, 64)
        for i in range(10):
            for j in range(i + 1, 10):
                assert not torch.allclose(emb[i], emb[j])

    def test_deterministic(self):
        t = torch.tensor([42])
        e1 = sinusoidal_embedding(t, 64)
        e2 = sinusoidal_embedding(t, 64)
        assert torch.allclose(e1, e2)


class TestUNet:
    @pytest.fixture
    def mnist_config(self):
        return UNetConfig(
            in_channels=1, out_channels=1, base_channels=32,
            channel_mults=(1, 2), num_res_blocks=1,
            attention_resolutions=(14,),  # 28→14, attention at 14x14
            dropout=0.0, num_classes=10, image_size=28,
        )

    @pytest.fixture
    def cifar_config(self):
        return UNetConfig(
            in_channels=3, out_channels=3, base_channels=32,
            channel_mults=(1, 2, 2), num_res_blocks=1,
            attention_resolutions=(16,),  # 32→16→8, attention at 16x16
            dropout=0.0, num_classes=10, image_size=32,
        )

    def test_output_shape_mnist(self, mnist_config):
        model = UNet(mnist_config)
        x = torch.randn(2, 1, 28, 28)
        t = torch.randint(0, 1000, (2,))
        y = torch.randint(0, 10, (2,))
        out = model(x, t, y)
        assert out.shape == (2, 1, 28, 28)

    def test_output_shape_cifar(self, cifar_config):
        model = UNet(cifar_config)
        x = torch.randn(2, 3, 32, 32)
        t = torch.randint(0, 1000, (2,))
        y = torch.randint(0, 10, (2,))
        out = model(x, t, y)
        assert out.shape == (2, 3, 32, 32)

    def test_unconditional(self):
        cfg = UNetConfig(
            in_channels=1, out_channels=1, base_channels=32,
            channel_mults=(1, 2), num_res_blocks=1,
            attention_resolutions=(), dropout=0.0, num_classes=0,
            image_size=28,
        )
        model = UNet(cfg)
        x = torch.randn(2, 1, 28, 28)
        t = torch.randint(0, 1000, (2,))
        out = model(x, t, None)
        assert out.shape == (2, 1, 28, 28)

    def test_null_class_token(self, mnist_config):
        """Model should handle the null class token (num_classes index)."""
        model = UNet(mnist_config)
        x = torch.randn(2, 1, 28, 28)
        t = torch.randint(0, 1000, (2,))
        y = torch.tensor([10, 10])  # null token for 10-class model
        out = model(x, t, y)
        assert out.shape == (2, 1, 28, 28)

    def test_param_count(self, mnist_config):
        model = UNet(mnist_config)
        count_str = model.param_count()
        assert count_str.endswith("M") or count_str.endswith("K")

    def test_from_config_dict(self):
        d = {
            "in_channels": 1, "out_channels": 1, "base_channels": 32,
            "channel_mults": [1, 2], "num_res_blocks": 1,
            "attention_resolutions": [14], "dropout": 0.0, "num_classes": 10,
            "image_size": 28,
        }
        cfg = UNetConfig.from_dict(d)
        model = UNet(cfg)
        x = torch.randn(1, 1, 28, 28)
        t = torch.tensor([0])
        out = model(x, t)
        assert out.shape == (1, 1, 28, 28)

    def test_gradient_flow(self, mnist_config):
        """Verify gradients flow through the entire model."""
        model = UNet(mnist_config)
        x = torch.randn(1, 1, 28, 28)
        t = torch.tensor([500])
        y = torch.tensor([3])
        out = model(x, t, y)
        loss = out.sum()
        loss.backward()

        no_grad_params = [
            name for name, p in model.named_parameters()
            if p.requires_grad and p.grad is None
        ]
        assert len(no_grad_params) == 0, f"Parameters without gradients: {no_grad_params}"

    def test_no_attention(self):
        """Model should work without any attention blocks."""
        cfg = UNetConfig(
            in_channels=1, out_channels=1, base_channels=32,
            channel_mults=(1, 2), num_res_blocks=1,
            attention_resolutions=(), dropout=0.0, num_classes=0,
            image_size=28,
        )
        model = UNet(cfg)
        x = torch.randn(1, 1, 28, 28)
        t = torch.tensor([100])
        out = model(x, t)
        assert out.shape == (1, 1, 28, 28)

        # Should still have gradient flow
        out.sum().backward()
        no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert len(no_grad) == 0
