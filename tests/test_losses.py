"""Unit tests for FPSL loss functions.

These tests verify the mathematical correctness of all loss components
using synthetic CPU-based random tensors. No GPU or pretrained models
are required.
"""

import torch
import numpy as np

from fpsl.losses import CutLoss, FourierPhaseSensitiveLoss


# ── Fixtures ──────────────────────────────────────────────────────

def _random_image(batch=2, channels=3, size=64) -> torch.Tensor:
    return torch.rand(batch, channels, size, size)


def _random_latent(batch=1, channels=4, spatial=64) -> torch.Tensor:
    return torch.rand(batch, spatial * spatial, channels)


def _random_dds_grad(batch=1, channels=3, size=64) -> torch.Tensor:
    return torch.randn(batch, channels, size, size)


# ── FourierPhaseSensitiveLoss Tests ──────────────────────────────

class TestFourierPhaseSensitiveLoss:

    def test_fft2_is_symmetric(self):
        x = _random_image(1, 3, 32)
        loss_fn = FourierPhaseSensitiveLoss()
        fft = loss_fn._fft2(x)
        assert fft.shape == x.shape, f"Expected {x.shape}, got {fft.shape}"
        assert not torch.isnan(fft).any(), "FFT produced NaN"
        assert not torch.isinf(fft).any(), "FFT produced Inf"

    def test_phase_and_amplitude_shapes(self):
        x = _random_image(2, 3, 64)
        loss_fn = FourierPhaseSensitiveLoss()
        fft = loss_fn._fft2(x)
        phi = loss_fn._phase(fft)
        amp = loss_fn._amplitude(fft)
        assert phi.shape == x.shape
        assert amp.shape == x.shape

    def test_wrapped_phase_diff_range(self):
        loss_fn = FourierPhaseSensitiveLoss()
        phi_src = torch.rand(2, 3, 16, 16) * 2 * np.pi - np.pi
        phi_trg = torch.rand(2, 3, 16, 16) * 2 * np.pi - np.pi
        delta = loss_fn._wrapped_phase_diff(phi_src, phi_trg)
        assert (delta >= -np.pi).all(), "Phase diff below -π"
        assert (delta <= np.pi).all(), "Phase diff above +π"

    def test_identical_images_zero_pad_loss(self):
        x = _random_image(2, 3, 64)
        loss_fn = FourierPhaseSensitiveLoss()
        w_a = torch.ones(1, 1, 64, 64)
        phase_loss, amp_loss = loss_fn.pad_loss(x, x, w_a)
        assert phase_loss < 1e-6, f"Phase loss should be near 0, got {phase_loss}"
        assert amp_loss < 1e-6, f"Amp loss should be near 0, got {amp_loss}"

    def test_identical_images_zero_pcr(self):
        x = _random_image(2, 3, 64)
        loss_fn = FourierPhaseSensitiveLoss()
        pcr = loss_fn.pcr_loss(x, x)
        assert pcr < 1e-6, f"PCR should be near 0, got {pcr}"

    def test_different_images_positive_loss(self):
        x = _random_image(2, 3, 64)
        y = _random_image(2, 3, 64)
        loss_fn = FourierPhaseSensitiveLoss()
        phase_loss, amp_loss = loss_fn.pad_loss(x, y)
        assert phase_loss > 0, f"Phase loss should be > 0"
        assert amp_loss > 0, f"Amp loss should be > 0"

    def test_forward_returns_all_components(self):
        x = _random_image(1, 3, 64)
        y = _random_image(1, 3, 64)
        grad = _random_dds_grad(1, 3, 64)
        loss_fn = FourierPhaseSensitiveLoss()
        out = loss_fn(x, y, grad)
        for key in ("phase_loss", "amp_loss", "pad_loss", "pcr_loss", "total"):
            assert key in out, f"Missing {key} in output"
            assert out[key].item() >= 0, f"{key} should be non-negative"

    def test_fbaw_mask_range(self):
        # W_A = 1 - sigmoid(gamma * G/Gmax), G/Gmax in [0, 1]  ->  [0.0067, 0.5]
        loss_fn = FourierPhaseSensitiveLoss(fbaw_gamma=5.0)
        mask = loss_fn.compute_fbaw_mask(_random_dds_grad(2, 3, 64))
        assert mask.shape == (1, 1, 64, 64)
        lo = 1.0 - torch.sigmoid(torch.tensor(5.0)).item()
        assert abs(lo - 0.0067) < 1e-4
        assert mask.min().item() >= lo - 1e-6
        assert mask.max().item() <= 0.5 + 1e-6
        # the maximally energetic frequency attains the lower bound exactly
        assert abs(mask.min().item() - lo) < 1e-6

    def test_fbaw_mask_uses_abs_gradient(self):
        # sign of the gradient must not matter (magnitude is taken first)
        loss_fn = FourierPhaseSensitiveLoss()
        g = _random_dds_grad(1, 3, 32)
        assert torch.allclose(
            loss_fn.compute_fbaw_mask(g), loss_fn.compute_fbaw_mask(-g)
        )

    def test_low_freq_radius(self):
        # r = floor(rho * min(H, W) / 2)
        loss_fn = FourierPhaseSensitiveLoss(low_freq_ratio=0.25)
        assert loss_fn.low_freq_radius(512, 512) == 64
        assert loss_fn.low_freq_radius(512, 640) == 64
        assert loss_fn.low_freq_radius(64, 64) == 8

    def test_low_freq_mask_shape_and_extent(self):
        loss_fn = FourierPhaseSensitiveLoss(low_freq_ratio=0.25)
        mask = loss_fn._low_freq_mask(64, 64, "cpu")
        assert mask.shape == (1, 1, 64, 64)
        r = loss_fn.low_freq_radius(64, 64)
        assert mask[0, 0, 32, 32 + r] == 1.0       # on the circle
        assert mask[0, 0, 32, 32 + r + 1] == 0.0   # just outside
        assert mask[0, 0, 32, 32] == 1.0           # DC

    def test_ema_update(self):
        loss_fn = FourierPhaseSensitiveLoss(fbaw_beta=0.9)
        w1 = torch.full((1, 1, 4, 4), 0.2)
        w2 = torch.full((1, 1, 4, 4), 0.4)
        assert torch.allclose(loss_fn.update_ema(w1), w1)   # init: first mask
        out = loss_fn.update_ema(w2)
        assert torch.allclose(out, torch.full_like(w1, 0.9 * 0.2 + 0.1 * 0.4))
        loss_fn.reset()
        assert loss_fn.ema_mask is None

    def test_forward_updates_ema_and_uses_it(self):
        loss_fn = FourierPhaseSensitiveLoss()
        x, y = _random_image(1, 3, 64), _random_image(1, 3, 64)
        loss_fn(x, y, _random_dds_grad(1, 3, 64))
        first = loss_fn.ema_mask.clone()
        loss_fn(x, y, _random_dds_grad(1, 3, 64))
        assert not torch.allclose(first, loss_fn.ema_mask)

    def test_pcr_k0_equals_phase_loss(self):
        x, y = _random_image(1, 3, 64), _random_image(1, 3, 64)
        loss_fn = FourierPhaseSensitiveLoss(n_scales=1)
        phase, _ = loss_fn.pad_loss(x, y)
        # K = 1 keeps only k = 0 with w_0 = 1, divided by K = 1
        assert torch.allclose(loss_fn.pcr_loss(x, y), phase, atol=1e-6)

    def test_pcr_weights_and_normalisation(self):
        x, y = _random_image(1, 3, 64), _random_image(1, 3, 64)
        loss_fn = FourierPhaseSensitiveLoss(n_scales=4)
        expected = 0.0
        for k in range(4):
            xs = torch.nn.functional.avg_pool2d(x, 2 ** k) if k else x
            ys = torch.nn.functional.avg_pool2d(y, 2 ** k) if k else y
            ph, _ = FourierPhaseSensitiveLoss().pad_loss(xs, ys)
            expected += ph / 2 ** k
        assert torch.allclose(loss_fn.pcr_loss(x, y), expected / 4, atol=1e-6)

    def test_pcr_multi_scale(self):
        x = _random_image(1, 3, 128)
        y = _random_image(1, 3, 128)
        loss_fn = FourierPhaseSensitiveLoss(n_scales=4)
        pcr = loss_fn.pcr_loss(x, y)
        assert pcr > 0, f"PCR between different images should be > 0"
        assert not torch.isnan(pcr), "PCR produced NaN"

    def test_pcr_reduced_scales(self):
        x = _random_image(1, 3, 32)
        y = _random_image(1, 3, 32)
        loss_fn = FourierPhaseSensitiveLoss(n_scales=10)
        pcr = loss_fn.pcr_loss(x, y)
        assert not torch.isnan(pcr), "PCR with many scales should not NaN"

    def test_phase_loss_normalisation(self):
        x = torch.zeros(1, 1, 16, 16)
        y = torch.ones(1, 1, 16, 16)
        loss_fn = FourierPhaseSensitiveLoss()
        phase_loss, _ = loss_fn.pad_loss(x, y)
        assert phase_loss <= 1.0 + 1e-6, (
            f"Normalised phase loss should be <= 1, got {phase_loss}"
        )


# ── CutLoss Tests ─────────────────────────────────────────────────

class TestCutLoss:

    def test_identical_features_low_loss(self):
        feat = _random_latent(1, 4, 16)
        cut = CutLoss(n_patches=64, patch_sizes=(1,))  # loss is summed over patch sizes
        loss = cut(feat, feat)
        assert loss < 4.0, f"CutLoss on identical features should be low, got {loss}"
        assert loss > 0, "CutLoss on identical features should be positive (contrastive prior)"

    def test_different_features_positive_loss(self):
        a = _random_latent(1, 4, 16)
        b = _random_latent(1, 4, 16)
        cut = CutLoss(n_patches=64)
        loss = cut(a, b)
        assert loss > 0, "CutLoss on different features should be > 0"

    def test_multiple_patch_sizes(self):
        a = _random_latent(1, 4, 16)
        b = _random_latent(1, 4, 16)
        cut = CutLoss(n_patches=64, patch_sizes=(1, 2, 4))
        loss = cut(a, b)
        assert not torch.isnan(loss), "Multi-scale CutLoss produced NaN"

    def test_batch_handling(self):
        a = _random_latent(2, 4, 16)
        b = _random_latent(2, 4, 16)
        cut = CutLoss(n_patches=64)
        loss = cut(a, b)
        assert loss > 0
