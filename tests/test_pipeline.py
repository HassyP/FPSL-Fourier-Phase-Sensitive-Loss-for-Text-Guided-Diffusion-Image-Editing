"""Tests for the FPSL pipeline configuration and loss computation graph.

These tests verify that the pipeline constructs a valid computation graph
by checking shapes, gradients, and forward pass consistency on synthetic
data (no pretrained model required).
"""

import torch

from fpsl.config import FPSLConfig


class TestFPSLConfig:

    def test_default_values(self):
        cfg = FPSLConfig()
        assert cfg.n_steps == 200
        assert cfg.learning_rate == 0.1
        assert cfg.t_min == 50
        assert cfg.t_max == 950
        assert cfg.lambda_cut == 0.5
        assert cfg.lambda_fpsl == 1.0
        assert cfg.lambda_amp == 0.3
        assert cfg.lambda_pcr == 0.5
        assert cfg.fbaw_gamma == 5.0
        assert cfg.low_freq_ratio == 0.25
        assert cfg.n_pcr_scales == 4
        assert cfg.decode_every == 10
        assert cfg.guidance_scale == 7.5
        assert cfg.fbaw_beta == 0.9
        assert cfg.nce_temperature == 0.07
        assert cfg.n_cut_patches == 256

    def test_custom_values(self):
        cfg = FPSLConfig(n_steps=100, learning_rate=0.05, lambda_cut=0.8)
        assert cfg.n_steps == 100
        assert cfg.learning_rate == 0.05
        assert cfg.lambda_cut == 0.8


class TestOptimiserAndSeed:

    def test_global_seed_is_zero(self):
        from fpsl.utils import GLOBAL_SEED
        assert GLOBAL_SEED == 0

    def test_sgd_step_is_plain_gradient_descent(self):
        # z <- z - eta * G with no momentum and no clipping
        z = torch.nn.Parameter(torch.ones(2, 2))
        opt = torch.optim.SGD([z], lr=0.1, momentum=0.0)
        z.grad = torch.full((2, 2), 30.0)  # large gradient must not be clipped
        opt.step()
        assert torch.allclose(z, torch.full((2, 2), 1.0 - 0.1 * 30.0))

    def test_decoder_jvp_matches_finite_difference(self):
        from fpsl.utils import decoder_jvp
        torch.manual_seed(0)
        dec = torch.nn.Sequential(
            torch.nn.Conv2d(4, 3, 3, padding=1), torch.nn.Tanh(),
            torch.nn.Upsample(scale_factor=2, mode="nearest"),
        )
        z, v = torch.randn(1, 4, 8, 8), torch.randn(1, 4, 8, 8)
        jv = decoder_jvp(dec, z, v)
        assert jv.shape == (1, 3, 16, 16)
        h = 1e-3
        fd = (dec(z + h * v) - dec(z - h * v)) / (2 * h)
        assert torch.allclose(jv, fd, atol=1e-2)


class TestAttentionCapture:

    def test_processor_captures_self_attention_output(self):
        diffusers = __import__("pytest").importorskip("diffusers")
        from diffusers.models.attention_processor import Attention
        from fpsl.attention import SelfAttentionCapture

        attn = Attention(query_dim=16, heads=2, dim_head=8)
        attn.set_processor(SelfAttentionCapture())
        x = torch.randn(2, 9, 16, requires_grad=True)
        out = attn(x)
        assert out.shape == x.shape
        assert attn.hs is out
        out.sum().backward()
        assert x.grad is not None


class _FakeTokenizer:
    model_max_length = 8

    def __call__(self, texts, **kwargs):
        ids = torch.tensor([[hash(t) % 50 for _ in range(8)] for t in texts])
        return type("Tok", (), {"input_ids": ids})()


class _FakeTextEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(50, 32)

    def forward(self, ids):
        return (self.emb(ids),)


class TestPipelineSmoke:
    """End-to-end run of Algorithm 1 with tiny random networks on CPU."""

    def _build(self, **cfg_kwargs):
        pytest = __import__("pytest")
        diffusers = pytest.importorskip("diffusers")
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from fpsl.pipeline import FPSLPipeline

        torch.manual_seed(0)
        unet = UNet2DConditionModel(
            sample_size=16, in_channels=4, out_channels=4, layers_per_block=1,
            block_out_channels=(32, 64),
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            cross_attention_dim=32, attention_head_dim=8,
        )
        vae = AutoencoderKL(
            in_channels=3, out_channels=3, latent_channels=4,
            down_block_types=("DownEncoderBlock2D",) * 2,
            up_block_types=("UpDecoderBlock2D",) * 2,
            block_out_channels=(16, 32), layers_per_block=1, sample_size=32,
            norm_num_groups=8,
        )
        cfg = FPSLConfig(n_steps=4, decode_every=2, n_cut_patches=16,
                         t_min=50, t_max=950, **cfg_kwargs)
        pipe = FPSLPipeline(
            vae=vae, unet=unet, scheduler=DDIMScheduler(),
            tokenizer=_FakeTokenizer(), text_encoder=_FakeTextEncoder(),
            cfg=cfg, device="cpu",
        )
        return pipe

    def test_edit_runs_and_updates_latent(self):
        pipe = self._build()
        assert len(pipe.attn_layers) > 0
        src = torch.rand(1, 3, 32, 32)
        out, hist = pipe.edit(src, "a cat", "a dog", seed=0)
        assert out.shape == (1, 3, 32, 32)
        assert torch.isfinite(out).all()
        assert len(hist["total"]) == 4
        # FPSL is refreshed at steps 2 and 4 and cached in between
        assert hist["fpsl"][0] == 0.0 and hist["fpsl"][1] != 0.0
        assert hist["fpsl"][2] == hist["fpsl"][1]
        assert pipe.fpsl_loss.ema_mask is not None

    def test_edit_is_deterministic_for_fixed_seed(self):
        pipe = self._build()
        src = torch.rand(1, 3, 32, 32)
        a, _ = pipe.edit(src, "a cat", "a dog", seed=0)
        b, _ = pipe.edit(src, "a cat", "a dog", seed=0)
        assert torch.allclose(a, b, atol=1e-5)


class TestDecoderJVPPrimaryPath:

    def test_vae_decoder_uses_forward_mode_jvp_without_fallback(self):
        pytest = __import__("pytest")
        pytest.importorskip("diffusers")
        from diffusers import AutoencoderKL
        from fpsl import utils

        torch.manual_seed(0)
        vae = AutoencoderKL(
            in_channels=3, out_channels=3, latent_channels=4,
            down_block_types=("DownEncoderBlock2D",) * 2,
            up_block_types=("UpDecoderBlock2D",) * 2,
            block_out_channels=(16, 32), layers_per_block=1, sample_size=32,
            norm_num_groups=8,
        ).eval()
        decode = lambda z: vae.decode(z).sample
        z, v = torch.randn(1, 4, 16, 16), torch.randn(1, 4, 16, 16)
        before = dict(utils.JVP_FALLBACK_COUNT)
        jv = utils.decoder_jvp(decode, z, v)
        assert utils.JVP_FALLBACK_COUNT == before, "fallback JVP was used"
        with torch.no_grad():
            h = 1e-2
            fd = (decode(z + h * v) - decode(z - h * v)) / (2 * h)
        assert jv.shape == (1, 3, 32, 32)
        assert torch.allclose(jv, fd, atol=5e-2, rtol=5e-2)
