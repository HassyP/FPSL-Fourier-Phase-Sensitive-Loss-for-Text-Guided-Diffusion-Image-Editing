from typing import Callable, Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from .attention import install_attention_capture
from .config import FPSLConfig
from .losses import CutLoss, FourierPhaseSensitiveLoss
from .utils import GLOBAL_SEED, decoder_jvp, set_seed


class FPSLPipeline:
    """FPSL editing pipeline.

    Implements Algorithm 1 of the paper: optimises a target latent with plain
    gradient descent on the combined DDS + CUT + FPSL gradient.

    Usage:
        pipe = FPSLPipeline(vae, unet, scheduler, tokenizer, text_encoder)
        edited, losses = pipe.edit(src_image, src_prompt, trg_prompt)
    """

    def __init__(
        self,
        vae,
        unet,
        scheduler,
        tokenizer,
        text_encoder,
        cfg: Optional[FPSLConfig] = None,
        device: str = "cuda",
    ):
        self.vae = vae
        self.unet = unet
        self.scheduler = scheduler
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.device = device
        self.cfg = cfg or FPSLConfig()

        self.fpsl_loss = FourierPhaseSensitiveLoss(
            lambda_amp=self.cfg.lambda_amp,
            lambda_pcr=self.cfg.lambda_pcr,
            n_scales=self.cfg.n_pcr_scales,
            low_freq_ratio=self.cfg.low_freq_ratio,
            fbaw_gamma=self.cfg.fbaw_gamma,
            fbaw_beta=self.cfg.fbaw_beta,
            use_fbaw=self.cfg.use_fbaw,
            phase_weight=self.cfg.phase_weight,
        )
        self.cut_loss = CutLoss(
            n_patches=self.cfg.n_cut_patches,
            patch_sizes=self.cfg.cut_patch_sizes,
            temperature=self.cfg.nce_temperature,
        )
        for module in (self.vae, self.text_encoder):
            module.requires_grad_(False)
        # Freeze the U-Net and capture up-block self-attention features (CUT).
        self.attn_layers = install_attention_capture(self.unet)

    # -- VAE encode / decode ----------------------------------------

    @torch.no_grad()
    def encode(self, img: torch.Tensor) -> torch.Tensor:
        """Encode an image in [0, 1] to the scaled VAE latent mean."""
        dtype = next(self.vae.parameters()).dtype
        z = self.vae.encode((img * 2.0 - 1.0).to(dtype)).latent_dist.mean
        return (z * self.vae.config.scaling_factor).float()

    def _decode_raw(self, z: torch.Tensor) -> torch.Tensor:
        """Differentiable decoder D(z), mapped to [0, 1] without clamping."""
        dtype = next(self.vae.parameters()).dtype
        z_norm = z / self.vae.config.scaling_factor
        img = self.vae.decode(z_norm.to(dtype)).sample
        return img.float() / 2.0 + 0.5

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self._decode_raw(z).clamp(0.0, 1.0)

    # -- Text embeddings --------------------------------------------

    def _get_text_embedding(self, prompt: str) -> torch.Tensor:
        """Return a (2, 77, D) tensor [unconditional, conditional]."""
        def encode(text: str) -> torch.Tensor:
            ids = self.tokenizer(
                [text],
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(self.device)
            return self.text_encoder(ids)[0]

        with torch.no_grad():
            return torch.cat([encode(""), encode(prompt)], dim=0)

    # -- Guided noise prediction ------------------------------------

    def _guided_eps(self, z_t: torch.Tensor, t: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Classifier-free-guided epsilon prediction; ``emb`` = [uncond, cond]."""
        dtype = next(self.unet.parameters()).dtype
        out = self.unet(
            torch.cat([z_t] * 2).to(dtype),
            torch.cat([t] * 2),
            emb.to(dtype),
        ).sample.float()
        e_u, e_c = out.chunk(2)
        return e_u + self.cfg.guidance_scale * (e_c - e_u)

    def _attn_features(self):
        """Conditional-branch output of every captured self-attention layer."""
        return [m.hs[1:2].float() for _, m in self.attn_layers]

    # -- Main editing loop (Algorithm 1) -----------------------------

    def edit(
        self,
        src_image: torch.Tensor,
        src_prompt: str,
        trg_prompt: str,
        seed: int = GLOBAL_SEED,
        step_callback: Optional[Callable] = None,
    ) -> Tuple[torch.Tensor, Dict[str, list]]:
        """Edit ``src_image`` (1, 3, H, W in [0, 1]); return (image, loss history)."""
        cfg = self.cfg
        set_seed(seed)
        self.fpsl_loss.reset()

        src_image = src_image.to(self.device).float()

        # Algorithm 1, lines 1-5
        z_src = self.encode(src_image)
        z_trg = z_src.clone().detach().requires_grad_(True)
        emb_src = self._get_text_embedding(src_prompt)
        emb_trg = self._get_text_embedding(trg_prompt)
        with torch.no_grad():
            x_src_pixel = self._decode_raw(z_src)  # cached source image (spectrum)
        g_fpsl = torch.zeros_like(z_trg)           # cached Fourier gradient

        # Plain gradient descent: z <- z - eta * G
        optimizer = torch.optim.SGD([z_trg], lr=cfg.learning_rate, momentum=0.0)

        history = {"total": [], "dds": [], "cut": [], "fpsl": []}
        fpsl_val = 0.0
        latent_area = z_src.shape[-2] * z_src.shape[-1]

        pbar = tqdm(range(cfg.n_steps), desc="FPSL Edit")
        for step in pbar:
            i = step + 1  # 1-indexed step counter, as in Algorithm 1

            # line 7-9: t ~ U{t_min, ..., t_max} (half-open, t_max excluded), shared noise
            t = torch.randint(cfg.t_min, cfg.t_max, (1,), device=self.device)
            eps = torch.randn_like(z_src)
            z_t_src = self.scheduler.add_noise(z_src, eps, t)
            z_t_trg = self.scheduler.add_noise(z_trg, eps, t)

            # Step 1: DDS gradient; source attention features for Step 2
            with torch.no_grad():
                e_src = self._guided_eps(z_t_src, t, emb_src)
                feats_src = self._attn_features()
            with torch.set_grad_enabled(cfg.lambda_cut > 0):
                e_trg = self._guided_eps(z_t_trg, t, emb_trg)
                feats_trg = self._attn_features()
            grad_dds = (e_trg - e_src).detach()
            dds_loss = cfg.dds_grad_scale * (z_trg * grad_dds).sum() / latent_area

            # Step 2: CUT = sum_l L_NCE(A_l^trg, A_l^src) on attention features
            cut_loss = z_trg.new_zeros(())
            if cfg.lambda_cut > 0:
                for f_s, f_t in zip(feats_src, feats_trg):
                    cut_loss = cut_loss + self.cut_loss(f_s, f_t)

            optimizer.zero_grad(set_to_none=True)
            (dds_loss + cfg.lambda_cut * cut_loss).backward()

            # Step 3: refresh the cached Fourier gradient every delta steps
            if i % cfg.decode_every == 0:
                # grad_x L_DDS = upsample(J_D grad_DDS)
                grad_px = decoder_jvp(self._decode_raw, z_trg, grad_dds)
                if grad_px.shape[-2:] != x_src_pixel.shape[-2:]:
                    grad_px = F.interpolate(
                        grad_px, size=x_src_pixel.shape[-2:],
                        mode="bilinear", align_corners=False,
                    )
                with torch.enable_grad():
                    x_trg_pixel = self._decode_raw(z_trg)
                    out = self.fpsl_loss(x_src_pixel, x_trg_pixel, grad_px)
                    (g_fpsl,) = torch.autograd.grad(out["total"], z_trg)
                g_fpsl = g_fpsl.detach()
                fpsl_val = out["total"].detach().item()

            # Step 4: G = grad DDS + lambda_cut grad CUT + lambda_fpsl G_fpsl
            z_trg.grad.add_(g_fpsl, alpha=cfg.lambda_fpsl)
            optimizer.step()

            if torch.isnan(z_trg).any():
                break

            history["total"].append(
                (dds_loss + cfg.lambda_cut * cut_loss).item() + cfg.lambda_fpsl * fpsl_val
            )
            history["dds"].append(dds_loss.item())
            history["cut"].append(cut_loss.item())
            history["fpsl"].append(fpsl_val)
            pbar.set_postfix({"cut": f"{cut_loss.item():.3f}", "fpsl": f"{fpsl_val:.4f}"})

            if step_callback is not None:
                step_callback(step, self.decode(z_trg))

        return self.decode(z_trg).detach(), history
