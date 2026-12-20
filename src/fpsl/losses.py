import math

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple


class CutLoss:
    """Contrastive Unpaired Translation (CUT) loss on U-Net self-attention features.

    Computes the PatchNCE loss between source and target feature patches
    (Eq. 3 of the paper), following CDS [Nam et al., 2024]. Inputs are
    (B, N, C) token features of one attention layer; the loss is summed over
    the patch sizes (as in CDS) and the caller sums it over layers.

    References:
        - Park et al., "Contrastive Learning for Unpaired Image-to-Image
          Translation", ECCV 2020.
        - Nam et al., "Contrastive Denoising Score for Text-Guided Latent
          Diffusion Image Editing", CVPR 2024.
    """

    def __init__(
        self,
        n_patches: int = 256,
        patch_sizes: tuple = (1, 2),
        temperature: float = 0.07,
    ):
        self.n_patches = n_patches
        self.patch_sizes = patch_sizes
        self.temperature = temperature

    def _extract_patches(
        self, feat: torch.Tensor, patch_size: int
    ) -> torch.Tensor:
        B, N, C = feat.shape
        H = W = int(np.sqrt(N))
        feat_2d = feat.reshape(B, H, W, C).permute(0, 3, 1, 2)
        if patch_size > 1:
            feat_2d = F.avg_pool2d(feat_2d, kernel_size=patch_size)
        feat_norm = F.normalize(feat_2d, dim=1)
        B, C, Hp, Wp = feat_norm.shape
        return feat_norm.permute(0, 2, 3, 1).reshape(B, Hp * Wp, C)

    def _patch_nce_loss(
        self,
        src_patches: torch.Tensor,
        trg_patches: torch.Tensor,
    ) -> torch.Tensor:
        B, N, C = src_patches.shape
        src_patches = src_patches.detach()
        device = src_patches.device
        loss_fn = torch.nn.CrossEntropyLoss(reduction="none")

        pos = torch.bmm(
            src_patches.view(B * N, 1, C),
            trg_patches.view(B * N, C, 1),
        ).view(B, N)

        neg_logits = torch.bmm(
            src_patches, trg_patches.transpose(1, 2)
        )
        mask = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0)
        neg_logits.masked_fill_(mask, -float("inf"))

        logits = torch.cat([pos.unsqueeze(-1), neg_logits], dim=-1) / self.temperature
        labels = torch.zeros(B * N, dtype=torch.long, device=device)
        return loss_fn(logits.view(B * N, -1), labels).mean()

    def __call__(
        self,
        src_feat: torch.Tensor,
        trg_feat: torch.Tensor,
    ) -> torch.Tensor:
        total = 0.0
        for ps in self.patch_sizes:
            src_patches = self._extract_patches(src_feat, ps)
            trg_patches = self._extract_patches(trg_feat, ps)
            B, N, C = src_patches.shape
            n_sel = min(self.n_patches, N)

            perm = torch.randperm(N, device=src_feat.device)[:n_sel]
            src_sel = src_patches[:, perm, :].reshape(B * n_sel, C)
            trg_sel = trg_patches[:, perm, :].reshape(B * n_sel, C)

            total = total + self._patch_nce_loss(
                src_sel.unsqueeze(0), trg_sel.unsqueeze(0)
            )
        return total


class FourierPhaseSensitiveLoss(torch.nn.Module):
    """FPSL: Fourier Phase-Sensitive Loss for text-guided diffusion editing.

    1. PAD loss: phase loss (Eq. 5) + FBAW-masked low-frequency amplitude
       loss (Eq. 6).
    2. FBAW mask (Eqs. 8-9): spectrum of the edit-energy envelope, with an
       exponential moving average over decode steps (Eq. 10).
    3. PCR (Eq. 11): K-level Fourier pyramid of phase differences.

    The module is stateful: ``ema_mask`` holds the smoothed mask and is
    initialised to the first observed mask. Call :meth:`reset` between images.
    """

    def __init__(
        self,
        lambda_amp: float = 0.3,
        lambda_pcr: float = 0.5,
        n_scales: int = 4,
        low_freq_ratio: float = 0.25,
        fbaw_gamma: float = 5.0,
        fbaw_beta: float = 0.9,
        use_fbaw: bool = True,
        phase_weight: float = 1.0,
    ):
        super().__init__()
        self.use_fbaw = use_fbaw          # False: uniform amplitude weight (ablation)
        self.phase_weight = phase_weight  # scales L_phi inside L_PAD (ablation; 1 = paper)
        self.lambda_amp = lambda_amp
        self.lambda_pcr = lambda_pcr
        self.n_scales = n_scales
        self.low_freq_ratio = low_freq_ratio
        self.fbaw_gamma = fbaw_gamma
        self.fbaw_beta = fbaw_beta
        self.ema_mask: Optional[torch.Tensor] = None

    def reset(self) -> None:
        """Clear the EMA state (call before editing a new image)."""
        self.ema_mask = None

    # -- DFT helpers ------------------------------------------------

    @staticmethod
    def _fft2(x: torch.Tensor) -> torch.Tensor:
        # orthonormal DFT (norm='ortho')
        return torch.fft.fftshift(
            torch.fft.fft2(x, norm="ortho"), dim=(-2, -1)
        )

    @staticmethod
    def _phase(x: torch.Tensor) -> torch.Tensor:
        return torch.angle(x)

    @staticmethod
    def _amplitude(x: torch.Tensor) -> torch.Tensor:
        return x.abs()

    @staticmethod
    def _wrapped_phase_diff(phi_src: torch.Tensor, phi_trg: torch.Tensor) -> torch.Tensor:
        return torch.atan2(
            torch.sin(phi_src - phi_trg),
            torch.cos(phi_src - phi_trg),
        )

    # -- FBAW mask --------------------------------------------------

    def compute_fbaw_mask(self, grad_pixel: torch.Tensor) -> torch.Tensor:
        """W_A of Eqs. (8)-(9) from the pixel-space DDS gradient (B, C, H, W).

        G_freq = |F( mean_{b,c} |grad| )|,
        W_A = 1 - sigmoid(gamma * G_freq / max G_freq)  in [1-sigmoid(gamma), 0.5].
        """
        with torch.no_grad():
            energy = grad_pixel.abs().mean(dim=(0, 1), keepdim=True)  # (1,1,H,W)
            g_freq = self._fft2(energy).abs()
            g_freq = g_freq / (g_freq.max() + 1e-8)
            return 1.0 - torch.sigmoid(self.fbaw_gamma * g_freq)

    def update_ema(self, w_a: torch.Tensor) -> torch.Tensor:
        """Eq. (10): bar_W <- beta * bar_W + (1 - beta) * W_A (init: first mask)."""
        if self.ema_mask is None:
            self.ema_mask = w_a.detach().clone()
        else:
            self.ema_mask = (
                self.fbaw_beta * self.ema_mask + (1.0 - self.fbaw_beta) * w_a
            )
        return self.ema_mask

    # -- Low-frequency mask -----------------------------------------

    def low_freq_radius(self, H: int, W: int) -> int:
        """r = floor(rho * min(H, W) / 2)."""
        return int(math.floor(self.low_freq_ratio * min(H, W) / 2))

    def _low_freq_mask(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        cy, cx = H // 2, W // 2  # DC position after fftshift
        radius = self.low_freq_radius(H, W)
        ys = torch.arange(H, device=device).float() - cy
        xs = torch.arange(W, device=device).float() - cx
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        mask = ((grid_y ** 2 + grid_x ** 2) <= radius ** 2).float()
        return mask.unsqueeze(0).unsqueeze(0)

    # -- PAD loss ---------------------------------------------------

    def pad_loss(
        self,
        x_src: torch.Tensor,
        x_trg: torch.Tensor,
        w_a: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (phase_loss, amp_loss) of Eqs. (5)-(6).

        Phase loss: mean over (c, u, v) of the squared wrapped phase
        difference, divided by pi^2. Amplitude loss: FBAW-weighted
        low-frequency squared amplitude difference.
        """
        B, C, H, W = x_src.shape
        fft_src = self._fft2(x_src)
        fft_trg = self._fft2(x_trg)

        delta = self._wrapped_phase_diff(self._phase(fft_src), self._phase(fft_trg))
        phase_loss = (delta ** 2).mean() / (np.pi ** 2)

        lf_mask = self._low_freq_mask(H, W, x_src.device)
        if w_a is None:
            w_a = torch.ones_like(lf_mask)
        amp_mask = lf_mask * w_a
        amp_diff = (self._amplitude(fft_src) - self._amplitude(fft_trg)) ** 2
        amp_loss = (amp_mask * amp_diff).sum() / (amp_mask.sum() * C + 1e-8)
        return phase_loss, amp_loss

    # -- PCR loss ---------------------------------------------------

    def pcr_loss(self, x_src: torch.Tensor, x_trg: torch.Tensor) -> torch.Tensor:
        """Phase Coherence Regulariser, Eq. (11).

        L_PCR = (1/K) sum_{k=0}^{K-1} w_k * mean[(wrapped dphi_k)^2] / pi^2,
        with w_k = 1/2^k and scale k obtained by 2^k x 2^k average pooling.
        The k = 0 term equals the phase loss.
        """
        total = x_src.new_zeros(())
        for k in range(self.n_scales):
            if k > 0:
                if min(x_src.shape[-2:]) < 2 ** k:
                    break
                src = F.avg_pool2d(x_src, kernel_size=2 ** k, stride=2 ** k)
                trg = F.avg_pool2d(x_trg, kernel_size=2 ** k, stride=2 ** k)
            else:
                src, trg = x_src, x_trg
            delta = self._wrapped_phase_diff(
                self._phase(self._fft2(src)), self._phase(self._fft2(trg))
            )
            total = total + (1.0 / (2 ** k)) * (delta ** 2).mean() / (np.pi ** 2)
        return total / self.n_scales

    # -- Forward ----------------------------------------------------

    def forward(
        self,
        x_src: torch.Tensor,
        x_trg: torch.Tensor,
        grad_pixel: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute L_PAD + lambda_pcr * L_PCR.

        If ``grad_pixel`` (the pixel-space DDS gradient) is given, the FBAW
        mask is computed from it and the EMA is updated before the amplitude
        loss is evaluated; otherwise the current EMA mask (or all-ones) is
        used.
        """
        if self.use_fbaw and grad_pixel is not None:
            self.update_ema(self.compute_fbaw_mask(grad_pixel))
        w_bar = self.ema_mask if self.use_fbaw else None
        phase_loss, amp_loss = self.pad_loss(x_src, x_trg, w_bar)
        pcr = self.pcr_loss(x_src, x_trg)
        pad = self.phase_weight * phase_loss + self.lambda_amp * amp_loss
        total = pad + self.lambda_pcr * pcr
        return {
            "phase_loss": phase_loss,
            "amp_loss": amp_loss,
            "pad_loss": pad,
            "pcr_loss": pcr,
            "total": total,
        }
