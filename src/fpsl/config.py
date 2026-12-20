"""Configuration dataclasses.

Every default below is the value stated in the paper (Sections 3.6 and 4):
N = 200, eta = 0.1, t in [50, 950), lambda_cut = 0.5, lambda_fpsl = 1.0,
lambda_amp = 0.3, lambda_pcr = 0.5, gamma = 5, beta = 0.9, rho = 0.25,
K = 4, delta = 10, seed 0.  The classifier-free guidance scale (7.5) and
the DDS gradient scale (2000, divided by the latent area) are inherited from
the HMLF protocol that the paper states it follows.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    """Configuration for the pretrained diffusion model."""
    model_id: str = "runwayml/stable-diffusion-v1-5"
    device: str = "cuda"
    dtype: str = "float16"


@dataclass
class FPSLConfig:
    """Hyperparameters for the FPSL editing pipeline."""
    # Optimisation: plain gradient descent z <- z - eta * G (no momentum)
    n_steps: int = 200
    learning_rate: float = 0.1
    t_min: int = 50
    t_max: int = 950          # t ~ U{t_min, ..., t_max-1}, half-open as in the paper
    guidance_scale: float = 7.5

    # DDS surrogate: (dds_grad_scale / (h*w)) * <z_trg, grad_DDS>  (HMLF protocol)
    dds_grad_scale: float = 2000.0

    # Loss weights
    lambda_cut: float = 0.5
    lambda_fpsl: float = 1.0
    lambda_amp: float = 0.3
    lambda_pcr: float = 0.5

    # FBAW (Frequency-Band Adaptive Weight)
    fbaw_gamma: float = 5.0
    fbaw_beta: float = 0.9    # EMA decay of the mask
    use_fbaw: bool = True     # False: uniform amplitude weight (ablation only)

    # PAD: phase_weight scales L_phi inside L_PAD (1.0 = paper; ablation only)
    phase_weight: float = 1.0
    # PAD: low-frequency radius r = floor(rho * min(H, W) / 2)
    low_freq_ratio: float = 0.25

    # PCR (Phase Coherence Regulariser)
    n_pcr_scales: int = 4

    # CUT (PatchNCE on U-Net self-attention features, as in CDS)
    n_cut_patches: int = 256
    cut_patch_sizes: List[int] = field(default_factory=lambda: [1, 2])
    nce_temperature: float = 0.07

    # Decode interval (delta in the paper)
    decode_every: int = 10


def add_config_args(parser) -> None:
    """Add command-line flags that override :class:`FPSLConfig` defaults."""
    d = FPSLConfig()
    parser.add_argument("--steps", type=int, default=d.n_steps)
    parser.add_argument("--lr", type=float, default=d.learning_rate)
    parser.add_argument("--guidance_scale", type=float, default=d.guidance_scale)
    parser.add_argument("--lambda_cut", type=float, default=d.lambda_cut)
    parser.add_argument("--lambda_fpsl", type=float, default=d.lambda_fpsl)
    parser.add_argument("--lambda_amp", type=float, default=d.lambda_amp)
    parser.add_argument("--lambda_pcr", type=float, default=d.lambda_pcr)
    parser.add_argument("--phase_weight", type=float, default=d.phase_weight,
                        help="scale of L_phi inside L_PAD (ablation; 1 = paper)")
    parser.add_argument("--no_fbaw", action="store_true",
                        help="ablation: uniform amplitude weight W_A = 1")


def config_from_args(args) -> FPSLConfig:
    """Build an :class:`FPSLConfig` from flags added by :func:`add_config_args`."""
    return FPSLConfig(
        n_steps=args.steps, learning_rate=args.lr,
        guidance_scale=args.guidance_scale, lambda_cut=args.lambda_cut,
        lambda_fpsl=args.lambda_fpsl, lambda_amp=args.lambda_amp,
        lambda_pcr=args.lambda_pcr, phase_weight=args.phase_weight,
        use_fbaw=not args.no_fbaw,
    )
