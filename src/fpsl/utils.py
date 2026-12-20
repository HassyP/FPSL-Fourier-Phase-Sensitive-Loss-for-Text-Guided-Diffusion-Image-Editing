import random
import warnings
from typing import Optional

import numpy as np
import torch


GLOBAL_SEED = 0


def set_seed(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer: str = "cuda") -> str:
    """Return ``prefer`` if it is "cpu", else "cuda" when available ("auto" or "cuda")."""
    if prefer == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_image(path: str, size: int = 512) -> torch.Tensor:
    """Load an image as a (3, size, size) float tensor in [0, 1]."""
    from PIL import Image
    from torchvision import transforms

    img = Image.open(path).convert("RGB")
    return transforms.Compose([
        transforms.Resize((size, size),
                          interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
    ])(img)


def save_image(tensor: torch.Tensor, path: str) -> None:
    """Save a (3, H, W) tensor in [0, 1] to ``path``."""
    from torchvision import transforms

    transforms.ToPILImage()(tensor.detach().clamp(0, 1).cpu()).save(path)


def cosine_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return 1.0 - torch.cosine_similarity(a, b, dim=-1)


JVP_FALLBACK_COUNT = {"autograd": 0, "finite_difference": 0}


def decoder_jvp(decode_fn, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Jacobian-vector product J_D(z) v of the decoder ``decode_fn``.

    Primary path: forward-mode autodiff (``torch.func.jvp``) with the SDPA
    "math" backend, whose ops all have forward rules. If that fails, a
    warning is emitted and ``torch.autograd.functional.jvp`` (exact, double
    backward) is tried, and only then a central finite difference. The
    counters in ``JVP_FALLBACK_COUNT`` record fallbacks (tests assert 0).
    """
    z = z.detach()
    v = v.detach().to(z.dtype)
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel(SDPBackend.MATH):
            _, tangent = torch.func.jvp(decode_fn, (z,), (v,))
        return tangent
    except (RuntimeError, NotImplementedError, ImportError) as err:
        warnings.warn(f"torch.func.jvp failed ({err}); using a fallback JVP.")
    try:
        JVP_FALLBACK_COUNT["autograd"] += 1
        return torch.autograd.functional.jvp(decode_fn, z, v)[1].detach()
    except (RuntimeError, NotImplementedError) as err:
        warnings.warn(f"autograd JVP failed ({err}); using finite differences.")
    JVP_FALLBACK_COUNT["finite_difference"] += 1
    with torch.no_grad():
        h = 1e-2 * (z.abs().mean() + 1e-8) / (v.abs().mean() + 1e-8)
        return (decode_fn(z + h * v) - decode_fn(z - h * v)) / (2.0 * h)
