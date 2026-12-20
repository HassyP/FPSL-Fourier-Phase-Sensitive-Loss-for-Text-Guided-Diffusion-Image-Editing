import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler

from .config import ModelConfig
from .utils import get_device


def load_stable_diffusion(
    cfg: ModelConfig,
) -> StableDiffusionPipeline:
    device = cfg.device if cfg.device != "auto" else get_device()
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionPipeline.from_pretrained(
        cfg.model_id,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)

    scheduler = DDIMScheduler.from_pretrained(
        cfg.model_id, subfolder="scheduler"
    )
    pipe.scheduler = scheduler
    pipe.set_progress_bar_config(disable=True)
    return pipe
