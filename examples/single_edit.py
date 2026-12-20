"""Single-image FPSL editing example.

Usage:
    python examples/single_edit.py --src path/to/image.png \\
        --src_prompt "a photo of a cat" --trg_prompt "a photo of a dog" \\
        --output edited.png
"""

import argparse
from pathlib import Path

import torch

from fpsl import (FPSLPipeline, get_device, load_image,
                  save_image, set_seed)
from fpsl.config import ModelConfig, add_config_args, config_from_args
from fpsl.models import load_stable_diffusion


def main():
    parser = argparse.ArgumentParser(description="FPSL single-image edit")
    parser.add_argument("--src", type=str, required=True)
    parser.add_argument("--src_prompt", type=str, required=True)
    parser.add_argument("--trg_prompt", type=str, required=True)
    parser.add_argument("--output", type=str, default="edited.png")
    add_config_args(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    set_seed(args.seed)

    model_cfg = ModelConfig(device=device)
    fpsl_cfg = config_from_args(args)

    print(f"Loading Stable Diffusion on {device} ...")
    pipe = load_stable_diffusion(model_cfg)
    fpsl_pipe = FPSLPipeline(
        vae=pipe.vae,
        unet=pipe.unet,
        scheduler=pipe.scheduler,
        tokenizer=pipe.tokenizer,
        text_encoder=pipe.text_encoder,
        cfg=fpsl_cfg,
        device=device,
    )

    print(f"Loading source image: {args.src}")
    src_tensor = load_image(args.src).unsqueeze(0).to(device)

    print(f"Editing: \"{args.src_prompt}\" -> \"{args.trg_prompt}\"")
    edited, losses = fpsl_pipe.edit(
        src_tensor,
        args.src_prompt,
        args.trg_prompt,
        seed=args.seed,
    )

    save_image(edited.squeeze(0), args.output)
    print(f"Saved result to {args.output}")


if __name__ == "__main__":
    main()
