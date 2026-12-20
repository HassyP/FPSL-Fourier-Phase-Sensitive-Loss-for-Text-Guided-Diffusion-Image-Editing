"""Batch FPSL editing example.

Usage:
    python examples/batch_edit.py --csv metadata.csv --output_dir ./edits
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from fpsl import (FPSLPipeline, get_device, load_image,
                  save_image, set_seed)
from fpsl.config import ModelConfig, add_config_args, config_from_args
from fpsl.models import load_stable_diffusion


def main():
    parser = argparse.ArgumentParser(description="FPSL batch editing")
    parser.add_argument("--csv", type=str, required=True,
                        help="CSV with columns: image_path, source_prompt, target_prompt")
    parser.add_argument("--output_dir", type=str, default="edits")
    parser.add_argument("--max_images", type=int, default=None)
    add_config_args(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    df = pd.read_csv(args.csv)
    if args.max_images:
        df = df.iloc[:args.max_images]

    for idx, row in df.iterrows():
        print(f"[{idx+1}/{len(df)}] Processing {row['image_path']}")
        src_tensor = load_image(row["image_path"]).unsqueeze(0).to(device)
        edited, _ = fpsl_pipe.edit(
            src_tensor,
            row["source_prompt"],
            row["target_prompt"],
            seed=args.seed,
        )
        out_path = out_dir / f"{Path(row['image_path']).stem}.png"
        save_image(edited.squeeze(0), str(out_path))

    print(f"Done. Results saved in {out_dir}")


if __name__ == "__main__":
    main()
