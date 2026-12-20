"""Build the metadata CSV (image_path, source_prompt, target_prompt, task).

Draws a reproducible random subset of ``--n`` source images (default 500) from
a folder and attaches the source/target prompts of one editing sub-task.
Run it once per sub-task and concatenate the four CSVs to obtain the
2000-pair benchmark (4 sub-tasks x 500 images).

    python scripts/build_metadata.py --task cat2dog --src_dir data/afhq/cat \
        --out metadata_cat2dog.csv
"""

import argparse
import random
from pathlib import Path

import pandas as pd

# The paper shows "A dog" as the example target prompt; the matching source
# prompts follow the same style. Edit here if you use other wording.
PROMPTS = {
    "cat2dog": ("A cat", "A dog"),
    "dog2cat": ("A dog", "A cat"),
    "horse2zebra": ("A horse", "A zebra"),
    "zebra2horse": ("A zebra", "A horse"),
}
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=sorted(PROMPTS))
    p.add_argument("--src_dir", required=True, help="folder with the source images")
    p.add_argument("--out", required=True, help="output CSV path")
    p.add_argument("--n", type=int, default=500, help="images per sub-task")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    files = sorted(f for f in Path(args.src_dir).iterdir() if f.suffix.lower() in EXTS)
    if len(files) < args.n:
        raise SystemExit(f"only {len(files)} images in {args.src_dir}, need {args.n}")
    chosen = sorted(random.Random(args.seed).sample(files, args.n))
    src_prompt, trg_prompt = PROMPTS[args.task]
    pd.DataFrame({
        "image_path": [str(f) for f in chosen],
        "source_prompt": src_prompt,
        "target_prompt": trg_prompt,
        "task": args.task,
    }).to_csv(args.out, index=False)
    print(f"Wrote {len(chosen)} rows to {args.out}")


if __name__ == "__main__":
    main()
