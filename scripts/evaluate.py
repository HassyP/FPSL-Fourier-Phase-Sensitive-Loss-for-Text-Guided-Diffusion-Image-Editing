"""Evaluate edited images: LPIPS, SSIM, PSNR, DINO, CLIP-S, CLIP-Dir + Wilcoxon.

Usage (one ``--method NAME=DIR`` per method; ``--reference`` is the method the
others are compared against with a paired Wilcoxon signed-rank test):

    python scripts/evaluate.py --metadata metadata.csv \
        --method DDS=results/dds --method CDS=results/cds \
        --method HMLF=results/hmlf --method FPSL=results/fpsl \
        --reference FPSL --out_dir eval

``metadata.csv`` has the columns image_path, source_prompt, target_prompt
(and optionally task, used for per-task summaries). The edited image of a row
is looked up as ``<method dir>/<stem of image_path>.png``.

Metrics (all computed between the source and the edited image, 512x512):
  * LPIPS   official ``lpips`` package, AlexNet backbone, inputs in [-1, 1].
  * SSIM    scikit-image, multichannel, data_range 1.
  * PSNR    scikit-image, data_range 1.
  * DINO    cosine DISTANCE (1 - cos) between [CLS] tokens of DINO ViT-S/8
            (torch.hub: facebookresearch/dino:main, dino_vits8), 224x224 input
            with ImageNet normalisation.
  * CLIP-S  cosine(edited image, target prompt), OpenAI CLIP ViT-B/32.
  * CLIP-Dir cosine(E(edit) - E(src), E(trg prompt) - E(src prompt)).
The paper does not state the exact image pre-processing of DINO/CLIP; the
choices above are the library defaults.

Outputs in ``--out_dir``: per_image.csv, summary.csv, wilcoxon.csv.
"""

import argparse
from pathlib import Path

import lpips
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import wilcoxon
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torchvision import transforms
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor

METRICS = ["LPIPS", "SSIM", "PSNR", "DINO", "CLIP-S", "CLIP-Dir"]
SIZE = 512


def load_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC)


def to_tensor(img: Image.Image) -> torch.Tensor:
    return transforms.ToTensor()(img).unsqueeze(0)  # [0, 1]


class Evaluator:
    def __init__(self, device: str):
        self.device = device
        self.lpips = lpips.LPIPS(net="alex").to(device).eval()
        self.dino = torch.hub.load("facebookresearch/dino:main", "dino_vits8").to(device).eval()
        self.dino_tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
        self.clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    @torch.no_grad()
    def clip_image(self, img: Image.Image) -> torch.Tensor:
        inputs = self.clip_proc(images=img, return_tensors="pt").to(self.device)
        return F.normalize(self.clip.get_image_features(**inputs), dim=-1)

    @torch.no_grad()
    def clip_text(self, text: str) -> torch.Tensor:
        inputs = self.clip_proc(text=[text], return_tensors="pt", padding=True).to(self.device)
        return F.normalize(self.clip.get_text_features(**inputs), dim=-1)

    @torch.no_grad()
    def score(self, src: Image.Image, edit: Image.Image, p_src: str, p_trg: str) -> dict:
        s, e = to_tensor(src).to(self.device), to_tensor(edit).to(self.device)
        out = {"LPIPS": self.lpips(s * 2 - 1, e * 2 - 1).item()}
        s_np, e_np = np.asarray(src) / 255.0, np.asarray(edit) / 255.0
        out["SSIM"] = structural_similarity(s_np, e_np, channel_axis=2, data_range=1.0)
        out["PSNR"] = peak_signal_noise_ratio(s_np, e_np, data_range=1.0)
        fs = self.dino(self.dino_tf(s))
        fe = self.dino(self.dino_tf(e))
        out["DINO"] = 1.0 - F.cosine_similarity(fs, fe, dim=-1).item()
        ie, is_ = self.clip_image(edit), self.clip_image(src)
        t_trg, t_src = self.clip_text(p_trg), self.clip_text(p_src)
        out["CLIP-S"] = (ie @ t_trg.T).item()
        out["CLIP-Dir"] = F.cosine_similarity(ie - is_, t_trg - t_src, dim=-1).item()
        return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--method", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--reference", required=True, help="method compared against the others")
    ap.add_argument("--out_dir", default="eval")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    methods = dict(m.split("=", 1) for m in args.method)
    if args.reference not in methods:
        raise SystemExit(f"--reference {args.reference} is not among the methods")
    meta = pd.read_csv(args.metadata)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = Evaluator(args.device)

    rows = []
    for _, r in tqdm(meta.iterrows(), total=len(meta), desc="images"):
        stem = Path(r["image_path"]).stem
        src = load_rgb(Path(r["image_path"]))
        for name, folder in methods.items():
            edit_path = Path(folder) / f"{stem}.png"
            if not edit_path.exists():
                raise SystemExit(f"missing edited image: {edit_path}")
            row = {"image": stem, "method": name, "task": r.get("task", "all")}
            row.update(ev.score(src, load_rgb(edit_path), r["source_prompt"], r["target_prompt"]))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_image.csv", index=False)

    summary = df.groupby("method")[METRICS].mean().loc[list(methods)]
    summary.to_csv(out_dir / "summary.csv")
    if "task" in meta.columns:
        df.groupby(["task", "method"])[METRICS].mean().to_csv(out_dir / "summary_per_task.csv")
    print(summary.round(4).to_string())

    # Paired two-sided Wilcoxon signed-rank test of each method vs. the reference
    wide = {m: df[df.method == m].set_index("image") for m in methods}
    ref = wide[args.reference]
    tests = []
    for name in methods:
        if name == args.reference:
            continue
        for metric in METRICS:
            a, b = ref[metric].to_numpy(), wide[name].loc[ref.index, metric].to_numpy()
            stat, p = wilcoxon(a, b, alternative="two-sided")
            tests.append({"reference": args.reference, "baseline": name, "metric": metric,
                          "mean_ref": a.mean(), "mean_baseline": b.mean(),
                          "statistic": stat, "p_value": p})
    pd.DataFrame(tests).to_csv(out_dir / "wilcoxon.csv", index=False)
    print(pd.DataFrame(tests)[["baseline", "metric", "p_value"]].to_string(index=False))


if __name__ == "__main__":
    main()
