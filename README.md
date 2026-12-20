<div align="center">

# FPSL: Fourier Phase-Sensitive Loss for Text-Guided Diffusion Image Editing

**Hasseeb Ahmad Bhutta, Muhammad Khuram Shahzad, Mehdi Hussain**

School of Electrical Engineering and Computer Science (SEECS), National University of Sciences and Technology (NUST), Islamabad, Pakistan

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<img src="assets/teaser.jpg" width="90%" alt="FPSL teaser: cat to dog edit that keeps the layout of the source">

*Text-guided editing with FPSL: the cat becomes a dog while its pose and layout are preserved.*

</div>

## Overview

FPSL keeps the layout of the source image while the diffusion model changes its appearance. It works in the Fourier domain of the decoded image, where phase carries structure and amplitude carries appearance, and adds a phase-sensitive term to the latent optimisation so that layout is preserved while the intended edit is still applied.

## Method

<div align="center">
<img src="assets/fpsl_architecture.png" width="90%" alt="FPSL architecture">

*Architecture of FPSL. The Fourier phase of the decoded edit is regularised against the source phase, with the amplitude constraint re-weighted by the spectral energy of the edit, and combined with the DDS and CUT gradients.*
</div>

## Installation

```bash
git clone https://github.com/HassyP/FPSL-Fourier-Phase-Sensitive-Loss-for-Text-Guided-Diffusion-Image-Editing.git
cd FPSL-Fourier-Phase-Sensitive-Loss-for-Text-Guided-Diffusion-Image-Editing
pip install -r requirements.txt
pip install -e ".[dev]"
```

## Usage

```bash
python examples/single_edit.py --src cat.png \
    --src_prompt "A cat" --trg_prompt "A dog" --output dog.png
```

## License

Released under the MIT License, see [LICENSE](LICENSE).
