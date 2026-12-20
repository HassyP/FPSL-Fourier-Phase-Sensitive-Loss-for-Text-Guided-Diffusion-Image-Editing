"""Capture of U-Net self-attention features for the CUT / PatchNCE term.

Following CDS (Nam et al., 2024), the features A_l are the outputs of the
self-attention layers (``attn1``) in the U-Net up-blocks. A custom attention
processor stores the output of each such layer in ``module.hs`` (the full
batch, graph attached) so the caller can pick the conditional branch.
"""

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttentionCapture:
    """Self-attention processor that stores its output in ``attn.hs``."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None,
                 attention_mask=None, **kwargs):
        b, n, _ = hidden_states.shape
        ctx = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        h = attn.heads

        def split(x):
            return x.view(b, -1, h, x.shape[-1] // h).transpose(1, 2)

        q, k, v = split(attn.to_q(hidden_states)), split(attn.to_k(ctx)), split(attn.to_v(ctx))
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(b, -1, h * q.shape[-1])
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        attn.hs = out
        return out


def install_attention_capture(unet: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Freeze ``unet`` and capture the up-block self-attention outputs.

    Returns the list of (name, module) pairs whose ``hs`` attribute is
    filled at every forward pass.
    """
    unet.requires_grad_(False)
    layers = []
    for name, module in unet.named_modules():
        if type(module).__name__ == "Attention" and "attn1" in name and "up_blocks" in name:
            module.set_processor(SelfAttentionCapture())
            layers.append((name, module))
    return layers
