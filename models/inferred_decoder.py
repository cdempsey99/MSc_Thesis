"""InferredDecoder: rebuild a trained DecoderEnsemble's heads from its state_dict alone
(moved here from evaluation/posthoc_ensemble_reben.py so core scripts do not import an experiment script)."""
import re

import torch
import torch.nn as nn

from models.ensemble import SegFormerDecoderHead


class InferredDecoder(nn.Module):
    """Rebuilds a DecoderEnsemble's heads from its state_dict alone: number of heads, each head's
    embed_dim and refine-block count are read off the weight shapes/keys, so arch-var and uniform
    checkpoints both load. State-dict keys are identical to DecoderEnsemble's ('heads.i.*').
    Dropout rates are irrelevant at eval (eval mode), so they are not reconstructed."""

    def __init__(self, state_dict):
        super().__init__()
        head_ids = sorted({int(m.group(1)) for k in state_dict
                           for m in [re.match(r"heads\.(\d+)\.", k)] if m})
        heads = []
        self.head_configs = []
        for i in head_ids:
            w = state_dict[f"heads.{i}.linear_fusion.weight"]
            embed_dim, in_channels = w.shape[0], w.shape[1]
            num_classes = state_dict[f"heads.{i}.classifier.weight"].shape[0]
            n_extra = len({int(m.group(1)) for k in state_dict
                           for m in [re.match(rf"heads\.{i}\.extra_refine_blocks\.(\d+)\.", k)] if m})
            n_blocks = 1 + int(f"heads.{i}.spatial_refine2.weight" in state_dict) + n_extra
            heads.append(SegFormerDecoderHead(in_channels, embed_dim, num_classes, num_refine_blocks=n_blocks))
            self.head_configs.append((embed_dim, n_blocks))
        self.heads = nn.ModuleList(heads)
        self.M = len(heads)
        self.load_state_dict(state_dict)

    def forward(self, x):
        return torch.stack([head(x) for head in self.heads])
