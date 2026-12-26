"""Downstream representation probing for b2b-jit checkpoints.

Mirrors the linear-probe protocol in b2b-pretrain-charlie
(``main_linprobe_br.py`` + ``scripts/linprobe/v7_recipe_all_diseases``) so that
AUROC numbers are comparable: same label CSV, same fold files, same breathing
preprocessing, same MIL bagging over a full night, same BN-whitened head, same
LARS/EMA recipe.  What differs is the frozen encoder — here it is the breathing
path of a diffusion denoiser rather than a masked-autoregressive encoder — and
that difference is exposed through selectable taps (see ``encoder.py``).
"""

from .dataset import (
    BreathBagDataset,
    bag_collate,
    build_probe_samples,
    load_label_map,
)
from .encoder import TAPS, ProbeEncoder, load_encoder
from .heads import EMAModel, MILAttentionGating, ProbeHead, pad_bags

__all__ = [
    "BreathBagDataset",
    "bag_collate",
    "build_probe_samples",
    "load_label_map",
    "TAPS",
    "ProbeEncoder",
    "load_encoder",
    "EMAModel",
    "MILAttentionGating",
    "ProbeHead",
    "pad_bags",
]
