"""V4 explicitly shares the mixed visual encoder and causal head architecture with V3."""
from pathlib import Path

import torch

from sig_model_v3 import load_v3


def load_v4(checkpoint_or_bundle, device="auto"):
    if isinstance(checkpoint_or_bundle, (Path, str)):
        bundle = torch.load(checkpoint_or_bundle, map_location="cpu", weights_only=True)
    else:
        bundle = checkpoint_or_bundle
    version = bundle["arch_version"]
    if version not in ("sig_v4_stage3", "sig_v4_stage4"):
        raise ValueError(f"Unsupported V4 checkpoint {version!r}")
    model, chars, device = load_v3({**bundle, "arch_version": version.replace("v4", "v3")}, device)
    model.arch_version = version
    return model, chars, device
