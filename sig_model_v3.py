"""A mixed-HWDB warm start followed by a residual visual encoder and optional verifier."""
from pathlib import Path

import torch
from transformers import PPOCRV5MobileRecConfig, PPOCRV5MobileRecForTextRecognition

from infer import HandwritingRecognizer
from sig_model_v2 import SignatureTransformerRecognizer, padding_mask


def legacy_skeleton(config):
    config = PPOCRV5MobileRecConfig.from_dict(config)
    return HandwritingRecognizer(PPOCRV5MobileRecForTextRecognition(config))


class WarmSignatureRecognizer(SignatureTransformerRecognizer):
    """Retain the original mixed adapter as a frozen, differentiable transformation."""

    def __init__(self, mixed, hybrid=False):
        super().__init__(mixed.base, hybrid=hybrid)
        self.mixed_transformer = mixed.transformer
        self.mixed_projection = mixed.projection
        self.arch_version = "sig_v3_stage4" if hybrid else "sig_v3_stage3"

    def encode_pixels(self, pixels, lengths):
        spatial = self.base.model(pixels).last_hidden_state
        raw = self.base.head.encoder(spatial).last_hidden_state
        mask = padding_mask(lengths, raw.shape[1])
        adapted = raw + self.mixed_projection(self.mixed_transformer(raw, src_key_padding_mask=mask))
        hidden = self.up_proj(adapted)
        for layer in self.blocks:
            hidden = layer(hidden, mask)
        memory = self.final_norm(hidden).masked_fill(mask.unsqueeze(-1), 0)
        return adapted + self.down_proj(memory), memory


def from_mixed(bundle):
    mixed = legacy_skeleton(bundle["config"])
    mixed.load_state_dict(bundle["state"], strict=True)
    return WarmSignatureRecognizer(mixed)


def load_v3(checkpoint_or_bundle, device="auto"):
    if isinstance(checkpoint_or_bundle, (str, Path)):
        bundle = torch.load(checkpoint_or_bundle, map_location="cpu", weights_only=True)
    else:
        bundle = checkpoint_or_bundle
    stage = bundle["arch_version"]
    if stage not in ("sig_v3_stage3", "sig_v3_stage4"):
        raise ValueError(f"Unsupported V3 model {stage!r}")
    if str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    model = WarmSignatureRecognizer(legacy_skeleton(bundle["config"]), hybrid=stage == "sig_v3_stage4")
    model.load_state_dict(bundle["state"], strict=True)
    model.to(device).eval()
    model.base.model.to(memory_format=torch.channels_last)
    return model, bundle["characters"], device
