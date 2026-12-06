"""Consistent batched and single-image inference for v2 preprocessing and decoding."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch

from infer import image_groups
from sig_beam import PrefixBeam
from sig_preprocess import prepare_image_v2

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "artifacts/sig_v2"


@dataclass
class Predictor:
    model: object
    chars: list
    device: torch.device
    stage: str
    beam: PrefixBeam
    params: dict
    attention_weight: float = 0.0
    confidence_gap: float = 6.0


def predictor_from_model(model, chars, device, stage, decode_config=None):
    if decode_config is None:
        decode_config = json.loads((RUN / "stage1_decode/selection.json").read_text())
    params = dict(decode_config.get("parameters",decode_config))
    return Predictor(model,chars,torch.device(device),stage,
                     PrefixBeam(chars,RUN / "priors_from_train.json"),params,
                     float(decode_config.get("lambda",0.0)),float(decode_config.get("confidence_gap",6.0)))


def load_predictor_v2(checkpoint, device="auto", stage=None, decode_config=None):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return predictor_from_bundle_v2(bundle,device,stage,decode_config)


def predictor_from_bundle_v2(bundle,device,stage=None,decode_config=None):
    from infer import HandwritingRecognizer
    from transformers import PPOCRV5MobileRecConfig, PPOCRV5MobileRecForTextRecognition
    device=torch.device(device)
    arch = bundle.get("arch_version")
    expected = {"sig_v2_stage3":"stage3","sig_v2_stage4":"stage4"}.get(arch,"stage1")
    if stage is not None and stage != expected:
        raise ValueError(f"Requested {stage} for checkpoint architecture {arch!r}, expected {expected}")
    if expected == "stage1":
        config = PPOCRV5MobileRecConfig.from_dict(bundle["config"])
        model = HandwritingRecognizer(PPOCRV5MobileRecForTextRecognition(config))
        model.load_state_dict(bundle["state"])
        model.prepare_device(device)
        chars = bundle["characters"]
    else:
        from sig_model_v2 import load_sig_checkpoint
        model,chars,device = load_sig_checkpoint(bundle, device)
    if expected == "stage4" and decode_config is None:
        decode_config = json.loads((RUN / "stage4_hybrid_attn/decode_selection.json").read_text())
    return predictor_from_model(model,chars,device,expected,decode_config)


def capacity(width):
    """Use one physical batch extent per bucket, independent of request size and order."""
    return 16 if width <= 512 else 8 if width <= 1152 else 4


def fixed_groups(arrays, batch_size=32):
    for ids,pixels,lengths in image_groups(arrays,min(batch_size,16)):
        limit=capacity(pixels.shape[-1])
        for start in range(0,len(ids),limit):
            end=start+limit
            yield ids[start:end],pixels[start:end],lengths[start:end]


@torch.inference_mode()
def visual(p, pixels, lengths, widths):
    used=len(lengths)
    physical=capacity(pixels.shape[-1])
    if not 0 < used <= physical:
        raise ValueError("Unexpected batch size; use fixed_groups()")
    if used < physical:
        pad=pixels.new_zeros((physical-used,*pixels.shape[1:]))
        pixels=torch.cat((pixels,pad),dim=0)
    pixels = pixels.to(p.device).contiguous(memory_format=torch.channels_last)
    lengths_t = torch.as_tensor([*lengths,*([1]*(physical-used))],device=p.device,dtype=torch.long)
    memory = None
    if p.stage == "stage1":
        logits = p.model.logits(p.model.features(pixels),lengths_t)
    else:
        with torch.autocast(p.device.type,dtype=torch.bfloat16,enabled=p.device.type=="cuda"):
            encoded,memory = p.model.encode_pixels(pixels,lengths_t)
            logits = p.model.ctc_head(encoded)
    logits = logits.float()
    # Only effective frames enter the beam; keep the full GPU logits for exact S4 rescoring.
    scores,ids = logits.topk(20,dim=-1)
    z = logits.logsumexp(-1)
    values = scores-z[:,:,None]
    blank = logits[:,:,0]-z
    pack = (ids[:used].int().contiguous().cpu().numpy(),values[:used].contiguous().cpu().numpy(),
            blank[:used].contiguous().cpu().numpy(),np.asarray(lengths,dtype=np.int32),
            np.asarray(widths,dtype=np.int32))
    return pack, logits[:used], z[:used], memory[:used] if memory is not None else None


def predict_batch_v2(p, images, mode="general", batch_size=32):
    return predict_prepared_v2(p,[prepare_image_v2(image) for image in images],mode,batch_size)


@torch.inference_mode()
def predict_prepared_v2(p, arrays, mode="general", batch_size=32):
    if mode not in {"general","signature"}:
        raise ValueError(f"Unknown decoding mode {mode}")
    result = [""] * len(arrays)
    for ids,pixels,lengths in fixed_groups(arrays,batch_size):
        widths = [arrays[i].shape[1] for i in ids]
        pack,logits,z,memory = visual(p,pixels,lengths,widths)
        if p.stage == "stage4" and p.attention_weight:
            from sig_rescore import score_hypotheses, pick_texts
            hypotheses = score_hypotheses(p,pack,logits,z,memory,mode,p.confidence_gap)
            texts = pick_texts(hypotheses,p.chars,p.attention_weight)
        else:
            texts = p.beam.texts(pack,p.params,mode)
        for idx,text in zip(ids,texts):
            result[idx] = text
    return result
