"""Pretrained SVTR and a separately trained residual Transformer for Chinese handwriting."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
import torch.nn.functional as F
from torch.nn.utils import fuse_conv_bn_eval
from transformers.models.pp_lcnet_v3.modeling_pp_lcnet_v3 import PPLCNetV3LearnableRepLayer
from transformers import PPOCRV5MobileRecConfig, PPOCRV5MobileRecForTextRecognition


HEIGHT = 48
STRIDE = 8
MAX_WIDTH = 3200
DEFAULT_CHECKPOINT = Path(__file__).parent / "artifacts/model.pt"


def prepare_image(image):
    """Trim generous canvas borders, retain a small margin and preserve aspect ratio."""
    image = ImageOps.exif_transpose(image)
    if "A" in image.getbands():
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        background.alpha_composite(rgba)
        image = background
    gray = np.asarray(image.convert("L"))
    if gray.size == 0:
        raise ValueError("Empty image")
    # Preserve tight dataset crops; remove excess canvas around a signature or scan.
    mask = gray < min(210, int(np.percentile(gray, 90)) - 30)
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    if not len(xs):
        return np.full((HEIGHT, HEIGHT), 255, dtype=np.uint8)
    h, w = gray.shape
    box_h = ys[-1] - ys[0] + 1
    if box_h < 0.75 * h or xs[-1] - xs[0] + 1 < 0.75 * w:
        pad = max(1, round(box_h * 0.08))
        gray = gray[max(0, ys[0]-pad):min(h, ys[-1]+pad+1),
                    max(0, xs[0]-pad):min(w, xs[-1]+pad+1)]
    width = min(MAX_WIDTH, max(8, round(HEIGHT * gray.shape[1] / gray.shape[0])))
    if gray.shape == (HEIGHT, width):
        return gray
    return np.asarray(Image.fromarray(gray).resize((width, HEIGHT), Image.Resampling.BILINEAR))


def image_groups(arrays, batch_size=16):
    """Padding buckets keep each line's tensor independent of other batch members."""
    groups = {}
    for index, arr in enumerate(arrays):
        width = max(320, math.ceil(arr.shape[1] / 64) * 64)
        groups.setdefault(width, []).append(index)
    for width, indices in groups.items():
        for start in range(0, len(indices), batch_size):
            selected = indices[start:start+batch_size]
            data = np.full((len(selected), HEIGHT, width), 127.5, dtype=np.float32)
            lengths = []
            for j, index in enumerate(selected):
                arr = arrays[index]
                data[j, :, :arr.shape[1]] = arr
                lengths.append(min(width // STRIDE, math.ceil(arr.shape[1] / STRIDE) + 2))
            pixels = torch.from_numpy(data).div_(127.5).sub_(1).unsqueeze(1).expand(-1, 3, -1, -1)
            yield selected, pixels, lengths


@torch.no_grad()
def fuse_reparam_layer(layer):
    """Sum centered convolution and BN identity branches into one evaluation convolution."""
    layer.eval()
    fused = fuse_conv_bn_eval(layer.conv_symmetric[0].convolution, layer.conv_symmetric[0].normalization)
    for branch in list(layer.conv_symmetric[1:]) + ([layer.conv_small_symmetric] if layer.conv_small_symmetric else []):
        conv = fuse_conv_bn_eval(branch.convolution, branch.normalization)
        pad = (fused.weight.shape[-1] - conv.weight.shape[-1]) // 2
        fused.weight.add_(F.pad(conv.weight, (pad,pad,pad,pad)))
        fused.bias.add_(conv.bias)
    if layer.identity is not None:
        bn = layer.identity
        factor = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        center = fused.kernel_size[0] // 2
        out = torch.arange(fused.out_channels, device=fused.weight.device)
        fused.weight[out, out % fused.weight.shape[1], center, center] += factor
        fused.bias.add_(bn.bias - bn.running_mean*factor)
    fused.weight.mul_(layer.lab.scale)
    fused.bias.mul_(layer.lab.scale).add_(layer.lab.bias)
    return nn.Sequential(fused, layer.act) if layer.stride != 2 else fused


def fuse_backbone(module):
    for name, child in list(module.named_children()):
        if isinstance(child, PPLCNetV3LearnableRepLayer):
            setattr(module, name, fuse_reparam_layer(child))
        else:
            fuse_backbone(child)


class HandwritingRecognizer(nn.Module):
    def __init__(self, base):
        super().__init__()
        fuse_backbone(base.model.backbone)
        self.base = base
        dim = base.config.hidden_size
        self.transformer = nn.TransformerEncoderLayer(
            dim, nhead=4, dim_feedforward=2*dim, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.projection = nn.Linear(dim, dim)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        self.base.requires_grad_(False)

    def prepare_device(self, device):
        self.to(device).eval()
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        for network in (self.base.model, self.base.head.encoder):
            network.to(dtype=dtype, memory_format=torch.channels_last)
        return self

    def features(self, images):
        dtype = next(self.base.model.parameters()).dtype
        visual = self.base.model(images.to(dtype)).last_hidden_state
        return self.base.head.encoder(visual).last_hidden_state.float()

    def adapt(self, features, lengths):
        time = torch.arange(features.shape[1], device=features.device)
        padding = time[None, :] >= lengths[:, None]
        residual = self.transformer(features, src_key_padding_mask=padding)
        return features + self.projection(residual)

    def logits(self, features, lengths, baseline=False):
        encoded = features if baseline else self.adapt(features, lengths)
        return self.base.head.head(encoded)


def decode(ids, lengths, chars):
    results = []
    for sequence, length in zip(ids, lengths):
        last = -1
        text = []
        for index in sequence[:length]:
            if index and index != last:
                text.append(chars[index])
            last = index
        results.append("".join(text))
    return results


_decode_ctc_ids = decode


def load_predictor(checkpoint=DEFAULT_CHECKPOINT, device="auto", *, decoding="auto"):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if Path(checkpoint) == Path("best_v4_1") or decoding == "v4_1":
        from sig_decoders_v4_1 import load_decoder
        from sig_v4_1_release import ALIAS, HYBRID, selected
        origin = HYBRID if Path(checkpoint) == ALIAS else Path(checkpoint)
        if origin.resolve() != HYBRID.resolve():
            from sig_v3_release import hash_file
            if hash_file(origin) != hash_file(HYBRID):
                raise ValueError("V4.1 requires the validated V4 weights")
        record = selected()
        predictor = load_decoder(origin, device=device, selection=record)
        predictor._release_selection = record
        return predictor
    if Path(checkpoint) == Path("best_v4"):
        from sig_v4_release import HYBRID, selected
        selected()
        checkpoint = HYBRID
    if Path(checkpoint) == Path("best_v3"):
        from sig_v3_release import HYBRID, selected
        selected()
        checkpoint = HYBRID
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if str(bundle.get("arch_version", "")).startswith("sig_v4_"):
        from sig_decoders_v4 import load_decoder
        return load_decoder(bundle, device=device)
    if decoding == "v3" or str(bundle.get("arch_version", "")).startswith("sig_v3_"):
        from sig_decoders import load_decoder
        return load_decoder(bundle, device=device)
    if decoding not in {"auto", "legacy", "v2"}:
        raise ValueError(f"Unknown decoding strategy: {decoding}")
    if "arch_version" in bundle or decoding == "v2":
        if decoding == "legacy":
            raise ValueError("This checkpoint requires the signature v2 architecture")
        from infer_v2 import predictor_from_bundle_v2
        return predictor_from_bundle_v2(bundle, device)
    config = PPOCRV5MobileRecConfig.from_dict(bundle["config"])
    model = HandwritingRecognizer(PPOCRV5MobileRecForTextRecognition(config))
    model.load_state_dict(bundle["state"])
    model.prepare_device(device)
    return model, bundle["characters"], device


@torch.inference_mode()
def predict_batch(predictor, images, *, baseline=False, batch_size=16, mode=None,
                  decode=None, num_candidates=None):
    if str(getattr(predictor, "stage", "")).startswith("v4"):
        if getattr(predictor, "decoding_release", None) == "v4_1":
            from sig_decoders_v4_1 import decode_batch
            from sig_v4_1_release import selected, defaults
        else:
            from sig_decoders_v4 import decode_batch
            from sig_v4_release import selected, defaults
        if baseline:
            raise ValueError("The pretrained baseline requires the original checkpoint")
        if not hasattr(predictor, "_release_selection"):
            predictor._release_selection = selected()
        mode = mode or "general"
        algorithm, n = defaults(predictor._release_selection, mode, decode, num_candidates)
        return [r["text"] for r in decode_batch(predictor, images, decode=algorithm, num_candidates=n,
                mode=mode, batch_size=batch_size, top_k=1)]
    # V3's common decoder can also wrap a mixed or V2 checkpoint.
    if getattr(predictor, "stage", None) in {"mixed","v2_stage3","v2_stage4","v3_stage3","v3_stage4"}:
        if baseline:
            raise ValueError("A V3 model cannot be used as the pretrained baseline")
        from sig_decoders import decode_batch
        from sig_v3_release import selected, defaults
        if not hasattr(predictor, "_release_selection"):
            predictor._release_selection = selected()
        algorithm, n = defaults(predictor._release_selection, decode, num_candidates)
        rows = decode_batch(predictor, images, decode=algorithm, num_candidates=n,
                            mode=mode or "general", batch_size=batch_size, top_k=1)
        return [row["text"] for row in rows]
    if decode is not None or num_candidates is not None:
        raise ValueError('Load the checkpoint with decoding="v3" to select a V3 algorithm')
    if hasattr(predictor, "stage"):
        if baseline:
            raise ValueError("Use a legacy checkpoint for pretrained-only baseline inference")
        from infer_v2 import predict_batch_v2
        return predict_batch_v2(predictor, images, mode=mode or "general", batch_size=batch_size)
    model, chars, device = predictor
    if mode is not None and mode != "legacy":
        if baseline:
            raise ValueError("The pretrained greedy baseline has no signature prior")
        from infer_v2 import predictor_from_model, predict_batch_v2
        enhanced=getattr(model,"_v2_inference_predictor",None)
        if enhanced is None:
            enhanced=predictor_from_model(model,chars,device,"stage1")
            model._v2_inference_predictor=enhanced
        return predict_batch_v2(enhanced,images,mode=mode,batch_size=batch_size)
    arrays = [prepare_image(image) for image in images]
    results = [""] * len(arrays)
    for indices, pixels, lengths in image_groups(arrays, batch_size):
        features = model.features(pixels.to(device).contiguous(memory_format=torch.channels_last))
        lengths_t = torch.tensor(lengths, device=device)
        logits = model.logits(features, lengths_t, baseline=baseline)
        decoded = _decode_ctc_ids(logits.argmax(-1).cpu().tolist(), lengths, chars)
        for i, value in zip(indices, decoded):
            results[i] = value
    return results


def predict_image(predictor, image, *, mode=None, decode=None, num_candidates=None):
    return predict_batch(predictor, [image], mode=mode, decode=decode, num_candidates=num_candidates)[0]


def main():
    parser = argparse.ArgumentParser(description="Recognize a single handwritten Chinese signature or text line")
    parser.add_argument("image", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Model path or alias: best, best_v3, best_v4, best_v4_1")
    parser.add_argument("--decode", choices=["greedy","beam","progressive","best_of_n"])
    parser.add_argument("--num-candidates", type=int, help="Maximum number of unique Best-of-N candidates")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--mode", choices=["auto","legacy","general","signature"], default="auto",
                        help="auto retains the original decoder for old weights; signature adds a soft short-name prior")
    args = parser.parse_args()
    if args.device == "cpu" or not torch.cuda.is_available():
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.checkpoint is None:
        args.checkpoint = Path("best_v4") if args.decode == "progressive" else Path("best_v3") if args.decode or args.num_candidates is not None else DEFAULT_CHECKPOINT
    selected_stage=None
    if args.checkpoint==Path("best"):
        from sig_routing import validation_winner
        selected_stage,args.checkpoint=validation_winner()
        if args.mode=="auto" and selected_stage in {"stage1","stage3","stage4"}:
            args.mode="signature"
    from sig_v4_1_release import components
    v4 = components(args.checkpoint)
    if v4 or args.checkpoint == Path("best_v3") or args.decode or args.num_candidates is not None:
        mode = "general" if args.mode in ("general", "legacy") else "signature"
        if v4:
            release, decoder = v4
            HYBRID, selected, v4_defaults = release.HYBRID, release.selected, release.defaults
            load_decoder, decode_batch = decoder.load_decoder, decoder.decode_batch
        else:
            from sig_v3_release import HYBRID, selected, defaults
            from sig_decoders import load_decoder, decode_batch
        selected_record = selected()
        try:
            if v4:
                algorithm, n = v4_defaults(selected_record, mode, args.decode, args.num_candidates)
            else:
                algorithm, n = defaults(selected_record, args.decode, args.num_candidates)
        except ValueError as exc:
            parser.error(str(exc))
        checkpoint = HYBRID if args.checkpoint in (Path("best_v3"),Path("best_v4"),Path("best_v4_1")) else args.checkpoint
        predictor = load_decoder(checkpoint, device=args.device)
        with Image.open(args.image) as image:
            result = decode_batch(predictor, [image], decode=algorithm, num_candidates=n,
                                  mode="general" if args.mode in ("general","legacy") else "signature",
                                  top_k=5)[0]
        print(json.dumps({"image": str(args.image), "decode": algorithm, **result}, ensure_ascii=False))
        return
    strategy = "v2" if args.mode in {"general","signature"} else args.mode
    predictor = load_predictor(args.checkpoint, args.device, decoding=strategy)
    with Image.open(args.image) as image:
        if selected_stage=="pretrained" and args.mode in {"auto","legacy"}:
            text=predict_batch(predictor,[image],baseline=True)[0]
        else:
            text = predict_image(predictor, image, mode=args.mode if args.mode in {"general","signature"} else None)
    print(json.dumps({"image": str(args.image), "text": text}, ensure_ascii=False))


if __name__ == "__main__":
    main()
