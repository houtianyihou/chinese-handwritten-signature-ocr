"""Train V4 with semantic-only causal supervision and four-domain attention-aware selection."""
import argparse
import ast
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import random
import tarfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from sig_model_v2 import CausalScorer, padding_mask
from sig_model_v3 import from_mixed, legacy_skeleton
from sig_model_v4 import load_v4
from sig_preprocess_v4 import prepare_image_v4
from sig_train_validation_v4 import ValidationCTC, mean_causal_nll, validate
from train import write_json, load_jsonl
from train_sig_v2 import (TrainImages, checksum, collate_train, initialize_optimizer,
                          augment, as_list, save_torch)

ROOT = Path(__file__).resolve().parent
OUT = Path("artifacts/sig_v4")
MIXED = Path("artifacts/hwdb12_mix/model.pt")
MIXED_SHA = "ccac640a601dfee043a46ac2197a945ee419671901d906b3cf5ee481ff835627"
NAMES = ("lines", "signatures", "phrases", "chars_and_shorts")
COUNTS = (16, 10, 8, 14)
VERSIONS = ("1.0", "1.1", "1.2")
TRAIN = (Path("data/processed/train.jsonl"), Path("data/sig_v4/train_signatures.jsonl"),
         Path("data/sig_v3/train_phrases.jsonl"), Path("data/sig_v3/train_chars_and_shorts.jsonl"))
VALID = {"lines": Path("data/processed/val.jsonl"), "short": Path("data/hwdb1/processed/val.jsonl"),
         "single": Path("data/hwdb1/processed/val_single.jsonl"), "names": Path("data/sig_v3/val_names.jsonl")}
STAGES = {3: "stage3_e2e_transformer", 4: "stage4_hybrid_attn"}
STEPS = 750
BATCH = sum(COUNTS)
SEED = 20261202
EMA = 0.999
ANCHOR = 0.005
KD = 0.04
TEMPERATURE = 2.0


class MixedImages(TrainImages):
    def __init__(self, chars):
        vocab = {ch: index for index, ch in enumerate(chars) if index}
        self.domains = []
        self.stats = {}
        self.version_codes = []
        self.pools = [[] for _ in VERSIONS]
        counts = {v: Counter() for v in VERSIONS}
        classes = {v: set() for v in VERSIONS}
        for domain, (name, path) in enumerate(zip(NAMES, TRAIN, strict=True)):
            eligible = []
            total = 0
            with path.open() as source:
                for line in source:
                    row = json.loads(line)
                    total += 1
                    if row.get("split", "train") != "train":
                        raise ValueError(f"Non-training row in {path}")
                    text = row["text"]
                    if not text or len(text) + sum(a == b for a, b in zip(text, text[1:])) > 400:
                        continue
                    if any(ch not in vocab for ch in text):
                        continue
                    if domain == 3:
                        version = row["version"]
                        k = VERSIONS.index(version)
                        self.pools[k].append(len(eligible))
                        self.version_codes.append(k)
                        counts[version][len(text)] += 1
                        classes[version].update(text)
                    eligible.append((row["image"], [vocab[ch] for ch in text]))
            self.domains.append(eligible)
            self.stats[name] = {"path": str(path), "manifest_rows": total, "eligible_rows": len(eligible),
                                "excluded_rows": total - len(eligible), "manifest_sha256": checksum(path)}
        self.stats[NAMES[3]]["version_length_counts"] = {v: dict(counts[v]) for v in VERSIONS}
        self.stats[NAMES[3]]["distinct_characters_per_version"] = {v: len(classes[v]) for v in VERSIONS}
        if [len(p) for p in self.pools] != [84000, 50400, 33600]:
            raise ValueError("The formal 168,000-row HWDB1 training roster has changed")
        self.pools = [np.asarray(p, dtype=np.int64) for p in self.pools]

    def __getitem__(self, key):
        domain, idx, seed = key
        path, label = self.domains[domain][idx]
        with Image.open(path) as im:
            arr = prepare_image_v4(im)
        arr = augment(arr, np.random.default_rng(seed))
        arr = ensure_alignment_width(arr, label)
        return arr, label, domain + self.version_codes[idx] if domain == 3 else domain


def required_steps(label):
    return len(label) + sum(a == b for a,b in zip(label,label[1:]))


def ensure_alignment_width(arr, label):
    # collate_train caps the two extra time positions at the end of the physical bucket.
    w = arr.shape[1]
    bucket = next(n for n in (320,512,768,1024,1536,2048,3200) if n>=w)
    available = min(bucket//8, math.ceil(w/8)+2)
    n = required_steps(label)
    if available >= n:
        return arr
    return np.asarray(Image.fromarray(arr).resize((n*8,48), Image.Resampling.BILINEAR))


class ValidationImages(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        with Image.open(self.rows[idx]["image"]) as image:
            return prepare_image_v4(image)


def make_validation(paths, workers):
    result = {}
    for name, path in paths.items():
        rows = load_jsonl(path)
        loader = DataLoader(ValidationImages(rows), batch_size=128, num_workers=workers, collate_fn=as_list)
        result[name] = (rows, [im for batch in loader for im in batch])
    return result


def shuffled_slice(pool, start, count, seed):
    parts = []
    while count:
        cycle, offset = divmod(start, len(pool))
        n = min(count, len(pool) - offset)
        order = np.random.default_rng(seed + cycle).permutation(len(pool))
        parts.append(pool[order[offset:offset + n]])
        start += n
        count -= n
    return np.concatenate(parts)


class BalancedBatches:
    def __init__(self, dataset):
        self.groups = [np.arange(len(domain)) for domain in dataset.domains[:3]] + dataset.pools
        self.epoch = 0

    def __len__(self):
        return STEPS

    def __iter__(self):
        quotas = [STEPS * n for n in COUNTS[:3]] + [5250, 3150, 2100]
        streams = [iter(shuffled_slice(pool, self.epoch * n, n, SEED + 10000 * i))
                   for i, (pool, n) in enumerate(zip(self.groups, quotas, strict=True))]
        rng = np.random.default_rng(SEED + 100000 + self.epoch)
        for step in range(STEPS):
            # The 1.1 / 1.2 fractional quotas rotate over groups of five updates.
            counts = [*COUNTS[:3], 7, 5, 2] if step % 5 == 4 else [*COUNTS[:3], 7, 4, 3]
            items = []
            for k, (n, stream) in enumerate(zip(counts, streams, strict=True)):
                for idx, seed in zip((next(stream) for _ in range(n)), rng.integers(2**32, size=n), strict=True):
                    items.append((min(k, 3), int(idx), int(seed)))
            yield items


def configure(model, stage, epoch):
    model.eval().requires_grad_(False)
    groups = {
        "visual": list(model.base.model.backbone.encoder.blocks[-2:]) + [model.base.head.encoder],
        "transformer": [model.up_proj, model.blocks, model.final_norm, model.down_proj],
        "head": [model.base.head.head],
    }
    if stage == 4:
        groups["decoder"] = [model.decoder]
    active = set(groups)
    if stage == 3 and epoch <= 2:
        active = {"transformer"}
    if stage == 4 and epoch <= 3:
        active = {"decoder"}
    for name, modules in groups.items():
        for part in modules:
            part.train(name in active).requires_grad_(name in active)
    for part in model.modules():
        if isinstance(part, nn.modules.batchnorm._BatchNorm):
            part.eval()
    return groups, active


def learning_rates(optimizer, stage, epoch):
    if stage == 3:
        rates = ({"transformer": 3e-4} if epoch <= 2 else
                 {"visual": 5e-5, "transformer": 2.5e-4, "head": 8e-5})
    else:
        rates = ({"decoder": 5e-4} if epoch <= 3 else
                 {"visual": 1e-5, "transformer": 5e-5, "head": 1e-5, "decoder": 2e-4})
    for group in optimizer.param_groups:
        group["lr"] = rates.get(group["name"], 0.0)


def ctc_per_image(logits, lengths, labels):
    if any(required_steps(label) > available for label,available in zip(labels,lengths,strict=True)):
        raise ValueError("Training image has too few CTC timesteps after physical bucket padding")
    ids = sorted({0}.union(*labels))
    lookup = {token: i for i, token in enumerate(ids)}
    targets = torch.tensor([lookup[c] for seq in labels for c in seq], device=logits.device)
    ids = torch.tensor(ids, device=logits.device)
    fp = logits.float()
    compact_ids = torch.zeros(fp.shape[-1], dtype=torch.bool, device=fp.device)
    compact_ids[ids] = True
    others = fp.masked_fill(compact_ids, -torch.inf).logsumexp(-1,keepdim=True)
    compact = torch.cat((fp.index_select(-1, ids), others),dim=-1).log_softmax(-1).transpose(0,1)
    target_lengths = [len(seq) for seq in labels]
    loss = F.ctc_loss(compact, targets, lengths, target_lengths, reduction="none", zero_infinity=False)
    return loss / torch.tensor(target_lengths, device=fp.device)


def retention_loss(teacher, logits, pixels, lengths, indices):
    if not indices:
        return logits.new_zeros((), dtype=torch.float32)
    select = torch.tensor(indices, device=logits.device)
    size = lengths.index_select(0, select)
    valid = ~padding_mask(size, logits.shape[1])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        old_features = teacher.features(pixels.index_select(0, select))
        old = teacher.logits(old_features, size)
    source = logits.index_select(0, select)[valid].float() / TEMPERATURE
    target = old[valid].float() / TEMPERATURE
    loss = F.kl_div(source.log_softmax(-1), target.softmax(-1), reduction="none").sum(-1)
    frame_weights = size.float().reciprocal()[:, None].expand_as(valid)[valid]
    # Sum of per-image means, subsequently divided by the effective batch size.
    return (loss * frame_weights).sum() * TEMPERATURE**2


def train_epoch(model, ema, teacher, loader, optimizer, stage, epoch):
    _, active = configure(model, stage, epoch)
    original = dict(model.named_parameters())
    moving = dict(ema.named_parameters())
    names = [key for key, value in original.items() if value.requires_grad]
    sources = [original[key].detach() for key in names]
    targets = [moving[key] for key in names]
    trainable = [original[key] for key in names]
    totals = torch.zeros(4, device="cuda")
    seen = Counter()
    semantic_seen, single_seen = Counter(), Counter()
    start = time.monotonic()
    for step, microbatches in enumerate(loader):
        learning_rates(optimizer, stage, epoch)
        optimizer.zero_grad(set_to_none=True)
        for pixels, lengths, labels, domains in microbatches:
            n = len(labels)
            pixels = pixels.cuda(non_blocking=True).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)
            lens = torch.tensor(lengths, device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                features, memory = model.encode_pixels(pixels, lens)
                logits = model.ctc_head(features)
            ctc = ctc_per_image(logits, lengths, labels)
            totals[0] += ctc.detach().sum()
            supervision = ctc.sum()
            semantic = [i for i, domain in enumerate(domains) if domain in (0, 1, 2)]
            if stage == 4 and semantic:
                select = torch.tensor(semantic, device=lens.device)
                nll, count = mean_causal_nll(model, memory[select], lens[select],
                                             [labels[i] for i in semantic], smoothing=.1)
                ce = (nll / count).sum()
                # Semantic rows have .7 CTC + .3 CE. Random strings and glyphs retain 1.0 CTC.
                supervision = supervision + .3 * (ce - ctc[select].sum())
                totals[1] += ce.detach()
                semantic_seen.update(domains[i] for i in semantic)
            singles = [i for i, seq in enumerate(labels) if len(seq) == 1]
            single_seen.update(domains[i] for i in singles)
            distill = retention_loss(teacher, logits, pixels, lens, singles)
            totals[2] += distill.detach()
            loss = (supervision + KD * distill) / BATCH
            if loss.requires_grad:
                loss.backward()
            seen.update(domains)
        if "head" in active:
            head = model.base.head.head
            reference = teacher.base.head.head
            distance = (head.weight - reference.weight).square().mean() + (head.bias - reference.bias).square().mean()
            (ANCHOR * distance).backward()
            totals[3] += distance.detach()
        torch.nn.utils.clip_grad_norm_(trainable, 2., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(targets, sources, 1 - EMA)
        if step == 9 or (step + 1) % 125 == 0:
            stats = totals.tolist()
            print(f"S{stage} E{epoch} {step+1}/{STEPS} CTC={stats[0]/((step+1)*BATCH):.4f} "
                  f"CE={stats[1]/max(sum(semantic_seen.values()),1):.4f} charKL={stats[2]/max(sum(single_seen.values()),1):.4f} "
                  f"{time.monotonic()-start:.1f}s", flush=True)
    observed = [seen[k] for k in range(6)]
    if observed != [STEPS * n for n in COUNTS[:3]] + [5250, 3150, 2100]:
        raise RuntimeError(f"Incorrect domain or release mix: {observed}")
    if stage == 4 and [semantic_seen[k] for k in range(6)] != observed[:3] + [0, 0, 0]:
        raise RuntimeError("Nonsemantic sample used for causal supervision or semantic row skipped")
    stats = totals.tolist()
    return {"train_ctc": stats[0] / (STEPS * BATCH), "train_ce": stats[1] / sum(semantic_seen.values()) if stage == 4 else None,
            "char_teacher_kl_T2": stats[2] / sum(single_seen.values()), "head_squared_distance": stats[3] / STEPS,
            "semantic_ce_counts": [semantic_seen[i] for i in range(6)],
            "single_label_kd_counts": [single_seen[i] for i in range(6)],
            "domain_exposures": dict(zip(NAMES, observed[:3] + [sum(observed[3:])], strict=True)),
            "version_exposures": dict(zip(VERSIONS, observed[3:], strict=True)),
            "trainable_parameters": sum(p.numel() for p in trainable), "train_seconds": time.monotonic() - start,
            "last_step_learning_rates": {g["name"]: g["lr"] for g in optimizer.param_groups}}


@torch.inference_mode()
def check_warm_start(mixed_bundle):
    old = legacy_skeleton(mixed_bundle["config"]).eval()
    old.load_state_dict(mixed_bundle["state"])
    new = from_mixed(mixed_bundle).eval()
    gen = torch.Generator().manual_seed(SEED)
    samples = torch.randn(2, 3, 48, 320, generator=gen)
    lengths = torch.tensor([17, 38])
    raw = old.features(samples)
    old_features = old.adapt(raw, lengths)
    encoded, memory = new.encode_pixels(samples, lengths)
    old_logits = old.base.head.head(old_features)
    new_logits = new.ctc_head(encoded)
    result = {"mode": "CPU FP32 eval, reproducible synthetic tensors", "mixed_sha256": checksum(MIXED),
              "max_abs_encoded_difference": float((old_features - encoded).abs().max()),
              "max_abs_logits_difference": float((old_logits - new_logits).abs().max()),
              "mixed_adapter_max_abs_contribution": float((old_features - raw).abs().max()),
              "logit_shape": list(new_logits.shape), "memory_shape": list(memory.shape)}
    if result["max_abs_logits_difference"] != 0 or result["mixed_adapter_max_abs_contribution"] == 0:
        raise RuntimeError(f"Mixed warm-start equality failed: {result}")
    return result


def source_manifest():
    folder = OUT / "protocol"
    folder.mkdir(parents=True, exist_ok=True)
    sources = ["train_sig_v4.py", "sig_model_v4.py", "sig_preprocess_v4.py", "sig_train_validation_v4.py",
               "sig_decoders.py", "ctc_prefix_v3.cpp", "sig_model_v3.py", "train_sig_v2.py", "sig_model_v2.py",
               "sig_preprocess.py", "train.py", "infer.py"]
    def dependency_digest(name, data):
        if name != "infer.py":
            return hashlib.sha256(data).hexdigest()
        # CLI routing is maintained alongside training. Only these operators and
        # constants are used by the frozen model and validation implementations.
        definitions = {"HandwritingRecognizer", "image_groups", "decode", "fuse_reparam_layer", "fuse_backbone"}
        constants = {"HEIGHT", "STRIDE", "MAX_WIDTH"}
        nodes = []
        for node in ast.parse(data).body:
            if getattr(node, "name", None) in definitions or (
                isinstance(node, ast.Assign) and any(getattr(t, "id", None) in constants for t in node.targets)
            ):
                nodes.append(node)
        tree = ast.Module(body=nodes, type_ignores=[])
        return hashlib.sha256(ast.dump(tree).encode()).hexdigest()

    paths = {name: dependency_digest(name, (ROOT / name).read_bytes()) for name in sources}
    snapshot = folder / "training_sources.tar.gz"
    if not snapshot.exists():
        temp = snapshot.with_suffix(".part")
        with tarfile.open(temp, "w:gz") as dst:
            for name in sources:
                dst.add(ROOT / name, arcname=name, recursive=False)
        temp.replace(snapshot)
    with tarfile.open(snapshot) as src:
        content = {name: src.extractfile(name).read() for name in sources}
        stored = {name: dependency_digest(name, content[name]) for name in sources}
    if paths != stored:
        raise RuntimeError("Trainer source differs from the archived training snapshot")
    return {"archived_files": {name: hashlib.sha256(content[name]).hexdigest() for name in sources},
            "inference_core_ast_sha256": paths["infer.py"], "archive_sha256": checksum(snapshot)}


def selected_bundle(model, chars, epoch, score):
    return {"arch_version": model.arch_version, "config": model.base.config.to_dict(), "characters": chars,
            "state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "selected_epoch": epoch, "selection_score": score, "ema_decay": EMA}


def qualifies_for_selection(stage, epoch, name_nll):
    return stage == 3 or (4 <= epoch <= 8 and math.isfinite(name_nll) and name_nll < 1.0)


def formal_stage(stage, dataset, valid, mixed_bundle, teacher, sources, workers):
    folder = OUT / STAGES[stage]
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "selection.json"
    weight = folder / "model.pt"
    protocol_path = folder / "protocol.json"
    parent = MIXED if stage == 3 else OUT / STAGES[3] / "model.pt"
    epochs = 14 if stage == 3 else 8
    chars = mixed_bundle["characters"]
    protocol = {"stage": stage, "epochs": epochs, "steps_per_epoch": STEPS, "examples_per_update": BATCH,
                "domain_counts": dict(zip(NAMES, COUNTS, strict=True)),
                "char_version_counts_per_epoch": dict(zip(VERSIONS, [5250, 3150, 2100], strict=True)),
                "char_version_sampling": "independent no-repeat version cycles; 147000/168000 unique rows in Stage 3, first complete cycle at total epoch 16",
                "selection": "For S3 score all 14 greedy epochs. For S4 first restrict to epochs 4-8 with open-name NLL < 1, then minimize mean(line CER, short CER, single error, open-name error) with true single-view top3 prefix candidates, exact CTC + .25*mean causal logp including EOS. Ties by name NLL then earliest.",
                "initialization": str(parent), "init_sha256": checksum(parent), "mixed_teacher_sha256": checksum(MIXED),
                "head_l2": ANCHOR, "distillation": {"weight": KD, "temperature": TEMPERATURE, "scope": "all and only len(label)==1, irrespective of domain"},
                "loss": "S3 all CTC; S4 semantics .7CTC+.3CE, chars-and-shorts CTC only; KL single labels only",
                "rates": {"S3_e1_2": [0,3e-4,0], "S3_e3_14": [5e-5,2.5e-4,8e-5],
                          "S4_e1_3": [0,0,0,5e-4], "S4_e4_8": [1e-5,5e-5,1e-5,2e-4]},
                "ema_reset": "After Stage 4 epoch 3 copy raw decoder state into EMA decoder",
                "precision": "CUDA BF16 forward, FP32 weights, CTCLoss and optional token cross-entropy",
                "ema_decay": EMA, "seed": SEED, "training_manifests": dataset.stats, "code_sha256": sources,
                "validation_manifests": {k: {"path": str(p), "rows": len(valid[k][0]), "sha256": checksum(p)}
                                         for k, p in VALID.items()}}
    # JSON round-trip canonicalizes integer label-length histogram keys.
    protocol = json.loads(json.dumps(protocol))
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Existing training protocol differs")
    if not protocol_path.exists():
        write_json(protocol_path, protocol)
    if lock.exists():
        release = json.loads(lock.read_text())
        if checksum(weight) != release["checkpoint_sha256"] or checksum(protocol_path) != release["protocol_sha256"]:
            raise ValueError("Finalized stage differs from its selection lock")
        print("Reused locked stage", stage, flush=True)
        return
    start = time.monotonic()
    torch.manual_seed(SEED + stage)
    if stage == 3:
        model = from_mixed(mixed_bundle)
        model.arch_version = "sig_v4_stage3"
    else:
        model, previous_chars, _ = load_v4(parent, "cpu")
        if previous_chars != chars:
            raise ValueError("Main and decoder vocabularies differ")
        model.decoder = CausalScorer(len(chars))
        model.arch_version = "sig_v4_stage4"
    model.cuda()
    model.base.model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    groups, _ = configure(model, stage, 1)
    optimizer = initialize_optimizer(groups)
    sampler = BalancedBatches(dataset)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=workers, collate_fn=collate_train,
                        persistent_workers=True, prefetch_factor=2, pin_memory=True)
    resume = folder / "resume.pt"
    history, winner = [], None
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["protocol_sha256"] != checksum(protocol_path):
            raise ValueError("Resume belongs to a different protocol")
        model.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        history, winner = state["history"], state["winner"]
        del state
    best = min(((r["score"], r["attention_nll_tiebreak"], r["epoch"]) for r in history
                if qualifies_for_selection(stage, r["epoch"], r["attention_nll_tiebreak"])),
               default=(math.inf, math.inf, 0))
    before_resume = sum(r["elapsed_seconds"] for r in history)
    torch.cuda.reset_peak_memory_stats()
    native = ValidationCTC(len(chars)) if stage == 4 else None
    for epoch in range(1 + len(history), epochs + 1):
        begin = time.monotonic()
        sampler.epoch = epoch - 1 + (14 if stage == 4 else 0)
        record = train_epoch(model, ema, teacher, loader, optimizer, stage, epoch)
        if stage == 4 and epoch == 3:
            before = max(float((a-b).abs().max()) for a,b in zip(ema.decoder.parameters(), model.decoder.parameters()))
            ema.decoder.load_state_dict(model.decoder.state_dict(), strict=True)
            if not all(torch.equal(a,b) for a,b in zip(ema.decoder.state_dict().values(),model.decoder.state_dict().values(),strict=True)):
                raise RuntimeError("Failed to reset decoder EMA")
            record["ema_decoder_reset"] = {"raw_ema_max_abs_before":before, "raw_ema_max_abs_after":0.0}
        val_start = time.monotonic()
        eligible = stage == 3 or epoch >= 4
        metrics, score = validate(ema, valid, chars, stage, native if stage == 4 and eligible else None)
        tie = metrics["names"].get("attention_teacher_nll_per_token", 0.0)
        record.update(epoch=epoch, eligible=eligible, decoding="ctc_top3_attention_0.25" if stage==4 and eligible else "greedy", validation=metrics, score=score, attention_nll_tiebreak=tie,
                      validation_seconds=time.monotonic() - val_start, elapsed_seconds=time.monotonic() - begin)
        if qualifies_for_selection(stage, epoch, tie) and (score, tie, epoch) < best:
            best = (score, tie, epoch)
            winner = selected_bundle(ema, chars, epoch, score)
        history.append(record)
        save_torch(resume, {"model": model.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(),
                            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(), "history": history,
                            "winner": winner, "protocol_sha256": checksum(protocol_path)})
        write_json(folder / "history.json", history)
        print(json.dumps({"stage": stage, "epoch": epoch, "validation": metrics, "score": score,
                          "elapsed_seconds": record["elapsed_seconds"]}, ensure_ascii=False), flush=True)
    if stage == 4 and not (4 <= best[2] <= 8 and best[1] < 1.0):
        raise RuntimeError(f"Eligible joint winner failed epoch/NLL requirement: {best}")
    save_torch(weight, winner)
    write_json(folder / "history.json", history)
    info = {"stage": stage, "arch_version": model.arch_version, "completed_epochs": len(history), "selected_epoch": best[2],
            "selection_score": best[0], "selected_validation": history[best[2]-1]["validation"],
            "checkpoint_sha256": checksum(weight), "protocol_sha256": checksum(protocol_path),
            "optimizer_updates": epochs * STEPS, "example_exposures": epochs * STEPS * BATCH,
            "domain_exposures": {n: epochs * STEPS * c for n, c in zip(NAMES, COUNTS, strict=True)},
            "char_version_exposures": {v: epochs * c for v, c in zip(VERSIONS, [5250, 3150, 2100], strict=True)},
            "model_parameters": sum(p.numel() for p in model.parameters()),
            "train_seconds": sum(r["train_seconds"] for r in history),
            "validation_seconds": sum(r["validation_seconds"] for r in history),
            "stage_wall_seconds": time.monotonic() - start + before_resume,
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(), "gpu": torch.cuda.get_device_name(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda}
    write_json(lock, info)
    print("LOCKED", json.dumps(info, ensure_ascii=False), flush=True)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["3", "4", "both"], default="both")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--warm-check", action="store_true", help="verify exact CPU mixed logits without training")
    parser.add_argument("--run-dir", type=Path, default=Path("artifacts/sig_v4/reproduction"),
                        help="Directory for a fresh run or resuming the same run")
    args = parser.parse_args()
    OUT = args.run_dir
    if checksum(MIXED) != MIXED_SHA:
        raise ValueError("Mixed initial weight has changed")
    torch.set_num_threads(2)
    mixed = torch.load(MIXED, map_location="cpu", weights_only=True)
    warm = check_warm_start(mixed)
    folder = OUT / "protocol"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "warm_start.json", warm)
    print("WARM", json.dumps(warm), flush=True)
    if args.warm_check:
        return
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires CUDA BF16")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.set_float32_matmul_precision("high")
    sources = source_manifest()
    dataset = MixedImages(mixed["characters"])
    valid = make_validation(VALID, args.workers)
    if [len(valid[k][0]) for k in VALID] != [4114, 2700, 2700, 800]:
        raise ValueError("Validation rosters differ from the predeclared four-domain sample sizes")
    teacher = legacy_skeleton(mixed["config"])
    teacher.load_state_dict(mixed["state"])
    teacher.cuda().eval().requires_grad_(False)
    teacher.base.model.to(memory_format=torch.channels_last)
    for stage in ([3, 4] if args.stage == "both" else [int(args.stage)]):
        formal_stage(stage, dataset, valid, mixed, teacher, sources, args.workers)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
