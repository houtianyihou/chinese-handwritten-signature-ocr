"""Cache frozen visual features, train an identity-initialized Transformer, and evaluate CTC OCR."""
import argparse
import hashlib
import json
import math
import random
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from rapidfuzz.distance import Levenshtein
from torch.utils.data import Dataset, DataLoader
from transformers import PPOCRV5MobileRecForTextRecognition

from infer import HandwritingRecognizer, decode, image_groups, prepare_image


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + ".part")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def load_jsonl(path):
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


class LineImages(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        with Image.open(self.rows[idx]["image"]) as image:
            return idx, prepare_image(image)


def as_list(items):
    return items


class FeatureBank:
    """Store frozen 120-dimensional vectors on disk instead of repeatedly evaluating the CNN."""
    def __init__(self, rows, vectors, offsets):
        self.rows = rows
        self.vectors = vectors
        self.offsets = offsets

    def batch(self, indices, device):
        lengths = [int(self.offsets[i, 1]) for i in indices]
        data = np.zeros((len(indices), max(lengths), self.vectors.shape[-1]), dtype=np.float32)
        for j, (i, length) in enumerate(zip(indices, lengths)):
            start = self.offsets[i, 0]
            data[j, :length] = self.vectors[start:start+length]
        return torch.from_numpy(data).to(device), torch.tensor(lengths, device=device)


@torch.inference_mode()
def feature_bank(path, model, device, args):
    rows = load_jsonl(path)
    cache = args.cache / path.stem
    cache.mkdir(parents=True, exist_ok=True)
    metadata = cache / "manifest.json"
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    # Include the entire preprocessing implementation so incompatible old caches are never reused.
    code_hash = hashlib.sha256(Path(__file__).with_name("infer.py").read_bytes()).hexdigest()
    key = {"manifest_sha256":fingerprint, "code_sha256":code_hash, "rows":len(rows),
           "encoder_weights": hashlib.sha256((args.pretrained / "model.safetensors").read_bytes()).hexdigest(),
           "precision":"fused-fp16-cuda-fp32-cache", "features":model.base.config.hidden_size}
    data_path = cache / "features.f32"
    offsets_path = cache / "offsets.npy"
    if not (metadata.exists() and data_path.exists() and offsets_path.exists() and
            json.loads(metadata.read_text()) == key):
        print(f"Extracting {len(rows)} lines from {path}", flush=True)
        ids = sorted(range(len(rows)), key=lambda i: rows[i]["width"] / rows[i]["height"])
        loader = DataLoader(LineImages(rows), batch_size=128, sampler=ids,
                            num_workers=args.workers, collate_fn=as_list)
        offsets = np.zeros((len(rows), 2), dtype=np.int64)
        start = time.monotonic()
        pointer = done = 0
        model.eval()
        waiting = defaultdict(list)
        with (cache / "features.part").open("wb") as output:
            def flush(items):
                nonlocal pointer, done
                arrays = [arr for _, arr in items]
                for selected, pixels, lengths in image_groups(arrays, args.extract_batch):
                    pixels = pixels.to(device).contiguous(memory_format=torch.channels_last)
                    features = model.features(pixels).cpu().numpy()
                    for j, (local, length) in enumerate(zip(selected, lengths)):
                        idx = items[local][0]
                        if length > features.shape[1]:
                            raise ValueError(f"Stride mismatch: {length} > {features.shape[1]}")
                        output.write(features[j, :length].tobytes())
                        offsets[idx] = (pointer, length)
                        pointer += length
                done += len(items)

            for items in loader:
                previous = done
                for idx, arr in items:
                    bucket = max(320, math.ceil(arr.shape[1] / 64) * 64)
                    group = waiting[bucket]
                    group.append((idx, arr))
                    if len(group) == args.extract_batch:
                        flush(group)
                        group.clear()
                if done // 2048 > previous // 2048:
                    print(f"  features {path.stem} {done}/{len(rows)} elapsed={time.monotonic()-start:.1f}s", flush=True)
            for group in waiting.values():
                if group:
                    flush(group)
            print(f"  features {path.stem} {done}/{len(rows)} elapsed={time.monotonic()-start:.1f}s", flush=True)
        (cache / "features.part").replace(data_path)
        np.save(offsets_path, offsets)
        write_json(metadata, key)
    offsets = np.load(offsets_path)
    dim = model.base.config.hidden_size
    vectors = np.memmap(data_path, dtype="float32", mode="r").reshape(-1, dim)
    assert offsets.shape == (len(rows), 2) and (offsets[:,1] > 0).all()
    assert len(vectors) == offsets[:,1].sum()
    return FeatureBank(rows, vectors, offsets)


def batches(indices, bank, batch_size, seed=None):
    ids = sorted(indices, key=lambda i: bank.offsets[i, 1])
    rng = random.Random(seed)
    if seed is not None:
        windows = [ids[i:i+batch_size*8] for i in range(0, len(ids), batch_size*8)]
        for window in windows:
            rng.shuffle(window)
        ids = [idx for window in windows for idx in window]
    result = [ids[i:i+batch_size] for i in range(0, len(ids), batch_size)]
    if seed is not None:
        rng.shuffle(result)
    return result


def eligible_targets(bank, chars):
    lookup = {c:i for i,c in enumerate(chars) if i}
    targets = {}
    exclusions = Counter()
    for i, row in enumerate(bank.rows):
        text = row["text"]
        if not text or any(c not in lookup for c in text):
            exclusions["empty_or_out_of_vocabulary"] += 1
            continue
        label = [lookup[c] for c in text]
        required = len(label) + sum(x == y for x,y in zip(label, label[1:]))
        if required > bank.offsets[i,1]:
            exclusions["ctc_alignment_too_long"] += 1
            continue
        targets[i] = label
    return targets, dict(exclusions)


class OtherClassLogsumexp(torch.autograd.Function):
    """Exact log-sum-exp over non-target classes with bounded GPU memory.

    For a frozen classifier the derivative wrt a frame is the softmax-weighted
    mean of its classifier vectors. Save that mean instead of all class logits.
    """
    @staticmethod
    def forward(ctx, encoded, weights, bias, selected):
        frames = encoded.detach().reshape(-1, encoded.shape[-1])
        means = torch.empty_like(frames)
        logz = frames.new_empty((len(frames), 1))
        for start in range(0, len(frames), 384):
            part = slice(start, start+384)
            logits = F.linear(frames[part], weights, bias)
            logits[:, selected] = -torch.inf
            logz[part] = logits.logsumexp(-1, keepdim=True)
            probs = logits.sub_(logz[part]).exp_()
            means[part] = probs @ weights
        ctx.save_for_backward(means.reshape_as(encoded))
        return logz.reshape(*encoded.shape[:-1], 1)

    @staticmethod
    def backward(ctx, grad_output):
        (means,) = ctx.saved_tensors
        return grad_output * means, None, None, None


def compressed_logits(model, encoded, selected):
    head = model.base.head.head
    chosen = F.linear(encoded, head.weight[selected], head.bias[selected])
    remainder = OtherClassLogsumexp.apply(encoded, head.weight, head.bias, selected)
    return torch.cat([chosen, remainder], dim=-1)


def predicted_ids(model, features, lengths, baseline):
    encoded = features if baseline else model.adapt(features, lengths)
    flat = encoded.reshape(-1, encoded.shape[-1])
    # Only per-frame winning labels are needed during evaluation.
    parts = [model.base.head.head(chunk).argmax(-1) for chunk in flat.split(384)]
    return torch.cat(parts).view(encoded.shape[:2]).cpu().tolist()


def train_epoch(model, bank, targets, optimizer, device, args, epoch):
    model.eval()
    model.transformer.train()
    model.projection.train()
    seqs = batches(targets.keys(), bank, args.batch, args.seed+epoch)
    total = n = 0
    for step, indices in enumerate(seqs, start=1):
        values, lengths = bank.batch(indices, device)
        labels = [targets[i] for i in indices]
        # Merge all classes absent from the batch targets into one unused class.
        # Its exp(logit) is the sum of their exp(logit), so CTC retains both the
        # original full-vocabulary normalizer and its gradient.
        selected = sorted({0}.union(*labels))
        remap = {old:new for new,old in enumerate(selected)}
        y = torch.tensor([remap[ch] for seq in labels for ch in seq], device=device)
        target_lengths = [len(seq) for seq in labels]
        encoded = model.adapt(values, lengths)
        ids = torch.tensor(selected, device=device)
        log_p = F.log_softmax(compressed_logits(model, encoded, ids), dim=-1)
        loss = F.ctc_loss(log_p.transpose(0,1), y, lengths.tolist(), target_lengths, blank=0)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Invalid CTC loss for {indices}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*model.transformer.parameters(), *model.projection.parameters()], 2.0)
        optimizer.step()
        total += loss.detach().item() * len(indices)
        n += len(indices)
        if step == 10 or step % 100 == 0:
            print(f"  epoch={epoch} step={step}/{len(seqs)} loss={total/n:.4f}", flush=True)
    return total / n


def score(records, field):
    edits = chars = exact = 0
    normalized_edits = normalized_chars = normalized_exact = 0
    for row in records:
        truth, pred = row["text"], row[field]
        chars += len(truth)
        edits += Levenshtein.distance(truth, pred)
        exact += int(truth == pred)
        a, b = unicodedata.normalize("NFKC",truth), unicodedata.normalize("NFKC",pred)
        normalized_edits += Levenshtein.distance(a,b)
        normalized_chars += len(a)
        normalized_exact += int(a == b)
    return {"lines":len(records), "reference_chars":chars, "edits":edits, "exact_lines":exact,
            "cer":edits/max(1,chars), "exact_rate":exact/max(1,len(records)),
            "nfkc_cer":normalized_edits/max(1,normalized_chars), "nfkc_exact_rate":normalized_exact/max(1,len(records))}


@torch.inference_mode()
def evaluate(model, bank, chars, device, args, modes, save=None):
    model.eval()
    records = [dict(row) for row in bank.rows]
    for indices in batches(range(len(records)), bank, args.batch):
        features, lengths = bank.batch(indices, device)
        seq_lengths = lengths.tolist()
        for mode in modes:
            ids = predicted_ids(model, features, lengths, baseline=mode == "baseline")
            for i, text in zip(indices, decode(ids,seq_lengths,chars)):
                records[i][mode] = text
    if save:
        part = save.with_suffix(".jsonl.part")
        with part.open("w",encoding="utf-8") as out:
            for row in records:
                out.write(json.dumps(row,ensure_ascii=False)+"\n")
        part.replace(save)
    subsets = defaultdict(list)
    for row in records:
        subsets["all"].append(row)
        subsets["HWDB"+row["version"]].append(row)
        if 2 <= len(row["text"]) <= 4:
            subsets["length_2_to_4"].append(row)
    return {name:{mode:score(rows,mode) for mode in modes} for name,rows in subsets.items()}


def save_checkpoint(path, model, chars, epoch, valid):
    temp = path.with_suffix(".part")
    torch.save({"config":model.base.config.to_dict(), "state":model.state_dict(),
                "characters":chars, "epoch":epoch, "val_cer":valid,
                "source":"PaddlePaddle/PP-OCRv5_mobile_rec_safetensors"}, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("data/processed"))
    parser.add_argument("--pretrained",type=Path,default=Path("data/pretrained/ppocrv5"))
    parser.add_argument("--cache",type=Path,default=Path("data/feature_cache"))
    parser.add_argument("--out",type=Path,default=Path("artifacts"))
    parser.add_argument("--epochs",type=int,default=3)
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--extract-batch",type=int,default=24)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--lr",type=float,default=0.0005)
    parser.add_argument("--seed",type=int,default=2026)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--cache-only",choices=["train","val","test"])
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    base = PPOCRV5MobileRecForTextRecognition.from_pretrained(args.pretrained,local_files_only=True)
    chars = json.loads((args.pretrained/"preprocessor_config.json").read_text())["character_list"]
    assert len(chars) == base.head.head.out_features
    model = HandwritingRecognizer(base).prepare_device(device)
    if args.cache_only:
        feature_bank(args.data/(args.cache_only+".jsonl"),model,device,args)
        return
    train = feature_bank(args.data/"train.jsonl",model,device,args)
    valid = feature_bank(args.data/"val.jsonl",model,device,args)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    targets,excluded = eligible_targets(train,chars)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=args.lr, weight_decay=0.01)
    baseline_val = evaluate(model,valid,chars,device,args,["baseline"])["all"]["baseline"]
    print("baseline validation",baseline_val,flush=True)
    history = []
    best = float("inf")
    for epoch in range(1,args.epochs+1):
        start = time.monotonic()
        loss = train_epoch(model,train,targets,optimizer,device,args,epoch)
        val = evaluate(model,valid,chars,device,args,["adapted"])["all"]["adapted"]
        record = {"epoch":epoch,"train_ctc":loss,"val":val,"seconds":time.monotonic()-start}
        print(json.dumps(record),flush=True)
        history.append(record)
        write_json(args.out/"history.json",{"baseline_val":baseline_val,"epochs":history})
        if val["cer"] < best:
            best = val["cer"]
            save_checkpoint(args.out/"model.pt",model,chars,epoch,best)
    saved = torch.load(args.out/"model.pt",weights_only=True,map_location="cpu")
    model.load_state_dict(saved["state"])
    test = feature_bank(args.data/"test.jsonl",model,device,args)
    metrics = evaluate(model,test,chars,device,args,["baseline","adapted"],args.out/"test_predictions.jsonl")
    params = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    run = {"args":params,"trained_lines":len(targets),"excluded_training":excluded,"train_total":len(train.rows),
           "validation_total":len(valid.rows),"selected_epoch":saved["epoch"],"best_val_cer":saved["val_cer"],
           "model_parameters":sum(p.numel() for p in model.parameters()),
           "trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
           "torch":str(torch.__version__),"cuda":torch.version.cuda,
           "hardware":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
           "peak_allocated_gpu_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0}
    write_json(args.out/"test_metrics.json",metrics)
    write_json(args.out/"training_run.json",run)
    print(json.dumps({"run":run,"test":metrics["all"]},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
