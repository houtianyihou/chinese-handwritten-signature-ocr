"""Train the SVTR residual adapter on original lines and isolated-character composites.

Run from the project root with the same pretrained encoder, vocabulary, fixed seed,
HWDB2 mini-batch order and number of optimizer updates as the line-only experiment.
"""
import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import PPOCRV5MobileRecForTextRecognition

from infer import HandwritingRecognizer, decode, load_predictor, predict_batch
from train import (batches, compressed_logits, eligible_targets, feature_bank, load_jsonl,
                   predicted_ids, score, write_json)


DOMAINS = ("lines", "short", "remainder")
WEIGHTS = (0.50, 0.30, 0.20)
EPOCHS = 5
BATCH = 32
SEED = 2026
LEARNING_RATE = 0.0005


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def get_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lines", type=Path, default=Path("data/processed"))
    p.add_argument("--characters", type=Path, default=Path("data/hwdb1/processed"))
    p.add_argument("--line-cache", type=Path, default=Path("data/feature_cache"))
    p.add_argument("--cache", type=Path, default=Path("data/hwdb1/mixed_feature_cache"))
    p.add_argument("--out", type=Path, default=Path("artifacts/hwdb12_mix"))
    p.add_argument("--original-model", type=Path, default=Path("artifacts/model.pt"))
    p.add_argument("--pretrained", type=Path, default=Path("data/pretrained/ppocrv5"))
    p.add_argument("--name-probe", type=Path, default=Path("data/name_probe/test.jsonl"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--extract-batch", type=int, default=48)
    return p.parse_args()


def protocol_for(args):
    manifests = [args.lines/(s+".jsonl") for s in ("train","val")]
    manifests += [args.characters/(s+".jsonl") for s in ("train","train_full","val")]
    return {
        "epochs": EPOCHS, "seed": SEED, "line_batch": BATCH, "lr": LEARNING_RATE,
        "adamw_weight_decay": 0.01, "gradient_clip_norm": 2.0,
        "domain_weights": dict(zip(DOMAINS, WEIGHTS)),
        "selection_rule": "Smallest arithmetic mean of raw held-out HWDB2 line CER and held-out HWDB1 short-string CER; earliest epoch on exact tie.",
        "coverage": "Every eligible HWDB2 line and every core short string each epoch; version-stratified, disjoint rotating fifths of remaining character composites, exhausting all eligible rows across five epochs.",
        "input_sha256": {str(p):digest(p) for p in manifests + [args.pretrained/"model.safetensors",args.original_model]},
        "code_sha256": {name:digest(Path(__file__).with_name(name)) for name in ("train_mixed.py","train.py","infer.py")},
    }


def make_bank(manifest, model, device, args, cache):
    settings = SimpleNamespace(cache=cache, pretrained=args.pretrained,
                               workers=args.workers, extract_batch=args.extract_batch)
    return feature_bank(manifest, model, device, settings)


def aligned_batches(indices, bank, steps, seed):
    """Use each row exactly once in similarly sized, roughly length-matched mini-batches."""
    ordered = sorted(indices, key=lambda i: bank.offsets[i, 1])
    quotient, extra = divmod(len(ordered), steps)
    if not quotient:
        raise ValueError("Each training domain must span all optimizer steps")
    rng = random.Random(seed)
    window = max(1, quotient+1)*8
    for i in range(0,len(ordered),window):
        section = ordered[i:i+window]
        rng.shuffle(section)
        ordered[i:i+window] = section
    sizes = [quotient+1]*extra + [quotient]*(steps-extra)
    rng.shuffle(sizes)
    result = []
    start = 0
    for size in sizes:
        result.append(ordered[start:start+size])
        start += size
    rng.shuffle(result)
    assert start == len(ordered)
    return result


def rotating_shards(bank, targets):
    by_version = defaultdict(list)
    for i in targets:
        by_version[bank.rows[i]["version"]].append(i)
    parts = [[] for _ in range(EPOCHS)]
    for version, rows in sorted(by_version.items()):
        random.Random(f"{SEED}:remaining:{version}").shuffle(rows)
        for n in range(EPOCHS):
            parts[n].extend(rows[n::EPOCHS])
    assert sum(map(len,parts)) == len(targets)
    return parts


def ctc_batch(model, bank, targets, indices, device):
    values,lengths = bank.batch(indices,device)
    labels = [targets[i] for i in indices]
    kept = sorted({0}.union(*labels))
    mapping = {symbol:j for j,symbol in enumerate(kept)}
    target = torch.tensor([mapping[c] for label in labels for c in label],device=device)
    encoded = model.adapt(values,lengths)
    logits = compressed_logits(model,encoded,torch.tensor(kept,device=device))
    return F.ctc_loss(logits.log_softmax(-1).transpose(0,1),target,
                      lengths.tolist(),[len(label) for label in labels],blank=0)


def exposure(bank, indices):
    counts = defaultdict(lambda:{"rows":0,"reference_chars":0})
    for i in indices:
        row = bank.rows[i]
        group = counts[row["version"]]
        group["rows"] += 1
        group["reference_chars"] += len(row["text"])
    return dict(counts)


def train_one(model, banks, targets, remainder, optimizer, device, epoch):
    model.eval()
    model.transformer.train()
    model.projection.train()
    line_batches = batches(targets["lines"],banks["lines"],BATCH,SEED+epoch)
    steps = len(line_batches)
    domain_batches = (
        line_batches,
        aligned_batches(targets["short"],banks["short"],steps,SEED+100+epoch),
        aligned_batches(remainder,banks["remainder"],steps,SEED+200+epoch),
    )
    sums = defaultdict(float)
    counts = defaultdict(int)
    for step, groups in enumerate(zip(*domain_batches,strict=True),1):
        optimizer.zero_grad(set_to_none=True)
        for key,weight,indices in zip(DOMAINS,WEIGHTS,groups,strict=True):
            loss = ctc_batch(model,banks[key],targets[key],indices,device)
            if not torch.isfinite(loss):
                raise ArithmeticError(f"Nonfinite CTC for {key} in epoch {epoch} step {step}")
            (weight*loss).backward()
            sums[key] += float(loss.detach())*len(indices)
            counts[key] += len(indices)
        torch.nn.utils.clip_grad_norm_([*model.transformer.parameters(),*model.projection.parameters()],2.0)
        optimizer.step()
        if step == 10 or step % 200 == 0:
            means = {key:round(sums[key]/counts[key],4) for key in DOMAINS}
            print(f"epoch {epoch} step {step}/{steps} cumulative domain losses {means}",flush=True)
    return {"steps":steps,"mean_ctc_by_domain":{k:sums[k]/counts[k] for k in DOMAINS},
            "rows_by_domain":dict(counts),"rotating_shard":exposure(banks["remainder"],remainder)}


@torch.inference_mode()
def predictions(model,bank,chars,device):
    model.eval()
    result = [""]*len(bank.rows)
    for ids in batches(range(len(result)),bank,BATCH):
        features,lengths = bank.batch(ids,device)
        pred_ids = predicted_ids(model,features,lengths,False)
        texts = decode(pred_ids,lengths.tolist(),chars)
        for index,text in zip(ids,texts,strict=True):
            result[index] = text
    return result


def validation_score(model,bank,chars,device):
    texts = predictions(model,bank,chars,device)
    return score([{"text":row["text"],"output":text} for row,text in zip(bank.rows,texts,strict=True)],"output")


def save_weights(path,model,chars,record):
    temp = path.with_suffix(".part")
    obj = {"config":model.base.config.to_dict(),"state":model.state_dict(),"characters":chars,
           "epoch":record["epoch"],"val_cer":record["validation_lines"]["cer"],
           "val_hwdb1_short_cer":record["validation_shorts"]["cer"],"selection_score":record["selection_score"],
           "source":"PaddlePaddle/PP-OCRv5_mobile_rec_safetensors"}
    torch.save(obj,temp)
    temp.replace(path)


def save_resume(path,model,optimizer,protocol_hash,history):
    temp = path.with_suffix(".part")
    torch.save({"transformer":model.transformer.state_dict(),"projection":model.projection.state_dict(),
                "optimizer":optimizer.state_dict(),"cpu_rng":torch.random.get_rng_state(),
                "cuda_rng":torch.cuda.get_rng_state(),"protocol_sha256":protocol_hash,"history":history},temp)
    temp.replace(path)


def train_and_select(args, model, chars, device, protocol_hash):
    cache = args.cache
    banks = {
        "lines": make_bank(args.lines/"train.jsonl",model,device,args,args.line_cache),
        "short": make_bank(args.characters/"train.jsonl",model,device,args,cache),
        "remainder": make_bank(args.characters/"train_full.jsonl",model,device,args,cache),
    }
    valid_lines = make_bank(args.lines/"val.jsonl",model,device,args,args.line_cache)
    valid_shorts = make_bank(args.characters/"val.jsonl",model,device,args,cache)
    torch.cuda.empty_cache()
    targets = {}
    eligibility = {}
    for k,bank in banks.items():
        targets[k],exclusions = eligible_targets(bank,chars)
        eligibility[k] = {"input_rows":len(bank.rows),"excluded_rows_by_reason":exclusions,
                          "eligible_rows":len(targets[k]),"eligible_by_version":exposure(bank,targets[k])}
    write_json(args.out/"training_eligibility.json",eligibility)
    shards = rotating_shards(banks["remainder"],targets["remainder"])
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=LEARNING_RATE,weight_decay=0.01)
    resume = cache/"training_resume.pt"
    history = []
    if resume.is_file():
        state = torch.load(resume,weights_only=True,map_location="cpu")
        if state["protocol_sha256"] != protocol_hash:
            raise ValueError("Resume state belongs to a different training protocol")
        model.transformer.load_state_dict(state["transformer"])
        model.projection.load_state_dict(state["projection"])
        optimizer.load_state_dict(state["optimizer"])
        torch.random.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        history = state["history"]
    best_score = min((r["selection_score"] for r in history),default=float("inf"))
    for epoch in range(1+len(history),EPOCHS+1):
        start = time.monotonic()
        record = train_one(model,banks,targets,shards[epoch-1],optimizer,device,epoch)
        record["epoch"] = epoch
        record["validation_lines"] = validation_score(model,valid_lines,chars,device)
        record["validation_shorts"] = validation_score(model,valid_shorts,chars,device)
        record["selection_score"] = (record["validation_lines"]["cer"]+record["validation_shorts"]["cer"])/2
        record["seconds"] = time.monotonic()-start
        print(json.dumps(record,ensure_ascii=False),flush=True)
        if record["selection_score"] < best_score:
            best_score = record["selection_score"]
            save_weights(args.out/"model.pt",model,chars,record)
        history.append(record)
        write_json(args.out/"history.json",history)
        save_resume(resume,model,optimizer,protocol_hash,history)
    selected = min(history,key=lambda r:r["selection_score"])
    epoch = selected["epoch"]
    result = {
        "selected_epoch":epoch,"selection_score":selected["selection_score"],
        "checkpoint_sha256":digest(args.out/"model.pt"),"protocol_sha256":protocol_hash,
        "completed_epochs":len(history),"validation_lines":selected["validation_lines"],
        "validation_shorts":selected["validation_shorts"],
        "selection_exposure_remainder":exposure(banks["remainder"],(i for shard in shards[:epoch] for i in shard)),
        "full_run_exposure_remainder":eligibility["remainder"]["eligible_by_version"],
        "selection_core_and_line_exposure":{d:eligibility[d]["eligible_by_version"] for d in ("lines","short")},
        "peak_allocated_gpu_bytes":torch.cuda.max_memory_allocated(device),
        "torch":str(torch.__version__),"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(device),
    }
    write_json(args.out/"selection.json",result)
    print("Selection locked",json.dumps(result,ensure_ascii=False),flush=True)


def row_results(rows,old,new,output):
    paired = []
    tmp = output.with_suffix(".part")
    with tmp.open("w",encoding="utf-8") as f:
        for row,a,b in zip(rows,old,new,strict=True):
            r = {k:row[k] for k in ("id","image","text","writer","version","page","line") if k in row}
            r.update(old=a,new=b)
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
            paired.append(r)
    tmp.replace(output)
    sets = defaultdict(list)
    for r in paired:
        sets["all"].append(r)
        sets["version_"+r["version"]].append(r)
        n = len(r["text"])
        if n in (1,2,3,4):
            sets["length_"+str(n)].append(r)
    return {name:{key:score(items,key) for key in ("old","new")} for name,items in sets.items()}


def old_parity(path,previous):
    if not previous.is_file():
        return {"checked":False}
    old = load_jsonl(previous)
    new = load_jsonl(path)
    assert len(old) == len(new)
    for a,b in zip(old,new,strict=True):
        assert (a["image"],a["text"]) == (b["image"],b["text"])
    exact = sum(a["adapted"] == b["old"] for a,b in zip(old,new,strict=True))
    return {"checked":True,"total":len(old),"identical_old_predictions":exact,
            "different_old_predictions":len(old)-exact,"previous_prediction_sha256":digest(previous)}


def test_selected(args,device):
    prior = load_predictor(args.original_model,str(device))
    candidate = load_predictor(args.out/"model.pt",str(device))
    assert prior[1] == candidate[1]
    results = {}
    for key,manifest,cache in (
        ("test_hwdb2",args.lines/"test.jsonl",args.line_cache),
        ("test_hwdb1_short",args.characters/"test.jsonl",args.cache),
        ("test_hwdb1_single",args.characters/"test_single.jsonl",args.cache),
    ):
        bank = make_bank(manifest,candidate[0],device,args,cache)
        before = predictions(prior[0],bank,prior[1],device)
        after = predictions(candidate[0],bank,candidate[1],device)
        out = args.out/(key+"_predictions.jsonl")
        results[key] = row_results(bank.rows,before,after,out)
        if key == "test_hwdb2":
            results["old_hwdb2_recheck"] = old_parity(out,args.original_model.parent/"test_predictions.jsonl")
    # Match the deployment defaults and fixed 16-image batches used in the prior proxy evaluation.
    torch.set_float32_matmul_precision("highest")
    rows = load_jsonl(args.name_probe)
    before = []
    after = []
    for i in range(0,len(rows),16):
        images = []
        for r in rows[i:i+16]:
            with Image.open(r["image"]) as im:
                images.append(im.convert("L"))
        before.extend(predict_batch(prior,images))
        after.extend(predict_batch(candidate,images))
    out = args.out/"test_name_probe_predictions.jsonl"
    results["test_name_probe"] = row_results(rows,before,after,out)
    results["old_name_recheck"] = old_parity(out,args.original_model.parent/"name_predictions.jsonl")
    results["evaluated_manifests_sha256"] = {str(p):digest(p) for p in
        (args.lines/"test.jsonl",args.characters/"test.jsonl",args.characters/"test_single.jsonl",args.name_probe)}
    write_json(args.out/"eval_metrics.json",results)
    print("Completed paired tests",flush=True)


def main():
    args = get_args()
    args.out.mkdir(parents=True,exist_ok=True)
    args.cache.mkdir(parents=True,exist_ok=True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    protocol = protocol_for(args)
    path = args.out/"protocol.json"
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise ValueError("A different immutable protocol is present in the output directory")
    write_json(path,protocol)
    protocol_hash = digest(path)
    lock = args.out/"selection.json"
    if not lock.exists():
        base = PPOCRV5MobileRecForTextRecognition.from_pretrained(args.pretrained,local_files_only=True)
        chars = json.loads((args.pretrained/"preprocessor_config.json").read_text())["character_list"]
        model = HandwritingRecognizer(base).prepare_device(device)
        train_and_select(args,model,chars,device,protocol_hash)
        del model, base
        torch.cuda.empty_cache()
    selected = json.loads(lock.read_text())
    if selected["protocol_sha256"] != protocol_hash or selected["checkpoint_sha256"] != digest(args.out/"model.pt"):
        raise ValueError("Selection/checkpoint hash mismatch")
    test_selected(args,device)


if __name__ == "__main__":
    main()
