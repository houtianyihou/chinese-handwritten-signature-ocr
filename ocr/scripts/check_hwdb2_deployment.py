"""Replay the official HWDB2 lines in fixed deployment-order batches with both selected models."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys
import time

from PIL import Image
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from infer import load_predictor, predict_batch
from train import load_jsonl, score, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=Path("artifacts/hwdb12_mix"))
    parser.add_argument("--old",type=Path,default=Path("artifacts/model.pt"))
    parser.add_argument("--manifest",type=Path,default=Path("data/processed/test.jsonl"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    old = load_predictor(args.old,"cuda")
    new = load_predictor(args.run/"model.pt","cuda")
    frozen_equal = all(torch.equal(p,new[0].base.state_dict()[k]) for k,p in old[0].base.state_dict().items())
    assert frozen_equal
    rows = load_jsonl(args.manifest)
    cache_path = args.run/"test_hwdb2_predictions.jsonl"
    cached = load_jsonl(cache_path)
    assert len(rows) == len(cached)
    deployed = []
    differences = {"old":[],"new":[]}
    digest = hashlib.sha256()
    start = time.monotonic()
    for i in range(0,len(rows),16):
        part = rows[i:i+16]
        images = []
        for r in part:
            with Image.open(r["image"]) as im:
                images.append(im.convert("L"))
        before = predict_batch(old,images,batch_size=16)
        after = predict_batch(new,images,batch_size=16)
        for row,cache,b,a in zip(part,cached[i:i+16],before,after,strict=True):
            assert (row["image"],row["text"]) == (cache["image"],cache["text"])
            rec = {"image":row["image"],"version":row["version"],"text":row["text"],"old":b,"new":a}
            deployed.append(rec)
            digest.update((json.dumps(rec,ensure_ascii=False,sort_keys=True)+"\n").encode())
            for mode in ("old","new"):
                if rec[mode] != cache[mode]:
                    differences[mode].append({"image":row["image"],"version":row["version"],"text":row["text"],
                                              "cached":cache[mode],"deployed":rec[mode]})
        if i%1024 == 0 or i+16>=len(rows):
            print(f"{min(i+16,len(rows))}/{len(rows)} in {time.monotonic()-start:.1f}s",flush=True)
    subsets = defaultdict(list)
    for r in deployed:
        subsets["all"].append(r)
        subsets["version_"+r["version"]].append(r)
    metrics = {name:{mode:score(items,mode) for mode in ("old","new")} for name,items in subsets.items()}
    for group,scores in metrics.items():
        for mode in ("old","new"):
            diffs = differences[mode]
            scores[mode]["differing_texts_from_cached"] = sum(group=="all" or group=="version_"+r["version"] for r in diffs)
    result = {"input_manifest":str(args.manifest),"manifest_sha256":hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "old_sha256":hashlib.sha256(args.old.read_bytes()).hexdigest(),
              "new_sha256":hashlib.sha256((args.run/"model.pt").read_bytes()).hexdigest(),
              "cached_predictions_sha256":hashlib.sha256(cache_path.read_bytes()).hexdigest(),
              "deployed_predictions_sha256":digest.hexdigest(),
              "rows":len(rows),"batch":16,"order":"unchanged original HWDB2 test manifest",
              "precision":torch.get_float32_matmul_precision(),"device":torch.cuda.get_device_name(),
              "frozen_base_weights_identical":frozen_equal,"elapsed_seconds":time.monotonic()-start,
              "metrics":metrics,"differences":differences}
    write_json(args.run/"deployment_hwdb2.json",result)
    print(json.dumps(metrics,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
