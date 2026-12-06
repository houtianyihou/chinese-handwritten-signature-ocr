"""Paired old/new prediction audit with writer-cluster bootstrap on each held-out task."""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from infer import load_predictor, predict_batch
from train import load_jsonl, write_json


def audit(rows):
    cluster = defaultdict(lambda:np.zeros(4,dtype=np.int64))
    pairs = Counter()
    for r in rows:
        old,right = r["old"] == r["text"],r["new"] == r["text"]
        pairs[("old_correct" if old else "old_error")+("_new_correct" if right else "_new_error")] += 1
        delta_edits = Levenshtein.distance(r["new"],r["text"])-Levenshtein.distance(r["old"],r["text"])
        cluster[r["writer"]] += [len(r["text"]),1,delta_edits,int(right)-int(old)]
    vectors = np.stack(list(cluster.values()))
    rng = np.random.default_rng(2026)
    sampled = rng.integers(len(vectors),size=(3000,len(vectors)))
    agg = vectors[sampled].sum(axis=1)
    cer = agg[:,2]/agg[:,0]
    exact = agg[:,3]/agg[:,1]
    total = vectors.sum(axis=0)
    return {"writers":len(cluster),"rows":len(rows),"reference_chars":int(total[0]),"transitions":dict(pairs),
            "new_minus_old_cer":float(total[2]/total[0]),"new_minus_old_exact_rate":float(total[3]/total[1]),
            "writer_bootstrap_reps":len(sampled),"seed":2026,
            "percentile_95_cer_delta":np.quantile(cer,[0.025,0.975]).tolist(),
            "percentile_95_exact_delta":np.quantile(exact,[0.025,0.975]).tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=Path("artifacts/hwdb12_mix"))
    p.add_argument("--old",type=Path,default=Path("artifacts/model.pt"))
    args=p.parse_args()
    old=load_predictor(args.old)
    new=load_predictor(args.run/"model.pt")
    torch.set_num_threads(2)
    result={}
    for p in sorted(args.run.glob("*_predictions.jsonl")):
        task=p.name.removesuffix("_predictions.jsonl")
        rows=load_jsonl(p)
        result[task]=audit(rows)
        rng=random.Random(2026)
        versions=sorted({r["version"] for r in rows})
        probe=[]
        for version in versions:
            by_version=[r for r in rows if r["version"]==version]
            probe.extend(rng.sample(by_version,min(8,len(by_version))))
        images=[]
        for r in probe:
            with Image.open(r["image"]) as im:
                images.append(im.copy())
        matches={}
        for name,predictor in (("old",old),("new",new)):
            predicted=predict_batch(predictor,images)
            matches[name]=sum(pred==r[name] for pred,r in zip(predicted,probe,strict=True))
        result[task]["checkpoint_reload_matches"]={"rows":len(probe),**matches}
    write_json(args.run/"paired_audit.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
