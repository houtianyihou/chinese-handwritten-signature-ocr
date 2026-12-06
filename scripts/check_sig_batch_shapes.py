"""Verify singleton vs two batched orderings on fixed, validation-only input cohorts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from infer_v2 import load_predictor_v2, predict_batch_v2
from tune_sig_decode import DOMAINS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    p=load_predictor_v2(args.checkpoint)
    result={"checkpoint_sha256":hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),"domains":{}}
    if p.stage=="stage4":
        lock=ROOT/"artifacts/sig_v2/stage4_hybrid_attn/decode_selection.json"
        result["decode_selection_sha256"]=hashlib.sha256(lock.read_bytes()).hexdigest()
    for name,(path,mode) in DOMAINS.items():
        rows=[json.loads(s) for s in (ROOT/path).read_text().splitlines()]
        def stable(row):
            return hashlib.sha256(("deployment-consistency|"+row["image"]).encode()).digest()
        rows=sorted(rows,key=stable)[:160 if name=="names" else 64]
        images=[]
        for row in rows:
            with Image.open(ROOT/row["image"]) as image:
                images.append(image.convert("L"))
        for im in images[:3]:
            predict_batch_v2(p,[im],mode)
        singles=[]; latency=[]
        for im in images:
            start=time.perf_counter()
            singles.extend(predict_batch_v2(p,[im],mode))
            latency.append((time.perf_counter()-start)*1000)
        forward=predict_batch_v2(p,images,mode,32)
        reverse=predict_batch_v2(p,images[::-1],mode,11)[::-1]
        different=[{"image":r["image"],"single":a,"batch":b,"reverse":c}
                   for r,a,b,c in zip(rows,singles,forward,reverse) if a!=b or b!=c]
        result["domains"][name]={"n":len(rows),"mismatches":len(different),"examples":different,
                                 "p50_ms":float(np.median(latency)),"p95_ms":float(np.percentile(latency,95))}
        print(name,result["domains"][name],flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    temp=args.out.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    temp.replace(args.out)
    if any(v["mismatches"] for v in result["domains"].values()):
        raise RuntimeError("Singleton/batch mismatch; see "+str(args.out))


if __name__=="__main__":
    main()
