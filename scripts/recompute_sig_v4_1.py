"""Recompute the six-domain metrics and all paired intervals offline from per-writer sufficient counts."""
import argparse
import json
from pathlib import Path

import numpy as np


def rates(v):
    n,c,ok,ed=map(int,v)
    return {"images":n,"chars":c,"correct":ok,"edits":ed,"exact_rate":ok/n,"cer":ed/c}


def compute(raw):
    methods=raw["historical_methods"]+raw["methods"]
    out={k:v for k,v in raw.items() if k!="tasks"}
    result={}
    for task,records in raw["tasks"].items():
        ids=sorted(records["authors"])
        base=np.array([records["authors"][w] for w in ids],dtype=np.int64)
        if base.shape!=(len(ids),len(methods),4) or not np.all(base[:,0:1,:2]==base[:,:,:2]):
            raise ValueError("Nonidentical paired denominators")
        indices=np.random.default_rng(raw["bootstrap"]["seed"]).integers(len(ids),size=(raw["bootstrap"]["draws"],len(ids)))
        weights=np.array([np.bincount(k,minlength=len(ids)) for k in indices])
        total=base.sum(axis=0)
        sums=(weights@base.reshape((len(ids),-1))).reshape((-1,len(methods),4))
        percentages=100*sums[:,:,2:]/sums[:,:,:2]
        est=100*total[:,2:]/total[:,:2]
        models={}
        for i,m in enumerate(methods):
            acc,cer=np.percentile(percentages[:,i,:],[2.5,97.5],axis=0).T.tolist()
            paired={}
            for j,c in enumerate(methods):
                ci=np.percentile(percentages[:,i,:]-percentages[:,j,:],[2.5,97.5],axis=0)
                da,dc=np.vstack((est[i]-est[j],ci)).T.tolist()
                paired[c]={"exact_delta_pp":da,"cer_delta_pp":dc}
            models[m]={**rates(total[i]),"exact95_pct":acc,"cer95_pct":cer,"paired_vs":paired}
        result[task]={k:v for k,v in records.items() if k!="authors"}
        result[task].update(clusters=len(ids),models=models)
    out["tasks"]=result
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=Path("artifacts/sig_v4_1/test/writer_counts.json"))
    parser.add_argument("--check",type=Path,default=Path("artifacts/sig_v4_1/test/summary.json"))
    args=parser.parse_args()
    result=compute(json.loads(args.input.read_text()))
    if result!=json.loads(args.check.read_text()):
        raise ValueError("Recomputed summary differs")
    print("All six domains, ten paired methods, and author-level bootstrap intervals match.")


if __name__=="__main__":
    main()
