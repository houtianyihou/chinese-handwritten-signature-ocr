"""Independently align official sources and historical predictions, then compute paired writer intervals."""
from collections import defaultdict
from contextlib import ExitStack
import gzip
import json
from pathlib import Path

import numpy as np
from rapidfuzz.distance import Levenshtein
from eval_sig_v3 import EVAL, test_rows
from lock_sig_v3 import LOCK, verify
from sig_v3_protocol import ROOT, METHODS, COUNTS, read, sha, store

OLD=("pretrained","hwdb2","mixed","stage1","stage4")
COMPARE=OLD+METHODS
V2=ROOT/"artifacts/sig_v2"
OLD_DIR={"stage1":"stage1_decode","stage4":"stage4_hybrid_attn"}

def stats(v):
    n,c,ok,err=map(int,v)
    return {"images":n,"chars":c,"correct":ok,"edits":err,"exact_rate":ok/n,"cer":err/c}
def vectors():
    return {m:[0,0,0,0] for m in COMPARE}
def add(by_model,ref,preds):
    for m,p in zip(COMPARE,preds,strict=True):
        v=by_model[m]
        v[0]+=1; v[1]+=len(ref); v[2]+=ref==p; v[3]+=Levenshtein.distance(ref,p)

def read_lines(fp):
    return map(json.loads,fp)
def legacy_file(m,task):
    return V2/OLD_DIR.get(m,"stage0_baselines/"+m)/"ablation_test"/(task+".jsonl.gz")

def join(task,shards,grouped,by_version,by_kind,cases,signature):
    # Reference labels come from the fixed official manifests/records. Historical rows align by unique source ID.
    expected=test_rows(task) if task!="full_gnt" else None
    with ExitStack() as stack:
        if expected is not None:
            refs=iter(expected)
            prior=[]
            for m in OLD:
                path=legacy_file(m,task)
                assert sha(path)==read(path.with_suffix("").with_suffix(".json"))["prediction_sha256"]
                prior.append(read_lines(stack.enter_context(gzip.open(path,"rt",encoding="utf-8"))))
        for path in shards:
            meta=read(path)
            gz=path.with_suffix(".jsonl.gz")
            assert meta["lock_sha256"]==signature and sha(gz)==meta["predictions_sha256"]
            partial=defaultdict(vectors)
            with ExitStack() as opened:
                new=read_lines(opened.enter_context(gzip.open(gz,"rt",encoding="utf-8")))
                if expected is None:
                    legacy=V2/"stage5_test/full_gnt"/gz.name
                    older=read(legacy.with_suffix("").with_suffix(".json"))
                    assert sha(legacy)==older["sha256"] and meta["member"]==older["member"]
                    full=read_lines(opened.enter_context(gzip.open(legacy,"rt",encoding="utf-8")))
                for source,writer,ref,*pred in new:
                    if expected is None:
                        offset,r,pre,domain,mixed,s1,_,s4=next(full)
                        assert (offset,r)==(source,ref) and writer==path.stem.split("-")[1]
                        previous=[pre,domain,mixed,s1,s4]
                    else:
                        row=next(refs)
                        assert (source,writer,ref)==(row["image"],str(row["writer"]),row["text"])
                        previous=[]
                        for rng in prior:
                            item=next(rng)
                            assert (source,writer,ref)==(item["image"],item["writer"],item["text"])
                            previous.append(item["prediction"])
                    allpred=previous+pred
                    add(partial[writer],ref,allpred)
                    if task in ("names","msds"):
                        case={"image":source,"writer":writer,"text":ref,"kind":row.get("kind")}
                        cases[task].append({**case,**dict(zip(COMPARE,allpred,strict=True))})
                        if task=="msds":
                            add(by_kind[row.get("kind") or "unspecified"],ref,allpred)
                if expected is None:
                    assert next(full,None) is None
            for writer,the_models in partial.items():
                for m in COMPARE:
                    v=the_models[m]
                    if m in METHODS:
                        assert v==meta["counts"][m][writer]
                    else:
                        if expected is None:
                            assert v==older["counts"][m]
                    for i in range(4):
                        grouped[writer][m][i]+=v[i]
                        if expected is None:
                            by_version[path.stem.split("-")[0]][m][i]+=v[i]
        if expected is not None:
            assert next(refs,None) is None and all(next(it,None) is None for it in prior)

def interval(x):
    return np.quantile(x,[.025,.975]).tolist()
def describe(grouped,task,base):
    ids=sorted(grouped)
    idx=np.random.default_rng(2026).integers(len(ids),size=(2000,len(ids)))
    measured={}; draws={}
    for method in COMPARE:
        v=np.asarray([grouped[i][method] for i in ids],dtype=np.int64)
        summed=v[idx].sum(axis=1)
        draws[method]=(100*summed[:,2]/summed[:,0],100*summed[:,3]/summed[:,1])
        ac,ce=draws[method]
        measured[method]={**stats(v.sum(0)),"exact95_pct":interval(ac),"cer95_pct":interval(ce)}
        out=measured[method]
        assert out["images"]==COUNTS[task]
        if method in OLD:
            assert all(out[k]==base[task][method][k] for k in ("images","chars","correct","edits"))
    for m,result in measured.items():
        result["paired_vs"]={}
        for control,c in measured.items():
            delta={"exact_delta_pp":[100*(result["exact_rate"]-c["exact_rate"]),*interval(draws[m][0]-draws[control][0])],
                   "cer_delta_pp":[100*(result["cer"]-c["cer"]),*interval(draws[m][1]-draws[control][1])]}
            result["paired_vs"][control]=delta
    return {"clusters":len(ids),"cluster_unit":"reference_name" if task=="msds" else "writer","models":measured}

def main():
    lock=verify()
    signature=sha(LOCK)
    result={"winner":lock["winner"],"lock_sha256":signature,"methods":list(METHODS),"tasks":{}}
    cases={"names":[],"msds":[]}
    by_kind=defaultdict(vectors); by_version=defaultdict(vectors)
    base=read(V2/"stage5_test/summary.json")
    for task in COUNTS:
        grouped=defaultdict(vectors)
        shards=sorted((EVAL/task).glob("*.json"))
        if task=="full_gnt":
            assert len(shards)==204 and sum(read(p)["empty"] for p in shards)==135
        join(task,shards,grouped,by_version,by_kind,cases,signature)
        result["tasks"][task]=describe(grouped,task,base)
        print(task,len(grouped),result["tasks"][task]["models"][lock["winner"]]["correct"],flush=True)
    for key,data in (("msds_by_kind",by_kind),("full_gnt_versions",by_version)):
        result[key]={group:{m:stats(v) for m,v in models.items()} for group,models in data.items()}
    store(EVAL/"signature_cases.json",cases)
    store(EVAL/"summary.json",result)
if __name__=="__main__":
    main()
