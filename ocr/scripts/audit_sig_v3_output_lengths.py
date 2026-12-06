"""Reconcile output lengths after model/decoder lock, without using them for selection."""
import argparse
import gzip
from hashlib import file_digest
import json
from pathlib import Path

METHODS=("greedy","beam","best_of_8","best_of_16")
OLD=("pretrained","hwdb2","mixed","stage1","stage4")
TASKS=("lines","short","single","full_gnt","names","msds")
LABELS=("exact","empty","shorter_nonempty","equal_length_wrong","longer")

def sha(path):
    with path.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with gzip.open(path,"rt",encoding="utf-8") as f:
        for row in f:yield json.loads(row)


def add(v,truth,pred):
    if not truth:raise ValueError("Zero-length reference")
    if truth==pred:k=0
    elif not pred:k=1
    elif len(pred)<len(truth):k=2
    elif len(pred)==len(truth):k=3
    else:k=4
    v[k]+=1


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[1]);root=parser.parse_args().project
    parent=root/"artifacts";out=parent/"sig_v3";ev=out/"test";v2=parent/"sig_v2"
    gate=out/"protocol/evaluation_lock.json"; lock=read(gate); signature=sha(gate)
    summary=read(ev/"summary.json")
    if lock["winner"]!=summary["winner"] or summary["lock_sha256"]!=signature:
        raise ValueError("Final independent summary does not match the validation lock")
    result={}
    for t in TASKS:
        counters={m:[0]*5 for m in (*OLD,*METHODS)}
        for info_path in sorted((ev/t).glob("*.json")):
            meta=read(info_path); f=info_path.with_suffix(".jsonl.gz")
            assert meta["lock_sha256"]==signature and sha(f)==meta["predictions_sha256"]
            if t=="full_gnt":
                historic_path=v2/"stage5_test/full_gnt"/f.name
                legacy=lines(historic_path)
                old_meta=read(v2/"stage5_test/full_gnt"/info_path.name)
                assert sha(historic_path)==old_meta["sha256"] and meta["member"]==old_meta["member"]
            for source,writer,truth,*predictions in lines(f):
                for name,pred in zip(METHODS,predictions,strict=True):add(counters[name],truth,pred)
                if t=="full_gnt":
                    offset,old_label,pre,domain,mixed,s1,_,s4=next(legacy)
                    assert (source,truth)==(offset,old_label)
                    for name,pred in zip(OLD,(pre,domain,mixed,s1,s4),strict=True):add(counters[name],truth,pred)
            if t=="full_gnt":assert next(legacy,None) is None
        if t!="full_gnt":
            for method in OLD:
                stage={"stage1":"stage1_decode","stage4":"stage4_hybrid_attn"}.get(method,"stage0_baselines/"+method)
                folder=v2/stage/"ablation_test";pred_path=folder/(t+".jsonl.gz")
                assert sha(pred_path)==read(folder/(t+".json"))["prediction_sha256"]
                for r in lines(pred_path):add(counters[method],r["text"],r["prediction"])
        for m,v in counters.items():
            expected=summary["tasks"][t]["models"][m]
            if sum(v)!=expected["images"] or v[0]!=expected["correct"]:raise ValueError(f"Length counts differ: {t}/{m}")
        result[t]={m:dict(zip(LABELS,v,strict=True)) for m,v in counters.items()}
    dest=ev/"output_lengths.json";temp=dest.with_suffix(".tmp")
    temp.write_text(json.dumps({"lock_sha256":signature,"summary_sha256":sha(ev/"summary.json"),"tasks":result,
          "categories":"Five disjoint categories: exact, empty, shorter nonempty, equal length but wrong, longer."},indent=2)+"\n")
    temp.replace(dest);print(dest,sha(dest))


if __name__=="__main__":main()
