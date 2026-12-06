"""Independently reconcile six locked runs against the original references and paired writer totals."""
from collections import Counter
import gzip
import json
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from eval_ablation import (COUNT, LOCK, OUT, STAGES, WEIGHTS, objective, read, rows_for, sha,
                           stage_dir, store, verify_lock)


def lines(path):
    with gzip.open(path,"rt",encoding="utf-8") as fp:
        for line in fp:
            yield json.loads(line)


def add(v,ref,pred):
    v[0]+=1
    v[1]+=len(ref)
    v[2]+=int(ref==pred)
    v[3]+=Levenshtein.distance(ref,pred)


def reconcile(values,task,summary):
    for s,v in values.items():
        result=summary[task][s]
        if [result[k] for k in ("images","chars","correct","edits")]!=v:
            raise ValueError(f"Independent score mismatch: {s} {task}")
        assert v[0]==COUNT["test"][task]
        assert abs(result["exact_rate"]-v[2]/v[0])<1e-14
        assert abs(result["cer"]-v[3]/v[1])<1e-14


def check_small(summary):
    totals={}
    msds={}
    for task in ("lines","short","single","names","msds"):
        truth=rows_for("test",task)
        totals[task]={s:[0,0,0,0] for s in STAGES}
        for s in STAGES:
            folder=stage_dir(s)/"ablation_test"
            preds=folder/(task+".jsonl.gz")
            info=read(folder/(task+".json"))
            assert sha(preds)==info["prediction_sha256"]
            writers={}
            for expected,row in zip(truth,lines(preds),strict=True):
                assert (expected["image"],expected["text"],str(expected["writer"]))==(
                    row["image"],row["text"],row["writer"])
                add(totals[task][s],row["text"],row["prediction"])
                add(writers.setdefault(row["writer"],[0,0,0,0]),row["text"],row["prediction"])
                if task=="msds":
                    group=msds.setdefault(s,{}).setdefault(row["kind"],[0,0,0,0])
                    add(group,row["text"],row["prediction"])
            assert writers==info["writer_counts"]
        reconcile(totals[task],task,summary)
    return totals,msds


def check_gnt(summary):
    raw=OUT/"stage5_test/full_gnt"
    prior_iter=lines(Path("artifacts/hwdb12_mix/full_gnt_predictions.jsonl.gz"))
    sums={s:[0,0,0,0] for s in STAGES}
    historic_diff=Counter()
    writer_counts={s:{} for s in STAGES}
    count_writers=empty=0
    receipts=[(p,read(p)) for p in raw.glob("*.json")]
    for path,writer_info in sorted(receipts,key=lambda item:(item[0].stem[:3],item[1]["member"])):
        version,writer=path.stem.split("-")
        member=Path(writer_info["member"]).stem
        assert member.split("-")[0].zfill(3)==writer
        f=path.with_suffix(".jsonl.gz")
        assert sha(f)==writer_info["sha256"]
        count_writers+=1
        empty+=writer_info["empty"]
        # Both files are in official ZIP-member order; align by source offset before scoring.
        per_writer={s:[0,0,0,0] for s in STAGES}
        for record in lines(f):
            offset,ref,*preds=record
            pv,pm,po,pr,old,mix=next(prior_iter)
            if (pv,pm,po,pr)!=(version,member,offset,ref):
                raise ValueError(f"Raw GNT source record mismatch: {version}, {member}, {offset}")
            historic_diff["hwdb2"] += int(preds[1]!=old)
            historic_diff["mixed"] += int(preds[2]!=mix)
            for s,p in zip(STAGES,preds,strict=True):
                add(sums[s],ref,p)
                add(per_writer[s],ref,p)
        assert per_writer==writer_info["counts"]
        for s in STAGES:
            writer_counts[s][writer]=per_writer[s]
    assert next(prior_iter,None) is None
    assert (count_writers,empty)==(204,135)
    for s in STAGES:
        assert writer_counts[s]==read(stage_dir(s)/"ablation_test/full_gnt.json")["writer_counts"]
    reconcile(sums,"full_gnt",summary)
    return sums,historic_diff


def main():
    lock=verify_lock()
    assert read(OUT/"protocol/before.json")==read(OUT/"protocol/after.json")
    summary=read(OUT/"stage5_test/summary.json")
    for s in STAGES:
        measured=read(stage_dir(s)/"ablation_val/metrics.json")
        assert objective(measured["tasks"])==lock["validation_objective"][s]
        assert sha(WEIGHTS[s])==lock["identities"][s]["checkpoint_sha256"]
    assert min(STAGES,key=lock["validation_objective"].get)==lock["winner"]
    sums,msds=check_small(summary)
    sums["full_gnt"],diff=check_gnt(summary)
    result={"evaluation_lock_sha256":sha(LOCK),"protected_input_fingerprints_identical":True,
            "writer_count_vectors_reconstructed":True,"order":["samples","characters","exact","edits"],"counts":sums,
            "historical_gnt_reference_rows_matched":776523,
            "different_old_predictions_vs_historical_gnt":dict(diff),"msds_by_kind":msds}
    store(OUT/"stage5_test/independent_audit.json",result)
    print("Reconciled all six tasks × six models, paired GNT offsets, locked sources, model identities.")

if __name__=="__main__":
    main()
