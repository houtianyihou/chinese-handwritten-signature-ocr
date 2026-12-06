"""Join every official reference, V4 shard and V4.1 shard; archive matched sufficient statistics."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from sig_v4_1_protocol import EVAL, V4, PLAN, METHODS, COUNTS, LOCK, read, sha, store
from eval_sig_v4 import gnt_jobs, test_rows
from lock_sig_v4_1 import verify
from recompute_sig_v4_1 import compute, rates
from summarize_sig_v4 import official_gnt

HIST=tuple("v4_"+m for m in METHODS)
ALL=HIST+METHODS
ORDER=("images","chars","correct","edits")


def sums():
    return [[0,0,0,0] for _ in ALL]


def payload(path,signature):
    meta=read(path)
    gz=path.with_suffix(".jsonl.gz")
    if meta["lock_sha256"]!=signature or sha(gz)!=meta["predictions_sha256"]:
        raise ValueError(f"Invalid sealed predictions: {path}")
    return meta,gz


def merge(dest,source):
    for u,v in zip(dest,source,strict=True):
        for i,x in enumerate(v):
            u[i]+=x


def main():
    lock=verify()
    here,previous=sha(LOCK),lock["historical_lock_sha256"]
    historical=read(V4/"test/summary.json")
    assert historical["lock_sha256"]==previous
    data={"methods":list(METHODS),"historical_methods":list(HIST),"winners":lock["winners"],"historical_winners":lock["historical_winners"],
          "lock_sha256":here,"historical_lock_sha256":previous,"bootstrap":PLAN["bootstrap"],"tasks":{}}
    cases={"names":[],"msds":[]}
    jobs={j[0]:j for j in gnt_jobs()}
    sections={"full_gnt_versions":defaultdict(sums),"msds_by_kind":defaultdict(sums)}
    for task,n in COUNTS.items():
        current=sorted((EVAL/task).glob("*.json"))
        ref=None if task=="full_gnt" else test_rows(task)
        expected=set(jobs) if ref is None else {f"{i:06}" for i in range(0,len(ref),256)}
        assert {p.stem for p in current}=={p.stem for p in (V4/"test"/task).glob("*.json")}==expected
        writers=defaultdict(sums);fast=Counter();empty=0
        widths=defaultdict(sums)
        # Counts of paired outcome changes, same top-1 predictions and both-wrong disagreements.
        transitions=defaultdict(Counter)
        for path in current:
            old=V4/"test"/task/path.name
            meta,newgz=payload(path,here);prevmeta,oldgz=payload(old,previous)
            if ref is None:
                job=jobs[path.stem]
                official,skipped=official_gnt(job)
                assert job[3]==meta["member"]==prevmeta["member"] and skipped==meta["empty"]==prevmeta["empty"]
                assert Path(meta["archive"]).name==Path(prevmeta["archive"]).name==Path(job[2]).name
                empty+=skipped
            else:
                start=int(path.stem)
                official=[(r["image"],str(r["writer"]),r["text"],r.get("kind")) for r in ref[start:start+256]]
            assert meta["images"]==prevmeta["images"]==len(official)
            chunk=defaultdict(sums)
            with gzip.open(newgz,"rt",encoding="utf-8") as nf,gzip.open(oldgz,"rt",encoding="utf-8") as of:
                for row,new,oldrow,width in zip(official,map(json.loads,nf),map(json.loads,of),meta["ink_widths"],strict=True):
                    src,w,truth,kind=row;assert [src,w,truth]==new[:3]==oldrow[:3] and len(new)==len(oldrow)==8
                    guesses=oldrow[3:]+new[3:]
                    by_width=widths["single" if width<=52 else "short" if width<=200 else "line"]
                    for i,guess in enumerate(guesses):
                        dst=chunk[w][i]
                        edit=Levenshtein.distance(guess,truth)
                        dst[0]+=1;dst[1]+=len(truth);dst[2]+=guess==truth;dst[3]+=edit
                        b=by_width[i];b[0]+=1;b[1]+=len(truth);b[2]+=guess==truth;b[3]+=edit
                        if task=="msds":
                            sub=sections["msds_by_kind"][kind or "unspecified"][i]
                            sub[0]+=1;sub[1]+=len(truth);sub[2]+=guess==truth;sub[3]+=edit
                    for name,left,right in [(m,guesses[i],guesses[i+5]) for i,m in enumerate(METHODS)]+[("n16_vs_n8",guesses[-2],guesses[-1])]:
                        t=transitions[name]
                        state=("both_correct" if left==truth else "fixed") if right==truth else ("regressed" if left==truth else "both_wrong")
                        t[state]+=1;t["same_prediction"]+=right==left
                    if task in cases:
                        cases[task].append({"image":src,"writer":w,"text":truth,"kind":kind,**dict(zip(ALL,guesses,strict=True))})
            for w,v in chunk.items():
                for i,m in enumerate(METHODS):
                    assert v[i]==prevmeta["counts"][m][w] and v[i+5]==meta["counts"][m][w]
                merge(writers[w],v)
                if ref is None:merge(sections["full_gnt_versions"][path.stem.split("-",1)[0]],v)
            fast.update(meta["fast_exits"])
        if ref is None:assert empty==135 and len(writers)==204
        for m in ALL:
            i=ALL.index(m)
            v=[sum(g[i][j] for g in writers.values()) for j in range(4)]
            assert v[0]==n
            if m.startswith("v4_"):
                assert v==[historical["tasks"][task]["models"][m[3:]][k] for k in ORDER]
        data["tasks"][task]={"authors":writers,"cluster_unit":"reference_name" if task=="msds" else "writer","empty_gnt_records":empty,
                             "early_exits":dict(fast),"matched_outcome_changes":transitions,
                             "width_groups":{key:{m:rates(v[i]) for i,m in enumerate(ALL)} for key,v in widths.items()}}
        print(task,n,len(writers),flush=True)
    data.update({key:{g:{m:rates(vec[i]) for i,m in enumerate(ALL)} for g,vec in groups.items()} for key,groups in sections.items()})
    assert len(cases["names"])==41 and len(cases["msds"])==17
    casepath=EVAL/"signature_cases.json"
    if casepath.exists():
        assert read(casepath)==cases
    else:
        store(casepath,cases)
    data["signature_cases_sha256"]=sha(EVAL/"signature_cases.json")
    store(EVAL/"writer_counts.json",data)
    store(EVAL/"summary.json",compute(read(EVAL/"writer_counts.json")))


if __name__=="__main__":
    main()
