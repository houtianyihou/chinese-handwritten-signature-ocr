"""Score every nonempty official GNT image and compute joint, writer-paired confidence intervals."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing
from pathlib import Path
import time
import zipfile

import numpy as np
from PIL import Image

from eval_ablation import (OUT, STAGES, COUNT, LOCK, add, executable, identity,
                           read, run_prepared, sha, stage_dir, store, total, verify_lock)


def generate_writer(arg):
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parent/"hwdb1"))
    from prepare_gnt import iter_glyphs
    from infer import prepare_image
    from infer_v2 import prepare_image_v2
    archive,member=arg
    with zipfile.ZipFile(archive) as z:
        blob=z.read(member)
    refs,idx,old,new=[],[],[],[]
    empty=0
    for offset,char,w,h,pixels in iter_glyphs(blob,include_empty=True):
        if not w or not h:
            empty+=1
            continue
        if char=="\ufffd":
            raise ValueError("Missing transcription for scorable image")
        image=Image.frombytes("L",(w,h),bytes(pixels))
        refs.append(char)
        idx.append(offset)
        old.append(prepare_image(image))
        new.append(prepare_image_v2(image))
    return idx,refs,old,new,empty


def run_full():
    lock=verify_lock()
    signature=sha(LOCK)
    out=OUT/"stage5_test/full_gnt"
    out.mkdir(parents=True,exist_ok=True)
    tasks=[]
    for version in ("1.0","1.1","1.2"):
        archive=Path("data/hwdb1/raw")/f"Gnt{version}Test.zip"
        with zipfile.ZipFile(archive) as z:
            names=sorted(n for n in z.namelist() if n.lower().endswith(".gnt"))
        for member in names:
            writer=Path(member).stem.split("-")[0].zfill(3)
            tasks.append((version,writer,archive,member))
    assert len(tasks)==204 and len({r[1] for r in tasks})==204
    pending=[]
    for version,writer,archive,member in tasks:
        dest=out/(version+"-"+writer+".json")
        data=out/(version+"-"+writer+".jsonl.gz")
        if dest.exists():
            record=read(dest)
            if record["evaluation_lock_sha256"]!=signature or sha(data)!=record["sha256"]:
                raise ValueError("Saved writer result is from a different run or has changed")
        else:
            pending.append((version,writer,archive,member))
    if pending:
        models=executable(STAGES)
        workers=3
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn")) as pool:
            futures={i:pool.submit(generate_writer,pending[i][2:]) for i in range(min(workers,len(pending)))}
            for i,(version,writer,archive,member) in enumerate(pending):
                offsets,truth,old,new,empty=futures.pop(i).result()
                if i+workers<len(pending):
                    futures[i+workers]=pool.submit(generate_writer,pending[i+workers][2:])
                counts={s:defaultdict(lambda:[0,0,0,0]) for s in STAGES}
                path=out/(version+"-"+writer+".jsonl.gz")
                temp=path.with_suffix(".partial")
                with gzip.open(temp,"wt",encoding="utf-8",compresslevel=1) as fp:
                    for first in range(0,len(truth),96):
                        part=slice(first,first+96)
                        pred=run_prepared(models,old[part],new[part],"general",96)
                        for j,(k,ref) in enumerate(zip(offsets[part],truth[part],strict=True)):
                            labels=[pred[s][j] for s in STAGES]
                            fp.write(json.dumps([k,ref,*labels],ensure_ascii=False,separators=(",",":"))+"\n")
                            for s,p in zip(STAGES,labels,strict=True):
                                add(counts[s],writer,ref,p)
                temp.replace(path)
                store(out/(version+"-"+writer+".json"),{"evaluation_lock_sha256":signature,
                      "sha256":sha(path),"counts":{s:c[writer] for s,c in counts.items()},
                      "images":len(truth),"empty":empty,"archive":str(archive),"member":member})
                if (i+1)%5==0 or i==len(pending)-1:
                    print("Full GNT writers",i+1,"/",len(pending),flush=True)
    writers=len(tasks)
    refs={s:{} for s in STAGES}
    by_version={s:defaultdict(list) for s in STAGES}
    empty=0
    for version,writer,_,_ in tasks:
        record=read(out/(version+"-"+writer+".json"))
        empty+=record["empty"]
        for s in STAGES:
            refs[s][writer]=record["counts"][s]
            by_version[s][version].append(record["counts"][s])
    for s in STAGES:
        m=total(list(refs[s].values()))
        assert m["images"]==COUNT["test"]["full_gnt"] and empty==135
        store(stage_dir(s)/"ablation_test/full_gnt.json",{"metric":m,"writer_counts":refs[s],"excluded_empty":empty,
              "by_version":{v:total(a) for v,a in by_version[s].items()},"identity":lock["identities"][s],
              "writers":writers,"prediction_schema":["offset","ref",*STAGES],"paired_shards":str(out)})
        path=stage_dir(s)/"ablation_test/metrics.json"
        report=read(path)
        report["tasks"]["full_gnt"]=m
        store(path,report)


def interval(x):
    return list(map(float,np.quantile(x,[.025,.975])))


def summarize_test():
    remaining=["lines","short","single","names","msds","full_gnt"]
    summary={}
    cases={}
    for task in remaining:
        tables={s:read(stage_dir(s)/"ablation_test"/(task+".json"))["writer_counts"] for s in STAGES}
        ids=sorted(tables["mixed"])
        assert all(sorted(t.keys())==ids for t in tables.values())
        indexes=np.random.default_rng(2026).integers(len(ids),size=(2000,len(ids)))
        draws={}
        for s,by_writer in tables.items():
            v=np.array([by_writer[i] for i in ids],dtype=np.int64)
            a=v[indexes].sum(1)
            draws[s]=(100*a[:,2]/a[:,0],100*a[:,3]/a[:,1])
        summary[task]={}
        for s,by_writer in tables.items():
            acc,cer=draws[s]
            previous=STAGES[max(0,STAGES.index(s)-1)]
            summary[task][s]={**total(list(by_writer.values())),"clusters":len(ids),
                         "cluster_unit":"reference name proxy" if task=="msds" else "writer",
                         "exact_95_percent":interval(acc),"cer_95_percent":interval(cer),
                         "previous_stage":previous,
                         "exact_delta_95_pp_vs_previous":interval(acc-draws[previous][0]),
                         "cer_delta_95_pp_vs_previous":interval(cer-draws[previous][1]),
                         "exact_delta_95_pp_vs_mixed":interval(acc-draws["mixed"][0]),
                         "cer_delta_95_pp_vs_mixed":interval(cer-draws["mixed"][1])}
        if task in ("names","msds"):
            paired=None
            for s in STAGES:
                with gzip.open(stage_dir(s)/"ablation_test"/(task+".jsonl.gz"),"rt",encoding="utf-8") as fp:
                    rows=[json.loads(line) for line in fp]
                if paired is None:
                    paired=[{k:v for k,v in r.items() if k!="prediction"} for r in rows]
                for row,target in zip(rows,paired,strict=True):
                    assert row["image"]==target["image"] and row["text"]==target["text"]
                    target[s]=row["prediction"]
            cases[task]=paired
    store(OUT/"stage5_test"/"summary.json",summary)
    store(OUT/"stage5_test"/"signature_cases.json",cases)
    lines=["| 模型 | HWDB2 行 CER | HWDB1 短串整对 | 排版单字正确 | 拼接姓名整对 | MSDS 整名全对 | 全量 GNT 正确 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for s in STAGES:
        cells=[f"{summary[t][s]['cer' if t=='lines' else 'exact_rate']:.2%}" for t in remaining]
        lines.append("| "+" | ".join([s,*cells])+" |")
    (OUT/"stage5_test"/"summary.md").write_text("\n".join(lines)+"\n")
