"""Run the five locked V4 decoders on paired images with atomic, resumable per-shard outputs."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import multiprocessing
from pathlib import Path
import sys
import time
import zipfile

from PIL import Image
from rapidfuzz.distance import Levenshtein
from sig_v4_protocol import ROOT,V4,PLAN,COUNTS,METHODS,read,sha,store
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"scripts/hwdb1"))
from lock_sig_v4 import LOCK,verify

EVAL=V4/"test"
SMALL={"lines":"data/processed/test.jsonl","short":"data/hwdb1/processed/test.jsonl",
       "single":"data/hwdb1/processed/test_single.jsonl","names":"data/name_probe/test.jsonl"}

def test_rows(task):
    if task=="msds":
        from evaluate_msds_figures import load_inputs
        _,records,_=load_inputs(Path("data/msds_public_figure"),False)
        rows=[{"image":"data/msds_public_figure/crops/"+r["id"]+".png","text":r["reference"],
               "writer":r["reference"],"kind":r["kind"]} for r in records]
    else:
        rows=[json.loads(line) for line in Path(SMALL[task]).read_text().splitlines()]
    if len(rows)!=COUNTS[task] or len({r["image"] for r in rows})!=len(rows):
        raise ValueError(f"Bad {task} roster")
    return rows

def gnt_jobs():
    from hwdb1.prepare_gnt import writer_id
    jobs=[]
    for version in ("1.0","1.1","1.2"):
        path=Path("data/hwdb1/raw")/f"Gnt{version}Test.zip"
        with zipfile.ZipFile(path) as z:
            for member in sorted(x for x in z.namelist() if x.lower().endswith(".gnt")):
                writer=writer_id(member)
                jobs.append((version+"-"+writer,writer,str(path),member))
    if len(jobs)!=204 or len({j[1] for j in jobs})!=204:
        raise ValueError("Unexpected full GNT writer roster")
    return jobs

def read_gnt(job):
    from hwdb1.prepare_gnt import iter_glyphs
    from sig_preprocess_v4 import prepare_image_v4
    key,writer,archive,member=job
    with zipfile.ZipFile(archive) as z:
        blob=z.read(member)
    records=[]; arrays=[]; empty=0
    for off,ch,w,h,buf in iter_glyphs(blob,include_empty=True):
        if not w or not h:
            empty+=1
            continue
        if ch=="\ufffd":
            raise ValueError("Undecodable GNT reference")
        records.append((off,writer,ch))
        arrays.append(prepare_image_v4(Image.frombytes("L",(w,h),bytes(buf))))
    return records,arrays,{"archive":archive,"member":member,"empty":empty}

def files(task,key):
    folder=EVAL/task
    return folder/(key+".jsonl.gz"),folder/(key+".json")

def completed(task,key,lock_hash):
    data,receipt=files(task,key)
    if not receipt.exists():
        return False
    meta=read(receipt)
    if meta["lock_sha256"]!=lock_hash or sha(data)!=meta["predictions_sha256"]:
        raise ValueError(f"Invalid saved {task}/{key}")
    return True

def score_shard(p,task,key,records,arrays,info,batch,lock_hash):
    import torch
    from sig_decoders_v4 import decode_suite_prepared
    mode=PLAN["modes"][task]
    data,receipt=files(task,key)
    data.parent.mkdir(parents=True,exist_ok=True)
    tmp=data.with_suffix(".part")
    counts={m:defaultdict(lambda:[0,0,0,0]) for m in METHODS}
    fast={m:0 for m in METHODS}
    start=time.monotonic()
    with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=2) as fp:
        for i in range(0,len(records),batch):
            outputs=decode_suite_prepared(p,arrays[i:i+batch],mode=mode,batch_size=batch,top_k=1)
            if set(outputs)!=set(METHODS):
                raise ValueError(f"Unexpected algorithm names {tuple(outputs)}")
            for row,*pieces in zip(records[i:i+batch],*(outputs[m] for m in METHODS),strict=True):
                source,writer,ref=row
                texts=[]
                for m,item in zip(METHODS,pieces,strict=True):
                    pred=item["text"]
                    v=counts[m][writer]
                    v[0]+=1; v[1]+=len(ref); v[2]+=ref==pred; v[3]+=Levenshtein.distance(ref,pred)
                    fast[m]+=bool(item.get("early_exit"))
                    texts.append(pred)
                fp.write(json.dumps([source,writer,ref,*texts],ensure_ascii=False,separators=(",",":"))+"\n")
    torch.cuda.synchronize()
    tmp.replace(data)
    store(receipt,{"lock_sha256":lock_hash,"predictions_sha256":sha(data),"images":len(records),
                   "counts":counts,"fast_exits":fast,"whole_suite_wall_s":time.monotonic()-start,**info})

def run_small(p,task,batch,signature):
    from sig_preprocess_v4 import prepare_image_v4
    rows=test_rows(task)
    for i in range(0,len(rows),256):
        key=f"{i:06}"
        if completed(task,key,signature):
            continue
        part=rows[i:i+256]
        arrays=[]
        for row in part:
            with Image.open(row["image"]) as im:
                arrays.append(prepare_image_v4(im))
        score_shard(p,task,key,[(r["image"],str(r["writer"]),r["text"]) for r in part],
                    arrays,{},batch,signature)
        if (i//256)%8==0:
            print(task,min(i+len(part),len(rows)),"/",len(rows),flush=True)

def run_gnt(p,batch,signature):
    jobs=gnt_jobs()
    pending=[j for j in jobs if not completed("full_gnt",j[0],signature)]
    workers=min(3,len(pending))
    if not workers:
        return
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        queue={i:pool.submit(read_gnt,pending[i]) for i in range(workers)}
        for i,job in enumerate(pending):
            records,arrays,info=queue.pop(i).result()
            if i+workers<len(pending):
                queue[i+workers]=pool.submit(read_gnt,pending[i+workers])
            score_shard(p,"full_gnt",job[0],records,arrays,info,batch,signature)
            if i%4==0 or i+1==len(pending):
                print("full_gnt",len(jobs)-len(pending)+i+1,"/",len(jobs),flush=True)

def main():
    import torch
    from sig_decoders_v4 import load_decoder
    from sig_v4_release import HYBRID
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=int,default=48)
    args=parser.parse_args()
    torch.set_num_threads(2)
    verify()
    signature=sha(LOCK)
    p=load_decoder(HYBRID,device="cuda")
    for task in ("names","msds","single","short","lines"):
        run_small(p,task,args.batch,signature)
    run_gnt(p,args.batch,signature)
    for task in COUNTS:
        pieces=[read(x) for x in (EVAL/task).glob("*.json")]
        assert sum(x["images"] for x in pieces)==COUNTS[task]
        if task=="full_gnt":
            assert sum(x["empty"] for x in pieces)==135
    print("All six domains complete.",flush=True)
if __name__=="__main__":
    main()
