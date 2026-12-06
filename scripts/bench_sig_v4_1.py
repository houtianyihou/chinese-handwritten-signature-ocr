"""Benchmark independent single-image production calls on deterministically chosen examples in each test domain."""
import gzip
import hashlib
import heapq
import json
from pathlib import Path
import random
import struct
import time
import zipfile

import numpy as np
from PIL import Image
import torch
from sig_v4_1_protocol import method_args
from sig_v4_1_protocol import EVAL
from lock_sig_v4_1 import LOCK,verify
from sig_decoders_v4_1 import decode_batch,load_decoder
from sig_v4_1_protocol import WEIGHT as HYBRID
from sig_v4_1_protocol import COUNTS,METHODS,PLAN,OUT,read,sha,store


def cohort(task):
    def walk():
        for path in sorted((EVAL/task).glob("*.json")):
            meta=read(path)
            with gzip.open(path.with_suffix(".jsonl.gz"),"rt",encoding="utf-8") as fp:
                for line in fp:
                    source,_,_,*pred=json.loads(line)
                    key=f"{path.stem}/{source}" if task=="full_gnt" else source
                    yield hashlib.sha256(key.encode()).digest(),key,source,meta,pred
    chosen=heapq.nsmallest(PLAN["latency"]["samples_per_domain"],walk(),key=lambda row:row[0])
    ims={}
    if task=="full_gnt":
        groups={}
        for _,key,source,meta,_ in chosen:
            groups.setdefault((meta["archive"],meta["member"]),[]).append((source,key))
        for (archive,member),offsets in groups.items():
            with zipfile.ZipFile(archive) as f:
                raw=f.read(member)
            for offset,key in offsets:
                size,_,w,h=struct.unpack_from("<I2sHH",raw,offset)
                assert size==10+w*h
                ims[key]=Image.frombytes("L",(w,h),raw[offset+10:offset+size])
    else:
        for _,key,source,_,_ in chosen:
            with Image.open(source) as im:
                ims[key]=im.copy()
    return [(key,ims[key],dict(zip(METHODS,pred,strict=True))) for _,key,_,_,pred in chosen]

def main():
    verify()
    torch.set_num_threads(2)
    p=load_decoder(HYBRID,device="cuda")
    randomizer=random.Random(2026)
    result={"lock_sha256":sha(LOCK),"gpu":torch.cuda.get_device_name(),"timing":PLAN["latency"],"tasks":{}}
    for task in COUNTS:
        rows=cohort(task)
        if len(rows)!=min(50,COUNTS[task]):
            raise ValueError(f"Missing latency inputs for {task}")
        timings={m:[] for m in METHODS}
        first_differences=[]
        for cycle in range(1+PLAN["latency"]["timed_passes"]):
            calls=[(m,i) for i in range(len(rows)) for m in METHODS]
            randomizer.shuffle(calls)
            for m,i in calls:
                key,im,preds=rows[i]
                alg,n=method_args(m)
                torch.cuda.synchronize()
                start=time.perf_counter()
                result_row=decode_batch(p,[im],decode=alg,num_candidates=n,mode=PLAN["modes"][task],
                                        batch_size=1,top_k=5)[0]
                torch.cuda.synchronize()
                elapsed=(time.perf_counter()-start)*1000
                if cycle:
                    timings[m].append(elapsed)
                if result_row["text"]!=preds[m] and cycle==0:
                    first_differences.append([key,m,preds[m],result_row["text"]])
        result["tasks"][task]={"samples":len(rows),"repeats":PLAN["latency"]["timed_passes"],
            "source_ids":[r[0] for r in rows],"batch_single_differences":first_differences,
            "methods":{m:{"n":len(v),"mean_ms":float(np.mean(v)),"p50_ms":float(np.median(v)),
                          "p95_ms":float(np.percentile(v,95)),"values_ms":v} for m,v in timings.items()}}
        print(task,len(rows),{m:round(np.mean(v),2) for m,v in timings.items()},"differences",len(first_differences),flush=True)
    store(OUT/"benchmark/latency.json",result)
if __name__=="__main__":
    main()
