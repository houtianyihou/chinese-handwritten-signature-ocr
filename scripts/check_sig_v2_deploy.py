"""Validation smoke or released MSDS HTTP/decoder deployment audit on the assigned PC."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from demo_server import make_handler
from infer_v2 import fixed_groups, load_predictor_v2, predict_batch_v2, visual
from sig_preprocess import prepare_image_v2
from sig_rescore import attention_candidate_scores

RUN=ROOT/"artifacts/sig_v2"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(values):
    if not values:
        return {"n":0,"p50_ms":None,"p95_ms":None}
    return {"n":len(values),"p50_ms":float(np.percentile(values,50)),
            "p95_ms":float(np.percentile(values,95)), "min_ms":float(min(values)),
            "max_ms":float(max(values))}


def cohort(split):
    if split=="val":
        data=[json.loads(s) for s in (ROOT/"data/sig_v2/val_names.jsonl").read_text().splitlines()]
        data=sorted(data,key=lambda r:hashlib.sha256(("web-pilot:"+r["image"]).encode()).digest())[:24]
        return [(row["image"],ROOT/row["image"],row["text"]) for row in data]
    from evaluate_msds_figures import load_inputs
    _,rows,_=load_inputs(ROOT/"data/msds_public_figure",prepare=False)
    return [(row["id"],ROOT/"data/msds_public_figure/crops"/(row["id"]+".png"),row["reference"]) for row in rows]


@torch.inference_mode()
def measure_attention(p, samples):
    if p.stage!="stage4":
        raise ValueError("Decoder timing requires the Stage 4 checkpoint")
    cases=[]; skipped=0; no_ten=0
    for _,path,_ in samples:
        with Image.open(path) as image:
            arr=prepare_image_v2(image)
        _,pixels,lengths=next(fixed_groups([arr],1))
        pack,_,_,memory=visual(p,pixels,lengths,[arr.shape[1]])
        seq,lens,ctc,priors=p.beam.search(pack,p.params,"signature",10)
        ranks=ctc[0]+p.params["alpha"]*priors[0]+p.params["beta"]*lens[0]
        escaped=not p.attention_weight or ranks[0]-ranks[1]>=p.confidence_gap
        skipped+=int(escaped)
        candidates=[tokens[:n].tolist() for tokens,n in zip(seq[0],lens[0]) if n>=0]
        if len(candidates)==10:
            cases.append((memory,lengths,candidates))
        else:
            no_ten+=1
    # Host dispatch and GPU completion are both included; events also measure the device interval.
    gpu=[];wall=[]
    for i in range(4):
        for memory,lengths,candidates in cases:
            start_event=torch.cuda.Event(enable_timing=True);end_event=torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start=time.perf_counter()
            start_event.record()
            attention_candidate_scores(p,memory,lengths[0],candidates)
            end_event.record(); end_event.synchronize()
            if i:
                wall.append((time.perf_counter()-start)*1000)
                gpu.append(start_event.elapsed_time(end_event))
    return {"candidate_count":10,"domain_size":len(samples),"examples_with_10_candidates":len(cases),
            "examples_with_fewer_candidates":no_ten,"lambda":p.attention_weight,
            "confidence_gap":p.confidence_gap,"production_fast_exits":skipped,
            "production_fast_exit_rate":skipped/len(samples),"forced_cuda_events":distribution(gpu),
            "forced_synchronized_wall":distribution(wall)}


def post(port, raw, mode):
    conn=http.client.HTTPConnection("127.0.0.1",port,timeout=120)
    try:
        start=time.perf_counter()
        conn.request("POST","/api/recognize",body=raw,
                     headers={"Content-Type":"image/png","X-Signature-OCR":"1","X-OCR-Mode":mode})
        response=conn.getresponse()
        fields=json.loads(response.read())
        elapsed=(time.perf_counter()-start)*1000
        if response.status!=200:
            raise RuntimeError(fields)
        return fields,elapsed
    finally:
        conn.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split",choices=["val","msds"],required=True)
    parser.add_argument("--checkpoint",required=True,type=Path)
    parser.add_argument("--mode",choices=["signature","legacy"],default="signature")
    parser.add_argument("--attention-checkpoint",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    release=RUN/"protocol/evaluation_lock.json"
    if args.split=="msds" and not release.is_file():
        raise RuntimeError("The independent evaluation release has not been written")
    winner=None
    if args.split=="msds":
        from sig_routing import validation_winner
        winner,path=validation_winner()
        if sha(path)!=sha(args.checkpoint):
            raise ValueError("Deployment audit must match the frozen validation winner")
    samples=cohort(args.split)
    raw=[path.read_bytes() for _,path,_ in samples]
    handler=make_handler("best" if winner else args.checkpoint,"cuda")
    server=ThreadingHTTPServer(("127.0.0.1",0),handler)
    th=threading.Thread(target=server.serve_forever,daemon=True)
    th.start()
    initial=[];warm_wall=[];warm_model=[]
    try:
        for i,(ident,_,truth) in enumerate(samples):
            fields,wall=post(server.server_port,raw[i],args.mode)
            initial.append({"id":ident,"reference":truth,"http_prediction":fields["text"],
                            "image_sha256":hashlib.sha256(raw[i]).hexdigest(),
                            "first_pass_model_ms":fields["elapsed_ms"],"first_pass_http_ms":wall})
        # Give every observed width/candidate shape a second visit before measuring hot latency.
        for i,blob in enumerate(raw):
            fields,_=post(server.server_port,blob,args.mode)
            if fields["text"]!=initial[i]["http_prediction"]:
                raise ValueError("Warm-up prediction changed")
        rng=np.random.default_rng(1743)
        for _ in range(3):
            for i in rng.permutation(len(samples)):
                fields,wall=post(server.server_port,raw[i],args.mode)
                if initial[i]["http_prediction"]!=fields["text"]:
                    raise ValueError("Repeated HTTP prediction changed on "+initial[i]["id"])
                warm_wall.append(wall);warm_model.append(fields["elapsed_ms"])
    finally:
        server.shutdown();th.join();server.server_close();handler.shutdown_worker()
    images=[]
    for _,path,_ in samples:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    if args.mode=="legacy":
        from infer import load_predictor,predict_batch
        batch=predict_batch(load_predictor(args.checkpoint,"cuda"),images,baseline=winner=="pretrained")
    else:
        p=load_predictor_v2(args.checkpoint,device="cuda")
        batch=predict_batch_v2(p,images,mode=args.mode,batch_size=32)
    for r,pred in zip(initial,batch,strict=True):
        r["batch_prediction"]=pred
    mismatches=[r["id"] for r in initial if r["batch_prediction"]!=r["http_prediction"]]
    exact=sum(r["http_prediction"]==r["reference"] for r in initial)
    edits=sum(Levenshtein.distance(r["http_prediction"],r["reference"]) for r in initial)
    chars=sum(len(r["reference"]) for r in initial)
    result={"split":args.split,"release_sha256":sha(release) if args.split=="msds" else None,
            "checkpoint_sha256":sha(args.checkpoint),"mode":args.mode,"n":len(samples),
            "exact":exact,"accuracy":exact/len(samples),"edits":edits,"characters":chars,"cer":edits/chars,
            "single_batch_mismatches":mismatches,
            "cold_first_request":{"id":initial[0]["id"],"model_ms":initial[0]["first_pass_model_ms"],
                                  "http_ms":initial[0]["first_pass_http_ms"]},
            "warmup_passes_after_initial":1,"measured_hot_passes":3,
            "warm_model":distribution(warm_model),"warm_http":distribution(warm_wall),"predictions":initial}
    if args.attention_checkpoint:
        result["stage4_attention"]=measure_attention(load_predictor_v2(args.attention_checkpoint,"cuda"),samples)
    out=args.out or RUN/"deployment"/("metrics.json" if args.split=="msds" else "val_smoke.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="predictions"},ensure_ascii=False))
    if mismatches:
        raise RuntimeError("Single/batch output mismatch; see "+str(out))


if __name__=="__main__":
    main()
