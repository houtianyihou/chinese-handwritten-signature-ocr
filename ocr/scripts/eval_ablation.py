"""Validation-only selection followed by one locked paired test on all six OCR tasks."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from infer import image_groups, load_predictor, prepare_image, decode

OUT = Path("artifacts/sig_v2")
STAGES = ("pretrained","hwdb2","mixed","stage1","stage3","stage4")
NEW = STAGES[3:]
FOLDERS = dict(zip(NEW,("stage1_decode","stage3_e2e_transformer","stage4_hybrid_attn")))
WEIGHTS = {
    "pretrained":Path("artifacts/model.pt"), "hwdb2":Path("artifacts/model.pt"),
    "mixed":Path("artifacts/hwdb12_mix/model.pt"), "stage1":Path("artifacts/hwdb12_mix/model.pt"),
    **{s:OUT/FOLDERS[s]/"model.pt" for s in ("stage3","stage4")}}
VAL = {"lines":"data/processed/val.jsonl","short":"data/hwdb1/processed/val.jsonl",
       "single":"data/hwdb1/processed/val_single.jsonl","names":"data/sig_v2/val_names.jsonl"}
TEST = {"lines":"data/processed/test.jsonl","short":"data/hwdb1/processed/test.jsonl",
        "single":"data/hwdb1/processed/test_single.jsonl","names":"data/name_probe/test.jsonl"}
COUNT = {"val":{"lines":4114,"short":2700,"single":2700,"names":600},
         "test":{"lines":10449,"short":2700,"single":2700,"names":41,"msds":17,"full_gnt":776523}}
LOCK = OUT/"protocol"/"evaluation_lock.json"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def store(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")
    tmp.replace(path)


def stage_dir(stage):
    return OUT/FOLDERS.get(stage,"stage0_baselines/"+stage)


def identity(stage):
    payload = {"checkpoint_sha256":sha(WEIGHTS[stage]),"stage":stage}
    if stage in NEW:
        payload["stage1_decoder_sha256"] = sha(OUT/FOLDERS["stage1"]/"selection.json")
        payload["priors_sha256"] = sha(OUT/"priors_from_train.json")
    if stage=="stage4":
        payload["stage4_decoder_sha256"] = sha(OUT/FOLDERS["stage4"]/"decode_selection.json")
    return payload


def objective(groups):
    return (groups["lines"]["cer"]+groups["short"]["cer"]+1-groups["single"]["exact_rate"]
            +1-groups["names"]["exact_rate"])/4


def lock_experiment():
    results,identities = {},{}
    for stage in STAGES:
        identities[stage] = identity(stage)
        report = read(stage_dir(stage)/"ablation_val"/"metrics.json")
        if report["identity"] != identities[stage]:
            raise ValueError("Validation checkpoint/decoder has changed: "+stage)
        results[stage] = objective(report["tasks"])
    shape_path = OUT/"deployment/stage4_shape_final.json"
    shapes = read(shape_path)
    if shapes["checkpoint_sha256"]!=identities["stage4"]["checkpoint_sha256"]:
        raise ValueError("Single-image equivalence was checked with a different Stage 4 weight")
    if shapes.get("decode_selection_sha256")!=identities["stage4"]["stage4_decoder_sha256"]:
        raise ValueError("Stage 4 single/batch equivalence used a different decoder configuration")
    for task,n in {"hwdb2":64,"short":64,"single":64,"names":160}.items():
        result=shapes["domains"][task]
        if result["n"]!=n or result["mismatches"]!=0:
            raise ValueError(f"Stage 4 single/batch equivalence failed in {task}")
    code = {p:sha(p) for p in ("infer.py","infer_v2.py","sig_model_v2.py","sig_preprocess.py","sig_routing.py","demo_server.py",
                                "ctc_prefix.cpp","sig_beam.py","sig_rescore.py","scripts/tune_sig_decode.py","scripts/eval_ablation.py",
                                "scripts/ablation_full_gnt.py")}
    for pattern in ("*beam*.cpp","*beam*.py","*prior*.py","*ctc*.cpp","sig_decode*.py","*rescor*.py"):
        for parent in (Path("."),Path("scripts")):
            for p in parent.glob(pattern):
                code[str(p)]=sha(p)
    result = {"identities":identities,"validation_objective":results,
              "winner":min(STAGES,key=results.get),"code_sha256":code,
              "stage4_shape_sha256":sha(shape_path),
              "val_manifest_sha256":{key:sha(path) for key,path in VAL.items()},
              "criterion":"mean of line CER, short CER, 1 - single exact, 1 - name exact; earliest listed stage wins ties",
              "modes":{"lines":"general","short":"general","single":"general","full_gnt":"general",
                       "names":"signature","msds":"signature"}}
    if LOCK.exists():
        if read(LOCK)!=result:
            raise ValueError("A different independent test protocol is already locked")
    else:
        store(LOCK,result)
    return result


def verify_lock():
    lock = read(LOCK)
    if lock["identities"]!={s:identity(s) for s in STAGES}:
        raise ValueError("Model or decoder changed after the validation lock")
    for path,expected in lock["code_sha256"].items():
        if sha(path)!=expected:
            raise ValueError("Inference or evaluation code changed after lock: "+path)
    return lock


def rows_for(split,task):
    if task=="msds":
        from evaluate_msds_figures import load_inputs
        _,records,_ = load_inputs(Path("data/msds_public_figure"),False)
        return [{"image":"data/msds_public_figure/crops/"+r["id"]+".png","text":r["reference"],
                 "writer":r["reference"],"kind":r["kind"],"id":r["id"]} for r in records]
    return [json.loads(line) for line in Path((VAL if split=="val" else TEST)[task]).read_text().splitlines()]


def executable(stages):
    models = {}
    for stage in stages:
        if stage=="pretrained" and "hwdb2" in stages:
            continue
        if stage in NEW:
            from infer_v2 import load_predictor_v2
            models[stage] = load_predictor_v2(WEIGHTS[stage],device="cuda",stage=stage)
        else:
            models[stage] = load_predictor(WEIGHTS[stage],device="cuda")
    if "pretrained" in stages and "hwdb2" in stages:
        models["pretrained"] = models["hwdb2"]
    if "mixed" in models and "hwdb2" in models:
        left=models["hwdb2"][0].base.state_dict()
        right=models["mixed"][0].base.state_dict()
        if left.keys()!=right.keys() or any(not torch.equal(v,right[k]) for k,v in left.items()):
            raise ValueError("Cannot share a forward pass across different old backbones")
    return models


@torch.inference_mode()
def run_prepared(models,old_arrays,new_arrays,mode,batch):
    result={}
    legacy=[s for s in STAGES[:3] if s in models]
    if legacy:
        reference,chars,device = models[legacy[0]]
        result.update({s:[""]*len(old_arrays) for s in legacy})
        for indices,pixels,lengths in image_groups(old_arrays,batch):
            f=reference.features(pixels.to(device).contiguous(memory_format=torch.channels_last))
            lt=torch.tensor(lengths,device=device)
            for s in legacy:
                model=models[s][0]
                ids=model.logits(f,lt,baseline=(s=="pretrained")).argmax(-1)
                texts=decode(ids.cpu().tolist(),lengths,chars)
                for i,txt in zip(indices,texts,strict=True):
                    result[s][i]=txt
    for s in NEW:
        if s in models:
            from infer_v2 import predict_prepared_v2
            result[s]=predict_prepared_v2(models[s],new_arrays,mode=mode,batch_size=batch)
    return result


def total(vectors):
    n,chars,correct,edits=map(int,np.sum(vectors,axis=0))
    return {"images":n,"chars":chars,"correct":correct,"edits":edits,"exact_rate":correct/n,"cer":edits/chars}


def add(counts,writer,truth,pred):
    v=counts[writer]
    v[0]+=1
    v[1]+=len(truth)
    v[2]+=truth==pred
    v[3]+=Levenshtein.distance(truth,pred)


def score_tasks(split,stages,batch):
    datasets = list(VAL) if split=="val" else [*TEST,"msds"]
    models=executable(stages)
    for task in datasets:
        rows=rows_for(split,task)
        if len(rows)!=COUNT[split][task] or len({r["image"] for r in rows})!=len(rows):
            raise ValueError(f"Unexpected {split} {task} input roster")
        if split=="val":
            roster=read("data/hwdb1/processed/writers.json")
            if any(roster[str(r["writer"])]["split"]!="val" for r in rows):
                raise ValueError("Validation writer assignment mismatch")
        mode="signature" if task in ("names","msds") else "general"
        dirs={s:stage_dir(s)/("ablation_"+split) for s in stages}
        active=[]
        for s in stages:
            dirs[s].mkdir(parents=True,exist_ok=True)
            receipt=dirs[s]/(task+".json")
            done=receipt.exists() and read(receipt)["identity"]==identity(s)
            if done:
                done=read(receipt)["prediction_sha256"]==sha(dirs[s]/(task+".jsonl.gz"))
            if not done:
                active.append(s)
        if not active:
            continue
        old=any(s not in NEW for s in active)
        new=any(s in NEW for s in active)
        if new:
            from infer_v2 import prepare_image_v2
        counts={s:defaultdict(lambda:[0,0,0,0]) for s in active}
        handles={s:gzip.open(dirs[s]/(task+".partial.gz"),"wt",encoding="utf-8",compresslevel=2) for s in active}
        start=time.monotonic()
        try:
            for first in range(0,len(rows),batch):
                part=rows[first:first+batch]
                images=[]
                for r in part:
                    with Image.open(r["image"]) as image:
                        images.append(image.copy())
                before=[prepare_image(i) for i in images] if old else []
                updated=[prepare_image_v2(i) for i in images] if new else []
                predictions=run_prepared({s:models[s] for s in active},before,updated,mode,batch)
                for stage in active:
                    for r,p in zip(part,predictions[stage],strict=True):
                        add(counts[stage],str(r["writer"]),r["text"],p)
                        record={"image":r["image"],"writer":str(r["writer"]),"text":r["text"],"prediction":p}
                        if "kind" in r:
                            record["kind"]=r["kind"]
                        handles[stage].write(json.dumps(record,ensure_ascii=False)+"\n")
        finally:
            for h in handles.values():
                h.close()
        for s in active:
            outputs=dirs[s]/(task+".jsonl.gz")
            (dirs[s]/(task+".partial.gz")).replace(outputs)
            metric=total(list(counts[s].values()))
            store(dirs[s]/(task+".json"),{"identity":identity(s),"metric":metric,"writer_counts":counts[s],
                                           "prediction_sha256":sha(outputs),"paired_wall_seconds":time.monotonic()-start})
            print(split,s,task,metric,flush=True)
    for s in stages:
        d=stage_dir(s)/("ablation_"+split)
        group={t:read(d/(t+".json"))["metric"] for t in datasets}
        store(d/"metrics.json",{"identity":identity(s),"tasks":group,"objective":objective(group) if split=="val" else None})
        lines=["| 任务 | 样本 | 完全正确率 | CER |","|---|---:|---:|---:|"]
        lines.extend(f"| {task} | {m['images']} | {m['exact_rate']:.2%} | {m['cer']:.2%} |" for task,m in group.items())
        (d/"metrics.md").write_text("\n".join(lines)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",choices=["val","test"],required=True)
    p.add_argument("--stages",nargs="+",choices=STAGES,default=STAGES)
    p.add_argument("--lock",action="store_true",help="Lock all six validations, without opening any test data")
    p.add_argument("--batch",type=int,default=16)
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if args.lock:
        if args.split!="val":
            p.error("--lock requires --split val")
        print(json.dumps(lock_experiment(),indent=2))
        return
    if args.split=="test":
        if tuple(args.stages)!=STAGES:
            p.error("test runs the complete, locked paired experiment")
        verify_lock()
    score_tasks(args.split,args.stages,args.batch)
    if args.split=="test":
        from ablation_full_gnt import run_full, summarize_test
        run_full()
        summarize_test()

if __name__=="__main__":
    main()
