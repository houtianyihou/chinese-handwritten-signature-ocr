"""Search only the four validation manifests and lock the selected parameters."""
import argparse
import hashlib
import itertools
import json
import time
import sys
from pathlib import Path

import torch
from PIL import Image
from rapidfuzz.distance import Levenshtein
from torch.utils.data import DataLoader,Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from infer_v2 import fixed_groups
from infer_v2 import RUN, load_predictor_v2, visual
from sig_preprocess import prepare_image_v2

DOMAINS = {
    "hwdb2": ("data/processed/val.jsonl","general"),
    "short": ("data/hwdb1/processed/val.jsonl","general"),
    "single": ("data/hwdb1/processed/val_single.jsonl","general"),
    "names": ("data/sig_v2/val_names.jsonl","signature"),
}
GRID = list(itertools.product([0.0,0.08,0.18], [0.0,0.8], [-0.35,0.0]))


class ValidationImages(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        with Image.open(ROOT / self.rows[idx]["image"]) as image:
            arr = prepare_image_v2(image)
        return idx,arr


def items(batch):
    return batch


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def collect(p):
    for name,(path,mode) in DOMAINS.items():
        rows = [json.loads(s) for s in (ROOT/path).read_text().splitlines()]
        if any(row.get("split","val")!="val" for row in rows):
            raise ValueError("Non-validation example in "+path)
        order = sorted(range(len(rows)),key=lambda i:rows[i].get("width",128)/rows[i].get("height",48))
        print("collecting",name,len(rows),flush=True)
        loader = DataLoader(ValidationImages(rows),sampler=order,batch_size=96,num_workers=3,collate_fn=items)
        for batch in loader:
            ids,arrays = zip(*batch)
            for selected,pixels,lengths in fixed_groups(arrays,batch_size=16):
                pack,logits,z,memory = visual(p,pixels,lengths,[arrays[i].shape[1] for i in selected])
                truths = [rows[ids[i]]["text"] for i in selected]
                yield name,mode,truths,pack,logits,z,memory


def update(acc,name,truths,preds):
    counts = acc.setdefault(name,[0,0,0,0])
    counts[0] += len(truths)
    counts[1] += sum(map(len,truths))
    counts[2] += sum(Levenshtein.distance(a,b) for a,b in zip(truths,preds,strict=True))
    counts[3] += sum(a==b for a,b in zip(truths,preds,strict=True))


def metrics(acc):
    out = {k:{"n":n,"chars":c,"edits":e,"exact":x,"cer":e/c,"accuracy":x/n}
           for k,(n,c,e,x) in acc.items()}
    total = (out["hwdb2"]["cer"] + out["short"]["cer"] + 1-out["single"]["accuracy"] + 1-out["names"]["accuracy"])/4
    return total,out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["stage1","stage4"],default="stage1")
    args=parser.parse_args()
    torch.set_num_threads(1)
    start=time.time()
    folder = RUN / ("stage1_decode" if args.stage=="stage1" else "stage4_hybrid_attn")
    release = RUN/"protocol/evaluation_lock.json"
    lock = folder/("selection.json" if args.stage=="stage1" else "decode_selection.json")
    if release.exists():
        identities=json.loads(release.read_text())["identities"]
        field="stage1_decoder_sha256" if args.stage=="stage1" else "stage4_decoder_sha256"
        expected=identities[args.stage][field]
        if not lock.is_file() or digest(lock)!=expected:
            raise RuntimeError("Existing decoder differs from the independent-test release: "+str(lock))
        print("Reused released decoder",lock,expected,flush=True)
        return
    folder.mkdir(parents=True,exist_ok=True)
    checkpoint=ROOT/"artifacts/hwdb12_mix/model.pt" if args.stage=="stage1" else folder/"model.pt"
    args_file = dict(zip(("alpha","beta","blank_bias"),(0.0,0.0,0.0)))
    if args.stage=="stage4":
        args_file=json.loads((RUN/"stage1_decode/selection.json").read_text())["parameters"]
    predictor=load_predictor_v2(checkpoint,"cuda",args.stage,args_file)
    settings = ([dict(zip(("alpha","beta","blank_bias"),v)) for v in GRID] if args.stage=="stage1"
                else [{"lambda":w,"confidence_gap":gap} for w in [0.0,0.08,0.2,0.4,0.8] for gap in [4.0,8.0]])
    protocol = {"manifests":{k:{"path":v[0],"sha256":digest(ROOT/v[0]),"mode":v[1]} for k,v in DOMAINS.items()},
                "grid":settings,"objective":"(line_CER + short_CER + 1-single_Acc + 1-name_Exact)/4",
                "tie_break":"prefer smaller total magnitude of decoding changes, then grid order",
                "checkpoint_sha256":digest(checkpoint),"beam":12,"frame_topk":20,"relative_log_prune":14.0,
                "inference_sha256":digest(ROOT/"infer_v2.py"),"beam_source_sha256":digest(ROOT/"ctc_prefix.cpp"),
                "physical_batch_by_width":"<=512:16; <=1152:8; wider:4"}
    (folder/"decode_protocol.json").write_text(json.dumps(protocol,indent=2))
    accum=[{} for _ in settings]
    for name,mode,truths,pack,logits,z,memory in collect(predictor):
        if args.stage=="stage4":
            from sig_rescore import score_hypotheses,pick_texts
            hypotheses=score_hypotheses(predictor,pack,logits,z,memory,mode,8.0)
        for param,acc in zip(settings,accum):
            if args.stage=="stage1":
                preds=predictor.beam.texts(pack,param,mode)
            else:
                preds=pick_texts(hypotheses,predictor.chars,param["lambda"],param["confidence_gap"])
            update(acc,name,truths,preds)
    outcomes=[]
    for param,acc in zip(settings,accum):
        objective,domains=metrics(acc)
        outcomes.append({"parameters":param,"objective":objective,"val_metrics":domains})
    best=min(outcomes,key=lambda r:(r["objective"],sum(abs(x) for x in r["parameters"].values())))
    result={**best,"checkpoint_sha256":digest(checkpoint),"elapsed_seconds":time.time()-start,
            "priors_sha256":digest(RUN/"priors_from_train.json"),"protocol_sha256":digest(folder/"decode_protocol.json")}
    if args.stage=="stage4":
        result.update(best["parameters"])
        result["parameters"]=args_file
    (folder/"decode_grid.json").write_text(json.dumps(outcomes,indent=2))
    temp=lock.with_suffix(".tmp")
    temp.write_text(json.dumps(result,indent=2)+"\n");temp.replace(lock)
    print("locked",lock,json.dumps(result),flush=True)


if __name__=="__main__":
    main()
