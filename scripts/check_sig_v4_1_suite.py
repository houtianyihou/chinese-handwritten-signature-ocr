"""Independently compare single images, image batches and the official five-algorithm suite."""
import json
import sys
from pathlib import Path
import torch
from PIL import Image
from sig_v4_1_protocol import ROOT, PROTOCOL, MANIFESTS, METHODS, sha, store
sys.path.insert(0,str(ROOT))
from sig_decoders_v4_1 import load_decoder, decode_batch, decode_suite_prepared
from sig_preprocess_v4 import prepare_image_v4
from sig_v4_1_protocol import WEIGHT as HYBRID, SELECTION


def method_args(method):
    return ("best_of_n",int(method.rsplit("_",1)[1])) if method.startswith("best_of_") else (method,16)


def main():
    torch.set_num_threads(2)
    p=load_decoder(HYBRID,device="cuda")
    checks={}
    for task,path in MANIFESTS.items():
        mode="signature" if task=="names" else "general"
        rows=[json.loads(x) for x in Path(path).read_text().splitlines()]
        rows=sorted(rows,key=lambda r:r["image"])[::max(1,len(rows)//16)][:16]
        ims=[]
        for row in rows:
            with Image.open(row["image"]) as image:
                ims.append(image.copy())
        suite=decode_suite_prepared(p,[prepare_image_v4(im) for im in ims],mode=mode,batch_size=32,top_k=5)
        details={}
        for m in METHODS:
            alg,n=method_args(m)
            kw=dict(decode=alg,num_candidates=n,mode=mode,top_k=5)
            batch=decode_batch(p,ims,batch_size=32,**kw)
            single=[decode_batch(p,[im],batch_size=1,**kw)[0] for im in ims]
            issues=[]
            for i,(one,bat,shared) in enumerate(zip(single,batch,suite[m],strict=True)):
                if one["text"]!=bat["text"] or one["text"]!=shared["text"]:
                    issues.append({"id":rows[i]["image"],"single":one["text"],"batch":bat["text"],"suite":shared["text"]})
                candidates=one["candidates"]
                if m!="greedy":
                    assert candidates and candidates[0]["text"]==one["text"]
                    assert all(a["score"]>=b["score"] for a,b in zip(candidates,candidates[1:]))
                    assert len({x["text"] for x in candidates})==len(candidates)
            details[m]={"n":len(rows),"mismatches":issues}
        checks[task]=details
    store(PROTOCOL/"deployment_validation.json",{"checkpoint_sha256":sha(HYBRID),
          "selection_sha256":sha(SELECTION),"domains":checks})
    diffs=sum(len(a["mismatches"]) for d in checks.values() for a in d.values())
    print("Independent API compared with shared suite:",diffs,"differences")
    if diffs:
        raise RuntimeError("Validation singleton / batch disagreement")
if __name__=="__main__":
    main()
