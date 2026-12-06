"""Apply the five historical recognizers, unmodified, to the V3 open-vocabulary validation names."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from sig_v3_protocol import ROOT,V3,sha,store

HISTORICAL=("pretrained","hwdb2","mixed","stage1","stage4")

def run(historical):
    sys.path.insert(0,str(historical/"scripts"))
    sys.path.insert(0,str(historical))
    from PIL import Image
    from rapidfuzz.distance import Levenshtein
    import torch
    import eval_ablation as legacy
    from sig_preprocess import prepare_image_v2
    torch.set_num_threads(2)
    old=Path.cwd()
    import os
    os.chdir(historical)
    try:
        models=legacy.executable(HISTORICAL)
        records=[json.loads(x) for x in (ROOT/"data/sig_v3/val_names.jsonl").read_text().splitlines()]
        assert len(records)==800
        scored=[]
        for i in range(0,len(records),16):
            part=records[i:i+16]
            ims=[]
            for r in part:
                with Image.open(ROOT/r["image"]) as f:
                    ims.append(f.copy())
            pred=legacy.run_prepared(models,[legacy.prepare_image(im) for im in ims],
                                     [prepare_image_v2(im) for im in ims],"signature",16)
            scored.extend({"image":r["image"],"text":r["text"],**{m:pred[m][j] for m in HISTORICAL}}
                          for j,r in enumerate(part))
        chars=sum(len(r["text"]) for r in scored)
        result={}
        for m in HISTORICAL:
            exact=sum(r[m]==r["text"] for r in scored)
            edits=sum(Levenshtein.distance(r[m],r["text"]) for r in scored)
            result[m]={"n":len(scored),"chars":chars,"edits":edits,"correct":exact,
                       "exact_rate":exact/len(scored),"cer":edits/chars}
        dst=V3/"validation"
        dst.mkdir(parents=True,exist_ok=True)
        with gzip.open(dst/"old_models_on_open_names.jsonl.gz","wt",encoding="utf-8") as out:
            for row in scored:
                out.write(json.dumps(row,ensure_ascii=False)+"\n")
        store(dst/"old_models_on_open_names.json",{"models":result,"historical_commit":
            subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),"manifest_sha256":
            sha(ROOT/"data/sig_v3/val_names.jsonl"),"split":"validation","mode":"signature"})
        print(result)
    finally:
        os.chdir(old)
if __name__=="__main__":
    bundle=ROOT/"artifacts/sig_v2/delivery/signature-ocr-sig-v2.bundle"
    with tempfile.TemporaryDirectory(prefix="sig-v3-frozen-v2-") as tmp:
        historical=Path(tmp)/"repo"
        subprocess.run(["git","clone","--quiet",str(bundle),str(historical)],check=True)
        run(historical)
