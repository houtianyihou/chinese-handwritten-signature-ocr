"""Compare CLI/HTTP outputs before and after installing the new entry points in an isolated V3 clone."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from check_v3_legacy_compat import web
from sig_v4_protocol import ROOT,V4,store

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--bundle",type=Path,default=ROOT/"artifacts/sig_v3/delivery/signature-ocr-sig-v3.bundle")
    args=a.parse_args()
    image=ROOT/json.loads((ROOT/"data/sig_v3/val_names.jsonl").read_text().splitlines()[0])["image"]
    env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
    env.pop("PYTHONPATH",None)
    cases=[[],["--checkpoint","artifacts/hwdb12_mix/model.pt"],["--checkpoint","best"],
           ["--checkpoint","best_v3"],["--checkpoint","best_v3","--decode","beam","--mode","general"]]
    weights=["artifacts/model.pt","artifacts/hwdb12_mix/model.pt","best","best_v3"]
    def observe(repo):
        cli=[json.loads(subprocess.check_output([sys.executable,"infer.py",str(image),"--device","cpu",*c],
                                                cwd=repo,text=True,env=env)) for c in cases]
        return {"cli":cli,"web":{w:web(repo,w,image,env) for w in weights}}
    with tempfile.TemporaryDirectory(prefix="v4-compat-") as tmp:
        repo=Path(tmp)/"repo"
        subprocess.run(["git","clone","-q",str(args.bundle.resolve()),str(repo)],check=True)
        base=subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
        old=observe(repo)
        for f in ("infer.py","demo_server.py","sig_v4_release.py","sig_v4_1_release.py"):
            shutil.copy2(ROOT/f, repo/f)
        current=observe(repo)
        if old!=current:
            raise ValueError("CLI or HTTP compatibility failure",old,current)
    store(V4/"deployment/legacy_compatibility.json",
          {"previous_commit":base,"device":"cpu","validation_image":str(image.relative_to(ROOT)),
           "commands":cases,"weights":weights,"identical":True,"outputs":current})
    print("Matched five CLI invocations and four HTTP configurations",base)

if __name__=="__main__":
    main()
