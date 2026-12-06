"""Verify a V4.1 release bundle in a fresh offline checkout, using a validation image."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from sig_v4_protocol import ROOT,sha,store
V41=ROOT/"artifacts/sig_v4_1"

PROBE = """
import json,sys
from PIL import Image
import torch
from sig_decoders_v4_1 import load_decoder,decode_batch
from sig_v4_1_release import HYBRID,selected
torch.set_num_threads(2)
selected()
p=load_decoder(HYBRID,device=sys.argv[2])
with Image.open(sys.argv[1]) as im:
    result={}
    for k,algo,n in [('greedy','greedy',16),('beam','beam',16),('progressive','progressive',16),('best_of_8','best_of_n',8),('best_of_16','best_of_n',16)]:
        pred=decode_batch(p,[im],decode=algo,num_candidates=n,mode='signature',top_k=5)[0]
        result[k]={'text':pred['text'],'candidates':pred['candidates']}
print(json.dumps(result,ensure_ascii=False,allow_nan=False))
"""

def command(args,cwd,env):
    return json.loads(subprocess.check_output(args,cwd=cwd,env=env,text=True))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,required=True)
    parser.add_argument("--output",type=Path,default=V41/"delivery/fresh_clone.json")
    args=parser.parse_args()
    bundle=args.bundle.resolve()
    row=json.loads((ROOT/"data/sig_v3/val_names.jsonl").read_text().splitlines()[0])
    sample=ROOT/row["image"]
    with tempfile.TemporaryDirectory(prefix="sig-v41-checkout-") as tmp:
        repo=Path(tmp)/"repo"
        subprocess.run(["git","clone","--quiet",str(bundle),str(repo)],check=True)
        subprocess.run(["git","fsck","--full","--no-dangling"],cwd=repo,check=True)
        assert not (repo/"data").exists()
        environment={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","HF_HOME":str(Path(tmp)/"empty-hf")}
        lock=json.loads((repo/"artifacts/sig_v4_1/protocol/evaluation_lock.json").read_text())
        assert all(sha(repo/f)==v for f,v in lock["sources"].items())
        receipts={}
        for device in ("cpu","cuda"):
            params=[sys.executable,"-c",PROBE,str(sample),device]
            expected=command(params,ROOT,environment)
            observed=command(params,repo,environment)
            assert observed==expected, f"{device} output drift in new clone"
            cli=command([sys.executable,"infer.py",str(sample),"--checkpoint","best_v4_1","--mode","signature","--device",device],
                        repo,environment)
            assert cli["text"]==expected[lock["winners"]["signature"]]["text"]
            receipts[device]={"algorithm_texts":{k:v["text"] for k,v in observed.items()},"default_cli_text":cli["text"],
                              "top_five_texts_and_scores_match_project":True}
        result={"commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip(),
                "bundle_sha256":sha(bundle),"bundle_bytes":bundle.stat().st_size,"source_hashes":len(lock["sources"]),
                "offline":True,"has_data_directory":False,"git_fsck":True,"image":row["image"],
                "image_sha256":sha(sample),"reference":row["text"],"devices":receipts}
    store(args.output,result)
    print(json.dumps(result,ensure_ascii=False))
if __name__=="__main__":
    main()
