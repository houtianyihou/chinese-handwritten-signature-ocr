"""Replay all 58 locked signature probes to retain actual top candidates and Progressive traces."""
import sys

import torch
from PIL import Image
from sig_v4_1_protocol import ROOT, EVAL, LOCK, WEIGHT, method_args, read, sha, store
from lock_sig_v4_1 import verify

sys.path.insert(0,str(ROOT))
from sig_decoders_v4_1 import decode_batch,load_decoder


def main():
    verify()
    torch.set_num_threads(2)
    cases=read(EVAL/"signature_cases.json")
    model=load_decoder(WEIGHT,device="cuda")
    output={"lock_sha256":sha(LOCK)}
    for task,rows in cases.items():
        out=[]
        for row in rows:
            with Image.open(row["image"]) as im:image=im.copy()
            decoded={}
            for m in ("progressive","best_of_8","best_of_16"):
                algorithm,n=method_args(m)
                item=decode_batch(model,[image],decode=algorithm,num_candidates=n,mode="signature",batch_size=1,top_k=5)[0]
                assert item["text"]==row[m] and item["candidates"][0]["text"]==row[m]
                decoded[m]=item
            out.append({**{k:row[k] for k in ("image","writer","text","kind")},"decoders":decoded})
        output[task]=out
    store(EVAL/"signature_decisions.json",output)
    print("174 singleton decisions agree with the official five-algorithm batches.")


if __name__=="__main__":
    main()
