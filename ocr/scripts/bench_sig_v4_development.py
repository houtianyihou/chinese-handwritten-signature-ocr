"""Validation-only throughput probe for budgeting the five-method formal evaluation."""
from pathlib import Path
import argparse
import json
import time
import sys
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sig_preprocess_v4 import prepare_image_v4
from sig_decoders_v4 import decode_suite_prepared,load_decoder
from sig_v4_protocol import MANIFESTS


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,required=True)
    args=parser.parse_args()
    p=load_decoder(args.weights, device="cuda", selection={"alpha":0.04,"gamma":0.3,"eta":0.7,"lambda":0.2})
    torch.set_num_threads(2)
    for task,n in (("names",6),("single",96),("lines",6)):
        rows=[json.loads(line) for line in Path(MANIFESTS[task]).read_text().splitlines()]
        arrays=[]
        for row in rows[::max(1,len(rows)//n)][:n]:
            with Image.open(row["image"]) as im:
                arrays.append(prepare_image_v4(im))
        if not arrays:
            raise ValueError(task)
        torch.cuda.synchronize()
        before=time.perf_counter()
        out=decode_suite_prepared(p,arrays,mode="signature" if task=="names" else "general",batch_size=48,top_k=5)
        torch.cuda.synchronize()
        progress=out["progressive"]
        print(json.dumps({"validation":task,"n":n,"total_s":time.perf_counter()-before,
                         "progressive_routes":[x["score_kind"] for x in progress],
                         "first_trace":progress[0].get("trace",[])[:2],
                         "first_pool":out["best_of_16"][0].get("pool_sources",{})},ensure_ascii=False),flush=True)
if __name__=="__main__":
    main()
