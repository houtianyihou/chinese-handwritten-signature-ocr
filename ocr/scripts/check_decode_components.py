"""Measure preprocessing and decoding separately on the locked validation folds."""
from pathlib import Path

import torch
from PIL import Image

from eval_ablation import VAL, OUT, decode, read, rows_for, sha, store
from infer_v2 import fixed_groups, load_predictor_v2, prepare_image_v2, visual
from tune_sig_decode import metrics, update


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    folder=OUT/"stage1_decode"
    p=load_predictor_v2(Path("artifacts/hwdb12_mix/model.pt"),"cuda","stage1")
    empty={"alpha":0.0,"beta":0.0,"blank_bias":0.0}
    results={key:{} for key in ("v2_greedy","v2_beam","v2_beam_prior")}
    for task in VAL:
        rows=rows_for("val",task)
        key="hwdb2" if task=="lines" else task
        mode="signature" if task=="names" else "general"
        for start in range(0,len(rows),16):
            part=rows[start:start+16]
            arrays=[]
            for r in part:
                with Image.open(r["image"]) as im:
                    arrays.append(prepare_image_v2(im))
            for ids,pixels,lengths in fixed_groups(arrays,16):
                pack,logits,_,_=visual(p,pixels,lengths,[arrays[i].shape[1] for i in ids])
                truths=[part[i]["text"] for i in ids]
                pred=decode(logits.argmax(-1).cpu().tolist(),lengths,p.chars)
                update(results["v2_greedy"],key,truths,pred)
                update(results["v2_beam"],key,truths,p.beam.texts(pack,empty,mode))
                update(results["v2_beam_prior"],key,truths,p.beam.texts(pack,p.params,mode))
        print("Finished",task,flush=True)
    store(folder/"validation_components.json",{"scope":"validation only; no parameter selection",
          "checkpoint_sha256":sha(Path("artifacts/hwdb12_mix/model.pt")),
          "control":read(OUT/"stage0_baselines/mixed/ablation_val/metrics.json"),
          "results":{k:{"objective":v[0],"val_metrics":v[1]} for k,a in results.items() if (v:=metrics(a))}})

if __name__=="__main__":
    main()
