"""Recompute each held-out decision on the final sealed code without updating locks or reported results."""
import gzip
import json
from pathlib import Path
import torch
import eval_ablation as study


def main():
    lock=study.verify_lock()
    origin=study.stage_dir
    out=study.OUT/"protocol"/"validation_replay"
    study.stage_dir=lambda s:out/s
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    study.score_tasks("val",study.STAGES,16)
    evidence={}
    for stage in study.STAGES:
        counts={}
        for task,manifest in study.VAL.items():
            a=origin(stage)/"ablation_val"/(task+".jsonl.gz")
            b=out/stage/"ablation_val"/(task+".jsonl.gz")
            with gzip.open(a,"rt",encoding="utf-8") as left,gzip.open(b,"rt",encoding="utf-8") as right:
                n=diff=0
                for l,r in zip(left,right,strict=True):
                    row,other=json.loads(l),json.loads(r)
                    assert (row["image"],row["text"],row["writer"])==(other["image"],other["text"],other["writer"])
                    diff+=(row["prediction"]!=other["prediction"])
                    n+=1
            assert n==study.COUNT["val"][task]
            counts[task]={"n":n,"different_predictions":diff,"manifest_sha256":study.sha(manifest)}
        evidence[stage]=counts
    result={"lock_sha256":study.sha(study.LOCK),"locked_winner":lock["winner"],
            "scoring_script_sha256":study.sha(Path(study.__file__)),
            "batch":16,"models":evidence,"inference_lock_reverified":True}
    study.store(out/"receipt.json",result)
    print(json.dumps(evidence,ensure_ascii=False))
    if any(v["different_predictions"] for s in evidence.values() for v in s.values()):
        raise ValueError("Numerical discrepancies recorded in the full validation replay")

if __name__=="__main__":
    main()
