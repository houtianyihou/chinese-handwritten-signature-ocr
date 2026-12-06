"""Capture joint EMA candidates during training; reconcile them to the preregistered NLL gate."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from train import write_json
from sig_model_v4 import load_v4

RUN=ROOT/"artifacts/sig_v4"
STAGE=RUN/"stage4_hybrid_attn"
POOL=RUN/"runtime/eligible_ema"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def capture():
    POOL.mkdir(parents=True,exist_ok=True)
    manifest=POOL/"candidates.json"
    records=read(manifest) if manifest.exists() else {}
    for epoch in range(4,9):
        if str(epoch) in records:
            assert sha(POOL/f"epoch_{epoch}.pt")==records[str(epoch)]["sha256"]
            continue
        while not (STAGE/"history.json").exists() or len(read(STAGE/"history.json"))<epoch:
            time.sleep(4)
        state=torch.load(STAGE/"resume.pt",map_location="cpu",weights_only=True)
        row=state["history"][-1]
        if row["epoch"]!=epoch:
            raise RuntimeError(f"Cannot reconstruct expired epoch {epoch} from epoch {row['epoch']}")
        base=torch.load(RUN/"stage3_e2e_transformer/model.pt",map_location="cpu",weights_only=True)
        temp=POOL/f"epoch_{epoch}.part"
        path=POOL/f"epoch_{epoch}.pt"
        torch.save({"arch_version":"sig_v4_stage4","config":base["config"],"characters":base["characters"],
                    "state":state["ema"],"selected_epoch":epoch,"selection_score":row["score"],"ema_decay":.999},temp)
        temp.replace(path)
        records[str(epoch)]={"sha256":sha(path),"score":row["score"],"name_nll":row["attention_nll_tiebreak"]}
        write_json(manifest,records)
        del state,base


def reconcile():
    candidates=read(POOL/"candidates.json")
    history=read(STAGE/"history.json")
    assert [r["epoch"] for r in history]==list(range(1,9))
    assert sorted(candidates)==list("45678")
    all_rows=history[3:]
    for row in all_rows:
        rec=candidates[str(row["epoch"])]
        if (row["score"],row["attention_nll_tiebreak"])!=(rec["score"],rec["name_nll"]):
            raise ValueError("Candidate history mismatch")
    key=lambda r:(r["score"],r["attention_nll_tiebreak"],r["epoch"])
    free=min(all_rows,key=key)
    feasible=[r for r in all_rows if 0<r["attention_nll_tiebreak"]<1.0]
    if not feasible:
        raise RuntimeError("None of the five actual trained EMAs satisfied the NLL gate")
    winner=min(feasible,key=key)
    path=POOL/f"epoch_{winner['epoch']}.pt"
    if sha(path)!=candidates[str(winner["epoch"])]["sha256"]:
        raise ValueError("Candidate bytes changed")
    lock=STAGE/"selection.json"
    dest=STAGE/"model.pt"
    basis="Trainer selected the constrained winner directly"
    if not lock.exists():
        # An exception after the eighth validation may only be recovered for this exact reason.
        if free["attention_nll_tiebreak"]<1.0 or "Eligible joint winner failed epoch/NLL requirement" not in (RUN/"runtime/formal_training.log").read_text():
            raise ValueError("Missing original selection lock for an unrelated reason")
        basis="Trainer rejected an ineligible unconstrained winner; finalized the best captured EMA satisfying the original NLL gate"
        temp=dest.with_suffix(".part")
        shutil.copyfile(path,temp)
        temp.replace(dest)
        model,_,_=load_v4(dest,"cpu")
        protocol=read(STAGE/"protocol.json")
        n=sum(r["train_seconds"] for r in history)
        v=sum(r["validation_seconds"] for r in history)
        info={"stage":4,"arch_version":"sig_v4_stage4","completed_epochs":8,"selected_epoch":winner["epoch"],
              "selection_score":winner["score"],"selected_validation":winner["validation"],"checkpoint_sha256":sha(dest),
              "protocol_sha256":sha(STAGE/"protocol.json"),"optimizer_updates":6000,"example_exposures":288000,
              "domain_exposures":{k:c*6000 for k,c in protocol["domain_counts"].items()},
              "char_version_exposures":{k:c*8 for k,c in protocol["char_version_counts_per_epoch"].items()},
              "model_parameters":sum(p.numel() for p in model.parameters()),"train_seconds":n,"validation_seconds":v,
              "epoch_sum_seconds":sum(r["elapsed_seconds"] for r in history),
              "stage_wall_seconds":None,"peak_gpu_allocated_bytes":None,"peak_gpu_reserved_bytes":None,
              "resource_note":"Exact stage-wide counters were unavailable after the trainer's terminal assertion; measured epoch durations are retained."}
        write_json(lock,info)
    info=read(lock)
    if info.get("epoch_sum_seconds") is not None and info.get("stage_wall_seconds") is None:
        basis="Trainer rejected an ineligible unconstrained winner; finalized the best captured EMA satisfying the original NLL gate"
    if (info["selected_epoch"],info["selected_validation"],info["checkpoint_sha256"])!=(winner["epoch"],winner["validation"],sha(dest)):
        raise ValueError("Release and constrained selection disagree")
    official=torch.load(dest,map_location="cpu",weights_only=True)["state"]
    captured=torch.load(path,map_location="cpu",weights_only=True)["state"]
    assert official.keys()==captured.keys() and all(torch.equal(official[k],captured[k]) for k in official)
    metadata={"rule":"Minimum four-domain rescored error among epochs 4–8 with open-name validation NLL < 1",
              "preregistration_source_sha256":sha(ROOT/"scripts/sig_v4_protocol.py"),"scope":"validation only",
              "unconstrained_minimum_epoch":free["epoch"],"constrained_minimum_epoch":winner["epoch"],
              "qualified_epochs":[r["epoch"] for r in feasible],"all_candidates":candidates,"selected_weight_sha256":sha(dest),
              "selected_candidate_state_bitwise_equal_to_release":True,"release_basis":basis}
    if info.get("stage_wall_seconds") is None:
        metadata["stage_timing"]={
            "epoch_sum_seconds":sum(r["elapsed_seconds"] for r in history),
            "protocol_to_eighth_history_seconds":((STAGE/"history.json").stat().st_mtime_ns-
                                                 (STAGE/"protocol.json").stat().st_mtime_ns)/1e9,
            "measurement":"PC filesystem modification times of stage protocol and final epoch history; stage-wide process peak memory was unavailable."}
    write_json(RUN/"protocol/candidate_selection.json",metadata)
    print(json.dumps(metadata,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("capture","reconcile"))
    p.add_argument("--run-dir",type=Path,default=RUN)
    torch.set_num_threads(2)
    args=p.parse_args()
    RUN=args.run_dir
    STAGE=RUN/"stage4_hybrid_attn"
    POOL=RUN/"runtime/eligible_ema"
    if args.mode=="capture":
        capture()
    else:
        reconcile()
