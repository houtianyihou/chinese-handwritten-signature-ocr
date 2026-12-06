"""Verify V4's training-only provenance, frozen warm-up, actual domain masks, and EMA selection."""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import train_sig_v4 as t
from sig_model_v4 import load_v4


def read(path):
    return json.loads(path.read_text())


def check(observed, expected):
    if observed != expected:
        raise ValueError(f"Expected {expected!r}, got {observed!r}")


def entrypoint_receipt():
    archive_path = t.OUT / "protocol/training_sources.tar.gz"
    with tarfile.open(archive_path) as archive:
        original = archive.extractfile("train_sig_v4.py").read()
    maintained = (ROOT / "train_sig_v4.py").read_bytes()
    def implementations(code):
        nodes = [n for n in ast.parse(code).body if isinstance(n, (ast.ClassDef, ast.FunctionDef))]
        return {n.name: ast.dump(n) for n in nodes}
    old, new = implementations(original), implementations(maintained)
    changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    if not set(changed) <= {"main", "formal_stage", "qualifies_for_selection"}:
        raise ValueError(f"Unexpected training implementation differences: {changed}")
    folder = t.OUT / t.STAGES[4]
    history = read(folder / "history.json")
    scored = [r for r in history if t.qualifies_for_selection(4, r["epoch"], r["attention_nll_tiebreak"])]
    key = lambda r:(r["score"],r["attention_nll_tiebreak"],r["epoch"])
    winner = min(scored, key=key)
    check(winner["epoch"], read(folder / "selection.json")["selected_epoch"])
    check(t.qualifies_for_selection(4, 4, 1.0), False)
    check(t.qualifies_for_selection(4, 3, 0.0), False)
    check(t.qualifies_for_selection(3, 1, 0.0), True)
    receipt = {"archived_trainer_sha256":hashlib.sha256(original).hexdigest(),
               "maintained_trainer_sha256":hashlib.sha256(maintained).hexdigest(),
               "archive_sha256":t.checksum(archive_path),
               "changed_or_added_definitions":changed,
               "qualified_epochs_on_original_validation_history":[r["epoch"] for r in scored],
               "selected_epoch_on_original_validation_history":winner["epoch"],
               "four_domain_selection_error":winner["score"],
               "source_validation_history_sha256":t.checksum(folder/"history.json"),
               "fresh_run_command":".venv/bin/python train_sig_v4.py --stage both --workers 8 --run-dir artifacts/sig_v4/reproduction",
               "original_run_completed_optimizer_epochs":{"3":14,"4":8},
               "retrained_after_entrypoint_change":False,
               "implementation_change":"Apply the preregistered NLL gate before comparing candidate scores, including on resume; add an isolated output-directory option."}
    t.write_json(t.OUT/"protocol/reproduction_entrypoint.json",receipt)
    print(json.dumps(receipt,indent=2),flush=True)


def warmup_receipt():
    dest = t.OUT / "protocol/warmup_independent.json"
    if dest.exists():
        return
    stage3 = t.OUT / t.STAGES[3] / "model.pt"
    stage4 = t.OUT / t.STAGES[4]
    hist = stage4 / "history.json"
    while not hist.exists() or len(read(hist)) < 3:
        time.sleep(5)
    state = torch.load(stage4/"resume.pt", map_location="cpu", weights_only=True)
    check(len(state["history"]), 3)
    original = torch.load(stage3,map_location="cpu",weights_only=True)["state"]
    for name, tensor in original.items():
        check(torch.equal(state["model"][name], tensor), True)
        check(torch.equal(state["ema"][name], tensor), True)
    decoder = [k for k in state["model"] if k.startswith("decoder.")]
    if not decoder:
        raise RuntimeError("Missing causal decoder")
    for key in decoder:
        check(torch.equal(state["model"][key], state["ema"][key]), True)
    after_reset = state["history"][-1]["ema_decoder_reset"]
    check(after_reset["raw_ema_max_abs_after"], 0.0)
    assert after_reset["raw_ema_max_abs_before"] > 0
    check(state["winner"], None)
    check(set(original) | set(decoder),set(state["model"]))
    t.write_json(dest, {"stage3_sha256": t.checksum(stage3), "stage4_epoch": 3,
                        "all_nondecoder_raw_and_ema_equal_to_stage3":True,
                        "frozen_state_tensors":len(original),"frozen_state_elements":sum(x.numel() for x in original.values()),
                        "decoder_raw_ema_equal_after_reset":True,"decoder_state_tensors":len(decoder),
                        "decoder_elements_compared":sum(state["model"][k].numel() for k in decoder),
                        "raw_ema_max_abs_before_reset":after_reset["raw_ema_max_abs_before"],
                        "selected_weight_during_warmup":False})
    print("Verified frozen visual/head weights and the step-2250 EMA copy.", flush=True)


def audit():
    source_archive=t.OUT/"protocol/training_sources.tar.gz"
    with tarfile.open(source_archive) as archive:
        sources={m.name:hashlib.sha256(archive.extractfile(m).read()).hexdigest() for m in archive}
    for name in ("sig_train_validation_v4.py","sig_preprocess_v4.py","sig_model_v4.py"):
        check(t.checksum(ROOT/name), sources[name])
    if t.checksum(ROOT/"train_sig_v4.py") != sources["train_sig_v4.py"]:
        fix=read(t.OUT/"protocol/reproduction_entrypoint.json")
        check(fix["archived_trainer_sha256"],sources["train_sig_v4.py"])
        check(fix["maintained_trainer_sha256"],t.checksum(ROOT/"train_sig_v4.py"))
        check(fix["archive_sha256"],t.checksum(source_archive))
    mixed=torch.load(t.MIXED,map_location="cpu",weights_only=True)
    data=t.MixedImages(mixed["characters"])
    sampler=t.BalancedBatches(data)
    initial=t.MIXED
    expected={"lines":4114,"short":2700,"single":2700,"names":800}
    all_stages={}
    for stage, epochs in [(3,14),(4,8)]:
        folder=t.OUT/t.STAGES[stage]
        weight=folder/"model.pt"
        sel, hist, proto = [read(folder/name) for name in ("selection.json","history.json","protocol.json")]
        check(sel["checkpoint_sha256"],t.checksum(weight))
        check(sel["protocol_sha256"],t.checksum(folder/"protocol.json"))
        check(proto["code_sha256"]["archived_files"],sources)
        check(proto["init_sha256"],t.checksum(initial))
        check((len(hist),sel["completed_epochs"],sel["optimizer_updates"],sel["example_exposures"]),
              (epochs,epochs,750*epochs,48*750*epochs))
        check((proto["head_l2"],proto["distillation"]["weight"]),(0.005,0.04))
        check((proto["steps_per_epoch"],proto["examples_per_update"]),(750,48))
        for i,record in enumerate(hist):
            check(record["epoch"], i+1)
            permitted=stage==3 or i+1>=4
            check(record["eligible"], permitted)
            check(record["domain_exposures"], dict(zip(t.NAMES,[12000,7500,6000,10500])))
            check(record["version_exposures"],dict(zip(t.VERSIONS,[5250,3150,2100])))
            check(record["semantic_ce_counts"],[12000,7500,6000,0,0,0] if stage==4 else [0]*6)
            sampler.epoch=i+(14 if stage==4 else 0)
            counted=Counter()
            for batch in sampler:
                for domain,idx,_ in batch:
                    if len(data.domains[domain][idx][1])==1:
                        counted[domain+data.version_codes[idx] if domain==3 else domain]+=1
            check(record["single_label_kd_counts"],[counted[k] for k in range(6)])
            values=record["validation"]
            check({k:v["rows"] for k,v in values.items()},expected)
            components=[values[k]["edits"]/values[k]["chars"] for k in ("lines","short")]
            components.extend(1-values[k]["exact"]/values[k]["rows"] for k in ("single","names"))
            assert abs(sum(components)/4-record["score"])<1e-12
            mode="ctc_top3_attention_0.25" if stage==4 and permitted else "greedy"
            check(record["decoding"],mode)
            if mode.startswith("ctc"):
                assert all(v["rows"] <= v["scored_candidates"] <= 3*v["rows"] for v in values.values())
            else:
                check([v["scored_candidates"] for v in values.values()],[0]*4)
            assert all(math.isfinite(v) for v in (record["score"],record["train_ctc"],record["char_teacher_kl_T2"]))
        scored=[r for r in hist if r["eligible"]]
        qualified=[r for r in scored if stage==3 or r["attention_nll_tiebreak"]<1.0]
        order=lambda r:(r["score"],r["attention_nll_tiebreak"],r["epoch"])
        unconstrained=min(scored,key=order)
        best=min(qualified,key=order)
        check((best["score"],best["epoch"],best["validation"]),(sel["selection_score"],sel["selected_epoch"],sel["selected_validation"]))
        if stage==4:
            assert 4<=best["epoch"]<=8 and 0<best["attention_nll_tiebreak"]<1.0
        model,chars,_=load_v4(weight,"cpu")
        check(len(chars),18385)
        check(sum(p.numel() for p in model.parameters()),sel["model_parameters"])
        for name,original in mixed["state"].items():
            if name.startswith(("transformer.","projection.")):
                check(torch.equal(model.state_dict()["mixed_"+name],original),True)
        old=mixed["state"]["base.head.head.weight"].float()
        drift=float((model.base.head.head.weight.detach().float()-old).norm()/old.norm())
        all_stages[str(stage)]={"checkpoint_sha256":t.checksum(weight),"selected_epoch":best["epoch"],
             "selection_error":best["score"],"optimizer_updates":epochs*750,
             "minimum_error_without_nll_gate_epoch":unconstrained["epoch"],
             "minimum_error_without_nll_gate":unconstrained["score"],
             "minimum_error_without_nll_gate_name_nll":unconstrained["attention_nll_tiebreak"] if stage==4 else None,
             "qualified_epochs":[r["epoch"] for r in qualified],"classifier_relative_L2":drift,
             "selection_name_nll":best["attention_nll_tiebreak"] if stage==4 else None,
             "causal_rescoring_changed_ctc_top1":{k:v["attention_changed_exact_ctc_top1"] for k,v in best["validation"].items()},
             "single_label_kd_counts_reconstructed_for_all_epochs":True,"semantic_ce_verified_all_epochs":True}
        initial=weight
    warm=read(t.OUT/"protocol/warmup_independent.json")
    check(warm["stage3_sha256"],all_stages["3"]["checkpoint_sha256"])
    t.write_json(t.OUT/"protocol/training_verification.json",
                 {"training_source_archive_sha256":t.checksum(source_archive),"mixed_sha256":t.checksum(t.MIXED),
                  "warmup_independent_sha256":t.checksum(t.OUT/"protocol/warmup_independent.json"),"stages":all_stages})
    print(json.dumps(all_stages,indent=2),flush=True)


def replay():
    folder=t.OUT/t.STAGES[4]
    lock=read(folder/"selection.json")
    torch.set_float32_matmul_precision("high")
    model,chars,_=load_v4(folder/"model.pt","cuda")
    model.requires_grad_(False).eval()
    valid=t.make_validation(t.VALID,4)
    start=time.monotonic()
    recomputed,score=t.validate(model,valid,chars,4,t.ValidationCTC(len(chars)))
    errors={}
    for domain,real in recomputed.items():
        expected=lock["selected_validation"][domain]
        for key in ["rows","chars","exact","edits","scored_candidates","attention_changed_exact_ctc_top1"]:
            if real[key]!=expected[key]:
                errors.setdefault(domain,{})[key]=[expected[key],real[key]]
    nll_gap=abs(recomputed["names"]["attention_teacher_nll_per_token"]-
                lock["selected_validation"]["names"]["attention_teacher_nll_per_token"])
    result={"checkpoint_sha256":t.checksum(folder/"model.pt"),"selected_epoch":lock["selected_epoch"],
            "metrics":recomputed,"objective":score,"objective_delta":score-lock["selection_score"],
            "name_nll_abs_delta":nll_gap,"integer_metric_mismatches":errors,
            "forward_scoring_seconds":time.monotonic()-start,"split":"validation only"}
    t.write_json(t.OUT/"protocol/selection_replay.json",result)
    if errors or abs(score-lock["selection_score"])>1e-12 or nll_gap>1e-5:
        raise RuntimeError(f"Final weight disagrees with the training-time validation: {result}")
    print(f"Reproduced all four validation domains and all reranking counts: objective={score:.8f}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["capture-warmup","audit","replay","check-entrypoint"])
    parser.add_argument("--run-dir",type=Path,default=t.OUT)
    torch.set_num_threads(2)
    args=parser.parse_args()
    t.OUT=args.run_dir
    mode=args.mode
    if mode=="check-entrypoint":
        entrypoint_receipt()
    elif mode=="capture-warmup":
        warmup_receipt()
    elif mode=="replay":
        replay()
    else:
        audit()
