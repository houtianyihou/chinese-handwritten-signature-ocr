"""Seal all five production algorithms and validation-selected weights before formal testing."""
import sys
from sig_v4_protocol import ROOT,V4,PROTOCOL,LOCK,MANIFESTS,METHODS,PLAN,read,sha,freeze
sys.path.insert(0,str(ROOT))
from sig_v4_release import HYBRID, SELECTION, selected

def identity():
    selection = selected()
    if not selection["official"]:
        raise ValueError("Incomplete mode validation")
    for mode, cfg in selection["modes"].items():
        winner = min(METHODS, key=cfg["objectives"].get)
        if winner != cfg["winner_algorithm"]:
            raise ValueError(f"Validation winner inconsistent for {mode}")
        counts = sorted(t["n"] for t in cfg["val_metrics"][winner].values())
        if counts != ([800] if mode == "signature" else [2700,2700,4114]):
            raise ValueError(f"Validation split incomplete for {mode}")
    if read(PROTOCOL/"plan.json")["tasks"] != PLAN["tasks"]:
        raise ValueError("Test protocol changed")
    stage = read(HYBRID.parent / "selection.json")
    if stage["checkpoint_sha256"] != sha(HYBRID) or stage["completed_epochs"] != 8 or not 4 <= stage["selected_epoch"] <= 8:
        raise ValueError("Invalid V4 Stage 4 winner")
    val = stage["selected_validation"]["names"]
    if val["attention_teacher_nll_per_token"] >= 1.0:
        raise ValueError("Open-name NLL threshold not met")
    validation = read(PROTOCOL/"deployment_validation.json")
    if validation["checkpoint_sha256"]!=sha(HYBRID) or validation["selection_sha256"]!=sha(SELECTION):
        raise ValueError("Validation/model mismatch")
    for name,methods in validation["domains"].items():
        if set(methods)!=set(METHODS) or any(x["mismatches"] for x in methods.values()):
            raise ValueError(f"Unresolved validation difference: {name}")
    numeric_path=V4/"decode/consistency.json"
    numeric=read(numeric_path)
    if (numeric["n"]!=96 or numeric["suite_single_reversed_mismatches"] or numeric["max_matching_candidate_score_difference"]>1e-5
        or numeric["selection_sha256"]!=sha(SELECTION) or numeric["checkpoint_sha256"]!=sha(HYBRID)):
        raise ValueError("Formal numerical consistency check failed")
    for name,digest in numeric["numerical_source_sha256"].items():
        if sha(ROOT/name)!=digest:
            raise ValueError(f"Decoder source differs from numeric receipt: {name}")
    tracked = {p for pattern in ("*v4*.py","*v4*.cpp","scripts/*v4*.py")
               for p in ROOT.glob(pattern) if p.is_file() and not any(word in p.stem for word in ("bench","summarize","report","web"))}
    tracked.update(ROOT/p for p in ("ctc_prefix_v3.cpp","infer.py","infer_v2.py","sig_model_v2.py","sig_model_v3.py","sig_preprocess.py"))
    return {"winners":{m:selection["modes"][m]["winner_algorithm"] for m in ("general","signature")},
            "checkpoint_sha256":sha(HYBRID),"selection_sha256":sha(SELECTION),
            "priors_sha256":sha(V4/"priors_from_train.json"),"stage_selection_sha256":sha(HYBRID.parent/"selection.json"),
            "numeric_consistency_sha256":sha(numeric_path),"deployment_validation_sha256":sha(PROTOCOL/"deployment_validation.json"),"plan_sha256":sha(PROTOCOL/"plan.json"),
            "validation_manifests":{k:sha(ROOT/p) for k,p in MANIFESTS.items()},
            "sources":{str(p.relative_to(ROOT)):sha(p) for p in sorted(tracked)}}

def verify():
    lock=read(LOCK)
    for path,key in ((HYBRID,"checkpoint_sha256"),(SELECTION,"selection_sha256"),(V4/"priors_from_train.json","priors_sha256"),(PROTOCOL/"plan.json","plan_sha256")):
        if sha(path)!=lock[key]:
            raise ValueError(f"Locked identity changed: {path}")
    if any(sha(ROOT/p)!=v for p,v in lock["sources"].items()):
        raise ValueError("Scoring source changed after test lock")
    return lock

if __name__=="__main__":
    freeze(LOCK, identity())
    print("Sealed V4",sha(LOCK),verify()["winners"])
