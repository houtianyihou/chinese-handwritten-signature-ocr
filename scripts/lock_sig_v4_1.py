"""Seal V4.1 production sources, the old classifier and both completed mode-specific validation recipes."""
import math
from pathlib import Path
from sig_v4_1_protocol import (
    ROOT, V4, OUT, MANIFESTS, PROTOCOL, LOCK, WEIGHT, PRIORS, SELECTION, NUMERIC,
    METHODS, PLAN, freeze, read, sha,
)


def identity():
    s = read(SELECTION)
    p = read(PROTOCOL/"plan.json")
    if not s.get("official") or set(s["modes"])!={"general","signature"} or p["tasks"]!=PLAN["tasks"]:
        raise ValueError("Official mode-specific validation or preregistration missing")
    if not (sha(WEIGHT)==p["classifier_sha256"]==s["checkpoint_sha256"] and sha(PRIORS)==s["priors_sha256"]):
        raise ValueError("Selected estimator or language prior differs from preregistration")
    buckets=s["modes"]["general"]["width_parameters"]
    if set(buckets)!={"single","short","line"} or float(buckets["line"]["lambda"])<=0:
        raise ValueError("General-mode width routing or positive long-line attention absent")
    if any(float(buckets["single"][k])!=0 for k in ("alpha","gamma","lambda")):
        raise ValueError("Narrow glyph language/length/attention guard missing")
    result={}
    for mode, cfg in s["modes"].items():
        if set(cfg["objectives"])!=set(METHODS):
            raise ValueError("Incomplete algorithm-selection objectives")
        m=min(METHODS,key=cfg["objectives"].get)
        if m!=cfg["winner_algorithm"]:
            raise ValueError("Default disagrees with validation")
        result[mode]=m
        expected={"names":800} if mode=="signature" else {"hwdb2":4114,"short":2700,"single":2700}
        for method in METHODS:
            v=cfg["val_metrics"][method]
            if {t:z["n"] for t,z in v.items()}!=expected:
                raise ValueError(f"Incomplete development validation for {mode}/{method}")
            error=1-v["names"]["accuracy"] if mode=="signature" else (v["hwdb2"]["cer"]+v["short"]["cer"]+1-v["single"]["accuracy"])/3
            if not math.isclose(error,cfg["objectives"][method],abs_tol=1.e-12):
                raise ValueError("Validation objective differs from the independently computed one")

    check=read(NUMERIC)
    assert check["checkpoint_sha256"]==sha(WEIGHT) and check["selection_sha256"]==sha(SELECTION)
    assert check["n"]==96 and not check["suite_single_reversed_mismatches"] and check["max_matching_candidate_score_difference"]<=1.e-5
    formula=check["formula_checks"]
    assert formula["pure_component_controls"] and formula["min_internal_span_checked"] and formula["width_edges_checked"]
    assert formula["multiview_gnmt_local_consensus_error"]<1.e-8 and formula["next_token_max_error_vs_unpadded_bf16_teacher"]<=.20
    more=read(PROTOCOL/"deployment_validation.json")
    assert more["selection_sha256"]==sha(SELECTION) and more["checkpoint_sha256"]==sha(WEIGHT)
    assert set(more["domains"])==set(MANIFESTS)
    assert all(set(m)==set(METHODS) and all(v["n"]==16 and not v["mismatches"] for v in m.values()) for m in more["domains"].values())
    sources=set()
    for name,h in check["numerical_source_sha256"].items():
        if sha(ROOT/name)!=h:
            raise ValueError("Numerical audit source changed: "+name)
        sources.add(name)
    sources.update(str(f.relative_to(ROOT)) for f in ROOT.glob("*v4_1*.py"))
    sources.update({"infer.py","infer_v2.py","train.py","sig_preprocess.py","sig_preprocess_v4.py","sig_model_v2.py","sig_model_v3.py","sig_model_v4.py","sig_progressive_v4_ctc.py","sig_progressive_v4_kernel.py","ctc_prefix_v3.cpp","sig_v4_reductions.py",
                    "scripts/eval_sig_v4.py","scripts/eval_sig_v4_1.py","scripts/sig_v4_1_protocol.py","scripts/lock_sig_v4_1.py",
                    "scripts/check_sig_v4_1_suite.py","scripts/check_sig_v4_1_decoders.py","scripts/tune_sig_v4_1_decode.py"})
    return {"winners":result,"historical_winners":read(V4/"protocol/evaluation_lock.json")["winners"],
            "checkpoint_sha256":sha(WEIGHT),"priors_sha256":sha(PRIORS),"selection_sha256":sha(SELECTION),
            "plan_sha256":sha(PROTOCOL/"plan.json"),"numeric_consistency_sha256":sha(NUMERIC),
            "deployment_validation_sha256":sha(PROTOCOL/"deployment_validation.json"),
            "historical_lock_sha256":sha(V4/"protocol/evaluation_lock.json"),
            "validation_manifests":{k:sha(ROOT/p) for k,p in MANIFESTS.items()},
            "sources":{n:sha(ROOT/n) for n in sorted(sources)}}


def verify():
    lock=read(LOCK)
    paths={WEIGHT:"checkpoint_sha256", PRIORS:"priors_sha256", SELECTION:"selection_sha256", NUMERIC:"numeric_consistency_sha256",
           PROTOCOL/"plan.json":"plan_sha256", PROTOCOL/"deployment_validation.json":"deployment_validation_sha256",
           V4/"protocol/evaluation_lock.json":"historical_lock_sha256"}
    for path,key in paths.items():
        if sha(path)!=lock[key]:raise ValueError("Changed release identity: "+str(path))
    for name,signature in lock["sources"].items():
        if sha(ROOT/name)!=signature:raise ValueError("Locked source changed: "+name)
    return lock


if __name__=="__main__":
    freeze(LOCK,identity())
    print("Sealed V4.1",sha(LOCK),verify()["winners"])
