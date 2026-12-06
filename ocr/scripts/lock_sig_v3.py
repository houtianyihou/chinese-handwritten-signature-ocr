"""Seal the validation-selected hybrid model, data, decoder and evaluation sources."""
import sys
from pathlib import Path
from sig_v3_protocol import ROOT,V3,PROTOCOL,MANIFESTS,METHODS,PLAN,read,sha,freeze
sys.path.insert(0,str(ROOT))
from sig_v3_release import HYBRID, SELECTION, selected, defaults

LOCK=PROTOCOL/"evaluation_lock.json"

def identity():
    selection=selected()
    alg,n=defaults(selection)
    winner=f"best_of_{n}" if alg=="best_of_n" else alg
    assert winner in METHODS and selection["official"]
    metrics=selection["val_metrics"]
    scores={}
    for method in METHODS:
        tables=metrics[method]
        assert [tables[t]["n"] for t in ("hwdb2","short","single","names")]==[4114,2700,2700,800]
        scores[method]=(tables["hwdb2"]["cer"]+tables["short"]["cer"]+
                        (1-tables["single"]["accuracy"])+(1-tables["names"]["accuracy"]))/4
        assert abs(scores[method]-selection["objectives"][method])<1e-12
    assert winner==min(METHODS,key=scores.get)
    stage=read(HYBRID.parent/"selection.json")
    assert stage["checkpoint_sha256"]==sha(HYBRID) and stage["completed_epochs"]==7
    numeric=read(PROTOCOL/"numeric_suite.json")
    assert numeric["n"]==96 and numeric["checkpoint_sha256"]==sha(HYBRID)
    assert numeric["suite_single_reversed_mismatches"]==[] and numeric["max_matching_candidate_score_difference"]<=1e-5
    checks=read(PROTOCOL/"deployment_validation.json")
    assert checks["selection_sha256"]==sha(SELECTION) and checks["checkpoint_sha256"]==sha(HYBRID)
    for k in MANIFESTS:
        for m in METHODS:
            c=checks["domains"][k][m]
            assert c["n"]==16 and c["mismatches"]==[]
    tracked={Path(x) for x in ("infer.py","infer_v2.py","sig_preprocess.py","sig_v3_release.py",
        "demo_server.py","sig_decoders.py","sig_model_v3.py","train_sig_v3.py","scripts/sig_v3_protocol.py",
        "scripts/lock_sig_v3.py","scripts/eval_sig_v3.py","scripts/check_sig_v3_decoders.py")}
    for pat in ("*v3*.cpp","*v3*.py","sig_decoder*.py","scripts/*sig_v3*.py"):
        tracked.update(f.relative_to(ROOT) for f in ROOT.glob(pat)
                       if not any(word in f.stem for word in ("report","summar","plot","bench","audit")))
    return {"winner":winner,"plan_sha256":sha(PROTOCOL/"plan.json"),"selection_sha256":sha(SELECTION),
        "checkpoint_sha256":sha(HYBRID),"priors_sha256":sha(V3/"priors_from_train.json"),
        "numeric_consistency_sha256":sha(PROTOCOL/"numeric_suite.json"),
        "deployment_validation_sha256":sha(PROTOCOL/"deployment_validation.json"),
        "validation_manifests":{k:sha(p) for k,p in MANIFESTS.items()},
        "sources":{str(p):sha(ROOT/p) for p in sorted(tracked)}}
def verify():
    lock=read(LOCK)
    if sha(HYBRID)!=lock["checkpoint_sha256"] or sha(SELECTION)!=lock["selection_sha256"]:
        raise ValueError("Weights or selection changed")
    if sha(V3/"priors_from_train.json")!=lock["priors_sha256"] or sha(PROTOCOL/"plan.json")!=lock["plan_sha256"]:
        raise ValueError("Priors or test protocol changed")
    if any(sha(ROOT/p)!=s for p,s in lock["sources"].items()):
        raise ValueError("Scoring sources changed after locking")
    return lock
if __name__=="__main__":
    freeze(LOCK,identity())
    print("Locked:",verify()["winner"],sha(LOCK))
