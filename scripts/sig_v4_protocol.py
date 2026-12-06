"""Preregistered paired evaluation. Test data becomes accessible only after sealing selection."""
from sig_v3_protocol import ROOT, TASKS, COUNTS, MANIFESTS, read, sha, store, freeze

V4 = ROOT/"artifacts/sig_v4"
PROTOCOL = V4/"protocol"
LOCK = PROTOCOL/"evaluation_lock.json"
METHODS = ("greedy","beam","progressive","best_of_8","best_of_16")
PLAN = {
    "tasks":COUNTS, "algorithms":METHODS,
    "weight_selection":"EMA checkpoint at minimum four-domain CTC + 0.25 mean attention validation error among Stage 4 epochs 4–8 with open-name NLL < 1",
    "decoder_selection":"Independent full general (line CER, short CER, single error) and open-signature (name error) validation; separate parameters and default algorithm",
    "modes":{t:"signature" if t in ("names","msds") else "general" for t in TASKS},
    "bootstrap":{"draws":2000,"seed":2026,"unit":"writer; same reference-name proxy for the small public MSDS illustrations",
                 "interval":"paired percentile 2.5%, 97.5%, aggregate counts after resampling clusters"},
    "latency":{"samples_per_domain":50,"timed_passes":3,"batch_size":1,"sample_method":"smallest SHA256 of source ID",
               "warmup":"one untimed full pass, four passes randomized independently",
               "boundary":"in-memory PIL, preprocessing through returned candidates, GPU synchronized"},
}

def method_args(name):
    return ("best_of_n",int(name.rsplit("_",1)[1])) if name.startswith("best_of_") else (name,16)

if __name__ == "__main__":
    freeze(PROTOCOL/"plan.json",PLAN)
