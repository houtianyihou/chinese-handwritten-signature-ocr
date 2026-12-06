"""Preregister the unchanged six public test rosters and the V4.1-versus-V4 paired analysis."""
from sig_v4_protocol import ROOT, V4, MANIFESTS, METHODS, COUNTS, method_args, read, sha, store, freeze, PLAN as V4_PLAN

OUT = ROOT/"artifacts/sig_v4_1"
PROTOCOL = OUT/"protocol"
LOCK = PROTOCOL/"evaluation_lock.json"
EVAL = OUT/"test"
WEIGHT = V4/"stage4_hybrid_attn/model.pt"
PRIORS = V4/"priors_from_train.json"
SELECTION = OUT/"decode/selection.json"
NUMERIC = OUT/"decode/consistency.json"
PLAN = {
    "tasks":COUNTS, "methods":METHODS, "modes":V4_PLAN["modes"], "bootstrap":V4_PLAN["bootstrap"],
    "latency":V4_PLAN["latency"], "calibration":"complete development images only; validation selects general and signature defaults",
    "controls":"V4 frozen predictions with identical source image or official GNT member/byte offset, writer and transcription",
    "classifier_sha256":"e687253858156bff6ab7d259a5d3f68895c5cbf30af8ee12f337ea65b30d7f6f",
    "evaluated_examples":"all 41 line-composed names and 17 MSDS figure transcriptions; genuine and forgery are transcribed identically",
    "checks":["strictly positive general lambda_line, narrow (width<=52) zero alpha/gamma/lambda",
              "Progressive radical/short-boundary and calibrated multi-view completion",
              "N16 GNMT length divisor, calibrated view likelihood, source/local evidence against N8"],
}


if __name__=="__main__":
    assert sha(WEIGHT) == PLAN["classifier_sha256"]
    freeze(PROTOCOL/"plan.json",PLAN)
    print("V4.1 validation-only preregistration",sha(PROTOCOL/"plan.json"))
