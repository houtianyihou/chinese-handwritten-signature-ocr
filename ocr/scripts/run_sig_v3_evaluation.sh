#!/usr/bin/env bash
# Execute from the project root after the full four-domain V3 decoding selection has been written.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
log=artifacts/sig_v3/protocol
mkdir -p "$log"
run() {
    local label=$1
    shift
    "$py" -u "$@" > "$log/$label.log" 2>&1 || { tail -30 "$log/$label.log" >&2; return 1; }
}
if ! test -f "$log/evaluation_lock.json"; then
    run singleton_validation scripts/check_sig_v3_suite.py
    if test -s artifacts/sig_v3/decode/consistency.json; then
        cp artifacts/sig_v3/decode/consistency.json "$log/numeric_suite.json"
    else
        run numeric_validation scripts/check_sig_v3_decoders.py --checkpoint artifacts/sig_v3/stage4_hybrid_attn/model.pt --per-domain 24 --selection artifacts/sig_v3/decode/selection.json --output "$log/numeric_suite.json"
    fi
    run seal scripts/lock_sig_v3.py
fi
run official_test scripts/eval_sig_v3.py
run reconciliation scripts/summarize_sig_v3.py
run latency scripts/bench_sig_v3.py
run web scripts/check_sig_v3_web.py
run immutable_inputs scripts/sig_v3_protocol.py after
