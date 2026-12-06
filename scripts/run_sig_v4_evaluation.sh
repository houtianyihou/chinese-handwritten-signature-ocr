#!/usr/bin/env bash
# Run from a full local HWDB/MSDS installation after validation has selected both modes.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
protocol=artifacts/sig_v4/protocol
mkdir -p "$protocol"
export PYTHONPATH=.:scripts${PYTHONPATH:+:$PYTHONPATH}
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR="$PWD/artifacts/sig_v4/runtime/triton"
exec 9> artifacts/sig_v4/runtime/evaluation.lock
flock -n 9 || { echo "Another V4 evaluation is active" >&2; exit 1; }
run() {
    local name=$1
    shift
    echo "$(date -Is) $name"
    "$py" -u "$@" > "$protocol/$name.log" 2>&1 || { tail -40 "$protocol/$name.log" >&2; return 1; }
}
if [[ ! -f "$protocol/evaluation_lock.json" ]]; then
    run singleton_validation scripts/check_sig_v4_suite.py
    run seal scripts/lock_sig_v4.py
fi
run official_test scripts/eval_sig_v4.py
run reconciliation scripts/summarize_sig_v4.py
if [[ ! -s artifacts/sig_v4/test/line_geometry.json ]]; then
    run line_geometry scripts/summarize_sig_v4_geometry.py
fi
run latency scripts/bench_sig_v4.py
run web scripts/check_sig_v4_web.py
run plot scripts/plot_sig_v4_report.py
run report scripts/write_sig_v4_report.py
