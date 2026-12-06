#!/usr/bin/env bash
# Seal after complete validation. Formal tests require a valid sealed release.
set -euo pipefail
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/bin/python}
out=artifacts/sig_v4_1
mkdir -p "$out/protocol" "$out/runtime"
export PYTHONPATH=.:scripts${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TRITON_CACHE_DIR="$PWD/$out/runtime/triton"
exec 9>"$out/runtime/evaluation.lock"
flock -n 9 || { echo "A V4.1 evaluation is active" >&2; exit 1; }
run() {
    local stage=$1
    shift
    echo "$(date -Is) $stage"
    "$py" -u "$@" > "$out/protocol/$stage.log" 2>&1 || { tail -50 "$out/protocol/$stage.log" >&2; return 1; }
}
case "${1:-}" in
    seal)
        run preregistration scripts/sig_v4_1_protocol.py
        run deployment_validation scripts/check_sig_v4_1_suite.py
        run seal scripts/lock_sig_v4_1.py
        ;;
    test)
        [[ -s "$out/protocol/evaluation_lock.json" ]]
        run official_signatures scripts/eval_sig_v4_1.py --signatures-only
        run paired_signatures scripts/collect_sig_v4_1_cases.py
        run signature_decisions scripts/decisions_sig_v4_1.py
        run official_test scripts/eval_sig_v4_1.py
        run reconciliation scripts/summarize_sig_v4_1.py
        run offline_counts scripts/recompute_sig_v4_1.py
        run latency scripts/bench_sig_v4_1.py
        run report scripts/write_sig_v4_1_report.py
        ;;
    *) echo "Usage: $0 {seal|test}" >&2; exit 2 ;;
esac
