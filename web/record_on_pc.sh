#!/usr/bin/env bash
# Run the model on SSH host PC, record the forwarded web interface on this Mac.
set -euo pipefail
demo_dir="$(cd "$(dirname "$0")" && pwd)"
checkpoint="artifacts/model.pt"
record_args=()
while (( $# )); do
    if [[ "$1" == "--checkpoint" ]]; then
        if (( $# < 2 )) || [[ -z "$2" ]]; then
            echo 'Supply the checkpoint path on PC after --checkpoint.' >&2
            exit 2
        fi
        checkpoint="$2"
        shift 2
    else
        record_args+=("$1")
        shift
    fi
done
if (( ${#record_args[@]} == 0 )); then
    echo 'Usage: bash demo/record_on_pc.sh [--checkpoint PC_PATH] --source public|personal --image file --output video.mp4' >&2
    exit 2
fi
printf -v checkpoint_arg '%q' "$checkpoint"
for tool in ssh curl node ffmpeg; do
    command -v "$tool" >/dev/null || { echo "Missing executable: $tool" >&2; exit 1; }
done
port="$(node -e "const s=require('node:net').createServer();s.listen(0,'127.0.0.1',()=>{console.log(s.address().port);s.close()})")"
tmpdir="$(mktemp -d)"
remote_pid=""
cleanup() {
    if [[ -n "$remote_pid" ]]; then
        kill "$remote_pid" 2>/dev/null || true
        wait "$remote_pid" 2>/dev/null || true
    fi
    rm -f "$tmpdir/server.log"
    rmdir "$tmpdir" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
ssh -tt -n -o ExitOnForwardFailure=yes -L "127.0.0.1:$port:127.0.0.1:$port" PC \
    "cd ~/project/dl/final && exec .venv/bin/python -u demo_server.py --checkpoint $checkpoint_arg --port $port" \
    >"$tmpdir/server.log" 2>&1 &
remote_pid=$!
ready=0
for ((second=0; second<75; second++)); do
    if ! kill -0 "$remote_pid" 2>/dev/null; then break; fi
    if curl -fsS --max-time 1 "http://127.0.0.1:$port/api/status" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 1
done
if [[ "$ready" != 1 ]]; then
    cat "$tmpdir/server.log" >&2
    echo "The OCR server did not start. Verify SSH PC, the project .venv environment and checkpoint: $checkpoint" >&2
    exit 1
fi
node "$demo_dir/record_demo.mjs" --url "http://127.0.0.1:$port" "${record_args[@]}"
