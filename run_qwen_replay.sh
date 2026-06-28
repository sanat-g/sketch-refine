#!/usr/bin/env bash
set -euo pipefail

require_cuda() {
  python - <<'PY'
import sys

try:
    import torch
except ImportError:
    print("PyTorch is not installed. Run 'pip install -r requirements.txt' first.", file=sys.stderr)
    raise SystemExit(1)

if not torch.cuda.is_available():
    print("Qwen replay requires a CUDA-enabled machine with a working PyTorch CUDA install.", file=sys.stderr)
    raise SystemExit(1)
PY
}

require_cuda

TRACE_PATH="${TRACE_PATH:-outputs/archive/qwen_traces/qwen2_5_0_5b_attention_traces_long.pt}"

if [[ "${1:-}" == "--capture" ]]; then
  echo "[1/3] Capturing fresh Qwen traces"
  python scripts/capture_qwen_attention_traces.py --prompt-mode mixed --target-seq-lens 128,256,512 --min-actual-seq-len 128 --max-traces 300
  TRACE_PATH="outputs/qwen_traces/qwen2_5_0_5b_attention_traces_long.pt"
else
  echo "[1/3] Using existing Qwen trace: ${TRACE_PATH}"
  if [[ ! -f "$TRACE_PATH" ]]; then
    echo "Trace file not found: $TRACE_PATH" >&2
    echo "Run './run_qwen_replay.sh --capture' to capture fresh traces, or set TRACE_PATH=/path/to/trace.pt." >&2
    exit 1
  fi
fi

echo "[2/3] Running full-distribution Qwen trace replay"
python scripts/replay_qwen_attention_traces.py --trace-path "$TRACE_PATH"

echo "[3/3] Running offline end-to-end replay benchmark"
python scripts/benchmark_qwen_end_to_end_replay.py --trace-path "$TRACE_PATH"

echo "Done. See outputs/csvs/ and outputs/reports/."
