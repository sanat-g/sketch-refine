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
    print("This demo requires a CUDA-enabled machine with a working PyTorch CUDA install.", file=sys.stderr)
    raise SystemExit(1)
PY
}

require_cuda

BUCKET_CSV="outputs/csvs/synthetic_bucket_policy_sweep.csv"
BACKUP=""
if [[ -f "$BUCKET_CSV" ]]; then
  BACKUP="$(mktemp)"
  cp "$BUCKET_CSV" "$BACKUP"
fi
cleanup() {
  if [[ -n "$BACKUP" && -f "$BACKUP" ]]; then
    cp "$BACKUP" "$BUCKET_CSV"
    rm -f "$BACKUP"
  fi
}
trap cleanup EXIT

echo "[1/2] Running correctness tests"
pytest -q

echo "[2/2] Running lightweight synthetic bucket-policy smoke check"
python scripts/run_synthetic_adaptive.py --bucket-policy-sweep --num-rows 512 --num-keys 256

cleanup
trap - EXIT

echo "Done. See outputs/csvs/ and outputs/reports/."
