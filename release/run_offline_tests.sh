#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-$ROOT/bangla-rag/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Python executable not found: $PYTHON" >&2
  echo "Create the frozen environment from bangla-rag/requirements.txt or set PYTHON." >&2
  exit 2
fi

unset GEMINI_API_KEY GOOGLE_API_KEY
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$ROOT/bangla-rag/data/cache/huggingface"
export TIKTOKEN_CACHE_DIR="$ROOT/bangla-rag/data/cache/tiktoken"
export PYTHONPATH="$ROOT/results/final_analysis:$ROOT/bangla-rag/results/phase5_v3/analysis:$ROOT/bangla-rag:${PYTHONPATH:-}"

if [[ $# -gt 0 ]]; then
  TARGETS=("$@")
else
  TARGETS=(
    bangla-rag/tests
    bangla-rag/results/final_build/tests
    bangla-rag/results/phase5_v3/tests
    results/final_plan/test_freeze_hashes.py
    results/final_run/tests
    results/final_analysis/tests
    release/tests
  )
fi

exec "$PYTHON" -m pytest -p pytest_skip_stale_blank_labels "${TARGETS[@]}" -q
