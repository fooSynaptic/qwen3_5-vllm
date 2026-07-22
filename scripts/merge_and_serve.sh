#!/usr/bin/env bash
# Merge PEFT LoRA into dense weights, then serve with third-party vLLM
# (must already be installed: pip install -r requirements-serve.txt).
#
#   BASE=/path/to/base ADAPTER=/path/to/lora OUT=/path/to/merged \
#     bash scripts/merge_and_serve.sh
#
# Env: DTYPE TP PORT SKIP_MERGE=1 LANGUAGE_MODEL_ONLY=1 EXTRA_VLLM_ARGS

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MERGE_PY="${ROOT}/scripts/merge_lora_to_dense.py"

: "${BASE:?set BASE}"
: "${ADAPTER:?set ADAPTER}"
: "${OUT:?set OUT}"

DTYPE="${DTYPE:-bfloat16}"
TP="${TP:-1}"
PORT="${PORT:-8000}"
SKIP_MERGE="${SKIP_MERGE:-0}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

if ! command -v vllm >/dev/null 2>&1; then
  echo "vllm not found. Install the third-party package first:" >&2
  echo "  pip install -r ${ROOT}/requirements-serve.txt" >&2
  exit 1
fi

if [[ "${SKIP_MERGE}" != "1" ]]; then
  python3 "${MERGE_PY}" \
    --base "${BASE}" \
    --adapter "${ADAPTER}" \
    --out "${OUT}" \
    --dtype "${DTYPE}"
else
  [[ -f "${OUT}/merge_meta.json" ]] || {
    echo "SKIP_MERGE=1 but ${OUT}/merge_meta.json missing" >&2
    exit 1
  }
fi

SERVE_ARGS=(serve "${OUT}" --dtype "${DTYPE}" --tensor-parallel-size "${TP}" --port "${PORT}")
if [[ "${LANGUAGE_MODEL_ONLY}" == "1" ]]; then
  SERVE_ARGS+=(--language-model-only)
fi

echo "[serve] vllm ${SERVE_ARGS[*]} ${EXTRA_VLLM_ARGS}"
echo "[serve] enable_lora is intentionally NOT set"
# shellcheck disable=SC2086
exec vllm "${SERVE_ARGS[@]}" ${EXTRA_VLLM_ARGS}
