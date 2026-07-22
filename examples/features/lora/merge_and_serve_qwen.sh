#!/usr/bin/env bash
# Merge a PEFT LoRA into a dense HF checkpoint, then serve with vLLM
# WITHOUT --enable-lora. Works for Qwen3.5/3.6 and other PEFT models.
#
# Usage:
#   BASE=/path/to/base ADAPTER=/path/to/lora OUT=/path/to/merged \
#     bash examples/features/lora/merge_and_serve_qwen.sh
#
# Env:
#   BASE ADAPTER OUT   required paths (or hub ids for BASE/ADAPTER)
#   DTYPE              default bfloat16
#   TP                 tensor parallel size (default 1)
#   SKIP_MERGE=1       reuse existing $OUT/merge_meta.json
#   LANGUAGE_MODEL_ONLY=1  pass --language-model-only to vllm serve
#   PORT               default 8000
#   EXTRA_VLLM_ARGS    extra args appended to vllm serve

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MERGE_PY="${ROOT}/tools/merge_peft_lora/merge_lora_to_dense.py"

: "${BASE:?set BASE to base model path/hub id}"
: "${ADAPTER:?set ADAPTER to PEFT adapter path/hub id}"
: "${OUT:?set OUT to merged dense output directory}"

DTYPE="${DTYPE:-bfloat16}"
TP="${TP:-1}"
PORT="${PORT:-8000}"
SKIP_MERGE="${SKIP_MERGE:-0}"
LANGUAGE_MODEL_ONLY="${LANGUAGE_MODEL_ONLY:-0}"
EXTRA_VLLM_ARGS="${EXTRA_VLLM_ARGS:-}"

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
  echo "[skip] reusing merged checkpoint at ${OUT}"
fi

SERVE_ARGS=(serve "${OUT}" --dtype "${DTYPE}" --tensor-parallel-size "${TP}" --port "${PORT}")
if [[ "${LANGUAGE_MODEL_ONLY}" == "1" ]]; then
  SERVE_ARGS+=(--language-model-only)
fi

# shellcheck disable=SC2086
echo "[serve] vllm ${SERVE_ARGS[*]} ${EXTRA_VLLM_ARGS}"
echo "[serve] NOTE: enable_lora is intentionally NOT set"
exec vllm "${SERVE_ARGS[@]}" ${EXTRA_VLLM_ARGS}
