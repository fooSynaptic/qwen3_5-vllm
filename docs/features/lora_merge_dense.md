# Merge PEFT LoRA into Dense Weights

!!! tip "qwen3_5-vllm"
    This repository is a vLLM derivative focused on the **Qwen3.5 / Qwen3.6**
    workflow: merge PEFT LoRA offline → serve the dense checkpoint with vLLM
    **without** `--enable-lora`. The merge tool itself is **generic** and works
    for other PEFT-compatible models (Llama, Gemma, Mistral, …).

## When to merge

Use offline merge when:

1. You need LoRA behavior on models where vLLM `enable_lora` is incorrect or a
   silent no-op (observed on some Qwen3.5 / Qwen3.6 paths).
2. You want a single dense deployment artifact (no runtime adapter switching).

Do **not** use `enable_lora` for that merged directory.

## Quick start

```bash
# 1) Merge (no vLLM required)
python tools/merge_peft_lora/merge_lora_to_dense.py \
  --base /path/to/Qwen3.5-base \
  --adapter /path/to/lora-adapter \
  --out /path/to/merged-dense \
  --dtype bfloat16

# 2) Serve as dense
vllm serve /path/to/merged-dense \
  --dtype bfloat16 \
  --tensor-parallel-size 2 \
  --language-model-only   # optional; Qwen VL text-only eval
```

Verify provenance:

```bash
python -c "import json; print(json.load(open('/path/to/merged-dense/merge_meta.json'))['method'])"
# peft.merge_and_unload
```

## Recommended policy (Qwen3.5 / Qwen3.6 LoRA)

| Path | Status |
|------|--------|
| Hugging Face + PEFT runtime | ✅ Authoritative for LoRA effect |
| Merge dense → vLLM **without** `enable_lora` | ✅ Production path for this repo |
| vLLM `--enable-lora` on Qwen3.5/3.6 | ❌ Not recommended (may no-op) |

Validated reference (external eval): HF LoRA ↔ vLLM merged dense match rate
**0.9727** (249/256, threshold ≥ 0.95) on Qwen3.6-27B.

## Generic PEFT support

`tools/merge_peft_lora/merge_lora_to_dense.py` reads `adapter_config.json`,
selects the Transformers Auto class from `task_type`, runs
`PeftModel.merge_and_unload()`, then:

- Aligns `architectures` / `model_type` / `text_config` / `vision_config` /
  `language_model_only` with the **base** config (so vLLM routes correctly).
- Copies missing preprocessor / `generation_config` from base.
- Prefers adapter tokenizer + `chat_template*` over base.

Override task routing with `--task-type` when needed
(`CAUSAL_LM`, `SEQ_2_SEQ_LM`, `IMAGE_TEXT_TO_TEXT`, …).

Full CLI and library API: [tools/merge_peft_lora/README.md](../../tools/merge_peft_lora/README.md).

## Example script

See [examples/features/lora/merge_and_serve_qwen.sh](../../examples/features/lora/merge_and_serve_qwen.sh).

## Related

- Runtime multi-LoRA (when it works for your model): [LoRA Adapters](lora.md)
- Upstream issue context: silent text-LoRA no-op on multimodal wrappers
