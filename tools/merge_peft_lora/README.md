# Merge PEFT LoRA → Dense HF Checkpoint

Generic offline tool: fuse any PEFT LoRA (or compatible) adapter into its base
model and write a **dense** Hugging Face directory. Serve that directory with
vLLM as a normal model — **do not** pass `--enable-lora`.

## Why

Some model families (notably Qwen3.5 / Qwen3.6 multimodal wrappers) can load
LoRA adapters under vLLM `enable_lora` as a silent no-op. Merging offline with
PEFT `merge_and_unload` recovers the fine-tune effect and lets vLLM treat the
result as a dense base.

This path is also useful when you want a single-weight deployment without
runtime LoRA switching.

## Requirements

```bash
pip install transformers peft accelerate safetensors
# optional for hub ids:
pip install huggingface_hub
```

Does **not** require a vLLM install to run the merge itself.

## Usage

```bash
python tools/merge_peft_lora/merge_lora_to_dense.py \
  --base /path/to/base-or-hub-id \
  --adapter /path/to/peft-adapter \
  --out /path/to/merged-dense \
  --dtype bfloat16
```

### CLI

| Flag | Default | Meaning |
|------|---------|---------|
| `--base` | required | Base HF dir or hub id |
| `--adapter` | required | PEFT adapter dir / hub id (`adapter_config.json`) |
| `--out` | required | Output dense directory |
| `--dtype` | `bfloat16` | `bfloat16` / `float16` / `float32` |
| `--device` | `auto` | `auto` / `cpu` / device map string |
| `--max-shard-size` | `5GB` | safetensors shard size |
| `--task-type` | from adapter | Override PEFT task (`CAUSAL_LM`, `SEQ_2_SEQ_LM`, …) |
| `--trust-remote-code` | off | Forward to `from_pretrained` |
| `--no-align-arch` | off | Skip rewriting `architectures` / `model_type` from base |
| `--skip-aux-copy` | off | Skip generation/preprocessor / tokenizer overlays |

### Serve with vLLM

```bash
vllm serve /path/to/merged-dense \
  --dtype bfloat16 \
  --tensor-parallel-size 2
# For Qwen3.5/3.6 VL text-only eval you may also need:
#   --language-model-only
# NEVER: --enable-lora / --lora-modules
```

## Model coverage

The tool picks a Transformers `Auto*` class from PEFT `task_type`
(overridable via `--task-type`):

| `task_type` | Auto class |
|-------------|------------|
| `CAUSAL_LM` | `AutoModelForCausalLM` |
| `SEQ_2_SEQ_LM` | `AutoModelForSeq2SeqLM` |
| `FEATURE_EXTRACTION` | `AutoModel` |
| `SEQ_CLS` / `TOKEN_CLS` / `QUESTION_ANS` | matching Auto* |
| `IMAGE_TEXT_TO_TEXT` / `MULTIMODAL` | `AutoModelForImageTextToText` (fallback Vision2Seq / CausalLM) |

Works for Llama, Mistral, Gemma, Qwen2/3, Qwen3.5/3.6, and other PEFT-compatible
adapters as long as `PeftModel.merge_and_unload()` succeeds.

## Outputs

| File | Role |
|------|------|
| `model-*.safetensors` + index | Dense weights |
| `config.json` | Architecture aligned to base when needed |
| `tokenizer*` / `chat_template*` | Prefer adapter copies |
| `merge_meta.json` | Provenance (`method=peft.merge_and_unload`) |

## Library API

```python
from tools.merge_peft_lora.merge_lora_to_dense import merge_lora_to_dense

meta = merge_lora_to_dense(
    base="/models/Qwen3.5-27B",
    adapter="/adapters/my-lora",
    out="/models/Qwen3.5-27B-merged",
    dtype="bfloat16",
)
assert meta["method"] == "peft.merge_and_unload"
```

## See also

- Feature doc: [`docs/features/lora_merge_dense.md`](../../docs/features/lora_merge_dense.md)
- Example: [`examples/features/lora/merge_and_serve_qwen.sh`](../../examples/features/lora/merge_and_serve_qwen.sh)
