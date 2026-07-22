# peft-adapter-merger

Offline tool to **merge PEFT LoRA** (and other mergeable adapters) into the base model and export a standard dense Hugging Face checkpoint. Serve that checkpoint with any inference stack as a normal model.

This repo ships merge scripts only. It does **not** vendor vLLM or other engine source. Install third-party packages yourself when serving.

---

## Problems this solves

A trained PEFT adapter often does **not** work out of the box in production serving stacks:

| Pain point | What goes wrong |
|------------|-----------------|
| **Engines lag the latest PEFT** | New adapter fields, `target_modules`, layouts, multimodal wrapper prefixes, etc. are frequently unsupported in vLLM, TensorRT-LLM, and other gateways — load fails or silently no-ops. |
| **Runtime LoRA paths are unreliable** | Even with `--enable-lora` / dynamic adapters, you can hit bad key maps, base-only behavior, or LM mount mismatches on multimodal wrappers. |
| **Multi-engine cost** | Each stack needs its own LoRA integration; every upgrade means another validation cycle. |

**Bottom line: merge to dense first, then run as a plain model — the most reliable and practical path to correct inference.**

- Merge uses Hugging Face + PEFT’s official `merge_and_unload` (aligned with the training side).
- Serving only loads standard weights — no dependency on each engine’s LoRA runtime.
- The same merged directory works across engines (vLLM, Transformers, others).

Works for Qwen3.5 / Qwen3.6, Llama, Gemma, Mistral, and any adapter PEFT can `merge_and_unload`.

---

## Dependencies

Merge:

```bash
pip install -r requirements.txt
```

Optional serving (third-party, not vendored here):

```bash
pip install -r requirements-serve.txt   # example: vllm
```

---

## Usage

```bash
python scripts/merge_lora_to_dense.py \
  --base /path/to/base \
  --adapter /path/to/lora \
  --out /path/to/merged \
  --dtype bfloat16
```

Outputs: `model-*.safetensors`, `config.json`, `merge_meta.json` (`method=peft.merge_and_unload`).

Useful flags: `--device cpu|auto`, `--task-type CAUSAL_LM`, `--trust-remote-code`, `--max-shard-size 5GB`.

When serving with vLLM, load as a **dense base** — do **not** enable LoRA:

```bash
vllm serve /path/to/merged --dtype bfloat16
# Do not pass: --enable-lora / --lora-modules
```

One-shot helper:

```bash
BASE=... ADAPTER=... OUT=... bash scripts/merge_and_serve.sh
```

---

## Layout

```text
scripts/merge_lora_to_dense.py   # generic PEFT → dense
scripts/merge_and_serve.sh       # merge then call installed vllm (optional)
requirements.txt                 # merge deps
requirements-serve.txt           # third-party serve deps (declaration only)
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
