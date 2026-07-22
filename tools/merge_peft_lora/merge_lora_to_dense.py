#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Merge a PEFT LoRA (or compatible) adapter into its base model.

Produces a dense Hugging Face checkpoint that can be served by vLLM as a
normal model (**without** ``--enable-lora``).

This tool is model-agnostic: any PEFT adapter that ``PeftModel.merge_and_unload``
supports can be merged (Qwen / Llama / Gemma / Mistral / VL wrappers, etc.).

Example (Qwen3.5 / Qwen3.6 LoRA → dense for vLLM)::

    python tools/merge_peft_lora/merge_lora_to_dense.py \\
        --base /path/to/Qwen3.5-base \\
        --adapter /path/to/lora-adapter \\
        --out /path/to/merged-dense \\
        --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Keys copied from the base config when the merged config drifts (common with
# multimodal / language_model wrappers where PEFT rewrite architectures).
_ARCH_ALIGN_KEYS = (
    "architectures",
    "model_type",
    "text_config",
    "vision_config",
    "language_model_only",
    "auto_map",
)

# Prefer adapter tokenizer / chat template over base when both exist.
_ADAPTER_TOKENIZER_GLOBS = (
    "tokenizer*",
    "vocab.*",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template*",
)

# Copy from base if missing in the merged output (do not overwrite weights).
_BASE_AUX_FILES = (
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "image_processing_*.json",
    "audio_*.json",
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Merge PEFT LoRA adapter weights into a base HF model and save a "
            "dense checkpoint for vLLM (serve WITHOUT --enable-lora)."
        )
    )
    p.add_argument("--base", required=True, help="Base model HF directory or hub id")
    p.add_argument(
        "--adapter",
        required=True,
        help="PEFT adapter directory or hub id (must contain adapter_config.json)",
    )
    p.add_argument("--out", required=True, help="Output directory for merged dense ckpt")
    p.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bfloat16", "float16", "float32"),
        help="Load / save dtype (default: bfloat16)",
    )
    p.add_argument(
        "--device",
        default="auto",
        help="Device map for loading (default: auto). Use cpu for CPU-only merge.",
    )
    p.add_argument(
        "--max-shard-size",
        default="5GB",
        help="Max safetensors shard size passed to save_pretrained (default: 5GB)",
    )
    p.add_argument(
        "--attn-implementation",
        default="sdpa",
        help="Transformers attn implementation (default: sdpa)",
    )
    p.add_argument(
        "--task-type",
        default=None,
        help=(
            "Override PEFT task_type (CAUSAL_LM, SEQ_2_SEQ_LM, FEATURE_EXTRACTION, "
            "SEQ_CLS, TOKEN_CLS, QUESTION_ANS, ...). Default: read from adapter."
        ),
    )
    p.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to from_pretrained",
    )
    p.add_argument(
        "--no-align-arch",
        action="store_true",
        help="Skip aligning architectures / model_type with the base config",
    )
    p.add_argument(
        "--skip-aux-copy",
        action="store_true",
        help="Skip copying generation/preprocessor configs and adapter tokenizer files",
    )
    return p.parse_args()


def _torch_dtype(name: str):
    import torch

    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def _resolve_local_or_hub(path_or_id: str) -> tuple[str, Path | None]:
    """Return (from_pretrained arg, local Path if exists)."""
    p = Path(path_or_id)
    if p.exists():
        return str(p.resolve()), p.resolve()
    return path_or_id, None


def _read_adapter_config(adapter_ref: str, adapter_local: Path | None) -> dict[str, Any]:
    if adapter_local is not None:
        cfg_path = adapter_local / "adapter_config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Missing adapter_config.json under {adapter_local}")
        return _load_json(cfg_path)

    # Hub id: download config only.
    from huggingface_hub import hf_hub_download

    cfg_file = hf_hub_download(repo_id=adapter_ref, filename="adapter_config.json")
    return _load_json(Path(cfg_file))


def _auto_model_class(task_type: str):
    """Map PEFT task_type → transformers Auto* class (generic across models)."""
    from transformers import (
        AutoModel,
        AutoModelForCausalLM,
        AutoModelForQuestionAnswering,
        AutoModelForSeq2SeqLM,
        AutoModelForSequenceClassification,
        AutoModelForTokenClassification,
    )

    mapping = {
        "CAUSAL_LM": AutoModelForCausalLM,
        "SEQ_2_SEQ_LM": AutoModelForSeq2SeqLM,
        "FEATURE_EXTRACTION": AutoModel,
        "SEQ_CLS": AutoModelForSequenceClassification,
        "TOKEN_CLS": AutoModelForTokenClassification,
        "QUESTION_ANS": AutoModelForQuestionAnswering,
    }
    # Newer PEFT / multimodal: try ImageTextToText when available.
    if task_type in {"IMAGE_TEXT_TO_TEXT", "MULTIMODAL", "VISION_2_SEQ"}:
        try:
            from transformers import AutoModelForImageTextToText

            return AutoModelForImageTextToText
        except ImportError:
            try:
                from transformers import AutoModelForVision2Seq

                return AutoModelForVision2Seq
            except ImportError:
                return AutoModelForCausalLM

    if task_type not in mapping:
        raise ValueError(
            f"Unsupported task_type={task_type!r}. Pass --task-type explicitly "
            f"or use one of: {sorted(mapping)} / IMAGE_TEXT_TO_TEXT"
        )
    return mapping[task_type]


def _detect_task_type(
    adapter_cfg: dict[str, Any],
    base_local: Path | None,
    override: str | None,
) -> str:
    if override:
        return override.upper()
    task = adapter_cfg.get("task_type")
    if task:
        return str(task).upper()

    # Fallback: inspect base config architectures.
    if base_local is not None:
        cfg_path = base_local / "config.json"
        if cfg_path.is_file():
            base_cfg = _load_json(cfg_path)
            arches = base_cfg.get("architectures") or []
            joined = " ".join(arches)
            if any(x in joined for x in ("ForCausalLM", "ForConditionalGeneration")):
                if "Vision" in joined or "VL" in joined or "Image" in joined:
                    return "IMAGE_TEXT_TO_TEXT"
                return "CAUSAL_LM"
            if "ForSeq2SeqLM" in joined:
                return "SEQ_2_SEQ_LM"
            if "ForSequenceClassification" in joined:
                return "SEQ_CLS"
            if "ForTokenClassification" in joined:
                return "TOKEN_CLS"
            if "ForQuestionAnswering" in joined:
                return "QUESTION_ANS"
    return "CAUSAL_LM"


def _align_config_with_base(out_dir: Path, base_ref: str, base_local: Path | None) -> dict[str, Any]:
    """Rewrite merged config.json so vLLM routes to the same architecture as base."""
    merged_cfg_path = out_dir / "config.json"
    if not merged_cfg_path.is_file():
        return {"aligned": False, "reason": "no config.json in output"}

    if base_local is not None:
        base_cfg_path = base_local / "config.json"
        if not base_cfg_path.is_file():
            return {"aligned": False, "reason": "base has no config.json"}
        base_cfg = _load_json(base_cfg_path)
    else:
        from huggingface_hub import hf_hub_download

        base_cfg = _load_json(Path(hf_hub_download(repo_id=base_ref, filename="config.json")))

    merged_cfg = _load_json(merged_cfg_path)
    changes: dict[str, Any] = {}
    for key in _ARCH_ALIGN_KEYS:
        if key not in base_cfg:
            continue
        if merged_cfg.get(key) != base_cfg.get(key):
            changes[key] = {"from": merged_cfg.get(key), "to": base_cfg.get(key)}
            merged_cfg[key] = base_cfg[key]

    if changes:
        _write_json(merged_cfg_path, merged_cfg)
    return {"aligned": bool(changes), "changes": changes}


def _copy_globs(src: Path, dst: Path, patterns: tuple[str, ...], *, overwrite: bool) -> list[str]:
    copied: list[str] = []
    for pattern in patterns:
        for src_file in src.glob(pattern):
            if not src_file.is_file():
                continue
            dest = dst / src_file.name
            if dest.exists() and not overwrite:
                continue
            shutil.copy2(src_file, dest)
            copied.append(src_file.name)
    return copied


def _copy_aux_assets(
    out_dir: Path,
    base_local: Path | None,
    adapter_local: Path | None,
) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {"from_base": [], "from_adapter": []}
    if base_local is not None:
        result["from_base"] = _copy_globs(
            base_local, out_dir, _BASE_AUX_FILES, overwrite=False
        )
    if adapter_local is not None:
        # Adapter tokenizer / chat template should win over base.
        result["from_adapter"] = _copy_globs(
            adapter_local, out_dir, _ADAPTER_TOKENIZER_GLOBS, overwrite=True
        )
    return result


def merge_lora_to_dense(
    *,
    base: str,
    adapter: str,
    out: str,
    dtype: str = "bfloat16",
    device: str = "auto",
    max_shard_size: str = "5GB",
    attn_implementation: str = "sdpa",
    task_type: str | None = None,
    trust_remote_code: bool = False,
    align_arch: bool = True,
    copy_aux: bool = True,
) -> dict[str, Any]:
    """Core merge API (also usable as a library)."""
    from peft import PeftModel
    from transformers import AutoConfig, AutoTokenizer

    base_ref, base_local = _resolve_local_or_hub(base)
    adapter_ref, adapter_local = _resolve_local_or_hub(adapter)
    out_dir = Path(out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_cfg = _read_adapter_config(adapter_ref, adapter_local)
    peft_type = str(adapter_cfg.get("peft_type", "LORA")).upper()
    if peft_type not in {"LORA", "ADALORA", "IA3", "LOHA", "LOKR", "OFT", "BOFT", "VERA"}:
        print(
            f"[warn] peft_type={peft_type!r} may not support merge_and_unload; attempting anyway",
            file=sys.stderr,
        )

    resolved_task = _detect_task_type(adapter_cfg, base_local, task_type)
    auto_cls = _auto_model_class(resolved_task)
    torch_dtype = _torch_dtype(dtype)

    print(f"[merge] base={base_ref}")
    print(f"[merge] adapter={adapter_ref} peft_type={peft_type} task_type={resolved_task}")
    print(f"[merge] auto_class={auto_cls.__name__} dtype={dtype} device={device}")
    print(f"[merge] out={out_dir}")

    # Tokenizer: prefer adapter (often carries the fine-tune chat template).
    tok_src = adapter_ref
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            tok_src, trust_remote_code=trust_remote_code
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            base_ref, trust_remote_code=trust_remote_code
        )

    load_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
        "attn_implementation": attn_implementation,
    }
    if device == "cpu":
        load_kwargs["device_map"] = "cpu"
    elif device == "auto":
        load_kwargs["device_map"] = "auto"
    else:
        load_kwargs["device_map"] = device

    # Some multimodal configs reject attn_implementation; retry without it.
    try:
        base_model = auto_cls.from_pretrained(base_ref, **load_kwargs)
    except (TypeError, ValueError) as exc:
        print(f"[merge] retry without attn_implementation ({exc})", file=sys.stderr)
        load_kwargs.pop("attn_implementation", None)
        base_model = auto_cls.from_pretrained(base_ref, **load_kwargs)

    peft_model = PeftModel.from_pretrained(
        base_model, adapter_ref, is_trainable=False
    )
    print("[merge] running merge_and_unload() ...")
    merged = peft_model.merge_and_unload()
    merged.eval()

    print(f"[merge] saving dense checkpoint (max_shard_size={max_shard_size}) ...")
    merged.save_pretrained(
        out_dir,
        safe_serialization=True,
        max_shard_size=max_shard_size,
    )
    tokenizer.save_pretrained(out_dir)

    # Ensure a usable config exists even if save_pretrained skipped odd cases.
    if not (out_dir / "config.json").is_file():
        try:
            AutoConfig.from_pretrained(base_ref, trust_remote_code=trust_remote_code).save_pretrained(
                out_dir
            )
        except Exception as exc:
            print(f"[warn] could not write config.json: {exc}", file=sys.stderr)

    align_info: dict[str, Any] = {"aligned": False, "skipped": True}
    if align_arch:
        align_info = _align_config_with_base(out_dir, base_ref, base_local)
        print(f"[merge] arch align: {align_info}")

    aux_info: dict[str, list[str]] = {}
    if copy_aux:
        aux_info = _copy_aux_assets(out_dir, base_local, adapter_local)
        print(f"[merge] aux copy: {aux_info}")

    meta = {
        "method": "peft.merge_and_unload",
        "peft_type": peft_type,
        "task_type": resolved_task,
        "auto_class": auto_cls.__name__,
        "base": base_ref,
        "adapter": adapter_ref,
        "out": str(out_dir),
        "dtype": dtype,
        "device": device,
        "max_shard_size": max_shard_size,
        "arch_align": align_info,
        "aux_copy": aux_info,
        "note": "Serve with vLLM WITHOUT enable_lora (treat as dense base model)",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "adapter_config_subset": {
            k: adapter_cfg.get(k)
            for k in (
                "peft_type",
                "task_type",
                "r",
                "lora_alpha",
                "lora_dropout",
                "target_modules",
                "base_model_name_or_path",
                "bias",
            )
            if k in adapter_cfg
        },
    }
    _write_json(out_dir / "merge_meta.json", meta)
    print(f"[merge] wrote {out_dir / 'merge_meta.json'}")
    print("[merge] done. Serve example:")
    print(f'  vllm serve "{out_dir}" --dtype {dtype}')
    print("  # Do NOT pass --enable-lora / --lora-modules")
    return meta


def main() -> int:
    args = _parse_args()
    merge_lora_to_dense(
        base=args.base,
        adapter=args.adapter,
        out=args.out,
        dtype=args.dtype,
        device=args.device,
        max_shard_size=args.max_shard_size,
        attn_implementation=args.attn_implementation,
        task_type=args.task_type,
        trust_remote_code=args.trust_remote_code,
        align_arch=not args.no_align_arch,
        copy_aux=not args.skip_aux_copy,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
