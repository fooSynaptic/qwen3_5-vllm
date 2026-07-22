# SPDX-License-Identifier: Apache-2.0
"""PEFT LoRA → dense merge utilities (generic across models)."""

from .merge_lora_to_dense import merge_lora_to_dense

__all__ = ["merge_lora_to_dense"]
