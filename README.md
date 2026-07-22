# qwen3_5-vllm

把 PEFT LoRA 权重融合进 base，得到稠密 HF 权重；再用 **vLLM**（第三方，本仓库不内嵌源码）按普通模型起服。

适用于 Qwen3.5 / Qwen3.6，以及其它 PEFT 可 `merge_and_unload` 的模型。

## 为什么要 merge

部分模型在 vLLM `--enable-lora` 下 LoRA 可能无效。离线融合后当 dense 加载即可恢复效果。

## 依赖

融合（本仓库脚本）：

```bash
pip install -r requirements.txt
```

起服（第三方模块，自行安装，不进本仓库）：

```bash
pip install -r requirements-serve.txt
# 或: pip install vllm
```

vLLM 上游：[https://github.com/vllm-project/vllm](https://github.com/vllm-project/vllm)

## 融合

```bash
python scripts/merge_lora_to_dense.py \
  --base /path/to/base \
  --adapter /path/to/lora \
  --out /path/to/merged \
  --dtype bfloat16
```

产出目录含 `model-*.safetensors`、`config.json`、`merge_meta.json`（`method=peft.merge_and_unload`）。

常用参数：`--device cpu|auto`、`--task-type CAUSAL_LM`、`--trust-remote-code`、`--max-shard-size 5GB`。

## 起服

融合后 **不要** 开 LoRA：

```bash
vllm serve /path/to/merged --dtype bfloat16
# 禁止: --enable-lora / --lora-modules
```

一键示例：

```bash
BASE=... ADAPTER=... OUT=... bash scripts/merge_and_serve.sh
```

## 目录

```text
scripts/merge_lora_to_dense.py   # 通用 PEFT → dense
scripts/merge_and_serve.sh       # merge 后调用系统/venv 中的 vllm
requirements.txt                 # 融合依赖
requirements-serve.txt           # 声明 vllm 为第三方起服依赖
```
