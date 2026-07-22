# adapter-merger

离线把 PEFT LoRA（及其它可 merge 的 adapter）**融合进 base**，导出标准稠密 HF 权重，再交给任意推理框架当普通模型加载。

本仓库只提供融合脚本；**不内嵌** vLLM 等框架源码。起服时自行安装第三方包即可。

---

## 解决什么问题

训好的 PEFT adapter 在很多推理栈里并不能「开箱即用」：

| 痛点 | 说明 |
|------|------|
| **框架跟不上最新 PEFT** | 新版 adapter 字段 / `target_modules` / 布局、多模态 wrapper 前缀等，vLLM、TensorRT-LLM、部分 serving 网关往往尚未对齐，加载失败或静默无效。 |
| **运行时 LoRA 路径不可靠** | 即使宣称支持 `--enable-lora` / 动态 adapter，也可能出现 key 映射错误、只吃 base、多模态语言模型挂载点不匹配等问题。 |
| **多框架部署成本高** | 每套引擎各写一套 LoRA 适配；版本一升级又要重验。 |

**结论：先 merge 成 dense，再按普通模型推理，是目前最可靠、也最好落地的方式。**

- 融合侧用 Hugging Face + PEFT 官方 `merge_and_unload`（语义与训练侧一致）。
- 推理侧只吃标准权重，不再依赖各框架的 LoRA 运行时。
- 换引擎（vLLM / Transformers / 其它）时，同一份 merged 目录可复用。

适用：Qwen3.5 / Qwen3.6、Llama、Gemma、Mistral 等，凡 PEFT 能 `merge_and_unload` 的 adapter。

---

## 依赖

融合：

```bash
pip install -r requirements.txt
```

可选起服（第三方，不进本仓库）：

```bash
pip install -r requirements-serve.txt   # 当前示例为 vllm
```

---

## 用法

```bash
python scripts/merge_lora_to_dense.py \
  --base /path/to/base \
  --adapter /path/to/lora \
  --out /path/to/merged \
  --dtype bfloat16
```

产出：`model-*.safetensors`、`config.json`、`merge_meta.json`（`method=peft.merge_and_unload`）。

常用参数：`--device cpu|auto`、`--task-type CAUSAL_LM`、`--trust-remote-code`、`--max-shard-size 5GB`。

用 vLLM 起服时按 **dense base** 加载，**不要**再开 LoRA：

```bash
vllm serve /path/to/merged --dtype bfloat16
# 不要: --enable-lora / --lora-modules
```

一键示例：

```bash
BASE=... ADAPTER=... OUT=... bash scripts/merge_and_serve.sh
```

---

## 目录

```text
scripts/merge_lora_to_dense.py   # 通用 PEFT → dense
scripts/merge_and_serve.sh       # merge 后调用已安装的 vllm（可选）
requirements.txt                 # 融合依赖
requirements-serve.txt           # 第三方起服依赖声明（不 vendoring）
```
