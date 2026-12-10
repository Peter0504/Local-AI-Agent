# LoRA 微调实验（FR-201、FR-301–303）

这是一个独立实验，不接入 Agent：Agent 仍然通过 Ollama 使用 qwen3.5:4b。

| 项目 | 内容 |
|---|---|
| 数据 | 公开数据集 Mind2Web（`osunlp/Multimodal-Mind2Web`），只用文字部分：网站 + 任务 → 操作步骤 |
| 任务 | 生成步骤计划，每行一步，例如 `[textbox] From -> TYPE: New York`；对应 Agent 的任务拆解（FR-203） |
| 模型 | Qwen2.5-1.5B-Instruct，4-bit NF4 量化 + LoRA（PEFT，QLoRA） |
| 对比 | 同一份模型权重，分别关闭 / 开启 LoRA；提示词、解码方式（贪心）、任务都相同 |

## 1. 环境（单独的 `.venv-lora`，不影响 Agent 的 `.venv`）

```bat
py -3.13 -m venv .venv-lora
.venv-lora\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv-lora\Scripts\pip install -r lora\requirements-lora.txt
.venv-lora\Scripts\python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

最后一行必须输出 `True`，否则装的是 CPU 版 torch。`cu130` 这一段要按 pytorch.org “Get Started” 页面上与你的驱动匹配的版本填写。

## 2. 数据和模型（需要联网，只做一次）

`huggingface.co` 访问慢时，先设置镜像：
```bat
set HF_ENDPOINT=https://hf-mirror.com
```

准备数据。脚本只读取文字列，不下载截图和网页 HTML：
```bat
.venv-lora\Scripts\python lora\prepare_mind2web.py
```

下载基础模型（约 3 GB）：
```bat
.venv-lora\Scripts\hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir models\Qwen2.5-1.5B-Instruct
```

数据会写到 `data/lora/`，同时生成 `stats.json`，里面是任务数、网站数、步数和动作分布。

## 3. 训练（先停掉 Ollama，把显存腾给训练）

```bat
ollama stop qwen3.5:4b
.venv-lora\Scripts\python lora\train_lora.py --model models\Qwen2.5-1.5B-Instruct --limit 50 --epochs 1
.venv-lora\Scripts\python lora\train_lora.py --model models\Qwen2.5-1.5B-Instruct
```

第一条命令是 2 分钟左右的试跑，用来确认整个流程没问题；第二条才是正式训练。

结果写在 `models/lora/qwen2.5-1.5b-mind2web/`：
- LoRA 权重：`adapter_model.safetensors`；
- 损失曲线：`train_log.csv`；
- 训练设置、耗时、显存峰值：`train_info.json`。

## 4. 微调前后对比

```bat
.venv-lora\Scripts\python lora\eval_lora.py --model models\Qwen2.5-1.5B-Instruct --adapter models\lora\qwen2.5-1.5b-mind2web
```

测试集：
- `val`：从训练集中留出的 10% 任务；
- `test_task`：官方测试集，任务是新的；
- `test_website`：官方测试集，网站在训练中从未出现。

输出写在 `<adapter>/eval_<时间>/`，包括 `report.md`、`metrics.json`、`predictions.jsonl`。指标定义见 `lora/common.py` 中的 `score()`。

## 局限

- 只用文字：模型看不到网页，所以元素名称只能根据任务去推断。这个实验衡量的是“步骤规划能力”，不是“在屏幕上找到元素的能力”。
- 1.5B 的模型比 Agent 实际使用的 4B 模型小：为了能在 8 GB 显存里训练，并且在两天内完成。
- LoRA 没有接入 Agent：接入后的效果需要重新跑验收，这一点列在“未来改进”里。
