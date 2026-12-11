# 私有化桌面 GUI 智能体（本地运行，内网可用）

这个 Agent 先看屏幕（截图 + OCR + UI Automation），再由本地多模态模型决定下一步，最后用鼠标和键盘操作电脑，每一步都由程序检查效果。

所有模型都在本机运行（Ollama + RapidOCR）：
- 不调用云端 API；
- 截图和文字不离开这台机器（NFR-001）。

已验证环境：Windows 11、Python 3.13、RTX 3060 Ti 8 GB。详见 [`docs/ENV_SETUP.md`](docs/ENV_SETUP.md)。

## 能做什么

- 打开、关闭白名单里的应用：记事本、浏览器、文件资源管理器、微信、WPS。
- 在记事本里输入并保存。
- 在网页里搜索。
- 打开本地文件或网址（只允许文档和 http(s)）。
- 在微信给允许的聊天发消息、发本地文件。
- 搜索网页并把搜索结果总结成文本文件。

带条件的任务也能处理，例如“如果还没发过就发一条”。

一个任务先被拆成几个部分（parts）：

| 部分 | 谁来做 | 怎么检查 |
|---|---|---|
| `send_file` 在微信发文件 | 程序（剪贴板粘贴 + 回车） | 读聊天窗口：文件卡片出现在会话里 |
| `web_search` 网页搜索 | 程序（新标签页打开搜索地址） | 浏览器标题或地址栏出现查询词 |
| `summarize` 总结搜索结果 | 程序读页面文字，模型只写总结（纯文本，不看截图） | 文件写入后读回核对，并在记事本打开 |
| `generic` 其他操作 | 模型逐步决策（Set-of-Marks 编号） | 每步之后看屏幕变化 / 新文字 / 新窗口 |

## 架构

```
任务 ──> planner（拆成部分）──> agent 循环 ───────────────────────────────┐
                                   │                                      │
          感知 perception/         │  决策 planning/          执行 action/  │
          截图 → OCR(RapidOCR)    ─┼─> prompt → 本地模型 ─────> 校验 → 安全检查 → 鼠标/键盘
          + UIA 控件树 + 编号标记   │   (Ollama qwen3.5:4b)      (validate)  (safety)  (winput)
                                   │                                      │
          channels.py：每个应用用 UIA / UIA+OCR / 纯视觉                    │
          adapters/：微信、记事本的专用读取与检查                            │
                                   └──────────── 检查效果（verify）<───────┘
```

| 目录 | 内容 |
|---|---|
| `gui_agent/perception/` | 截图（`screen`）、窗口、OCR、UIA 控件树（`ui_tree`）、编号标记（`som`）、DPI 布局 |
| `gui_agent/planning/` | 任务拆分（`planner`）、提示词（`prompt`）、模型调用（`vlm`）、回复解析与校验（`parse`、`validate`）、搜索总结（`summarize`） |
| `gui_agent/action/` | 动作格式、安全检查（`safety`）、执行器、Windows 鼠标键盘、系统通道（打开文件、发附件）、应用启动 |
| `gui_agent/adapters/` | 应用适配：微信（聊天标题、会话、输入框、发文件）、记事本（提示框、上次会话留下的旧标签页） |
| `gui_agent/channels.py` | 按应用选择感知通道 |
| `gui_agent/agent.py` | 感知 → 决策 → 执行 → 检查的循环，以及程序部分 |
| `gui_agent/cli.py` | 命令行 |
| `config/default.yaml` | 全部设置；本机覆盖写在 `config/local.yaml`（不提交） |
| `lora/` | LoRA 微调实验（FR-201、FR-301–303）：Mind2Web 数据预处理、QLoRA 训练、微调前后对比，见 [`lora/README.md`](lora/README.md) |

## 内网部署

内网机器不能联网。在一台能联网的同版本 Windows 电脑上准备好下面三样，再拷贝过去。

**1. Python 依赖**（联网电脑上）：
```bat
py -3.13 -m pip download -r requirements.txt -d wheels
```

**2. 本地模型**（联网电脑上，先安装 Ollama）：
```bat
ollama pull qwen3.5:4b
```
然后把下面两样拷到内网机器：
- Ollama 安装包；
- 模型文件夹 `%USERPROFILE%\.ollama\models`，放到内网机器的同一位置。

**3. OCR 模型**：RapidOCR 的模型已经包含在 wheel 里，不用另外下载，运行时也不会联网（`ocr.rapid_version` 保持为空）。

**内网机器上安装：**
```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install --no-index --find-links wheels -r requirements.txt
run scripts\check_env.py
```

用 GPU 跑 OCR 时，把 `onnxruntime` 换成 `onnxruntime-directml`（两者只能装一个），并在 `config/local.yaml` 设置：
```yaml
ocr:
  rapid_dml: true
```

**本机设置**写在 `config/local.yaml`：
- 允许操作的应用：`apps`；
- 微信只允许发送到的聊天：`apps.微信.send_to`，默认只有“文件传输助手”；
- 允许打开 / 发送的文件夹：`system.open_roots`、`system.attach_roots`。

## 使用

所有命令都在 cmd 里通过 `run.bat` 执行，用项目自己的 `.venv`，不需要先激活环境。

```bat
run agent 打开记事本，输入你好，保存到桌面，文件名叫测试
run agent                                   :: 交互模式：连续输入任务，每条结束后人工判定
run cli plan 把报价单.xlsx 发给文件传输助手   :: 只看任务怎么拆分，不执行
run cli som --app 记事本                     :: 模型看到的编号标记
run cli ocr                                 :: 当前窗口的 OCR 结果
```

**停止运行**：把鼠标甩到屏幕角落（pyautogui FailSafe），或按 Ctrl+C。

**日志**：截图、标记图和 `events.jsonl` 都写在本地 `runs/` 目录。

## 测试与验收

测试和评测代码按项目约定只保存在本地，不提交到仓库。

| 命令 | 用途 | 输出 |
|---|---|---|
| `run test` | 单元测试，不需要屏幕和模型 | 终端 |
| `run eval` | **调试集**（`evals/tasks.yaml`）：措辞随机，用于开发中找问题 | `runs/eval/` |
| `run accept` | **验收集**（`evals/accept.yaml`）：20 个固定任务 × 3 轮；必须是已提交的代码 | `runs/accept/<时间>/report.md`、`runs.csv`、`results.json` |

成功与否只看程序检查的真实结果（文件内容、窗口标题、微信会话），Agent 自己说“完成”不算数。

验收报告还统计这些指标：
- 感知、规划、决策、执行、检查、结束判断、恢复各环节的成功率；
- 一次通过率、人工干预率；
- 平均步数、平均耗时。

## 安全规则

- **只用本地模型**：模型地址必须是本机；Ollama 的 `cloud` 模型会被拒绝（NFR-001）。
- **应用白名单**：只打开、只操作 `apps` 里的应用（NFR-002）。
- **动作安全检查**：拒绝危险快捷键（Win+R 等）和危险文本。打开文件只允许文档类扩展名，绝不执行程序或脚本。
- **微信只发给 `send_to` 里的聊天**：发送前程序读聊天标题，不是允许的聊天就不按回车。
- **只用测试数据**：测试只使用 `data/dummy_files` 和随机命名的测试文件，不使用真实公司数据。
- **不提交本地数据**：`runs/`、`models/`、`data/`、`config/local.yaml` 都在 `.gitignore` 里。
