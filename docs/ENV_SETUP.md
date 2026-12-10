# 开发与运行环境记录

## 本机环境（开发 + 验收）

| 项目 | 版本 / 配置 |
|---|---|
| 系统 | Windows 11 |
| Python | 3.13（`.venv`），见下方问题 3 |
| GPU | NVIDIA RTX 3060 Ti 8 GB，驱动 610.60 / CUDA 13.3 |
| 本地模型 | Ollama + `qwen3.5:4b`：100 % 在 GPU 上，约 0.7 s/次回答（第 2 周 `run vlm-check` 实测） |
| OCR | RapidOCR 3.10.0 + `onnxruntime-directml` 1.24.4（GPU，`ocr.rapid_dml: true`） |

完整版本清单以 `run scripts\check_env.py` 的输出为准。

## 安装中遇到的问题

| # | 问题 | 原因 | 解决 |
|---|---|---|---|
| 1 | cmd 里 `source .venv/bin/activate` 报错 | `source` 是 Linux shell 命令 | 用 `.venv\Scripts\activate.bat`，或者直接用 `run.bat`（不需要激活） |
| 2 | EasyOCR 带来的 PyTorch 只能跑 CPU | PyPI 上的 torch 默认是 CPU 版 | 从 pytorch.org 安装 CUDA 版（只有第 1 周用 EasyOCR 时需要；现在默认用 RapidOCR，不需要 torch） |
| 3 | PaddlePaddle 装不上 | 没有 Python 3.14 的 wheel | 改用 Python 3.13 |
| 4 | PaddleOCR 和项目的 OpenCV 冲突 | paddleocr 依赖 `opencv-contrib-python`，和 `opencv-python` 都叫 `cv2` | Paddle 单独放在 `.venv-paddle`，用 `runp.bat` 运行（只在 OCR 对比时用） |
| 5 | `onnxruntime` 和 `onnxruntime-directml` 同时安装后出错 | 两者装进同一个 `onnxruntime/` 目录 | 只装一个：CPU 用 `onnxruntime`，GPU 用 `onnxruntime-directml` |
| 6 | Ollama 没启动时，评测把每一步都记成失败 | 连接被拒绝也被算成了 Agent 失败 | 现在启动前先检查模型（`VLMClient.check`），模型不可用就不开始、也不记录 |

## 检查环境

```bat
run scripts\check_env.py     :: 依赖、GPU、显示器
run test                     :: 单元测试（本地）
run cli ocr                  :: OCR 能否离线运行：断网后执行，必须能出结果
```
