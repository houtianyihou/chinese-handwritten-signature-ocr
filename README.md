# 中文手写签名识别

《深度学习实践》课程项目。输入一张中文手写签名或一行正文，输出 Unicode 转写。最终版 V4.1 在冻结的 V4 网络上比较 Greedy、Beam、Progressive、Best-of-8 与 Best-of-16。

## 目录与入口

| 目录 | 内容 |
| --- | --- |
| [ocr/](ocr/) | 识别、训练和预处理源码。最新训练入口是 [train_sig_v4.py](ocr/train_sig_v4.py)，解码实现见 [sig_decoders_v4_1.py](ocr/sig_decoders_v4_1.py) 和 [sig_progressive_v4_1.py](ocr/sig_progressive_v4_1.py)。 |
| [ocr/scripts/](ocr/scripts/) | [HWDB 数据准备](ocr/scripts/hwdb1/)、[验证集调参](ocr/scripts/tune_sig_v4_1_decode.py)、[六域评测](ocr/scripts/run_sig_v4_1_evaluation.sh)和[独立复核](ocr/scripts/audit_sig_v4_1_results.py)。 |
| [ocr/report/](ocr/report/) | 从实验结果生成课程报告图表和数值的脚本。 |
| [web/](web/) | 浏览器上传页面、交互逻辑、样式和录屏工具。 |
| [configs/](configs/) | 姓名采样配置、公开签名图例标注与来源。 |
| [third_party/](third_party/) | 上游模型与许可证说明。 |

从仓库根目录运行下方的识别和网页命令。训练、数据准备和评测脚本以 `ocr/` 为工作目录，例如在数据与依赖就绪后运行 `cd ocr && PYTHON=../.venv/bin/python bash scripts/run_sig_v4_1_evaluation.sh test`。项目使用符号链接兼容原有入口，建议在 Linux、WSL 或 macOS 下克隆。

## 运行推理

使用 Python 3.12 和 C++ 编译器。先安装 `requirements-model.txt` 所列依赖，再将课程离线交付包中的 `artifacts/` 目录置于仓库根目录。GitHub 提供源码；权重、训练先验和锁定的解码参数随课程离线包提供。

```bash
python infer.py signature.png --checkpoint best_v4_1 --mode signature
python demo_server.py --checkpoint best_v4_1 --device cuda --port 8765
```

启动后在运行服务的机器访问 http://127.0.0.1:8765/ 上传签名图片。

## 数据与实现来源

视觉主干和预训练识别权重的出处、许可证见 [上游识别器说明](third_party/recognizer.md)。本项目实现了签名数据合成、混合 Transformer 训练、渐进搜索、多视图候选重排及评测。训练数据由 [CASIA](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) 发布。公开签名图例及标注来源见 [MSDS 说明](configs/msds_public_figures/README.md)。姓名采样资源的许可随 `configs/sig_v3/` 和 `configs/sig_v4/` 保存。
