# 中文手写签名识别

《深度学习实践》课程项目。输入一张中文手写签名或一行正文，输出 Unicode 转写。最终版 V4.1 在冻结的 V4 网络上比较 Greedy、Beam、Progressive、Best-of-8 与 Best-of-16。

| 入口 | 用途 |
| --- | --- |
| `train_sig_v4.py`、`sig_model_v4.py` | 混合 CTC 与因果 Transformer 的模型及训练 |
| `sig_preprocess_v4.py` | 签名、单字与正文预处理 |
| `sig_decoders_v4_1.py`、`sig_progressive_v4_1.py` | 多视图重排、渐进式切分搜索 |
| `infer.py`、`demo_server.py`、`demo/` | 命令行和交互网页 |
| `scripts/` | 数据准备、验证集校准、配对评测和复算 |

## 运行推理

使用 Python 3.12 和 C++ 编译器。先安装 `requirements-model.txt` 所列依赖，再将课程离线交付包中的 `artifacts/` 目录置于仓库根目录。GitHub 提供源码；权重、训练先验和锁定的解码参数随课程离线包提供。

```bash
python infer.py signature.png --checkpoint best_v4_1 --mode signature
python demo_server.py --checkpoint best_v4_1 --device cuda --port 8765
```

启动后在运行服务的机器访问 http://127.0.0.1:8765/ 上传签名图片。

## 数据与实现来源

视觉主干和预训练识别权重的出处、许可证见 [上游识别器说明](third_party/recognizer.md)。本项目实现了签名数据合成、混合 Transformer 训练、渐进搜索、多视图候选重排及评测。训练数据由 [CASIA](https://nlpr.ia.ac.cn/databases/handwriting/Download.html) 发布。公开签名图例及标注来源见 [MSDS 说明](configs/msds_public_figures/README.md)。姓名采样资源的许可随 `configs/sig_v3/` 和 `configs/sig_v4/` 保存。
