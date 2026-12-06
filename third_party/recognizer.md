# 预训练模型与依赖

识别器使用 PaddleOCR 团队发布的 PP-OCRv5 mobile 中文文本行识别权重和字符词表。原始权重依模型卡以 Apache License 2.0 发布。本目录附有许可证全文。[官方模型卡](https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_safetensors) · [项目](https://github.com/PaddlePaddle/PaddleOCR) · [许可证全文](Apache-2.0.txt)

推理调用 Hugging Face Transformers 5.24.1 提供的 PP-LCNetV3 与 SVTR 网络实现。训练保留原始识别头与词表，自行实现画布处理、等价卷积分支融合、特征缓存、带残差的 Transformer 适配层、CTC 训练和逐行评测。交付的权重包含融合后的骨干和经本次 HWDB 训练的适配层。[Transformers 模型文档](https://huggingface.co/docs/transformers/model_doc/pp_ocrv5_mobile_rec)

`scripts/fetch_pretrained.py` 可从发布方的模型仓库重新下载三个原始文件，分别校验 SHA-256。官方公开模型卡未列出完整训练样本清单，公开基准与预训练数据的交集未知。
