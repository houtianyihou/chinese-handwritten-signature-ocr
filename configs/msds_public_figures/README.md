# MSDS 公开图例的配对复测

评估集合由论文 Figure 3 的四张签名、补充材料 Figure 3 的十二张签名、作者仓库采集界面的一张签名组成，涉及五个姓名。论文图中真迹 8 张、熟练模仿 8 张，界面截图单列。评测任务是识别签名中的文字。将模仿样本的输出与其所写姓名比较，即使文字相同也不代表通过身份验证。该集合仅能描述这些公开图例上的表现。

冻结文件均直接复制自上次评估。`reference.json` 含推理前的转写，正文和补充图采用人工读图共识，界面样本有印刷姓名可对照。补充图中的“卓纪”“阿克布”仍有读图不确定性。`provenance.json` 记录原图链接、裁剪位置、PNG 与 RGB 的 SHA-256。`predictions.jsonl` 保存旧实验的逐样本输出，供复测核对。

## 在 PC 上运行

项目数据目录 `data/msds_public_figure` 存有两幅原始 JPEG、作者界面 PNG 和 17 张已逐字节核对的裁图。新旧模型使用相同的像素、输入预处理与解码。脚本检查选定权重与 `selection.json` 的 SHA-256 一致，并逐一核对旧模型的 17 条输出。指标采用完整姓名严格相等的样本比例，以及编辑距离总数除以参考字数的微平均 CER。

```bash
cd ~/project/dl/final
.venv/bin/python scripts/evaluate_msds_figures.py --verify-inputs
.venv/bin/python scripts/evaluate_msds_figures.py
```

输出保存在 `artifacts/hwdb12_mix/msds/metrics.json` 和 `predictions.jsonl`。逐条结果同时含原标注、旧模型复测和新模型预测。分组结果包含论文真迹、熟练模仿、界面样本，以及按参考姓名的统计。每组还列出新增全对和由对变错的样本编号。

## 在只有原图时重建裁图

从 `provenance.json` 指定的作者论文、补充材料及 `reference.json` 中固定提交的界面图取得源文件。将原始 PDF 保存为 `paper.pdf`、`supplement.pdf`，界面原图保存为 `gui.png`。从当前项目根目录运行以下命令，`source_dir` 指向这三个源文件所在目录。

```bash
source_dir=/实际路径/原始文献
mkdir -p data/msds_public_figure
pdfimages -j -f 5 -l 5 "$source_dir/paper.pdf" "$source_dir/paper"
pdfimages -j -f 4 -l 4 "$source_dir/supplement.pdf" "$source_dir/sup"
cp "$source_dir/paper-000.jpg" data/msds_public_figure/paper_fig3.jpg
cp "$source_dir/sup-002.jpg" data/msds_public_figure/supplement_fig3.jpg
cp "$source_dir/gui.png" data/msds_public_figure/gui.png
python3 scripts/evaluate_msds_figures.py --prepare-crops
```

原编码环境使用 macOS 的 Pillow 11.3.0、libz 版本标识 `1.3.1.zlib-ng`、PNG 压缩级别 4。不同编码器即使生成相同像素，也可能得到不同的 PNG 文件字节。准备脚本会对照原始 17 个 PNG 哈希再写盘。在 PC 上评估时，使用上述流程生成并核验的 PNG，推理环境无需重新编码。

来源为 [NeurIPS 2022 论文](https://proceedings.neurips.cc/paper_files/paper/2022/file/eca896a8cf6363c9573a701c8c5c9cc5-Paper-Datasets_and_Benchmarks.pdf)、[补充材料](https://proceedings.neurips.cc/paper_files/paper/2022/file/eca896a8cf6363c9573a701c8c5c9cc5-Supplemental-Datasets_and_Benchmarks.pdf)及[作者仓库中的界面原图](https://raw.githubusercontent.com/HCIILAB/MSDS/9b938ed2d2994f7a826277e1477ea0aca419e426/images/gui.png)。
