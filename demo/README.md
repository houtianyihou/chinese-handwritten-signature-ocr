# 签名推理演示

## V4 网页演示

在 PC 项目目录运行 `.venv/bin/python demo_server.py --checkpoint best_v4 --device cuda`，在本机终端运行 `ssh -L 8765:127.0.0.1:8765 PC`，用浏览器打开 `http://127.0.0.1:8765`。上传姓名图片或在画板上写字，然后选择识别。页面显示搜索算法的前三个不同候选及得分。Greedy 直接显示其唯一预测。Progressive 还显示从首字到完整序列的候选演化。Best-of-N 可选 8 或 16。



## V3 解码对照

在 PC 项目目录运行 `.venv/bin/python demo_server.py --checkpoint best_v3 --port 8765`，通过 SSH 转发本地同一端口访问页面。上传一张图后可依次选择 Greedy Search、Beam Search、Best-of-N。后两种方法展示综合得分最高的三条文本，Best-of-N 还可切换候选池大小。候选得分用于同一幅图、同一算法内排序。

```bash
bash demo/record_on_pc.sh --checkpoint best_v3 --source personal --mode signature \
  --decode all --num-candidates 16 --image /实际路径/本人签名.png --output 本人签名三种解码.mp4
```

`POST /api/recognize` 接受图片字节。沿用 `X-Signature-OCR: 1`；可另设 `X-OCR-Decode` 为 `greedy`、`beam` 或 `best_of_n`，用 `X-OCR-Num-Candidates` 指定 1–64。新解码响应携带 `text`、`decode`、`elapsed_ms`、`candidates` 和 `early_exit`。Beam 与 Best-of-N 返回至多五条候选。发生多视图一致早停时，`score_kind` 标记为标准视图前缀分数。


推理在 SSH 主机 `PC` 的 `~/project/dl/final` 中运行，默认使用 `artifacts/model.pt`。正式评测锁定后，使用 `--checkpoint best` 自动校验并加载四域验证综合得分最优的权重。`artifacts/hwdb12_mix/model.pt` 可显式加载原混合训练版本。浏览器在本机显示输入图像、模型预测和一次推理的耗时。网页服务不将收到的图片写入磁盘。公开样例来自 CASIA 官方测试集的完整手写文本行。课程要求的本人签名视频请使用自己实际书写的签名。

## 用本人签名生成提交视频

在白纸上用深色笔写一行姓名，拍照或扫描并裁掉四周大面积空白，保存成 PNG 或 JPG。确保笔画完整。课程允许采用平时签名以外的写法。

在 Mac 本项目根目录运行下列命令。将两个路径换为实际文件名。需要可用的 `ssh PC`、Chrome 或 Chromium、Node.js 20+ 和 FFmpeg。

```bash
bash demo/record_on_pc.sh --checkpoint best \
  --source personal \
  --image '/实际路径/本人手写签名.png' \
  --output '学号姓名中文手写签名识别.mp4'
```

命令会启动 PC 上的推理服务和 SSH 隧道，实际录下上传图片、点击识别和显示结果的过程。生成 1280 × 720 的 H.264 MP4，通常约 15 秒。网页会标记“本人签名演示”。同名视频已存在时请更换输出名。如使用其他 Chromium 浏览器，可额外传入 `--chrome` 指定可执行文件。需要核对输出时，可加 `--metadata 记录.json` 保存图片 SHA-256、模型输出与推理耗时。视频和 JSON 都会包含画面中显示的文字。

## 直接手写或手动操作

在 Mac 终端运行下列命令，保持窗口打开，然后在浏览器打开 <http://127.0.0.1:8765>。上传照片，或切换到“在线手写”并用鼠标或触控笔写下姓名。点击“识别文字”即可查看结果。关闭服务可在终端按 Ctrl+C。

```bash
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 PC \
  'cd ~/project/dl/final && exec .venv/bin/python -u demo_server.py --checkpoint best'
```

如需记录自己在画板上签字的动作，可使用系统屏幕录制功能，从书写前开始录制，在识别结果出现并停留数秒后结束。演示服务支持白底深色、透明底深色的单行输入。潦草连笔、罕见姓氏和倾斜照片可能影响识别。

## 重现公开测试样例

选择样本时使用固定规则。在最早可读取的 1,818 条官方测试预览记录中，先筛选只含 2 至 4 个汉字的完整行，再按版本和图像路径排序取首条。选定时尚未查看模型输出。样本来自 HWDB2.0，书写者 013，页号 013-P19，第 13 行（索引 12），官方标注为“得到反映”。标注在推理完成后供对照，模型仅接收图像。

在本机执行以下命令，从 PC 完整数据中取该行并重录。原始测试数据保存在 PC，视频和样本限课程研究用途。数据来源为 [CASIA 数据下载页](https://nlpr.ia.ac.cn/databases/handwriting/Download.html)和[使用条件](https://nlpr.ia.ac.cn/databases/handwriting/Application_form.html)。

```bash
scp PC:project/dl/final/data/processed/images/2.0/013/013-P19-12.png HWDB2.0_013-P19-12.png
bash demo/record_on_pc.sh --checkpoint artifacts/hwdb12_mix/model.pt \
  --source public --image HWDB2.0_013-P19-12.png --reference 得到反映 \
  --output 公开样本演示.mp4 --metadata 公开样本记录.json
```

## 解码模式与命令行

网页右上角可选“原模型”“通用文字”或“签名优化”，可选项由加载的权重决定。通用模式适合正文与孤立字。签名模式给短输入加入姓氏和常见名用字的软先验。两份旧权重继续支持原有解码。预先锁定的最佳阶段可用以下命令调用，直接运行时须在 PC 项目根目录。

```bash
.venv/bin/python infer.py 本人签名.png --checkpoint best
.venv/bin/python infer.py 正文行.png --checkpoint artifacts/sig_v2/stage3_e2e_transformer/model.pt --mode general
.venv/bin/python infer.py 本人签名.png --checkpoint artifacts/hwdb12_mix/model.pt --mode legacy
```

新版解码首次启动会用 C++17 编译器构建原生 CTC 搜索库；Linux 编译时使用 OpenMP。运行需要 `artifacts/sig_v2/priors_from_train.json` 和 Stage 1 验证锁，Stage 4 另需对应的重排参数锁。网页模型耗时从图像解码后开始计时，总 HTTP 耗时另外包含上传、图片解码与响应传输。
