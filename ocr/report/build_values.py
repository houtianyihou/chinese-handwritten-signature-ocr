"""Populate the report from completed PC experiments and audit results."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
art = root/'artifacts'
def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

stats = read(root/'results/data/stats.json')
data_audit = read(root/'results/data/audit.json')
test = read(art/'test_audit.json')
names = read(art/'name_audit.json')
run = read(art/'training_run.json')
history = read(art/'history.json')
scores = read(art/'test_metrics.json')
exclusions = read(root/'configs/name_exclusions.json')
examples = read(art/'report_examples/examples.json')
doc = []
def macro(name, value):
    doc.append('\\newcommand{\\'+name+'}{'+value+'}')
def pc(rate):
    return f'{rate*100:.2f}\\%'
def line(cells):
    return ' & '.join(map(str,cells))+r'\\'
def n(value):
    return f'{value:,}'
def text(t):
    subs = {'\\':r'\textbackslash{}', '{':r'\{','}':r'\}', '$':r'\$','%':r'\%',
            '#':r'\#','&':r'\&','_':r'\_','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(subs.get(c,c) for c in t)

all_rows=test['all']
a=all_rows['adapted']
b=all_rows['baseline']
macro('testN', n(all_rows['samples']))
macro('finalCER', pc(a['cer']))
macro('finalEM', pc(a['exact']))
splits=['train','val','test']
table=[]
for v,g in stats['versions'].items():
    vals=[g[s]['lines'] for s in splits]
    table.append(line([f'HWDB{v}',*map(n,vals),n(sum(vals))]))
totals=[stats['splits'][s]['lines'] for s in splits]
table.append(r'\midrule '+line(['全部',*map(n,totals),n(sum(totals))]))
macro('dataRows','\n'.join(table))
seen=data_audit['splits']['test']['same_text_as_training_count']
macro('dataDetail', f'共 5,091 页、1,019 位书写者。训练、验证、测试分别来自 734、82、203 人。'
      f'测试行长中位数为 27 字符，有 {n(seen)} 行（{pc(seen/all_rows["samples"])}）'
      f'的转写也出现在训练划分，图像由不同书写者书写。')
args=run['args']
skipped=run['train_total']-run['trained_lines']
macro('trainDetail',
    f'PC 配备 RTX 4070 Ti SUPER（16 GiB）和 Ryzen 7 9800X3D，运行 WSL2、Python 3.12、PyTorch {text(run["torch"])}。'
    f'模型共 {n(run["model_parameters"])} 个参数，本次更新 {n(run["trainable_parameters"])} 个'
    f'（{pc(run["trainable_parameters"]/run["model_parameters"])}）。'
    f'冻结的视觉特征按行缓存，训练各轮重复读取。全词表分类按 384 帧分块计算。批内目标以外的类别用对数和保留其归一化贡献，从而控制显存占用。\\par '
    f'使用 AdamW，学习率 {args["lr"]:g}，权重衰减 0.01，批量 {args["batch"]}，梯度范数上限 2，随机种子 {args["seed"]}。'
    f'共 {n(run["trained_lines"])} 行进入参数更新，另 {n(skipped)} 行因词表覆盖或 CTC 对齐可行性条件被筛除。'
    f'共训练 {len(history["epochs"])} 轮，按验证 CER 选择权重，再运行完整官方测试。')
def test_row(label,r):
    return line([label,n(r['samples']),f'{100*r["baseline"]["cer"]:.2f}',f'{100*r["adapted"]["cer"]:.2f}',
            f'{100*r["baseline"]["exact"]:.2f}',f'{100*r["adapted"]["exact"]:.2f}'])
table=[test_row('HWDB'+v,test['version_'+v]) for v in stats['versions']]
table.extend([r'\midrule '+test_row('全部',all_rows),test_row('原生 2--4 字符',test['native_length_2_to_4'])])
macro('testRows','\n'.join(table))
ci=all_rows['delta_cer_writer_bootstrap_95_pp']
delta=all_rows['delta_cer_pp']
macro('resultDetail',
    f'在 {n(all_rows["characters"])} 个参考字符上，编辑错误由 {n(b["edits"])} 次变为 {n(a["edits"])} 次。'
    f'适配后 CER 减去基线为 ${delta:+.2f}$ 个百分点。以书写者为单位配对重采样 2,000 次，'
    f'95\\% 百分位区间为 $[{ci[0]:+.2f},\\,{ci[1]:+.2f}]$ 个百分点。')
series=[(0,history['baseline_val']['cer'])]+[(r['epoch'],r['val']['cer']) for r in history['epochs']]
macro('curvePoints', ' '.join(f'({i},{100*y:.4f})' for i,y in series))
macro('curveDetail', f'第 {run["selected_epoch"]} 轮验证 CER 最低（{pc(run["best_val_cer"])}）。'
      f'首轮与末轮平均训练 CTC 损失分别为 {history["epochs"][0]["train_ctc"]:.3f} 和 {history["epochs"][-1]["train_ctc"]:.3f}。')
m0=test['transcript_in_train_split']; m1=test['transcript_absent_from_train_split']
macro('errorDetail',
    f'适配模型对转写曾出现在训练划分的 {n(m0["samples"])} 行取得 {pc(m0["adapted"]["cer"])} CER，'
    f'对其余 {n(m1["samples"])} 行取得 {pc(m1["adapted"]["cer"])}。'
    f'原始测试标注含 {n(stats["splits"]["test"]["unknown_code_characters"])} 个无法解码的位置，主表将其纳入分母。'
    f'仅作敏感性分析时，对预测和参考同时做 Unicode NFKC 规范化，适配后 CER 为 {pc(scores["all"]["adapted"]["nfkc_cer"])}。')
nm=names['all']
native=data_audit['splits']['test']['natural_2_to_4_unified_cjk_lines']
t=[r'\begin{center}\begin{tabular}{lrrrr}\toprule 长度 & 样本数 & 基线全对 & 适配后全对 & 适配后整名匹配率\\\midrule']
for k in [2,3,4,0]:
    r=names['all' if k==0 else f'length_{k}']
    t.append(line(['全部' if k==0 else f'{k} 字',r['samples'],r['baseline']['correct'],r['adapted']['correct'],pc(r['adapted']['exact'])]))
t.append(r'\bottomrule\end{tabular}\end{center}')
macro('nameDetail',
      f'共生成 {nm["samples"]+len(exclusions)} 个候选，保留 {nm["writers"]} 人的 {nm["samples"]} 个样例。'
      f'结果偏向能够切清单字的字迹。官方测试中天然仅含 2--4 个汉字的行共有 {native} 条。'
      +'\n'+'\n'.join(t)+f'整名识别由 {nm["baseline"]["correct"]}/{nm["samples"]} 变为 {nm["adapted"]["correct"]}/{nm["samples"]}。正文上观察到的改善未延伸到这组短姓名。真实签名字迹的表现仍需实测。')
t=[r'\begin{center}\begin{tabular}{lllc}\toprule 样例 & 输入笔迹 & 参考文字 & 适配后预测\\\midrule']
for tag,r in examples.items():
    label={'public':'官方原行','correct':'拼接姓名','error':'拼接姓名'}[tag]
    t.append(line([label, r'\raisebox{-.3\height}{\includegraphics[width=29mm,height=7mm,keepaspectratio]{../artifacts/report_examples/'+tag+'.png}}', text(r['text']),text(r['adapted']) or '（空）']))
t.append(r'\bottomrule\end{tabular}\end{center}')
t.append('原行在查看预测前选定。姓名示例取自正确组与错误组中编号最靠前的样本。错误例中，模型将开头的“关月”读成一个“朔”。')
macro('exampleDetail','\n'.join(t))
(root/'report/numbers.tex').write_text('\n'.join(doc)+'\n',encoding='utf-8')
