"""Render the course report from the locked independent V3 experiment and web receipts."""
import argparse
from collections import Counter
from hashlib import file_digest
import html
import json
import math
from pathlib import Path
import re
from statistics import mean

TASKS={"lines":"HWDB2 正文","short":"HWDB1 随机短串","single":"HWDB1 排版单字","full_gnt":"Full GNT 原始单字","names":"HWDB2 拼接姓名","msds":"MSDS 公开签名"}
COUNTS=dict(zip(TASKS,(10449,2700,2700,776523,41,17)))
OLD={"pretrained":"公开预训练","hwdb2":"HWDB2 单域适配","mixed":"旧 HWDB1+2 混合","stage1":"V2 Stage 1","stage4":"V2 Stage 4"}
NEW={"greedy":"Greedy Search","beam":"Beam Search","best_of_8":"Best-of-8","best_of_16":"Best-of-16"}
ALL={**OLD,**NEW}
VAL={"hwdb2":"HWDB2 行","short":"随机短串","single":"排版单字","names":"开放姓名"}
KINDS={"genuine":"论文真签","skilled_forgery":"论文摹仿","unspecified":"界面样例（未标注类型）"}
V2F={"pretrained":"stage0_baselines/pretrained","hwdb2":"stage0_baselines/hwdb2","mixed":"stage0_baselines/mixed","stage1":"stage1_decode","stage4":"stage4_hybrid_attn"}

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    with p.open("rb") as f:return file_digest(f,"sha256").hexdigest()


def table(header,rows):
    def cells(r):
        cleaned=[html.escape(str(x),quote=False).replace("\\","\\\\").replace("|","\\|").replace("\n"," ") for x in r]
        return "| "+" | ".join(cleaned)+" |"
    return "\n".join([cells(header),cells(["---"]*len(header)),*(cells(row) for row in rows)])


def pc(x):return f"{x:.2%}"
def num(x):return f"{int(x):,}"
def ms(x):return f"{x:.2f}"
def signed(x):return "0.00" if abs(x)<.005 else f"{x:+.2f}"
def display(s):return s if s else "〔空串〕"
def ci(a):return f"[{a[0]:.2f}, {a[1]:.2f}]"
def delta(a):return f"{signed(a[0])} [{signed(a[1])}, {signed(a[2])}]"
def pair(m):return f"{pc(m['exact_rate'])} / {pc(m['cer'])}"


def inputs(project):
    out=project/"artifacts/sig_v3"
    gate=out/"protocol/evaluation_lock.json";lock=read(gate)
    for path,expected in lock["sources"].items():
        if sha(project/path)!=expected:raise ValueError("Changed locked source: "+path)
    for key,path in (("checkpoint_sha256","stage4_hybrid_attn/model.pt"),("selection_sha256","decode/selection.json"),
                     ("plan_sha256","protocol/plan.json"),("priors_sha256","priors_from_train.json")):
        if sha(out/path)!=lock[key]:raise ValueError("Changed locked file: "+path)
    if read(out/"protocol/before.json")!=read(out/"protocol/after.json"):raise ValueError("Protected earlier work changed")
    signature=sha(gate)
    selection=read(out/"decode/selection.json")
    result=read(out/"test/summary.json");cases=read(out/"test/signature_cases.json")
    latency=read(out/"benchmark/latency.json");web=read(out/"deployment/web.json")
    if any(d["lock_sha256"]!=signature for d in (result,latency,web)):raise ValueError("Final tables use different global locks")
    winner=lock["winner"]
    if not (result["winner"]==winner==selection["winner_algorithm"]==min(NEW,key=selection["objectives"].get)):raise ValueError("Validation winner mismatch")
    if tuple(result["methods"])!=tuple(NEW):raise ValueError("Four-way roster mismatch")
    historical=read(project/"artifacts/sig_v2/stage5_test/summary.json")
    for key,n in COUNTS.items():
        models=result["tasks"][key]["models"]
        if models.keys()!=ALL.keys():raise ValueError("Unexpected model roster")
        for name,m in models.items():
            assert m["images"]==n and math.isclose(m["correct"]/n,m["exact_rate"]) and math.isclose(m["edits"]/m["chars"],m["cer"],abs_tol=1e-15)
            if name in OLD:
                assert all(m[t]==historical[key][name][t] for t in ("images","chars","correct","edits"))
        timing=latency["tasks"][key]
        assert timing["samples"]==min(50,n) and timing["repeats"]==3
        for method in NEW:
            z=timing["methods"][method]
            assert z["n"]==len(z["values_ms"])==3*min(50,n) and math.isclose(mean(z["values_ms"]),z["mean_ms"])
    for key in ("msds","names"):
        records=cases[key]
        assert len(records)==COUNTS[key]==len({r["image"] for r in records})
        for name in ALL:
            assert sum(r[name]==r["text"] for r in records)==result["tasks"][key]["models"][name]["correct"]
        for method in NEW:
            u=web["tasks"][key][method]
            lookup={r["image"]:r for r in records}
            assert len(u["rows"])==u["n"]==len(lookup)
            assert all(r["text"]==lookup[r["image"]]["text"] and r["batch_prediction"]==lookup[r["image"]][method] for r in u["rows"])
    return out,lock,selection,result,cases,latency,web


def executive(res,winner,sel):
    get=lambda k,m:res["tasks"][k]["models"][m]
    v3=lambda k:get(k,winner)
    def transition(domain,baseline,count=False,metric="exact_rate"):
        old,new=get(domain,baseline),v3(domain)
        if count:
            return f"{old['correct']}/{old['images']} → {new['correct']}/{new['images']}"
        return f"{pc(old[metric])} → {pc(new[metric])}"
    best=v3("full_gnt")["exact_rate"];short=v3("short")["exact_rate"]
    blocks=["# 中文手写签名识别 V3 消融实验",
            "## 核心结果",
            f"独立测试采用四域验证选出的 **{NEW[winner]}**。与 V2 Stage 4 相比，MSDS 公开签名整名全对为 **{transition('msds','stage4',True)}**，HWDB2 拼接姓名为 **{transition('names','stage4',True)}**，HWDB1 随机短串全对率为 **{transition('short','stage4')}**。MSDS 有 17 张示例、5 个参考姓名，真实签名表现应结合逐图结果阅读。",
            f"以旧混合版为对照，MSDS 为 {transition('msds','mixed',True)}，随机短串为 {transition('short','mixed')}。V3 的原始 GNT 全对率为 **{pc(best)}**，距 77% 目标 {signed(100*(best-.77))} 个百分点。短串全对率为 **{pc(short)}**，距 63% 目标 {signed(100*(short-.63))} 个百分点。正文 CER 相对 V2 Stage 4 为 {transition('lines','stage4',metric='cer')}。"]
    if all(sel["parameters"][k]==0 for k in ("alpha","gamma","eta","lambda")):
        blocks.append(f"完整验证将 α、γ、η、λ 全部选为零。**Beam 实际按纯标准视图 CTC 排序。Best-of-16 使用六视图精确 CTC 对数概率边缘化与候选池，满足高置信视图一致条件时直接返回。** Best-of-8 和 Best-of-16 的四域综合错误率分别为 {100*sel['objectives']['best_of_8']:.4f}%、{100*sel['objectives']['best_of_16']:.4f}%。本次正式推理的注意力、语言先验、额外长度归一化和宽度惩罚权重均为零。训练时使用了注意力损失，多视角和候选池各自的贡献仍需单独实验。")
    return blocks


def two_tables(res,lat,winner):
    tasks=res["tasks"]
    heads=[f"{v}（{num(COUNTS[k])}）" for k,v in TASKS.items()]
    first=table(["候选",*heads],[(ALL[m] if m in OLD else "V3 · "+NEW[m],*[pair(tasks[t]["models"][m]) for t in TASKS]) for m in (*OLD,winner)])
    second=[]
    for m,title in NEW.items():
        cells=[]
        for t in TASKS:
            s=tasks[t]["models"][m];timer=lat["tasks"][t]["methods"][m]
            cells.append(f"{pair(s)} / {ms(timer['mean_ms'])}")
        second.append((title,*cells))
    return ["## 表 1　模型演进",
            "每格为整图转写完全正确率 / 字符错误率（CER）。五个历史模型沿用 V2 封存的逐图预测，按原图或 GNT 成员与字节偏移与本轮参考逐条配对。V3 采用验证胜出的固定算法。CER 汇总各图最少编辑次数，再除以全部参考字符数。",
            first,
            "## 表 2　固定 V3 权重的解码消融",
            "每格为全对率 / CER / 平均单图毫秒数。四行共用同一份混合 CTC–注意力权重。质量指标覆盖栏头全部样本。时延在每域最多 50 张图上测量，每张预热后重复三次。",table(["解码",*heads],second),
            "![各解码相对贪心的全对率配对差值、区间及六任务单图平均耗时](test/decoders.png)"]


def intervals_results(res,winner):
    blocks=["## 写者配对区间与单字分版",
            "全对率差为正、CER 差为负表示改善。各列单位为百分点，括号内为 95% 百分位区间。以相同的一组书写者有放回重采样 2,000 次，两模型在每次抽样中保留相同样本。MSDS 缺少摹仿者身份，使用五个参考姓名作簇，其区间不能表示独立写者总体的不确定性。"]
    rows=[]
    for t,title in TASKS.items():
        g=res["tasks"][t];m=g["models"][winner];p=m["paired_vs"]
        rows.append((title,g["clusters"],f"{pc(m['exact_rate'])} {ci(m['exact95_pct'])}",f"{pc(m['cer'])} {ci(m['cer95_pct'])}",
                     delta(p["stage4"]["exact_delta_pp"]),delta(p["stage4"]["cer_delta_pp"]),delta(p["mixed"]["exact_delta_pp"]),delta(p["mixed"]["cer_delta_pp"])))
    blocks.append(table(["任务","簇数","V3 全对率","V3 CER","全对率差对 V2 S4","CER 差对 V2 S4","全对率差对旧混合","CER 差对旧混合"],rows))
    rows=[]
    for t in TASKS:
        p=res["tasks"][t]["models"][winner]["paired_vs"]
        rows.append([TASKS[t],*[delta(p[a]["exact_delta_pp"]) for a in NEW],*[delta(p[a]["cer_delta_pp"]) for a in NEW]])
    blocks+=["<details><summary>验证胜出算法与其余 V3 解码的配对差</summary>",
             table(["任务",*["全对率差对 "+v for v in NEW.values()],*["CER 差对 "+v for v in NEW.values()]],rows),"</details>"]
    vs=res["full_gnt_versions"]
    blocks+=["原始 GNT 的三个发布版本分别报告全对率 / CER。官方测试包含 204 位作者，1.2 版的 135 条零尺寸记录没有位图。全部 776,523 条有效单字保留原始边界，允许模型输出空串或多字。",
             table(["方法",*[f"HWDB{v}（{num(vs[v][winner]['images'])}）" for v in sorted(vs)]],
                   [(ALL[m],*[pair(vs[v][m]) for v in sorted(vs)]) for m in ("mixed","stage1","stage4",*NEW)])]
    return blocks


def data_section(project,out):
    receipt=read(out/"data/train_receipt.json");v=read(out/"data/val_names_receipt.json")
    audit=read(out/"data/data_audit.json");coverage=read(out/"data/name_coverage_comparison.json")
    lex=read(out/"data/name_repertoires.json");old_eval=read(out/"validation/old_models_on_open_names.json")
    assert old_eval["manifest_sha256"]==v["manifest_sha256"]
    a,b,c=(receipt[k] for k in ("train_signatures","train_phrases","train_chars_and_shorts"))
    old,new=coverage["v2"],coverage["v3"]
    agreement=coverage["general_language_prior_agreement"]
    assert agreement["v3_sha256"]==audit["priors_sha256"]==sha(out/"priors_from_train.json")
    before=read(project/"artifacts/sig_v2/stage4_hybrid_attn/ablation_val/metrics.json")["tasks"]["names"]
    old_open=old_eval["models"]["stage4"]
    rows=[]
    for stage,label in OLD.items():
        old_closed=read(project/"artifacts/sig_v2"/V2F[stage]/"ablation_val/metrics.json")["tasks"]["names"]
        old_wide=old_eval["models"][stage]
        rows.append((label,f"{old_closed['correct']}/{old_closed['images']}，{pc(old_closed['cer'])}",
                     f"{old_wide['correct']}/{old_wide['n']}，{pc(old_wide['cer'])}"))
    diag=[]
    for c0 in old["train"]["prompt_examples"]:
        d=old["train"]["prompt_examples"][c0];e=new["train"]["prompt_examples"][c0]
        diag.append((c0,d["first"],d["given"],e["first"],e["given"]))
    return ["## 开放姓名验证与训练数据",
            f"V2 拟真姓名训练图中实际只有 {old['train']['distinct_name_chars']} 种汉字，其中 {old['train']['distinct_given_chars']} 种出现在名字位置。V2 解码先验单独使用 {old['prior']['first_chars']} 种首字和 {old['prior']['given_chars']} 种名用字。V3 在 {num(a['name_rows'])} 个合成姓名中实际出现 {num(a['distinct_first_chars'])} 种不同首字、{num(a['distinct_given_chars'])} 种名用字。下表按预先给出的历史示例字核对训练标签，计数分别来自姓氏首字和姓氏后的位置，统计只限拟真姓名。这些字也可能通过正文和独立字形参与训练。[训练与验证覆盖明细](data/name_coverage_comparison.json)",
            table(["示例字","V2 姓名首字次数","V2 名位置次数","V3 姓名首字次数","V3 名位置次数"],diag),
            f"旧权重反向验证进一步显示验证集构成的影响。固定 V2 Stage 4 在旧姓名表中为 {before['correct']}/{before['images']}（{pc(before['exact_rate'])}），在开放姓名表中为 {old_open['correct']}/{old_open['n']}（{pc(old_open['exact_rate'])}）。词表、排版与样本构成都有变化，二者的差不能估计任一因素的单独作用。下表每格为全对数/样本量、CER。[旧模型开放姓名验证](validation/old_models_on_open_names.json)",
            table(["旧模型","V2 原验证姓名","V3 开放验证姓名"],rows),
            f"新词表有 {len(lex['single'])} 个可取到手写字形的单姓或音译首字及 {len(lex['compound'])} 个复姓。通用名单合并《百家姓》、Unicode Unihan 姓氏释义及常见音译音节，含部分低频姓。训练语料平滑先验为 {new['prior']['first_chars']} 个首字加 {new['prior']['surname_log_bonus']:.2f}，对 {num(new['prior']['given_chars'])} 种广义名用字加 {new['prior']['given_log_bonus']:.2f}，未列入姓名表的字加 0。一般语言先验只统计 HWDB2 训练行的 {num(agreement['source_tokens'])} 个符号，全部 unigram、bigram、下限和回退项与 V2 逐项一致。[V3 先验](priors_from_train.json)、[《百家姓》公开文本](https://github.com/chinese-poetry/chinese-poetry/blob/master/%E8%92%99%E5%AD%A6/baijiaxing.json)、[Unicode Unihan 数据说明](https://www.unicode.org/reports/tr38/)",
            f"GB2312 一级为 3,755 字，原始训练 HWDB1.0 实有 {num(audit['raw_train_han_classes']['1.0'])} 类汉字，其中 {num(audit['uniform_first_support'])} 个属于一级。HWDB1.1 原始字形包含全部一级，固定 OCR 词表缺少“{''.join(audit['source_gb1_absent_from_model_vocab'])}”。以可输出的 1.0 和 1.1 常用汉字并集提供名位置候选，再限定为同一书写者真正写过的字。1.2 的字形与 1.0 常用字几乎互补，验证姓名中该版每位作者各贡献一张（共 {v['versions']['1.2']} 张）。[CASIA 发布者对字表的说明](https://nlpr.ia.ac.cn/2013papers/gjkw/gk27.pdf)、[实际训练字表](data/name_repertoires.json)",
            f"训练签名域 {num(a['rows'])} 张由 {num(a['name_rows'])} 个多字姓名与 {num(a['kinds']['wide_single'])} 个宽体单字对照组成。多字姓名的 20% 在该作者可用的 HWDB1.0 一级交集中固定均匀抽首字。全域含 {num(a['layouts']['compact'])} 个紧凑排版、{num(a['layouts']['normal'])} 个正常排版及 {num(a['layouts']['wide'])} 个宽体排版，三类字距分别为 −5 至 −1、0 至 10、8 至 20 像素。宽体字再水平拉伸 1.15–1.45 倍，每个原始字符仍用一个标签。",
            f"随机字符域 {num(c['rows'])} 张包含 {num(c['lengths']['1'])} 张单字、长度 2/3/4 各 {num(c['lengths']['2'])} 张。三个版本各占 50%/30%/20%，全部 {num(c['single_classes'])} 个可输出类别都以单字出现。短语域保持相同的 {num(b['rows'])} 个 V2 训练语料子串，含数字 {num(b['rows_with_digit'])}、字母 {num(b['rows_with_latin'])}、标点 {num(b['rows_with_punctuation'])} 张，类别可重叠。",
            f"开放验证集含 {v['rows']} 条、{v['writers']} 位作者、{num(v['distinct_names'])} 种不同全文姓名。独立审计逐图解码 {num(audit['all_pngs'])} 幅 PNG 并回读 {num(audit['all_gnt_byte_offsets'])} 个 GNT 源偏移，训练与验证姓名全文交集为 {audit['train_val_name_text_overlap']}，训练、验证、测试作者交集为 {audit['cross_split_writer_overlap']}。测试作者仅核对既定 ID。[源数据审计](data/data_audit.json)",
            "![V3 训练图像中的正常、紧凑、宽体、宽单字、随机短串和语料片段](data/training_examples.png)",
            "图中样例按限定类别内的文件路径哈希选取，均为训练图。标签和同一作者源偏移见 [六个样例记录](data/training_examples.json)。"]

def training_section(out,sel,winner):
    warm=read(out/"protocol/warm_start.json")
    checked=read(out/"protocol/training_verification.json")["stages"]
    rows=[];curves=[];model_logs=[]
    for name,caption in (("stage3_e2e_transformer","四层编码器"),("stage4_hybrid_attn","双层因果解码器")):
        folder=out/name;p=read(folder/"protocol.json");r=read(folder/"selection.json");h=read(folder/"history.json")
        if p["head_l2"]!=.02 or p["examples_per_update"]!=48 or p["steps_per_epoch"]!=750:raise ValueError("Unexpected training protocol")
        assert r["completed_epochs"]==len(h) and sum(r["domain_exposures"].values())==r["example_exposures"]
        model_logs.append((p,r));rows.append((caption,f"{r['selected_epoch']} / {r['completed_epochs']}",num(r["model_parameters"]),
                    num(r["optimizer_updates"]),num(r["example_exposures"]),f"{r['train_seconds']:.1f}",f"{r['validation_seconds']:.1f}",
                    f"{r['peak_gpu_allocated_bytes']/2**20:,.1f}"))
        curves.append((caption,h))
    for stage,(_,e) in zip(("3","4"),model_logs):
        assert checked[stage]["checkpoint_sha256"]==e["checkpoint_sha256"] and checked[stage]["selected_epoch"]==e["selected_epoch"]
    p=model_logs[0][0];weight=model_logs[1][1]
    assert weight["checkpoint_sha256"]==sel["checkpoint_sha256"]
    valrows=[]
    for m,caption in NEW.items():
        stat=sel["val_metrics"][m]
        assert [stat[k]["n"] for k in VAL]==[4114,2700,2700,800]
        obj=(stat["hwdb2"]["cer"]+stat["short"]["cer"]+1-stat["single"]["accuracy"]+1-stat["names"]["accuracy"])/4
        assert math.isclose(obj,sel["objectives"][m],abs_tol=1e-14)
        valrows.append((caption,*[f"{pc(stat[k]['accuracy'])} / {pc(stat[k]['cer'])}" for k in VAL],pc(obj)))
    out_text=["## 训练、验证与解码锁定",
         f"以旧混合权重和一层旧残差适配器热启动，再叠加四层 256 维、8 头局部卷积 Transformer。固定的 CPU FP32 输入上，新模型初始化与旧模型的分类 logits 最大绝对差为 {warm['max_abs_logits_difference']:.2g}。分类头权重锚定系数为 {p['head_l2']:g}，字符域加权 {p['distillation']['weight']:g}、温度 {p['distillation']['temperature']:g} 的旧模型蒸馏以保护单字的输出分布。视觉前向使用 BF16，参数和 CTC 计算使用 FP32。[初始化核验](protocol/warm_start.json)",
         "每步 48 张分为正文 14、拟真签名 10、短语 8、单字或随机短串 16。每轮 750 步，字符域按版本无放回依次取 6,000、3,600、2,400 行，首 14 轮正好遍历完整字符训练域。端到端后接 7 轮 CTC 与平滑交叉熵联合微调。各轮用 EMA 的四域验证综合错误率选择权重，保留轮次和实际用时如下。",
         table(["阶段","选中轮 / 总轮","参数","更新步数","样本呈现","训练秒数","验证秒数","峰值已分配显存 MiB"],rows),
         f"按最终选中的两份 EMA，编码器截至所选轮实际见到 {num(checked['3']['through_selected_epoch']['chars_and_shorts'])} 次字符域输入，混合解码器从该权重出发又见到 {num(checked['4']['through_selected_epoch']['chars_and_shorts'])} 次。分类头权重相对旧教师的 L2 变化比依次为 {pc(checked['3']['classifier_weight_relative_L2'])} 和 {pc(checked['4']['classifier_weight_relative_L2'])}。该量记录参数变化，不能直接证明每类字符的识别能力均得到保持。[训练独立核验](protocol/training_verification.json)",
         "<details><summary>逐轮验证曲线数值（贪心 CTC 选轮）</summary>",
         table(["阶段","轮","正文 CER","短串 CER","排版单字全对率","开放姓名全对率","综合错误率"],
               [(label,h["epoch"],pc(h["validation"]["lines"]["cer"]),pc(h["validation"]["short"]["cer"]),
                 pc(h["validation"]["single"]["exact_rate"]),pc(h["validation"]["names"]["exact_rate"]),pc(h["score"])) for label,ls in curves for h in ls]),"</details>",
         "固定所选混合权重，在完整四验证域搜索一组各算法共享的参数。首先最小化三个非贪心配置的平均目标，再在四种算法中选验证目标最低者。每个目标为正文 CER、短串 CER、排版单字错误率、开放姓名整串错误率的等权平均。表中每格为全对率 / CER。",
         table(["固定权重验证",*VAL.values(),"综合错误率"],valrows),
         f"选中的解码算法为 **{NEW[winner]}**，共享参数为 `{json.dumps(sel['parameters'],ensure_ascii=False)}`。[验证选参及逐域计数](decode/selection.json)"]
    rel=Path("decode/by_model")/sel["checkpoint_sha256"]/"grid.json"
    grid=read(out/rel)
    part=sorted((v for v in grid if all(v["parameters"][k]==0 for k in ("alpha","gamma","eta"))),
                key=lambda v:v["parameters"]["lambda"])
    assert [v["parameters"]["lambda"] for v in part]==[0,.2,.5]
    measured=[]
    for g in part:
        row=[g["parameters"]["lambda"]]
        for algorithm in ("beam","best_of_8","best_of_16"):
            selected=g["val_metrics"][algorithm]
            row.append(f"{100*g['objectives'][algorithm]:.3f}% / {selected['names']['exact']} / {selected['short']['exact']}")
        measured.append(row)
    out_text+=["仅在已封存验证网格内固定 α、γ、η 为零，比较注意力系数 λ。每格为四域综合错误率 / 开放姓名全对数（共 800）/ 短串全对数（共 2,700）。此对照使用相同权重与验证集。",
               table(["λ",NEW["beam"],NEW["best_of_8"],NEW["best_of_16"]],measured),
               f"Beam 的姓名全对数随 λ 从零到 0.5 由 {part[0]['val_metrics']['beam']['names']['exact']} 变为 {part[-1]['val_metrics']['beam']['names']['exact']}，短串全对数由 {part[0]['val_metrics']['beam']['short']['exact']} 变为 {part[-1]['val_metrics']['beam']['short']['exact']}。以完整四域综合错误率选择的结果保留在 [验证网格]({rel.as_posix()})。"]
    return out_text


def algorithms():
    return ["## 三种解码算法",
            "**Greedy Search** 在标准图像上逐帧取最大概率 token，先折叠相邻重复项，再移除 CTC 空白。它直接用视觉模型输出。",
            "**Beam Search** 在标准视图使用宽度 12 的 CTC 前缀搜索，每帧最多扩展 20 个 token。GNMT 长度因子为 `((5 + L) / 6)^γ`。参考 48 像素画布上的有效墨迹宽度，长度超出 `max(1, floor(W_ink/20))` 的部分按字符软扣分。保留的前十个候选可加入每 token 的注意力得分。",
            "**Best-of-N** 在标准图、0.74/0.86 倍横向压缩、1.16 倍拉伸和 ±7° 去斜共六个视图上收集前缀与温度 0.85 的采样候选，去重后最多保留 8 或 16 个文本。标准视图领先且主要视图一致时可早停。其余样本用 CTC 动态规划精算候选在各视图的对数似然，作 log-mean-exp 边缘化后与长度均值注意力、宽度惩罚及软先验共同排序。不同算法的候选分数只用于该次解码的内部排序。"]


def length_errors(out,res,winner):
    path=out/"test/output_lengths.json";doc=read(path)
    assert doc["summary_sha256"]==sha(out/"test/summary.json") and doc["lock_sha256"]==res["lock_sha256"]
    for t,groups in doc["tasks"].items():
        for m,vals in groups.items():
            official=res["tasks"][t]["models"][m]
            assert sum(vals.values())==official["images"] and vals["exact"]==official["correct"]
    single=doc["tasks"]["full_gnt"]
    denom=COUNTS["full_gnt"]
    which=("mixed","stage1","stage4",*NEW)
    rows=[]
    for m in which:
        v=single[m];assert v["shorter_nonempty"]==0
        rows.append((ALL[m],num(v["exact"]),num(v["empty"]),num(v["equal_length_wrong"]),num(v["longer"]),pc(v["longer"]/denom)))
    result=["## 输出过长与偏旁拆分",
            f"在 {num(denom)} 幅原始单字图上，V2 Stage 4 将 {num(single['stage4']['longer'])} 张转写为多字，验证选出的 V3 算法为 {num(single[winner]['longer'])} 张。这一计数捕捉包括偏旁被分成第二字在内的插入型错误，单凭输出长度不能断定模型拆分的是偏旁。每图只进入下列一种结果类别。",
            table(["方法","全对","空串","输出一个错字","输出多字","输出多字率"],rows)]
    domain_rows=[]
    for t in ("short","names","msds"):
        g=doc["tasks"][t]
        for m in ("stage4",winner):
            q=g[m]
            domain_rows.append((TASKS[t],ALL[m],num(q["exact"]),num(q["empty"]),num(q["shorter_nonempty"]),num(q["equal_length_wrong"]),num(q["longer"])))
    result+=[table(["任务","方法","全对","空串","非空偏短","等长但错","偏长"],domain_rows),
             "各域各模型的五类互斥计数由已封存预测重新计算，逐项对齐正式样本总数与全对数。[输出长度误差审计](test/output_lengths.json)"]
    return result


def latency_and_web(out,res,lat,web):
    rows=[]
    for t,g in lat["tasks"].items():
        rows.append((TASKS[t],g["samples"],g["repeats"],
                     *[f"{ms(g['methods'][m]['mean_ms'])} / {ms(g['methods'][m]['p50_ms'])} / {ms(g['methods'][m]['p95_ms'])}" for m in NEW]))
    mismatch=sum(len(r["batch_single_differences"]) for r in lat["tasks"].values())
    wr=[]
    for m in NEW:
        a=web["tasks"]["names"][m];b=web["tasks"]["msds"][m]
        wr.append((NEW[m],f"{a['correct']}/{a['n']}",a["mismatches"],f"{b['correct']}/{b['n']}",b["mismatches"]))
    return ["## 单图时延与网页一致性",
            f"在 {lat['gpu']} 上按来源 ID 的 SHA-256 确定测试子样本，同一算法/图像组合先预热一次，再随机交错重复三轮。每次从内存 PIL 图开始，包含预处理、同步 GPU、选定解码和结果返回。下表每格为平均数 / P50 / P95，单位毫秒。单图性能抽样中，与对应正式批量输出有 {mismatch} 处差异。[逐域测量回执](benchmark/latency.json)",
            table(["子集","图数","计时轮数",*NEW.values()],rows),
            "逐图通过网页的 HTTP 接口上传 41 个姓名和 17 个公开签名。非贪心算法在 API 中最多返回五个候选，按分数从高到低排列。表中差异数逐图比较网页输出与同一算法正式批量输出。[逐图 API 与候选明细](deployment/web.json)",
            table(["算法","姓名全对数","姓名单批差异数","MSDS 全对数","MSDS 单批差异数"],wr)]


def browser_section(out,lock,web):
    folder=out/"deployment";b=read(folder/"browser.json")
    assert b["checkpoint_sha256"]==lock["checkpoint_sha256"] and b["source"]=="msds"
    assert b["sha256_video"]==sha(folder/"browser.mp4") and b["sha256_screenshot"]==sha(folder/"browser.png")
    assert b["matches_web"] and b["matches_sealed_batch"] and b["lock_sha256"]==sha(out/"protocol/evaluation_lock.json")
    steps=b["decoding_steps"];assert [s["decode"] for s in steps]==["greedy","beam","best_of_n"]
    key=Path(b["image"]).stem;rows=[]
    for s,method in zip(steps,("greedy","beam","best_of_16"),strict=True):
        entry=next(r for r in web["tasks"]["msds"][method]["rows"] if Path(r["image"]).stem==key)
        assert b["reference"]==entry["text"] and sha(out.parents[1]/entry["image"])==b["image_sha256"]
        assert s["text"]==entry["prediction"]==entry["batch_prediction"]
        ranked=s["candidates"]
        if method!="greedy":
            assert [c[0] for c in ranked]==[r["text"] for r in entry["candidates"][:len(ranked)]]
            assert all(abs(float(pair[1])-candidate["score"])<=.00051 for pair,candidate in zip(ranked,entry["candidates"]))
        scores="、".join(f"{display(c[0])}（{float(c[1]):.3f}）" for c in ranked) or "—"
        rows.append((NEW[method],display(s["text"]),"全对" if s["text"]==b["reference"] else "有误",scores,ms(s["elapsed_ms"])))
    assert steps[-1]["text"]==b["prediction"]
    return ["### Chromium 真实上传与候选显示",
            f"预先固定 MSDS 论文图 3 第一行的第 1 次真签，参考为“{b['reference']}”。浏览器经 SSH 本地转发访问 PC 服务，在同张图上依次选贪心、Beam、Best-of-16。下表给出网页实际显示值，首个请求含首次加载，录屏与批量计算共享 GPU。正式速度比较采用上一节的预热单图计时。该示例已计入 17 图评测。",
            table(["算法","页面转写","与参考比较","页面展示的前置候选与综合分","当次处理 ms"],rows),
            "![实际 Chromium 页面上传及候选显示](deployment/browser.png)",
            f"录屏时长 {b['duration_seconds']:.1f} 秒。最终结果和候选文本按原图、权重与协议逐项与 API 对齐。[完整录屏](deployment/browser.mp4)、[浏览器实测回执](deployment/browser.json)。"]


def case_section(res,cases,winner):
    groups=res["msds_by_kind"]
    out=["## 真实签名、摹仿与拼接姓名的逐图结果",
         "MSDS 公开图包括论文真签、熟练摹仿及一张未标注签名类型的采集界面示例。每格为整名全对数 / 样本数及 CER。",
         table(["模型或算法",*[KINDS.get(k,k) for k in sorted(groups)]],
               [(ALL[m],*[f"{groups[k][m]['correct']}/{groups[k][m]['images']}，{pc(groups[k][m]['cer'])}" for k in sorted(groups)]) for m in (*OLD,*NEW)])]
    counts=[];examples=[]
    for task in ("names","msds"):
        rows=cases[task]
        for control in ("mixed","stage4","greedy","beam"):
            if control==winner:continue
            recovered=[r for r in rows if r[control]!=r["text"]==r[winner]]
            lost=[r for r in rows if r[control]==r["text"]!=r[winner]]
            counts.append((TASKS[task],ALL[control],len(recovered),len(lost)))
            for kind,lst in (("纠正",recovered),("回退",lost)):
                if lst:
                    r=min(lst,key=lambda x:x["image"])
                    examples.append((TASKS[task],ALL[control],kind,r["text"],display(r[control]),display(r[winner]),Path(r["image"]).stem))
    out+=["与验证胜出 V3 解码逐图配对后，列出整名原错变对和原对变错的数量。",
          table(["任务","对照","变对","变错"],counts)]
    if examples:
        out+=["每组变化按图像路径取第一例，下方附全部原始输出。",
              table(["任务","对照","变化","参考","对照输出","V3 输出","样本"],examples)]
    for t in ("names","msds"):
        rows=cases[t]
        out+=[f"<details><summary>{TASKS[t]}全部 {len(rows)} 图</summary>",
              table(["样本","参考",*ALL.values()],[(Path(r["image"]).stem,r["text"],*[display(r[m]) for m in ALL]) for r in rows]),"</details>"]
    return out


def build(project):
    out,lock,selection,result,cases,latency,web=inputs(project)
    winner=lock["winner"]
    sections=executive(result,winner,selection)
    sections+=two_tables(result,latency,winner)
    sections+=intervals_results(result,winner)
    sections+=data_section(project,out)
    sections+=training_section(out,selection,winner)
    sections+=algorithms()
    sections+=length_errors(out,result,winner)
    sections+=latency_and_web(out,result,latency,web)
    sections+=browser_section(out,lock,web)
    sections+=case_section(result,cases,winner)
    sections+=["## 外推范围与复现",
               "HWDB2 拼接姓名把同一作者的真实字形组合为姓名，宽体字和游丝均为几何合成。公开 MSDS 示例只有五个参考姓名，16 张论文裁图共用各行人工转写的目标姓名，一张界面图使用印刷姓名。项目此前已经评测这些公开样本，附件列出部分历史错误。本轮训练字频、选轮和解码参数只使用训练/验证数据，此次结果仍须由新采集的真实签名复核。上游预训练语料缺少逐页可查清单。不同训练版同时更改语料、配比和模型，单次随机种子与多项联合改动限制了因果解释。",
               "在 PC 项目目录使用 `.venv/bin/python`。运行前后检查旧适配文件及 V2 目录指纹，冻结新权重、训练先验、验证清单及解码参数，再启动完整测试。正式产物保留 [实验预案](protocol/plan.json)、[全局锁](protocol/evaluation_lock.json)、[全模型配对统计](test/summary.json) 和 [58 张姓名及签名的机器可读结果](test/signature_cases.json)。",
               "在独立副本中复训时，验证姓名的旧模型对照需要上一版 Git bundle，短语合成需要 V2 训练短语图和清单。以下命令使用 PC 现有的 Python 环境。独立测试入口会先完成单图一致性与数值核验，再生成封存文件。",
               '```bash\n.venv/bin/python scripts/sig_v3_protocol.py before\n.venv/bin/python scripts/build_sig_v3_data.py\n.venv/bin/python scripts/audit_sig_v3_data.py\n.venv/bin/python scripts/inspect_sig_v3_training.py\n.venv/bin/python train_sig_v3.py --stage both --workers 8\n.venv/bin/python scripts/verify_sig_v3_training.py\n.venv/bin/python scripts/check_open_name_transfer.py\n.venv/bin/python scripts/tune_sig_v3_decode.py --checkpoint artifacts/sig_v3/stage4_hybrid_attn/model.pt\nbash scripts/run_sig_v3_evaluation.sh\n.venv/bin/python scripts/audit_sig_v3_output_lengths.py\n.venv/bin/python scripts/check_v3_legacy_compat.py\n.venv/bin/python scripts/plot_sig_v3.py\n```',
               "报告还使用真实浏览器录屏。演示客户端以 `demo/record_on_pc.sh --checkpoint best_v3 --decode all --num-candidates 16` 录制同一张公开图，视频、末段截图和回执放在 `deployment/`。固定的公开图为 `paper_fig3_row1_session1_genuine.png`。使用发布包内已有的录像与回执可直接复核本次报告。备齐本轮证据后，在 PC 执行 `.venv/bin/python scripts/write_sig_v3_summary.py` 重新生成 Markdown。"]
    return "\n\n".join(sections)+"\n"


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[1])
    p=ap.parse_args().project;report=build(p)
    dest=p/"artifacts/sig_v3/ABLATION_SUMMARY.md"
    for link in re.findall(r"\]\(([^)]+)\)",report):
        if "://" not in link and not (dest.parent/link).is_file():raise ValueError("Missing report link: "+link)
    temp=dest.with_suffix(".md.tmp");temp.write_text(report,encoding="utf-8");temp.replace(dest)
    print(dest,len(report.splitlines()),sha(dest))


if __name__=="__main__":main()
