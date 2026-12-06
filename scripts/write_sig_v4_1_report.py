"""Build the Chinese V4.1 ablation report from frozen predictions and measured singleton timings."""
from pathlib import Path
import json
import re
import zipfile
from statistics import mean

import numpy as np
from plot_sig_v4_report import plot
from sig_v4_1_protocol import ROOT, V4, OUT, EVAL, LOCK, WEIGHT, PRIORS, SELECTION, NUMERIC, PLAN, METHODS, COUNTS, read, sha
from lock_sig_v4_1 import verify
from recompute_sig_v4_1 import compute
from write_sig_v3_summary import table, pc, num, pair, signed, display, ci, delta

TASKS={"lines":"HWDB2 正文","short":"HWDB1 随机短串","single":"HWDB1 排版单字","full_gnt":"GNT 原始单字","names":"HWDB2 拼接姓名","msds":"MSDS 公开签名"}
NAMES=dict(zip(METHODS,("Greedy","Beam","Progressive","Best-of-8","Best-of-16"),strict=True))
KINDS={"genuine":"论文真签","skilled_forgery":"熟练摹仿","unspecified":"界面样例（类型未标注）"}


def validated():
    lock=verify()
    summary=read(EVAL/"summary.json")
    raw=read(EVAL/"writer_counts.json")
    assert summary==compute(raw)
    cases=read(EVAL/"signature_cases.json")
    decisions=read(EVAL/"signature_decisions.json")
    latency=read(OUT/"benchmark/latency.json")
    assert all(m["lock_sha256"]==sha(LOCK) for m in (summary,decisions,latency))
    assert summary["signature_cases_sha256"]==sha(EVAL/"signature_cases.json")
    assert summary["winners"]==lock["winners"] and tuple(summary["methods"])==METHODS
    for t,count in COUNTS.items():
        g=summary["tasks"][t];l=latency["tasks"][t]
        assert l["samples"]==min(50,count) and l["repeats"]==3
        for m in METHODS:
            v=g["models"][m];tm=l["methods"][m]
            assert v["images"]==count and v["correct"]/count==v["exact_rate"] and v["edits"]/v["chars"]==v["cer"]
            times=tm["values_ms"]
            assert tm["n"]==len(times)==3*min(count,50) and min(times)>0
            assert np.allclose((mean(times),*np.percentile(times,[50,95])),[tm["mean_ms"],tm["p50_ms"],tm["p95_ms"]])
        if t not in cases:continue
        assert len(cases[t])==len(decisions[t])==count
        for r,d in zip(cases[t],decisions[t],strict=True):
            assert r["image"]==d["image"] and r["text"]==d["text"]
            for m,item in d["decoders"].items():assert r[m]==item["text"]==item["candidates"][0]["text"]
    return lock,summary,latency,cases,decisions


def defaults(s,t):
    mode=PLAN["modes"][t]
    return "v4_"+s["historical_winners"][mode],s["winners"][mode]


def executive(s,lat):
    def change(task,key):
        old,new=defaults(s,task);g=s["tasks"][task]["models"];a,b=g[old],g[new]
        return f"{a['correct']}/{a['images']} → {b['correct']}/{b['images']}" if key=="correct" else f"{pc(a[key])} → {pc(b[key])}"
    old_msds,new_msds=defaults(s,"msds")
    def kind_change(kind):
        g=s["msds_by_kind"][kind]
        return f"{g[old_msds]['correct']}/{g[old_msds]['images']} → {g[new_msds]['correct']}/{g[new_msds]['images']}"
    heads=[f"{title}（{num(COUNTS[k])}）" for k,title in TASKS.items()]
    rows=[]
    for m,name in NAMES.items():
        rows.append([name,*[f"{pair(s['tasks'][t]['models'][m])} / {lat['tasks'][t]['methods'][m]['mean_ms']:.2f}" for t in TASKS]])
    result=["# 中文手写签名识别 V4.1 · 同权重五算法消融",
            f"完整验证选出通用默认 **{NAMES[s['winners']['general']]}**、签名默认 **{NAMES[s['winners']['signature']]}**。V4 与 V4.1 使用同一份冻结权重。两版按各自的验证默认算法比较，正文 CER 为 **{change('lines','cer')}**，随机短串全对率为 **{change('short','exact_rate')}**，原始单字全对率为 **{change('full_gnt','exact_rate')}**。排版单字为 {change('single','exact_rate')}。",
            f"独立逐图配对的拼接姓名为 **{change('names','correct')}**，17 张公开签名为 **{change('msds','correct')}**。MSDS 共含 5 个参考姓名。其中真签为 **{kind_change('genuine')}**，熟练摹仿为 **{kind_change('skilled_forgery')}**，另 1 张界面图未标注类型。",
            "## 六个完整测试域",
            "每格为整串全对率 / CER / 平均单图毫秒数。CER 用全部参考字符作分母，以逐图最短编辑距离之和为分子。每域时延另外在固定子集独立测量。",
            table(["V4.1 解码",*heads],rows),
            "![六项任务各方法对 Greedy 的完全正确率差、写者配对区间及平均单图毫秒数](test/decoders.png)"]
    guard=[]
    for task,name in (("short","短串"),("full_gnt","原始单字")):
        old,new=defaults(s,task)
        models=s["tasks"][task]["models"]
        diff=models[new]["paired_vs"][old]["exact_delta_pp"]
        state="持平或提高" if diff[0]>=0 else "低于 V4"
        guard.append(f"{name}的全对率{state}，实际差为 {delta(diff)} 个百分点")
    result.append("按未舍入的 V4 指标检查保留效果。"+"。".join(guard)+"。本次同时更改打分、候选与路由，正文差值不能全部归于长行 λ。")
    def width_change(task, bucket):
        old,new=defaults(s,task)
        group=s['tasks'][task]['width_groups'][bucket]
        return (num(group[new]['images']), group[new]['correct']-group[old]['correct'],
                group[new]['edits']-group[old]['edits'])
    narrow=width_change('full_gnt','single');middle=width_change('full_gnt','short');wide=width_change('lines','line')
    result.append(f"按宽度拆解，V4.1 相对 V4 的变化可用“正确图数差 / 编辑次数差”表示。原始单字中，宽 ≤52 px 的 {narrow[0]} 张为 {narrow[1]:+d} / {narrow[2]:+d}，宽 53–200 px 的 {middle[0]} 张为 {middle[1]:+d} / {middle[2]:+d}。正文中宽 >200 px 的 {wide[0]} 张为 {wide[1]:+d} / {wide[2]:+d}。文中分层表列出其余宽度桶。")
    return result


def comparisons(s):
    rows=[]
    for t,h in TASKS.items():
        old,new=defaults(s,t);g=s["tasks"][t];m=g["models"];d=m[new]["paired_vs"][old]
        rows.append((h,g["clusters"],NAMES[old[3:]],NAMES[new],pair(m[old]),pair(m[new]),delta(d["exact_delta_pp"]),delta(d["cer_delta_pp"])))
    blocks=["## 同图成对比较",
            "以同一书写者为簇，有放回抽取同一组作者并汇总其全部图，再计算两方法的率差。固定种子 2026 作 2,000 次抽样，区间为 2.5% 和 97.5% 分位。表中全对率差、CER 差和相应区间以百分点表示，全对率差为正、CER 差为负表示改善。MSDS 用五个参考姓名作簇，因为公开图没有完整的摹仿者身份。",
            table(["任务","簇数","V4 默认","V4.1 默认","V4 全对率 / CER","V4.1 全对率 / CER","全对率差 [95%]","CER 差 [95%]"],rows)]
    rows=[]
    for t,h in TASKS.items():
        g=s["tasks"][t]
        for m,label in NAMES.items():
            v=g["models"][m];d=v["paired_vs"]["v4_"+m]
            rows.append((h,label,f"{num(v['correct'])}/{num(v['images'])}",f"{pc(v['exact_rate'])} {ci(v['exact95_pct'])}",
                         f"{num(v['edits'])}/{num(v['chars'])}",f"{pc(v['cer'])} {ci(v['cer95_pct'])}",
                         delta(d["exact_delta_pp"]),delta(d["cer_delta_pp"])))
    blocks+=["### 各算法相对 V4 同名方法",table(["任务","算法","正确/图","全对率与区间","编辑/参考字","CER 与区间","相对 V4 全对率差","相对 V4 CER 差"],rows)]
    for i,m in enumerate(METHODS):
        if i==0:continue
        rows=[]
        for t,h in TASKS.items():
            v=s["tasks"][t]["models"][m]
            for c in METHODS[:i]:
                d=v["paired_vs"][c]
                rows.append((h,NAMES[c],delta(d["exact_delta_pp"]),delta(d["cer_delta_pp"])))
        blocks += [f"<details><summary>{NAMES[m]} 相对其余先列 V4.1 方法的配对区间</summary>",table(["任务","参照算法","全对率差 [95%]","CER 差 [95%]"],rows),"</details>"]
    return blocks


def repairs(s,sel,consistency,cases):
    settings=sel["modes"];g=settings["general"];sig=settings["signature"];w=g["width_parameters"]
    opts=list(dict.fromkeys([k for p in [*(w.values()),sig["parameters"]] for k in p]))
    rows=[("通用 · "+d,*[p.get(k,"—") for k in opts]) for d,p in (("≤52 px",w["single"]),("53–200 px",w["short"]),(">200 px",w["line"]))]
    rows.append(("签名",*[sig["parameters"].get(k,"—") for k in opts]))
    out=["## 三项修订与验证选择",
         "V4.1 直接载入 V4 第 7 轮混合模型和同一份训练先验。正文验证使用 4,114 行，短串与排版单字各 2,700 张，姓名验证固定 800 张。正式测试前冻结两种模式、数值检查、权重和图像处理源文件。",
         "**渐进切分。** 对签名和净宽超过 52 px 的图抑制独立输出位置型偏旁，普通可独立成字仍可参与。按验证选择内部最小切分跨度。完整路径在终点用校准的六个几何视图精确 CTC，加上局部切分、因果解码器和模式先验。窄且高置信度的图可走快速路径。",
         "**Best-of-16。** 先按有效帧长校准视图光学分，再应用 GNMT 长度分母。短图额外接入自回归与渐进候选，Verifier 同时使用局部切分支持与独立提议来源的共识。相同字符串占一个候选位置，可有多条来源记录。额外候选带来的转对、转错和首选相同数均在下表列出。",
         "六视图校准光学分为 C(y) = logsumexpₘ(log wₘ + T₀/Tₘ × log P_CTC(y|m))，视图权重依次 0.34 / 0.12 / 0.16 / 0.14 / 0.12 / 0.12。多视图终评分先将 C(y) + α × 语言分除以 ((5 + 字数) / 6)^γ，再加 λ 倍含 EOS 的平均注意力对数分并减去过长惩罚。标准视图 Beam 使用单视图光学分。N16 另加带权局部完整覆盖对齐分及带权 ln(提议源种类数)。缺失局部证据或仅有一个提议源时，对应额外项为零。签名或宽图的 Progressive 对每个位置型纯部件再扣 24 分。",
         f"**通用宽度路由。** 墨迹宽 ≤52 px 时 α、γ、λ 置零。53–200 px 使用短图参数，>200 px 使用长行参数，实际固定 λ 为 {w['line']['lambda']:g}。对应域的测试分数涵盖全部样本，各宽度桶内的独立分母见后表。",
         table(["模式或墨迹宽",*opts],rows)]
    valrows=[]
    for mode,cap in (("general","通用"),("signature","签名")):
        a=settings[mode]
        for m,desc in NAMES.items():
            scores=a["val_metrics"][m];v= a["objectives"][m]
            valrows.append((cap,desc,*[f"{pc(scores[k]['accuracy'])} / {pc(scores[k]['cer'])}" if k in scores else "—" for k in ("hwdb2","short","single","names")],
                           pc(v),"★" if a["winner_algorithm"]==m else ""))
    out+=["通用模式目标为正文 CER、短串 CER 和单字错误率的等权平均，签名模式目标为开放姓名全名错误率。星号指发布默认算法。",
          table(["模式","算法","正文全对/CER","短串全对/CER","单字全对/CER","姓名全对/CER","验证错误","默认"],valrows),
          f"数值核对使用 {consistency['n']} 张开发图，单图、批次和共享评测路径的结果一致性及公式检查详见[验证数值回执](decode/consistency.json)。两模式的完整验证记录见[解码选择](decode/selection.json)。"]
    initial=OUT/"development/precanonical/consistency.json"
    if initial.exists():
        first=read(initial)
        errs=first["suite_single_reversed_mismatches"]
        assert errs and not consistency["suite_single_reversed_mismatches"]
        out.append(f"首次验证检查在 {first['checked_comparisons']} 项方法级比较中发现 {len(errs)} 处温度采样候选池来源差异，前五文字和分数一致。该版本在测试开启前被拒绝。校准程序将采样累积分布按固定物理行数计算，随后重新运行完整验证，发布版本的相同核验差异为 0。[首轮验证记录](development/precanonical/consistency.json)")
    rows=[]
    for t,h in TASKS.items():
        a=s["tasks"][t]["matched_outcome_changes"]["n16_vs_n8"]
        metric=s["tasks"][t]["models"]["best_of_16"]["paired_vs"]["best_of_8"]
        rows.append((h,a.get("fixed",0),a.get("regressed",0),a.get("both_correct",0),a.get("both_wrong",0),a.get("same_prediction",0),delta(metric["exact_delta_pp"])))
    out+=["### N=16 相对 N=8 的候选收益与代价",
          table(["域","错转对","对转错","均正确","均错误","最终文本完全相同","全对率差 [95%]"],rows)]
    rows=[]
    for t,h in TASKS.items():
        gt=s["tasks"][t]
        default=s["winners"][PLAN["modes"][t]]
        old="v4_"+s["historical_winners"][PLAN["modes"][t]]
        for bucket,label in (("single","≤52"),("short","53–200"),("line",">200")):
            if bucket in gt["width_groups"]:
                vals=gt["width_groups"][bucket]
                rows.append((h,label,num(vals[default]["images"]),pair(vals[old]),pair(vals[default])))
    out+=["<details><summary>按实际预处理后墨迹宽度分层</summary>",
          "分层由模型输入计算。前四个任务用通用路由，后两个用签名参数。后两项的宽度只用于描述。小分层的点估计应结合图数阅读。",
          table(["域","墨迹宽 px","图数","V4 默认全对/CER","V4.1 默认全对/CER"],rows),"</details>"]
    return out


def latency_section(lat):
    rows=[];diff=0
    for t,title in TASKS.items():
        x=lat["tasks"][t];diff+=len(x["batch_single_differences"])
        rows.append((title,f"{x['samples']} × {x['repeats']}",*[" / ".join(f"{x['methods'][m][k]:.2f}" for k in ("mean_ms","p50_ms","p95_ms")) for m in METHODS],len(x["batch_single_differences"])))
    old=read(V4/"benchmark/latency.json")
    assert old["gpu"]==lat["gpu"] and old["lock_sha256"]==read(LOCK)["historical_lock_sha256"]
    ratios=[]
    for t,title in TASKS.items():
        here,prior=lat["tasks"][t],old["tasks"][t]
        assert here["source_ids"]==prior["source_ids"] and here["repeats"]==prior["repeats"]
        ratios.append((title,*[f"{here['methods'][m]['mean_ms']/prior['methods'][m]['mean_ms']:.2f}×" for m in METHODS]))
    return ["## 单图推理时延",
            f"设备为 {lat['gpu']}。每域按样本标识 SHA-256 预选最多 50 张，签名域不足时取全部。每张每方法完整预热一次，随后打乱次序测三遍。计时自内存 PIL 图像到候选返回，包括预处理、光学模型和解码，两端同步 CUDA。下表依次为均值 / P50 / P95，单位为 ms。计时样本单图首选与已封存批量预测的差异共 {diff} 项。",
            table(["域","图数 × 重复",*NAMES.values(),"单图/批次差异"],rows),"[原始单图计时及样本标识](benchmark/latency.json)",
            "<details><summary>相同图像的 V4.1 / V4 平均时延比</summary>",
            "两轮使用相同 GPU、相同样本标识、预热及重复次数。比值大于 1 表示本轮更慢。两个版本运行在不同时间，系统负载波动也可能影响结果。",
            table(["域",*NAMES.values()],ratios),"</details>"]


def examples(s,cases,dec):
    fixed = []
    for t,rr in cases.items():
        for row,out in zip(rr,dec[t],strict=True):
            if row["text"] not in ("阿克布","金兴"):continue
            got=out["decoders"]["best_of_16"]
            pool=got.get("pool_sources",{})
            src=[k for k,ss in pool.items() if row["text"] in ss]
            top=[q["text"] for q in got["candidates"]]
            fixed.append((Path(row["image"]).stem,row["text"],display(row["v4_progressive"]),display(row["progressive"]),display(row["v4_best_of_16"]),
                          display(row["best_of_8"]),display(row["best_of_16"]),"/".join(src) or "未见",top.index(row["text"])+1 if row["text"] in top else "未入前五"))
    blocks=["## 点名案例与全部 58 张逐图结果",
            "下表按预先给出的参考姓名列出全部同名样例，报告 V4 与 V4.1 的实际文字、正确参考是否进入 N=16 前五及其提议来源。局部或先验评分影响候选排序，单张事后结果无法区分每个部件各自的因果贡献。",
            table(["样例","参考","V4 Progressive","V4.1 Progressive","V4 N16","V4.1 N8","V4.1 N16","N16中参考提议来源","参考排名"],fixed)]
    original_radical=[r for r in cases["msds"] if r["text"]=="阿克布" and "阝" in r["v4_progressive"]]
    mostly_removed=sum("阝" not in r["progressive"] for r in original_radical)
    corrected=sum(r["progressive"]==r["text"] for r in original_radical)
    missing=next((r for r in cases["names"] if r["text"]=="金兴"),None)
    if original_radical:
        blocks.append(f"在 V4 Progressive 把“阿”拆出独立“阝”的 {len(original_radical)} 张点名图中，V4.1 有 {mostly_removed} 张消除了这一纯部件，{corrected} 张整名完全恢复。合法独立汉字仍可能被错拼到前缀，所以抑制偏旁和正确完成整个姓名是两个可分别验证的结果。")
    if missing:
        blocks.append(f"紧凑双字“金兴”在 V4.1 Progressive、N8、N16 的首选依次为“{display(missing['progressive'])}”“{display(missing['best_of_8'])}”“{display(missing['best_of_16'])}”。上表给出了同一图上参考串的实际 N16 名次。")
    for t,title in (("names","41 个正文拼接姓名"),("msds","17 个公开签名")):
        old,new=defaults(s,t); rr=cases[t]
        win=sum(r[old]!=r["text"]==r[new] for r in rr)
        lose=sum(r[old]==r["text"]!=r[new] for r in rr)
        rows=[]
        for r in rr:
            rows.append((Path(r["image"]).stem, r["writer"] if t=="names" else KINDS.get(r["kind"] or "unspecified",r["kind"]),
                         r["text"],display(r[old]),*[display(r[m]) for m in METHODS]))
        blocks += ["### "+title, f"V4 默认到 V4.1 默认共有 {win} 张转对、{lose} 张转错。",
                   table(["图像标识","作者" if t=="names" else "图例类型","参考","V4 默认",*NAMES.values()],rows)]
    groups=s["msds_by_kind"]
    blocks+=["各类公开图中，表格内为全对数 / CER。识别目标是签名字面转写。",
             table(["类型","图数",*NAMES.values()],[(KINDS.get(k,k),g["greedy"]["images"],*[f"{g[m]['correct']} / {pc(g[m]['cer'])}" for m in METHODS]) for k,g in groups.items()]),
             "[58 张正式姓名与签名的逐图转写数据](test/signature_cases.json)　[58 图的 N8/N16 候选及 Progressive 前缀轨迹](test/signature_decisions.json)"]
    return blocks


def deployment(lock):
    folder=OUT/"deployment"
    browser=read(folder/"browser_check.json")
    compat=read(folder/"legacy_compatibility.json")
    assert browser["status"]=="passed" and browser["verified_requests"]==5 and compat["identical"]
    assert browser["provenance"]["checkpoint_sha256"]==lock["checkpoint_sha256"] and browser["provenance"]["selection_sha256"]==lock["selection_sha256"]
    assert sha(folder/"browser_progressive.png")==browser["screenshot"]["sha256"]
    sample=browser["provenance"]["row"]["text"]
    return ["## 网页与旧版兼容",
            f"真实 Chrome 浏览器通过 SSH 转发连接 PC 的 V4.1 CPU HTTP 服务。用推理前预选的开发姓名“{sample}”切换五种算法，核对 {browser['verified_requests']} 个实际请求及逐步候选。Progressive 可查看前缀变化，切换到 Best-of-8 时清除上一算法的轨迹。基于旧提交的接口回归输出逐项相同。网页操作用于功能核验，GPU 的独立单图耗时见时延表。",
            "[Progressive 实际网页截图](deployment/browser_progressive.png)　[Chrome 原始请求与界面读数](deployment/browser_check.json)　[旧版兼容性回执](deployment/legacy_compatibility.json)"]


def reproducibility(lock,s):
    n=sum(COUNTS.values())
    same=sum(g["matched_outcome_changes"]["greedy"]["same_prediction"] for g in s["tasks"].values())
    return ["## 复算与复现",
            f"作为固定光学模型的对照，两版 Greedy 的输出在 {num(same)}/{num(n)} 张上逐字相同，文本差异为 {num(n-same)} 张。",
            f"共 {num(n)} 张样本。正文、拼接姓名及 MSDS 从固定清单逐条对齐原图、作者与参考。原始 GNT 从 204 个官方成员回读字符头与文件偏移，排除 {s['tasks']['full_gnt']['empty_gnt_records']} 条零尺寸记录，保留 776,523 个有效字形。V4 与 V4.1 的每份分片分别核验 SHA-256，重新计算每位作者的图数、参考字数、全对数和编辑数，V4 各项与原封存汇总一致。",
            table(["官方 GNT 版本","有效图",*NAMES.values()],[(k,num(g["greedy"]["images"]),*[pair(g[m]) for m in METHODS]) for k,g in s["full_gnt_versions"].items()]),
            f"正式锁 `{sha(LOCK)}`，分类器 `{lock['checkpoint_sha256']}`，先验 `{lock['priors_sha256']}`。固定同一分类器，有利于比较整套解码修订。测试域在历次实验中已使用，任务点名若干历史错误。发布参数来自开发集。公开签名图例规模有限，MSDS 区间反映参考姓名簇的变异。",
            "在仓库根目录，仅用 Python、NumPy 及两份小型 JSON 即可离线重算六域十种新旧方法的全对率、CER、全部两两配对区间。完整 GPU 实验则需原始官方数据、V4 产物和开发集。",
            """```bash
python scripts/recompute_sig_v4_1.py
# 装有 HWDB / MSDS 和冻结 V4 权重的 PC 上，在新实验目录依次执行
.venv/bin/python scripts/sig_v4_1_protocol.py
.venv/bin/python scripts/tune_sig_v4_1_decode.py
.venv/bin/python scripts/check_sig_v4_1_decoders.py --checkpoint artifacts/sig_v4/stage4_hybrid_attn/model.pt --selection artifacts/sig_v4_1/decode/selection.json --per-domain 24
bash scripts/run_sig_v4_1_evaluation.sh seal
bash scripts/run_sig_v4_1_evaluation.sh test
```""",
            "[离线复算包（含脚本、计时及案例）](offline_recompute.zip)　[按作者的充分统计](test/writer_counts.json)　[全部指标与配对区间](test/summary.json)　[正式评测锁](protocol/evaluation_lock.json)"]


def offline_package():
    target=OUT/"offline_recompute.zip"
    tmp=target.with_suffix(".tmp")
    members={"recompute_sig_v4_1.py":ROOT/"scripts/recompute_sig_v4_1.py",
             "writer_counts.json":EVAL/"writer_counts.json","summary.json":EVAL/"summary.json",
             "signature_cases.json":EVAL/"signature_cases.json","signature_decisions.json":EVAL/"signature_decisions.json",
             "latency.json":OUT/"benchmark/latency.json","v4_latency.json":V4/"benchmark/latency.json","evaluation_lock.json":LOCK}
    guide=("离线复算六个冻结测试域的完全正确率、字符错误率和全部新旧算法配对区间。\n"
           "解压后，使用安装了 NumPy 的 Python 运行以下命令。\n"
           "python recompute_sig_v4_1.py --input writer_counts.json --check summary.json\n"
           "writer_counts.json 中每位作者顺序为历史5种 + 新5种，向量为图数、参考字符、整串正确、编辑次数。\n"
           "signature_cases.json 是58张姓名与公开签名的逐图文字，signature_decisions.json 给出3个搜索的候选。\n"
           "latency.json 保留单图计时样本与逐次毫秒数。evaluation_lock.json 记录实际权重和调参校验和。\n")
    with zipfile.ZipFile(tmp,"w") as out:
        for name in sorted([*members,"README.txt"]):
            z=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            z.compress_type=zipfile.ZIP_DEFLATED
            out.writestr(z,guide.encode() if name=="README.txt" else members[name].read_bytes())
    with zipfile.ZipFile(tmp) as check:
        assert check.testzip() is None
        assert compute(json.loads(check.read("writer_counts.json")))==json.loads(check.read("summary.json"))
    tmp.replace(target)


def main():
    lock,s,lat,cases,dec=validated()
    plot(EVAL/"decoders.png",s,lat,NAMES)
    offline_package()
    blocks=executive(s,lat)+comparisons(s)+repairs(s,read(SELECTION),read(NUMERIC),cases)+latency_section(lat)+examples(s,cases,dec)+deployment(lock)+reproducibility(lock,s)
    text="\n\n".join(blocks)+"\n"
    for link in re.findall(r"\]\(([^)]+)\)",text):
        if not link.startswith("https://"):assert (OUT/link).is_file(),link
    fname=OUT/"ABLATION_SUMMARY.md";tmp=fname.with_suffix(".md.tmp")
    tmp.write_text(text,encoding="utf-8");tmp.replace(fname)
    print(fname,sha(fname),flush=True)


if __name__=="__main__":
    main()
