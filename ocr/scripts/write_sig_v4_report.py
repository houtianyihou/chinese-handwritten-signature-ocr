"""Render the locked V4 five-decoder handwriting ablation and its paired diagnostic figure."""
import math
from pathlib import Path
import re
from statistics import mean

import numpy as np
from plot_sig_v4_report import plot
from sig_v4_protocol import ROOT, V4, LOCK, PLAN, METHODS, COUNTS, sha, read
from lock_sig_v4 import verify
from write_sig_v3_summary import table, pair, pc, num, signed, display, ms, delta, ci

TASKS = {"lines":"HWDB2 正文","short":"HWDB1 随机短串","single":"HWDB1 排版单字",
         "full_gnt":"Full GNT 原始单字","names":"HWDB2 拼接姓名","msds":"MSDS 公开签名"}
NAMES = dict(zip(METHODS,("Greedy","Beam","Progressive","Best-of-8","Best-of-16"),strict=True))
KINDS = {"genuine":"真签","skilled_forgery":"熟练摹仿","unspecified":"界面示例（类型未标注）"}


def winner(res, task):
    return res["winners"][PLAN["modes"][task]]


def validate_inputs():
    lock = verify()
    where = V4/"test"
    res = read(where/"summary.json")
    cases = read(where/"signature_cases.json")
    lat = read(V4/"benchmark/latency.json")
    web = read(V4/"deployment/web.json")
    sel = read(V4/"decode/selection.json")
    assert all(x["lock_sha256"]==sha(LOCK) for x in (res,lat,web))
    assert res["cases_sha256"]==sha(where/"signature_cases.json")
    assert sel["official"] and sel["checkpoint_sha256"]==lock["checkpoint_sha256"]
    assert res["winners"]==lock["winners"]=={k:s["winner_algorithm"] for k,s in sel["modes"].items()}
    assert tuple(res["methods"])==METHODS and res["full_gnt_empty_records"]==135
    for mode,s in sel["modes"].items():
        assert s["winner_algorithm"]==min(METHODS,key=s["objectives"].get)
        for m in METHODS:
            vals=s["val_metrics"][m]
            if mode=="signature":
                assert vals["names"]["n"]==800
                loss=1-vals["names"]["accuracy"]
            else:
                assert [vals[k]["n"] for k in ("hwdb2","short","single")]==[4114,2700,2700]
                loss=(vals["hwdb2"]["cer"]+vals["short"]["cer"]+1-vals["single"]["accuracy"])/3
            assert math.isclose(loss,s["objectives"][m],abs_tol=1e-12)
    for k,n in COUNTS.items():
        g=res["tasks"][k]
        assert g["fully_reconciled_images"]==n
        timing=lat["tasks"][k]
        assert timing["samples"]==min(50,n) and timing["repeats"]==3
        for m in METHODS:
            scores=g["models"][m]
            assert scores["images"]==n and math.isclose(scores["exact_rate"],scores["correct"]/n)
            assert math.isclose(scores["cer"],scores["edits"]/scores["chars"],abs_tol=1e-12)
            t=timing["methods"][m];raw=t["values_ms"]
            assert len(raw)==t["n"]==3*min(50,n)
            assert math.isclose(t["mean_ms"],mean(raw)) and np.allclose([t["p50_ms"],t["p95_ms"]],np.percentile(raw,[50,95]))
        if k in cases:
            lookup={r["image"]:r for r in cases[k]}
            assert len(lookup)==len(cases[k])==n
            for m in METHODS:
                w=web["tasks"][k][m]
                assert len(w["rows"])==w["n"]==n and len({r["image"] for r in w["rows"]})==n
                assert all(r["text"]==lookup[r["image"]]["text"] and r["batch_prediction"]==lookup[r["image"]][m] for r in w["rows"])
                assert w["mismatches"]==sum(r["prediction"]!=r["batch_prediction"] for r in w["rows"])
    return lock,res,cases,lat,web,sel


def top(res, lat):
    def change(k,metric="correct"):
        models=res["tasks"][k]["models"];old=models[res["historical_winner"]];new=models[winner(res,k)]
        if metric=="correct":
            return f"{old['correct']}/{old['images']} → {new['correct']}/{new['images']}"
        return f"{pc(old[metric])} → {pc(new[metric])}"
    scores=res["tasks"]["msds"]["models"]
    old=res["historical_winner"]
    rows=[]
    for m,caption in NAMES.items():
        rows.append((caption,*[f"{pair(res['tasks'][k]['models'][m])} / {ms(lat['tasks'][k]['methods'][m]['mean_ms'])}" for k in TASKS]))
    return ["# 中文手写签名识别 V4 · 五种解码消融",
            f"通用模式由完整开发集选出 **{NAMES[res['winners']['general']]}**，签名模式由 800 张开放姓名选出 **{NAMES[res['winners']['signature']]}**。与 V3 已发布的 {NAMES[old[3:]]} 逐图配对，V4 的公开签名整名全对为 **{change('msds')}**，拼接姓名为 **{change('names')}**。其中，8 张论文真签从 {res['msds_by_kind']['genuine'][old]['correct']} 张全对变为 {res['msds_by_kind']['genuine'][winner(res,'msds')]['correct']} 张。",
            f"通用模式的正文 CER 为 **{change('lines','cer')}**，随机短串全对率为 **{change('short','exact_rate')}**，排版单字为 **{change('single','exact_rate')}**，776,523 个原始单字为 **{change('full_gnt','exact_rate')}**。公开签名仅覆盖 5 个参考姓名，拼接姓名来自正文切字，二者分别列示。",
            f"固定 V4 权重后，Progressive 在 17 张 MSDS 中整对 **{scores['progressive']['correct']}** 张，Beam 和 Best-of-16 各为 {scores['beam']['correct']}、{scores['best_of_16']['correct']} 张。Progressive 在 41 个拼接姓名中整对 {res['tasks']['names']['models']['progressive']['correct']} 个。它在 MSDS 的平均单图时间为 {ms(lat['tasks']['msds']['methods']['progressive']['mean_ms'])} ms，Beam 为 {ms(lat['tasks']['msds']['methods']['beam']['mean_ms'])} ms。",
            "## 同一 V4 权重下的五种解码",
            "每格依次为完全正确率、CER、平均单图毫秒数。完全正确要求整串相同。CER 为所有图的最少字符编辑次数之和除以参考字符总数，可能超过 100%。质量指标覆盖栏头全部样本，时延分母见后表。",
            table(["解码",*[f"{name}（{num(COUNTS[k])}）" for k,name in TASKS.items()]],rows),
            "![五种方法在六个测试域相对 Greedy 的正确率差、95% 配对区间、平均单图时延](test/decoders.png)",
            "图中横向误差线为书写者簇配对区间。六个子图使用各自的百分点刻度以显示小差异，右侧为同一方法在该域的平均毫秒数。"]


def comparisons(res):
    rows=[]
    for k,name in TASKS.items():
        s=res["tasks"][k]
        for m,title in NAMES.items():
            r=s["models"][m]
            d=r["paired_vs"]["greedy"]
            rows.append((name,title,s["clusters"],f"{r['correct']:,}/{r['images']:,}",f"{pc(r['exact_rate'])} {ci(r['exact95_pct'])}",
                         f"{r['edits']:,}/{r['chars']:,}",f"{pc(r['cer'])} {ci(r['cer95_pct'])}",delta(d["exact_delta_pp"]),delta(d["cer_delta_pp"])))
    out=["## 逐域全对率、CER 与书写者配对区间",
         "表中差值及 95% 区间的单位均为百分点。全对率越高、CER 越低越好。每次有放回抽取相同的一组书写者并保留其所有图，再分别相加各模型的正确数、编辑数和分母。用固定种子 2026 重采样 2,000 次，取 2.5% 与 97.5% 分位。对 MSDS 使用五个参考姓名聚类，公开图缺少完整的独立书写者和摹仿者编号，因此 MSDS 区间反映参考姓名的抽样变化。",
         table(["测试域","解码","簇","正确/图","全对率与 95% 区间","编辑/参考字","CER 与 95% 区间","全对率差 vs Greedy","CER 差 vs Greedy"],rows)]
    old=res["historical_winner"]
    rows=[]
    for k,name in TASKS.items():
        m=winner(res,k);s=res["tasks"][k]["models"]
        p=s[m]["paired_vs"][old]
        rows.append((name,NAMES[m],pair(s[old]),pair(s[m]),delta(p["exact_delta_pp"]),delta(p["cer_delta_pp"])))
    out+=["### 与同图 V3 发布模型比较",
          "V3 与 V4 以相同图像键，或官方 GNT 文件及字节偏移配对。每个 V3 解码方法的图数、参考字符、全对数和编辑数均与历史封存汇总一致。整套差值同时包含数据、预处理、训练和解码的变化，分项贡献仍需单独的匹配实验。",
          table(["测试域","V4 发布算法","V3 全对率 / CER","V4 全对率 / CER","全对率差与配对区间","CER 差与配对区间"],rows)]
    order=list(METHODS)
    for i, m in enumerate(order):
        for c in order[:i]:
            if c=="greedy":continue
            rows=[(label,delta(res["tasks"][k]["models"][m]["paired_vs"][c]["exact_delta_pp"]),
                   delta(res["tasks"][k]["models"][m]["paired_vs"][c]["cer_delta_pp"])) for k,label in TASKS.items()]
            out += [f"<details><summary>{NAMES[m]} 相对 {NAMES[c]} 的逐域配对差</summary>",table(["测试域","全对率差（pp）","CER 差（pp）"],rows),"</details>"]
    return out


def split_and_lengths(res):
    groups=res["full_gnt_versions"]
    rows=[]
    for v,g in sorted(groups.items()):
        assert sum(1 for m in METHODS if g[m]["images"]==g["greedy"]["images"])==5
        rows.append((v,num(g["greedy"]["images"]),*[pair(g[m]) for m in METHODS]))
    out=["### 单字与真实签名细分",
         "官方三个版本共 204 位书写者。逐条解析原始 GNT 文件，排除 1.2 中 135 条宽或高为零的记录，保留全部有效单字。多字预测和空输出均按原串计错。",
         table(["GNT 版本","有效图",*NAMES.values()],rows)]
    rows=[]
    for kind,g in sorted(res["msds_by_kind"].items()):
        rows.append((KINDS.get(kind,kind),g["greedy"]["images"],*[f"{g[m]['correct']} / {pc(g[m]['cer'])}" for m in METHODS]))
    out += [table(["MSDS 示例类型","图数",*[n+" 全对数 / CER" for n in NAMES.values()]], rows)]
    rows=[]
    for k,name in TASKS.items():
        counts=res["tasks"][k]["output_lengths"]
        for m in (res["historical_winner"],"progressive",winner(res,k)):
            if m==winner(res,k)=="progressive" and rows and rows[-1][0]==name and rows[-1][1]=="Progressive":
                continue
            t=counts[m]
            rows.append((name,"V3 "+NAMES[m[3:]] if m.startswith("v3_") else NAMES[m],
                         *[num(t[key]) for key in ("exact","empty","shorter","equal_length_wrong","longer")]))
    out += ["<details><summary>输出长度与错误类型</summary>",
            "五类互斥并覆盖所有输入。过长表示输出字符数大于参考，过短只统计非空输出。这些计数不能直接推断模型切开了某个具体偏旁。",
            table(["测试域","方法","整对","空串","非空较短","等长错字","较长"],rows),"</details>"]
    return out


def speed(lat,res):
    rows=[]
    for k,name in TASKS.items():
        g=lat["tasks"][k]
        rows.append([name,f"{g['samples']} × {g['repeats']}",
                     *[" / ".join(ms(g["methods"][m][metric]) for metric in ("mean_ms","p50_ms","p95_ms")) for m in METHODS],
                     len(g["batch_single_differences"])])
    return ["## 单图端到端时延",
            f"在 {lat['gpu']} 上，以图像标识的 SHA-256 排序预选每域最多 50 张。每个图和方法先预热一次，再按打乱顺序独立测量三次。计时从内存中的 PIL 图像开始，涵盖预处理、GPU 推理、搜索和返回候选，前后同步 CUDA。下表每格单位为 ms，依次为均值 / 中位数 / P95。批量吞吐、文件读取和网络传输采用不同的计时边界。",
            table(["域","图数 × 重复",*NAMES.values(),"单图/正式批量差异"],rows),"[逐次单图计时与样本清单](benchmark/latency.json)"]


def data():
    a=read(V4/"data/train_receipt.json"); geom=read(V4/"data/preprocessing_checks.json"); width=read(V4/"data/development_widths.json")
    assert a["observed_given_classes"]==a["given_repertoire"]==3880
    assert a["name_text_overlap_train_val"]==a["writer_overlap_train_val_or_test"]==0 and not a["test_labels_images_or_archives_read"]
    assert a["source_hashes"]["artifacts/sig_v4/priors_from_train.json"]==sha(V4/"priors_from_train.json")
    lines=read(V4/"test/line_geometry.json")
    assert lines["lock_sha256"]==sha(LOCK) and lines["counts"]["all"]==COUNTS["lines"]
    hist=list(zip(("V3","V4"),(lines["v3_ink_height_histogram"],lines["v4_ink_height_histogram"])))
    bins=sorted({int(h) for _,hh in hist for h in hh})
    changed=lines["severe_examples"]
    example="、".join(f"{Path(r['image']).stem}（墨迹高 {r['v3_ink_height']} → {r['v4_ink_height']} px，画布宽 {r['v3_canvas_width']} → {r['v4_canvas_width']} px）" for r in changed[:3])
    c=lines["counts"]
    q=a["prompt_diagnostics"]
    rows=[(r["label"]," × ".join(map(str,r["input_ink_wh"]))," × ".join(map(str,r["v3_ink_wh"])),
           " × ".join(map(str,r["v4_ink_wh"]))," × ".join(map(str,r["v4_canvas_wh"]))) for r in geom["cases"]]
    return ["## 预处理与姓名合成",
            "正常字词及正文按有效墨迹高度等比缩至 38 px，垂直居中于 48 px 白底，左右各留 10 px。仅在墨迹宽高比至少 3.2、至少 85% 有墨列仅含 1 段前景、有效连通域不超过 3 且墨迹宽不超过 168 px 时限制笔画放大。下表使用构造横画和从同一训练作者组装的字形，最后一列为白底画布尺寸（宽 × 高，px）。",
            table(["训练侧诊断","输入墨迹","V3 墨迹","V4 墨迹","V4 画布"],rows),
            f"遍历 {num(width['train']['n'])} 条训练和 {num(width['val']['n'])} 条验证正文后，最大自然画布宽分别为 {width['train']['max_px']} 和 {width['val']['max_px']} px，超过 3,200 px 的开发图共 {sum(x['over_3200_px'] for x in width.values())} 张。[几何回归用例](data/preprocessing_checks.json)　[开发集宽度](data/development_widths.json)",
            f"正式锁定后，逐像素比较 {num(c['all'])} 条 HWDB2 正文。{num(c['identical_pixels'])} 条的 V3/V4 完整灰度数组相同，{c['v3_shorter_ink']} 条旧版墨迹较矮。满足旧高 ≤25 px 且新高 ≥35 px 的共有 {c['v3_at_most_25px_v4_at_least_35px']} 条，示例为 {example}。这批已存储的 48 px 正文输入只在极少数样本触发错误缩小，正文总体识别差异还包含训练和解码的变更。[全部正式行诊断与逐像素比较](test/line_geometry.json)",
            table(["归一化",*[f"墨迹高 {n} px" for n in bins]],[(v,*[num(hh.get(str(n),0)) for n in bins]) for v,hh in hist]),
            f"训练签名域有 {num(a['rows'])} 张，含 {num(a['kinds']['name'])} 个多字姓名和 {num(a['kinds']['wide_single'])} 个宽单字对照。保留 V3 每行作者、姓氏、名长度和布局类别，重新生成名用字及同作者字形图。紧凑 / 正常 / 宽体各 {num(a['layouts']['compact'])} / {num(a['layouts']['normal'])} / {num(a['layouts']['wide'])} 张。正文、短语、随机字符和固定开放验证名单沿用既有划分。",
            f"人名位置使用 ChineseNames 2025.8 公开字符级汇总的男女计数之和。该表覆盖 1930–2008 年出生且 2008 年仍在册的汉族人口，包含 {num(a['weighted_given_source_classes'])} 个字符，和开放字表相交 {num(a['source_present_classes'])} 个。每位作者的可用字形内，以 20% 均匀抽样、80% 按 (公开次数 + 1)^0.70 抽样，并为每个开放字预留一次名位置。全部 {num(a['given_positions'])} 个名位置实际覆盖 {num(a['observed_given_classes'])} 字。有公开计数的字占 {a['source_present_v3_positions']/a['given_positions']:.1%} → {a['source_present_v4_positions']/a['given_positions']:.1%}。来源为 GPL-3，随实验保留出处、原始接口 SHA-256 和许可证。公开表未收录一个字，不能据此认定现实中无人使用。[数据作者与来源](https://psychbruce.github.io/ChineseNames/)　[完整用字频数](data/given_position_counts.json)",
            table(["名用字","公开计数","V3 训练名位置","V4 训练名位置"],[(c,num(q[c]["public_count"]) if q[c]["public_count"] else "未收录",q[c]["v3_given_positions"],q[c]["v4_given_positions"]) for c in ("鹏","鸭","鸠")]),
            f"核验全部 {num(a['pngs_checked'])} 张 PNG 与 {num(a['official_train_gnt_character_offsets_checked'])} 个官方训练 GNT 字形偏移和标签。训练/验证/官方 GNT 测试作者为 {a['writers']}/82/204，训练作者未与后二者重合。多字训练姓名和验证姓名整串交集为 0。合成阶段读取既定作者编号及训练字形。历史实验已经评过相同正式测试，任务也预先点名若干错误。本轮的先验、训练、调参和选模仅用公开聚合频率与训练/验证数据。[签名来源与隔离核验](data/train_receipt.json)"]


def training(sel):
    stages = (("3","stage3_e2e_transformer"),("4","stage4_hybrid_attn"))
    audit = read(V4/"protocol/training_verification.json")["stages"]
    warm = read(V4/"protocol/warmup_independent.json")
    rows=[]; epochs=[]; histories={}
    for st,folder in stages:
        root = V4/folder
        prop=read(root/"protocol.json")
        rel=read(root/"selection.json")
        hist=read(root/"history.json")
        histories[st]=hist
        assert len(hist)==rel["completed_epochs"]==(14 if st=="3" else 8)
        assert prop["head_l2"]==.005 and prop["distillation"]["weight"]==.04
        assert rel["checkpoint_sha256"]==sha(root/"model.pt")==audit[st]["checkpoint_sha256"]
        assert rel["selected_epoch"]==audit[st]["selected_epoch"]
        rows.append((st,f"{rel['selected_epoch']} / {rel['completed_epochs']}",pc(rel["selection_score"]),
                     num(rel["model_parameters"]),num(rel["optimizer_updates"]),num(rel["example_exposures"]),
                     f"{rel['train_seconds']/60:.1f}",f"{rel['validation_seconds']/60:.1f}",f"{rel['peak_gpu_allocated_bytes']/2**20:,.0f}" if rel["peak_gpu_allocated_bytes"] is not None else "未留存"))
        for e in hist:
            nll=e["validation"]["names"].get("attention_teacher_nll_per_token")
            epochs.append((st,e["epoch"],"★" if e["epoch"]==rel["selected_epoch"] else "可选" if e["eligible"] else "预热",
                           f"{e['train_ctc']:.3f}",f"{e['train_ce']:.3f}" if e["train_ce"] is not None else "—",
                           f"{nll:.3f}" if nll is not None else "—",pc(e["score"])))
    g=histories["4"]; at=audit["4"]["selected_epoch"]; nll=g[at-1]["validation"]["names"]["attention_teacher_nll_per_token"]
    assert 4<=at<=8 and 0<nll<1 and g[2]["ema_decoder_reset"]["raw_ema_max_abs_after"]==0
    assert warm["all_nondecoder_raw_and_ema_equal_to_stage3"] and warm["decoder_raw_ema_equal_after_reset"]
    assert sel["checkpoint_sha256"]==audit["4"]["checkpoint_sha256"]
    cand=read(V4/"protocol/candidate_selection.json")
    assert cand["constrained_minimum_epoch"]==at and cand["selected_candidate_state_bitwise_equal_to_release"]
    e0=cand["unconstrained_minimum_epoch"]
    free=cand["all_candidates"][str(e0)]

    rows2=[]
    for mode,state in sel["modes"].items():
        for m in METHODS:
            vals=state["val_metrics"][m]
            cols=[]
            for k in ("hwdb2","short","single","names"):
                cols.append(f"{pc(vals[k]['accuracy'])} / {pc(vals[k]['cer'])}" if k in vals else "—")
            rows2.append(("通用" if mode=="general" else "签名",NAMES[m],*cols,pc(state["objectives"][m]),"★" if state["winner_algorithm"]==m else ""))
    states=sel["modes"]
    params=sorted(set.union(*(set(v["parameters"]) for v in states.values())))
    coeff=[]
    for mode,label in (("general","通用"),("signature","签名")):
        w=states[mode]["parameters"]["lambda"]
        explanation="正式终排序关闭该注意力项" if w==0 else "正式终排序使用该注意力项"
        coeff.append(f"{label}模式 λ={w:g}，{explanation}")
    ties=[]
    for mode,label in (("general","通用"),("signature","签名")):
        state=states[mode]
        score=state["objectives"][state["winner_algorithm"]]
        same=[NAMES[m] for m in METHODS if state["objectives"][m]==score]
        if len(same)>1:
            ties.append(f"{label}模式有 {'、'.join(same)} 同为 {pc(score)}，按预先规定的算法顺序选 {NAMES[state['winner_algorithm']]}。")
    attention_text="".join(ties)+"。".join(coeff)+"。Best-of-16 也可由自回归或渐进过程提出短图候选，候选来源与最终排序中 λ 的取值分别记录。"

    recovery = read(V4/"protocol/recovery.json")
    assert recovery["stopped_before_any_completed_epoch"] and recovery["corrected_width"] >= 8 * recovery["training_only_diagnostic"]["required"]
    issue = recovery["training_only_diagnostic"]
    return ["## 训练与验证选模",
            f"初次运行在第一个完整轮次前遇到一条训练正文的 CTC 时间不足（第 {issue['step']} 步，可用 {issue['available']} 帧，最少需要 {issue['required']} 帧）。修正训练宽度桶约束后为该样本保留 {recovery['corrected_width']} px 的物理宽度，并从相同初始权重、种子和采样器重新开始，下表只统计完整的正式运行。[训练启动恢复记录](protocol/recovery.json)",
            "从旧 HWDB1+2 混合模型的编码器和分类头热启动。每轮 750 个更新，每批 48 张，正文 / 签名 / 短语 / 单字与短串为 16 / 10 / 8 / 14。三个 GNT 版本在该字符域每轮为 5,250 / 3,150 / 2,100。锚定分类头到旧权重的系数 0.005，温度 2 的教师 KL 系数 0.04，仅作用于参考长度为 1 的训练样本。各阶段实际暴露次数包含多轮复用。",
            "Stage 3 前两轮仅训练四层 Transformer，学习率 0.0003。第 3–14 轮解冻 PPLCNetV3 最后两阶段与 SVTR、Transformer、CTC 分类头，学习率依次为 0.00005 / 0.00025 / 0.00008。Stage 4 前三轮冻结视觉、编码器与 CTC 头，仅以 0.0005 预热因果解码器。第 4–8 轮联合更新视觉 / Transformer / 头 / 解码器，学习率为 0.00001 / 0.00005 / 0.00001 / 0.0002。只有正文、训练合成姓名和语料短语计入因果交叉熵，随机字符域计算 CTC。",
            f"第 3 轮结束将原始 decoder 全量复制至 EMA。{num(warm['frozen_state_tensors'])} 个冻结状态张量与 Stage 3 逐项相同，复制前 decoder 最大绝对差为 {warm['raw_ema_max_abs_before_reset']:.5f}，复制后为 0。Stage 4 在第 4–8 轮用整图 CTC Top-3 加 0.25 倍含 EOS 的平均注意力对数分进行四域验证，选中第 **{at}** 轮。其开放姓名 teacher-forced NLL 为 **{nll:.3f}**。该数值在已给定正确前缀下统计，无教师前缀的识别质量见正式测试。[预热参数独立比对](protocol/warmup_independent.json)　[全部轮次独立核验](protocol/training_verification.json)",
            f"第 {e0} 轮的四域错误最低（{pc(free['score'])}），姓名 NLL 为 {free['name_nll']:.3f}。在预先规定的 NLL < 1 条件下，满足要求的是第 {'、'.join(map(str,cand['qualified_epochs']))} 轮。训练过程中旁存第 4–8 轮的 EMA 权重。训练器首次导出触发 NLL 断言后，按预注册条件从已存档候选中选出第 {at} 轮，所选张量与发布权重逐一相同。Stage 4 完整训练时长和验证时长可由逐轮日志相加；阶段峰值显存未在终止前写盘。[五轮候选、SHA 与选择核验](protocol/candidate_selection.json)",
            table(["阶段","选中轮 / 总轮数","四域验证错误","模型参数","更新次数","样本暴露","训练分钟","验证分钟","峰值已分配显存 MiB"],rows),
            "<details><summary>逐轮训练与姓名验证</summary>",
            table(["阶段","轮次","状态","训练 CTC","语义域 CE","开放姓名 NLL","四域验证错误"],epochs),"</details>",
            "### 两种模式分别锁定的验证参数",
            "通用模式最小化正文 CER、短串 CER 和排版单字错误率的等权均值。签名模式单独最小化开放姓名整串错误率。先用 Beam 与 Best-of-8 的模式平均错误选择排序参数，再在固定排序参数下按 Progressive 验证错误选择切分组合参数。最终比较五种算法决定每个模式的部署默认值。",
            table(["模式",*params],[("通用" if mode=="general" else "签名",*[v["parameters"].get(k,"—") for k in params]) for mode,v in states.items()]),
            table(["模式","解码","正文全对 / CER","短串全对 / CER","单字全对 / CER","姓名全对 / CER","模式错误","选中"],rows2),
            attention_text,
            "[完整验证选择与冻结参数](decode/selection.json)　[正式测试锁](protocol/evaluation_lock.json)"]


def algorithms():
    checks=read(V4/"decode/consistency.json")
    pools=checks["n16_source_overlap"]
    return ["## 解码实现与适用范围",
            f"固定权重后，在 {checks['n']} 张开发图上比较独立单图、打乱批次与共享评测入口。Top-5 文本及分值的 {checks['checked_comparisons']} 项方法级对照中，首选或候选分不一致 {len(checks['suite_single_reversed_mismatches']) if isinstance(checks['suite_single_reversed_mismatches'],list) else checks['suite_single_reversed_mismatches']} 项。{pools['eligible_images']} 张满足短图候选条件，逐图获得两条自回归及两条渐进候选。相对同一候选池的视觉束，额外候选按来源计为自回归 {pools['ar_outside_view_beams']} 条、渐进 {pools['progressive_outside_view_beams']} 条；两个来源的独占计数不能直接解释最终正确率差。[候选来源、校准算式与输出一致性](decode/consistency.json)",
            "**Greedy** 只对标准视图逐帧取最大概率标签，折叠相邻重复并删除 blank。**Beam** 在标准视图做宽 12 的前缀束搜索，对至多 10 个候选重算精确 CTC，加上锁定的长度归一化、宽度惩罚、因果解码器均值分及模式先验。净墨迹宽度不超过 52 px 时，语言先验与长度奖励置零。",
            "**Progressive** 从整图 CTC 的 blank 峰、标签跳变与垂直密度谷值提议边界，合并距离小于 8 px 的候选，最多保留 8 个内部点。短图取能够完整连接首尾的 12–110 px 区间，对子图单独恢复对比度、按同一 48 px 画布归一，并分批并行识别。同一短图的可行区间在一次 GPU 批前向中完成。每个区间取精确单字 CTC 的前 6 个字符，逐层保留 8 个前缀。拼接时每段视觉对数分乘以该段净宽占比，完整路径的占比之和为 1，再结合边界质量、模式先验、整图因果前缀打分，终点加入整图精确 CTC 和含 EOS 的注意力均值分。长于 280 px 的行用整图帧段逐步扩展。满足高置信窄单字条件时使用快速路径。网页可查看逐步前缀和候选。",
            "**Best-of-8 / 16** 在六种几何视图寻找候选。每个精确 CTC 对数分乘以标准视图有效帧长与当前帧长之比，再以 0.34 / 0.12 / 0.16 / 0.14 / 0.12 / 0.12 在概率空间加权融合。N=8 采用多视图 Beam。N=16 在短图上还接入温度 0.85 采样、最多两条因果自回归候选和两条 Progressive 候选。各候选去重后用同一验证冻结的排序器比较。不同候选来源可以产生同一字符串，候选数是上限。",
            "推理时名用字按公开次数加 0.5 后取平方根，除以词表内的平均值，再以 25% 均匀量与 75% 频率量平滑。相对对数分截断在 [−2, 3] 后加上 0.15 的基础项，未列入公开表的字符保留有限分值。该推理分在含语言先验的模式按实际验证系数加权。训练时的 0.70 次幂抽样与推理排序分分别定义。"]


def examples(res,cases):
    old=res["historical_winner"]
    orders=("金兴","方凡","来新书","毛之望月","张鹏")
    selected=[]
    for k in ("names","msds"):
        sample=[r for r in cases[k] if r["text"] in orders]
        for r in sorted(sample,key=lambda v:(orders.index(v["text"]),v["image"])):
            v3,v4=r["geometry"]["v3"],r["geometry"]["v4"]
            selected.append((Path(r["image"]).stem,r["text"],f"{v3['ink_wh'][0]}×{v3['ink_wh'][1]} → {v4['ink_wh'][0]}×{v4['ink_wh'][1]}",
                             display(r[old]),display(r["progressive"]),display(r["best_of_16"]),
                             "全对" if r[winner(res,k)]==r["text"] else "错"))
    probe_words=("金兴","方凡","来新书","毛之望月")
    references={v["text"]:v for v in cases["names"] if v["text"] in probe_words}
    distinct=sum(r["geometry"]["v4"]["ink_wh"]!=r["geometry"]["v3"]["ink_wh"] for r in references.values())
    exact_px=sum(r["geometry"]["all_pixels_equal"] for r in references.values())
    heights=sorted(set(r["geometry"]["v3"]["ink_wh"][1] for r in references.values()))
    detail=[]
    for word in probe_words:
        row=references[word]
        detail.append(f"“{word}”在 V3 默认、V4 Progressive、V4 签名默认下依次为“{display(row[old])}”“{display(row['progressive'])}”“{display(row[winner(res,'names')])}”")

    out=["## 预先指出的错误与 58 张逐图对照",
         f"独立重跑附件点名的四张正式 PNG，V3 与 V4 的墨迹宽高发生变化的是 {distinct}/{len(references)} 张，完整灰度数组逐像素相同的是 {exact_px}/{len(references)} 张。开发侧粗笔图可以复现旧规则误缩。这四张正式图实测 V3 墨迹高度只出现 {'、'.join(map(str,heights))} px，归因需以实际输入为准。",
         "。".join(detail)+"。",
         "下表按任务中预先给出的 5 个参考姓名筛选，列出全部同名样例。尺寸来自将正式样例分别送入冻结的 V3 与 V4 预处理后测量的墨迹宽×高。几何是否恢复、整串是否认对分别核对，单例的预测改变不能证明某个评分项独立起作用。",
         table(["样例 ID","参考","V3 → V4 墨迹 px","V3 发布","V4 Progressive","V4 Best-of-16","V4 默认"],selected)]
    for k,name in (("names","41 张 HWDB2 正文拼接姓名"),("msds","17 张 MSDS 公开图")):
        rr=cases[k];m=winner(res,k)
        fixed=sum(r[old]!=r["text"] and r[m]==r["text"] for r in rr)
        regressed=sum(r[old]==r["text"] and r[m]!=r["text"] for r in rr)
        wrong=sum(r[old]!=r["text"] and r[m]!=r["text"] for r in rr)
        correct=len(rr)-fixed-regressed-wrong
        rows=[]
        for r in rr:
            st="修复" if r[old]!=r["text"] and r[m]==r["text"] else "回退" if r[old]==r["text"] and r[m]!=r["text"] else "均正确" if r[m]==r["text"] else "均错误"
            rows.append((Path(r["image"]).stem, KINDS.get(r.get("kind") or "unspecified",r.get("kind")) if k=="msds" else r["writer"],
                         r["text"],display(r[old]),*[display(r[t]) for t in METHODS],st))
        out += ["### "+name,
                f"由 V3 默认算法变为 V4 已锁定的 {NAMES[m]}，{fixed} 张由错转对、{regressed} 张由对转错，{correct} 张均正确、{wrong} 张均错误。",
                table(["图像标识","类型" if k=="msds" else "作者","参考","V3 默认",*NAMES.values(),"默认变化"],rows)]
    out.append("MSDS 包含公开论文及补充材料图例。参考文字采用既有人工转写，Genuine 与熟练摹仿都按写出的参考姓名计算转写指标。本实验不预测签名者身份，也不检验签名真伪。历史与 V4 的九份输出、来源路径及墨迹尺寸均保存在[逐图机器可读表](test/signature_cases.json)。")
    return out


def deploy(web,lat,lock):
    rows=[]
    for k in ("names","msds"):
        for m in METHODS:
            w=web["tasks"][k][m]
            rows.append((TASKS[k],NAMES[m],w["n"],w["correct"],w["mismatches"]))
    total=sum(d["mismatches"] for g in web["tasks"].values() for d in g.values())
    diffs=sum(len(g["batch_single_differences"]) for g in lat["tasks"].values())
    texts=["## 网页核对与复现",
           f"正式 HTTP 逐张上传 58 张图、每图运行五种方法，共 290 次。单图网页和正式共享批量之间出现 {total} 项首选差异。单图时延基准预热轮另核对每个计时样本，出现 {diffs} 项差异。网页展示前三个候选及分数，CLI 和 API 可返回前五。Progressive 可输出前缀演化轨迹。[真实 HTTP 请求回执](deployment/web.json)",
           table(["域","解码","请求数","参考全对数","与正式批量差异"],rows)]
    browser=read(V4/"deployment/browser_check.json")
    screenshot=V4/"deployment/browser_progressive.png"
    assert browser["status"]=="passed" and browser["verified_requests"]==5
    assert browser["provenance"]["checkpoint_sha256"]==lock["checkpoint_sha256"]
    assert browser["provenance"]["selection_sha256"]==lock["selection_sha256"]
    assert screenshot.is_file() and sha(screenshot)==browser["screenshot"]["sha256"]
    reference=browser["provenance"]["row"]["text"]
    texts+=[f"真实 Chrome 浏览器通过 SSH 转发连接 PC 的 CPU 后端，对预选的验证姓名“{reference}”分别切换贪心、束搜索、渐进搜索及两种候选数，验证通过 {browser['verified_requests']} 项请求。可在截图中核对 Progressive 的前缀轨迹。[浏览器操作回执](deployment/browser_check.json)　[Progressive 网页截图](deployment/browser_progressive.png)"]
    b=V4/"deployment/browser.json"
    if b.is_file():
        rec=read(b)
        if (b.parent/"browser.mp4").is_file() and (b.parent/"browser.png").is_file():
            for key,ext in (("sha256_video","mp4"),("sha256_screenshot","png")):
                if key in rec: assert rec[key]==sha(b.with_suffix("."+ext))
            texts+=["[实际浏览器操作录像](deployment/browser.mp4)　[网页截图](deployment/browser.png)　[录屏元数据](deployment/browser.json)"]
    texts += [f"完整正式测试锁 SHA-256 为 `{sha(LOCK)}`，同一份 V4 权重 SHA-256 为 `{lock['checkpoint_sha256']}`。源码与权重可由交付的 Git bundle 恢复。公开原始样本与旧实验路径由 PC 的数据目录提供。离线识别单张图只需发布模型、解码先验、依赖和一张用户图片。",
              "在项目根目录的独立复现实验副本使用以下命令。预热张量核验须在第 3 轮结束、保存下一轮前抓取，因此在启动两阶段训练前先另开终端执行 `.venv/bin/python scripts/verify_sig_v4_training.py capture-warmup`。另开一个终端，在 Stage 4 开始前运行 `.venv/bin/python scripts/record_sig_v4_candidates.py capture` 保存每个联合训练轮的真实 EMA。如训练器在第 8 轮后因无约束最低轮未过 NLL 门槛终止，先运行下列 reconcile 命令按预注册门槛从完整候选中导出。训练和正式调参均需 GPU。",
              """```bash
.venv/bin/python scripts/sig_v4_protocol.py
.venv/bin/python scripts/check_sig_v4_geometry.py
.venv/bin/python scripts/build_sig_v4_data.py --workers 12
.venv/bin/python scripts/check_sig_v4_development_widths.py
.venv/bin/python train_sig_v4.py --stage both
.venv/bin/python scripts/record_sig_v4_candidates.py reconcile
.venv/bin/python scripts/verify_sig_v4_training.py audit
.venv/bin/python scripts/tune_sig_v4_decode.py --checkpoint artifacts/sig_v4/stage4_hybrid_attn/model.pt
.venv/bin/python scripts/check_sig_v4_suite.py
.venv/bin/python scripts/lock_sig_v4.py
.venv/bin/python scripts/eval_sig_v4.py
.venv/bin/python scripts/summarize_sig_v4.py
.venv/bin/python scripts/summarize_sig_v4_geometry.py
.venv/bin/python scripts/bench_sig_v4.py
.venv/bin/python scripts/check_sig_v4_web.py
.venv/bin/python scripts/write_sig_v4_report.py
```""",
              "在新目录克隆 `git clone signature-ocr-sig-v4.bundle signature-ocr` 后，可用 `.venv/bin/python infer.py 图像.png --checkpoint best_v4 --mode signature --decode progressive` 识别一张图。切换 `greedy`、`beam` 或 `best_of_n` 可比较其他方法。要复核所有两两配对的点估计及区间，请查看[完整统计 JSON](test/summary.json)。",
              "本实验进行一次训练并用固定组验证集选择超参数。区间衡量当前权重对这批书写者的抽样不确定性，未包含重新训练的随机性。多次使用同一组公开测试会限制新颖性。上游预训练样本的逐图清单未知，真实签名图例规模和人名范围均有限。"]
    return texts


def main():
    lock,res,cases,lat,web,sel=validate_inputs()
    chart=V4/"test/decoders.png"
    plot(chart,res,lat,NAMES)
    blocks=top(res,lat)+comparisons(res)+split_and_lengths(res)+speed(lat,res)+data()+training(sel)+algorithms()+examples(res,cases)+deploy(web,lat,lock)
    text="\n\n".join(blocks)+"\n"
    for url in re.findall(r"\]\(([^)]+)\)", text):
        if not url.startswith(("https://","http://")):
            assert (V4/url).is_file(),url
    dest=V4/"ABLATION_SUMMARY.md"
    temp=dest.with_suffix(".md.tmp")
    temp.write_text(text,encoding="utf-8")
    temp.replace(dest)
    print(dest,sha(dest),flush=True)


if __name__=="__main__":
    main()
