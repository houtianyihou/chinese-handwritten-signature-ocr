"""Regenerate the course report's numbers, figures and pictured cases on SSH PC.

From the project root use .venv/bin/python report/build_final_assets.py.
The encoder is loaded on CPU solely to count distinct named parameters.
"""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
V4 = "artifacts/sig_v4"
V41 = "artifacts/sig_v4_1"
TASKS = ("lines", "short", "single", "full_gnt", "names", "msds")
TASK_EN = ("HWDB2 lines", "HWDB1 strings", "HWDB1 sampled chars", "HWDB1 full GNT", "Composed names", "MSDS figures")
TASK_CN = ("正文", "短串", "排版单字", "原始单字", "拼接姓名", "公开签名")
METHODS = ("greedy", "beam", "progressive", "best_of_8", "best_of_16")
LABELS = dict(zip(METHODS, ("Greedy", "Beam", "Progressive", "Best-8", "Best-16")))
COLORS = ("#566977", "#54828A", "#A74F29", "#077A72", "#394E86")
OTH = ("#057E79", "#BA5529", "#394E86")
SHA = {}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(path):
    p = ROOT / path
    SHA[str(path)] = sha(p)
    return p


def read(path):
    return json.loads(source(path).read_bytes())


def esc(value):
    codes = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&", "%": r"\%",
             "#": r"\#", "_": r"\_", "$": r"\$", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    return "".join(codes.get(c, c) for c in str(value))


def row(items):
    return " & ".join(str(x) for x in items) + r" \\"


def out_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def save_commands(dest, commands):
    lines = ["% Generated from experimental records by build_final_assets.py."]
    lines += [r"\newcommand{"+chr(92)+k+"}{"+str(v)+"}" for k,v in commands.items()]
    dest.write_text("\n".join(lines)+"\n")


def plots_style():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.labelcolor":"#314956", "xtick.color":"#34434C",
                         "ytick.color":"#34434C", "axes.edgecolor":"#9DADAD", "pdf.fonttype":42})


def save_plot(fig,path):
    fig.savefig(path,bbox_inches="tight",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def convergence(figdir, h3, h4):
    fig, axs = plt.subplots(1, 3, figsize=(8.5, 2.5), layout="constrained")
    x3 = [r["epoch"] for r in h3]
    x4 = [r["epoch"] for r in h4]
    axs[0].plot(x3,[r["train_ctc"] for r in h3],".-",color=OTH[0],label="S3 CTC")
    axs[0].plot(x4,[r["train_ce"] for r in h4],".-",color=OTH[1],label="S4 train CE")
    axs[0].set_title("Training losses");axs[0].set_ylabel("loss")
    axs[1].plot(x3,[100*r["score"] for r in h3],".-",color=OTH[0],label="S3 greedy")
    axs[1].plot(x4[:3],[100*r["score"] for r in h4[:3]],"o:",ms=3,color="#909999",label="S4 warm-up")
    axs[1].plot(x4[3:],[100*r["score"] for r in h4[3:]],".-",color=OTH[1],label="S4 rerank")
    axs[1].set_title("Four-domain validation");axs[1].set_ylabel("error (%)")
    y=[r["attention_nll_tiebreak"] for r in h4]
    axs[2].plot(x4,y,".-",color=OTH[1],label="S4 names NLL")
    axs[2].axhline(1,ls="--",lw=.9,color="#65717B",label="selection gate")
    selected=min((r for r in h4[3:] if r["attention_nll_tiebreak"]<1),key=lambda r:(r["score"],r["attention_nll_tiebreak"],r["epoch"]))
    axs[2].scatter([selected["epoch"]],[selected["attention_nll_tiebreak"]],s=58,facecolor="none",edgecolor=OTH[2],zorder=3)
    axs[2].set_title("Open-name validation");axs[2].set_ylabel("NLL / token")
    for ax in axs:
        ax.set_xlabel("epoch within stage");ax.grid(axis="y",alpha=.2);ax.legend(fontsize=7,frameon=False)
    save_plot(fig,figdir/"convergence.pdf")


def static_assets(out):
    from sig_model_v4 import load_v4
    m, chars, _ = load_v4(source(V4+"/stage4_hybrid_attn/model.pt"), "cpu")
    s3=read(V4+"/stage3_e2e_transformer/selection.json")
    s4=read(V4+"/stage4_hybrid_attn/selection.json")
    assert s4["checkpoint_sha256"]==SHA[V4+"/stage4_hybrid_attn/model.pt"]
    h3=read(V4+"/stage3_e2e_transformer/history.json");h4=read(V4+"/stage4_hybrid_attn/history.json")
    cand=read(V4+"/protocol/candidate_selection.json")
    d1=read("results/hwdb1/stats.json");d2=read("results/data/stats.json")
    prep=read(V4+"/data/train_receipt.json")
    phr=read("artifacts/sig_v3/data/train_receipt.json")
    source("sig_model_v2.py");source("sig_model_v3.py");source("sig_model_v4.py")
    seen=set(); components=Counter()
    for name,param in m.named_parameters():
        assert id(param) not in seen
        seen.add(id(param))
        if name.startswith("base.model."): k="PPLCNetV3 融合视觉主干"
        elif name.startswith("base.head.encoder."): k="SVTR 行特征编码"
        elif name.startswith("base.head.head."): k="共享 CTC 分类矩阵与偏置"
        elif name.startswith("mixed_"): k="旧混合 Transformer 与残差投影"
        elif name.startswith("blocks."): k="四个局部与全局编码块"
        elif name.startswith(("up_proj.","down_proj.","final_norm.")): k="升降维投影与末层归一化"
        elif name.startswith("decoder."): k="双层因果解码器及其专用参数"
        else: raise ValueError("Unclassified parameter "+name)
        components[k]+=param.numel()
    assert sum(components.values())==s4["model_parameters"] and len(chars)==18385
    assert s3["model_parameters"]+components["双层因果解码器及其专用参数"]==sum(components.values())
    assert len(h3)==14 and len(h4)==8
    counts={k:d1["split_stats"][k]["all_records"] for k in ("train","val","test")}
    v=prep["writer_split_counts"]
    def pretty(x):return f"{x:,}"
    def drow(split,label):
        return row([label,pretty(v[split]),pretty(counts[split]),pretty(d2["splits"][split]["writers"]),pretty(d2["splits"][split]["lines"])])
    commands={
        "SourceSplitRows":"\n".join(drow(k,t) for k,t in [("train","训练"),("val","验证"),("test","官方测试")]),
        "GntTotal":pretty(sum(counts.values())), "LineTotal":pretty(sum(g["lines"] for g in d2["splits"].values())),
        "UnknownLineChars":pretty(d2["splits"]["test"]["unknown_code_characters"]),
        "UnknownLineRows":pretty(d2["splits"]["test"]["unknown_code_lines"]),
        "ParameterRows":"\n".join(row([k,pretty(v)]) for k,v in components.items()),
        "ParamTotal":pretty(sum(components.values())),"NumClasses":pretty(len(chars)),
        "NameCount":pretty(prep["kinds"]["name"]),"WideSingles":pretty(prep["kinds"]["wide_single"]),
        "GivenCount":pretty(prep["observed_given_classes"]),"NameUnique":pretty(prep["distinct_train_name_strings"]),
        "PhraseCount":pretty(phr["train_phrases"]["rows"]),"CharMixCount":pretty(phr["train_chars_and_shorts"]["rows"]),
        "StageThreeEpoch":s3["selected_epoch"],"StageFourEpoch":s4["selected_epoch"],
        "WarmScore":f"{100*s3['selection_score']:.2f}","JointScore":f"{100*s4['selection_score']:.2f}",
        "JointNLL":f"{s4['selected_validation']['names']['attention_teacher_nll_per_token']:.4f}",
        "StageThreeSeconds":f"{s3['stage_wall_seconds']:.1f}","StageFourSeconds":f"{sum(r['elapsed_seconds'] for r in h4):.1f}",
        "UngatedEpoch":cand["unconstrained_minimum_epoch"],
        "UngatedNLL":f"{h4[cand['unconstrained_minimum_epoch']-1]['attention_nll_tiebreak']:.3f}",
        "StageThreeTrainable":pretty(h3[0]["trainable_parameters"]),
        "StageFourTrainable":pretty(h4[-1]["trainable_parameters"]),
        "StageWarmTrainable":pretty(h4[0]["trainable_parameters"]),
    }
    specs=[("normal","正常字距"),("compact","负字距与游丝"),("wide","宽体排版")]
    samples={}
    manifest=source(prep["train_manifest"])
    with manifest.open() as f:
        for line in f:
            r=json.loads(line);layout=r["layout"]
            if r["kind"]!="name" or layout in samples or layout not in dict(specs):continue
            if layout=="compact" and not r["bridges"]:continue
            samples[layout]=r
            if len(samples)==3:break
    assert len(samples)==3
    examples=[]
    for layout,caption in specs:
        r=samples[layout]
        raw=source(r["image"])
        basename="train_"+layout+".png"
        with Image.open(raw) as im:im.convert("L").save(out/"figures"/basename)
        examples.append(r"\trainexample{"+basename+"}{"+caption+"}{"+esc(r["text"])+"}")
    commands["NameRenderExamples"]=r"\hfill ".join(examples)
    convergence(out/"figures",h3,h4)
    save_commands(out/"final_training.tex",commands)
    out_json(out/"final_training_sources.json",{"input_sha256":SHA.copy(),"pictured_training_rows":samples,"distinct_parameter_counts":components,
                                              "total_model_parameters":sum(components.values()),"includes_buffers":False})


def comparison_plots(figdir,summary,timing):
    fig,axgrid=plt.subplots(2,3,figsize=(8.5,4.35),layout="constrained")
    for ax,task,title in zip(axgrid.flat,TASKS,TASK_EN,strict=True):
        for n,method in enumerate(METHODS):
            q=summary["tasks"][task]["models"][method]
            delta,low,hi=q["paired_vs"]["greedy"]["exact_delta_pp"]
            ax.plot([low,hi],[n,n],color=COLORS[n],lw=2)
            ax.scatter([delta],[n],color=COLORS[n],s=17,zorder=3)
        ax.set_yticks(range(5),[LABELS[m] for m in METHODS],fontsize=7)
        ax.set_ylim(4.7,-.7);ax.axvline(0,color="#536676",ls=":",lw=.9);ax.grid(axis="x",alpha=.15)
        ax.set_title(title,loc="left",fontsize=10);ax.set_xlabel("Exact match difference (pp)",fontsize=8)
        ax.tick_params(axis="y",length=0);ax.spines["left"].set_visible(False)
    save_plot(fig,figdir/"accuracy_ci.pdf")
    fig,axgrid=plt.subplots(2,3,figsize=(8.5,4.35),layout="constrained")
    for ax,task,title in zip(axgrid.flat,TASKS,TASK_EN,strict=True):
        methods=timing["tasks"][task]["methods"]
        for n,method in enumerate(METHODS):
            r=methods[method];p50,p95=r["p50_ms"],r["p95_ms"]
            assert 0<p50<=p95
            ax.plot([p50,p95],[n,n],color=COLORS[n],lw=2)
            ax.scatter([p50],[n],color=COLORS[n],s=15,zorder=3)
            ax.scatter([p95],[n],marker="|",s=45,color=COLORS[n])
        ax.set_yticks(range(5),[LABELS[m] for m in METHODS],fontsize=7)
        ax.set_ylim(4.7,-.7);ax.set_xlim(left=0);ax.set_title(title,loc="left",fontsize=10)
        ax.set_xlabel("Latency in ms (P50 to P95)",fontsize=8);ax.grid(axis="x",alpha=.15)
        ax.tick_params(axis="y",length=0);ax.spines["left"].set_visible(False)
    save_plot(fig,figdir/"latency.pdf")

RADICALS=set("亻氵纟讠饣扌忄犭钅礻衤彳阝冫宀疒艹辶攵刂灬牜糹亠")
def select_cases(groups, winner):
    """Show real successes and residual errors; each priority and fallback describes its actual predicate."""
    all_rows=[(task,r) for task in ("names","msds") for r in groups[task]]
    ordered=sorted(all_rows,key=lambda x:x[1]["image"])
    picked=[];used=set()
    def choose(options):
        for label,predicate in options:
            for task,r in ordered:
                if r["image"] not in used and predicate(task,r):
                    picked.append((label,task,r));used.add(r["image"]);return
        raise ValueError("Could not assemble distinct original image examples")
    choose([
      ("旧渐进多读并输出部首字形",lambda t,r:len(r["v4_progressive"])>len(r["text"]) and any(c in RADICALS for c in r["v4_progressive"]) and r["progressive"]==r["text"]),
      ("渐进式拆字得到纠正",lambda t,r:len(r["v4_progressive"])>len(r["text"]) and r["progressive"]==r["text"]),
      ("同图渐进预测改变",lambda t,r:r["v4_progressive"]!=r["progressive"] and r["progressive"]==r["text"]),
      ("渐进式复原全文",lambda t,r:r["greedy"]!=r["text"] and r["progressive"]==r["text"]),
      ("渐进式整名全对",lambda t,r:r["progressive"]==r["text"])])
    choose([
      ("拼接姓名的首字纠错",lambda t,r:t=="names" and r["v4_best_of_8"]!=r["text"] and r[winner]==r["text"] and r["v4_best_of_8"][1:]==r["text"][1:]),
      ("较短转写得到补全",lambda t,r:len(r["greedy"])<len(r["text"]) and r[winner]==r["text"]),
      ("Beam 读错，发布方法读对",lambda t,r:r["beam"]!=r["text"] and r[winner]==r["text"]),
      ("同一图的两种读法",lambda t,r:r["beam"]!=r["progressive"]),
      ("拼接姓名实例",lambda t,r:t=="names")])
    choose([
      ("论文真签的实际转写",lambda t,r:t=="msds" and r["kind"]=="genuine" and r[winner]==r["text"] and r["greedy"]!=r["text"]),
      ("论文真签的实际转写",lambda t,r:t=="msds" and r["kind"]=="genuine"),
    ])
    choose([
      ("发布方法仍读错的真签",lambda t,r:t=="msds" and r["kind"]=="genuine" and r[winner]!=r["text"]),
      ("发布方法仍读错的签名",lambda t,r:t=="msds" and r[winner]!=r["text"]),
      ("发布方法仍读错的拼接姓名",lambda t,r:t=="names" and r[winner]!=r["text"]),
      ("另一个书写者的字形",lambda t,r:t=="names")])
    return picked


def case_assets(out, groups, winner, decisions):
    evidence=[]
    tex=[]
    for n,(label,task,r) in enumerate(select_cases(groups,winner),1):
        raw=source(r["image"])
        name=f"case{n}.png"
        with Image.open(raw) as im:
            im=ImageOps.exif_transpose(im).convert("L")
            arr=np.asarray(im)
            yy,xx=np.where(arr < 195)
            if len(yy):
                im=im.crop((max(0,int(xx.min())-4),max(0,int(yy.min())-4),
                            min(im.width,int(xx.max())+5),min(im.height,int(yy.max())+5)))
            im.thumbnail((560,155),Image.Resampling.LANCZOS)
            im=ImageOps.expand(im,border=(6,4),fill=255)
            im.save(out/"figures"/name)
        origin=("HWDB2 拼接姓名，作者 "+r["writer"]) if task=="names" else {"genuine":"MSDS 论文真签","skilled_forgery":"MSDS 论文熟练摹仿","unspecified":"MSDS 官方采集界面"}.get(r["kind"],"MSDS 官方图例")
        evidence.append({"panel":n,"caption":label,"input":r["image"],"input_sha256":SHA[r["image"]],
                         "reference":r["text"],"source":origin,"crop_sha256":sha(out/"figures"/name),
                         "historical_progressive":r["v4_progressive"],"historical_published":r["v4_best_of_8"],"greedy":r["greedy"],"progressive":r["progressive"],
                         "winner":winner,"chosen_prediction":r[winner]})
        preds=lambda k:esc(r[k]) if r[k] else "（空串）"
        tex.append(r"\casepanel{"+name+"}{"+esc(label)+"}{"+esc(origin)+"}{"+preds("text")+"}{"+preds("greedy")+"}{"+
                   preds("v4_progressive")+"}{"+preds("progressive")+"}{"+preds("v4_best_of_8")+"}{"+preds(winner)+"}")
    by_image={r["image"]:r["decoders"] for task in ("names","msds") for r in decisions[task]}
    observed=by_image[evidence[0]["input"]]["progressive"]
    assert observed["text"]==evidence[0]["progressive"]
    steps=observed.get("trace",[])
    if steps:
        prefix="；".join(f"第 {k['step']} 步为"+"、".join(esc(p) for p in k['prefixes'][:3]) for k in steps[:2])
        example="第一幅图的渐进轨迹中，"+prefix+"。完整路径再以全图证据重排，输出“"+esc(observed["text"])+"”。"
    else:
        example="第一幅图无逐步前缀记录，保存的完整图像预测为“"+esc(observed["text"])+"”。"
    for e in evidence:e["replayed_decoders"]=by_image[e["input"]]
    out_json(out/"figures/case_provenance.json",evidence)
    return "\n".join(tex),example


def validation_bridge(out):
    import torch
    from sig_decoders_v4_1 import load_decoder,decode_suite_prepared
    from sig_preprocess_v4 import prepare_image_v4
    manifest=source("data/sig_v3/val_names.jsonl")
    with manifest.open() as f:
        r=next(r for r in map(json.loads,f) if r["split"]=="val" and r["layout"]=="compact" and r["bridges"]>0 and min(r["gaps"])<0)
    raw=source(r["image"])
    selection=read(V41+"/decode/selection.json")
    torch.set_num_threads(2)
    model=load_decoder(ROOT/V4/"stage4_hybrid_attn/model.pt",device="cpu")
    with Image.open(raw) as image:
        image.convert("L").save(out/"figures/val_bridge.png")
        pixels=prepare_image_v4(image)
    with torch.inference_mode():
        results=decode_suite_prepared(model,[pixels],mode="signature",batch_size=1,top_k=3)
    texts={k:v[0]["text"] for k,v in results.items()}
    assert set(texts)==set(METHODS)
    out_json(out/"figures/val_bridge_provenance.json",{"selection_sha256":SHA[V41+"/decode/selection.json"],
             "device":"CPU","split":"validation","source_sha256":sha(raw),"manifest_sha256":sha(manifest),"row":r,
             "rule":"first development manifest row with compact geometry, negative gap and nonzero generated bridge count",
             "predictions":texts,"decisions":{k:v[0] for k,v in results.items()}})
    render=lambda text:esc(text) if text else "（空串）"
    return ("作者 "+esc(r["writer"])+"，参考“"+render(r["text"])+"”。生成记录含 "+str(r["bridges"])+" 处跨字游丝，字距为 "+
            "、".join(str(n) for n in r["gaps"])+" 像素。CPU 实测：Greedy“"+render(texts["greedy"])+"”，渐进“"+
            render(texts["progressive"])+"”，发布方法“"+render(texts[selection["modes"]["signature"]["winner_algorithm"]])+"”。")


def result_assets(out):
    history2=read("artifacts/sig_v2/stage5_test/summary.json")
    history3=read("artifacts/sig_v3/test/summary.json")
    previous=read(V4+"/test/summary.json")
    current=read(V41+"/test/summary.json")
    selection=read(V41+"/decode/selection.json")
    timing=read(V41+"/benchmark/latency.json")
    groups=read(V41+"/test/signature_cases.json")
    decisions=read(V41+"/test/signature_decisions.json")
    original_lock=read(V4+"/stage4_hybrid_attn/selection.json")
    assert selection["checkpoint_sha256"]==original_lock["checkpoint_sha256"]
    lock_path=V41+"/protocol/evaluation_lock.json"
    lock=read(lock_path)
    assert timing["lock_sha256"]==current["lock_sha256"]==decisions["lock_sha256"]==SHA[lock_path]
    assert SHA[V41+"/decode/selection.json"]==lock["selection_sha256"] and selection["official"]
    winners=current["winners"]
    def winner(task,versions=winners):return versions["signature" if task in ("names","msds") else "general"]
    models=lambda s,t:s["tasks"][t]["models"]
    def metric(t,m):
        return 100*(m["cer"] if t=="lines" else m["exact_rate"])
    label=lambda key:LABELS[key]
    def history_row(name,which):
        return row([name]+[f"{metric(t,which(t)):.2f}" for t in TASKS])
    hx=[history_row(name,lambda t,k=k:history2[t][k]) for name,k in [
         ("公开预训练","pretrained"),("HWDB2 正文适配","hwdb2"),("旧 HWDB1+2 混合","mixed"),
         ("V2 前缀 Beam","stage1"),("V2 端到端编码","stage3"),("V2 联合重排","stage4")]]
    hx.extend([history_row("V3 已发布",lambda t:models(history3,t)[history3["winner"]]),
               history_row("V4 已发布",lambda t:models(previous,t)[winner(t,previous["winners"])]),
               history_row(r"\textbf{V4.1 已发布}",lambda t:models(current,t)[winner(t)])])
    quality=[];paired=[];time_table=[];err_intervals=[];resolved=[];ambiguous=[];method_ci=[]
    for t,title,expected in zip(TASKS,TASK_CN,(10449,2700,2700,776523,41,17),strict=True):
        ms=models(current,t);algorithm=winner(t);r=ms[algorithm]
        assert r["images"]==expected
        assert all((x["images"],x["chars"])==(r["images"],r["chars"]) for x in ms.values())
        assert all(abs(x["cer"]-x["edits"]/x["chars"])<1e-10 and abs(x["exact_rate"]-x["correct"]/x["images"])<1e-10 for x in ms.values())
        hist_key="v4_"+winner(t,previous["winners"])
        old=models(previous,t)[winner(t,previous["winners"])]
        assert [ms[hist_key][k] for k in ["correct","edits","images","chars"]]==[old[k] for k in ["correct","edits","images","chars"]]
        quality.append(row([title,f"{r['images']:,}"]+[f"{100*ms[m]['exact_rate']:.2f}/{100*ms[m]['cer']:.2f}" for m in METHODS]))
        delta=r["paired_vs"][hist_key]
        low,hi=delta["exact_delta_pp"][1:]
        if low>0: resolved.append(title+"提高")
        elif hi<0: resolved.append(title+"降低")
        else: ambiguous.append(title)
        def fmt_ci(vec):return f"{vec[0]:+.2f} [{vec[1]:+.2f}, {vec[2]:+.2f}]"
        cluster=current["tasks"][t]["clusters"]
        paired.append(row([title,f"{cluster}",str(r['correct']),str(r['edits']),fmt_ci(delta['exact_delta_pp']),fmt_ci(delta['cer_delta_pp'])]))
        err_intervals.append(row([title,f"{r['correct']:,}/{r['images']:,}",f"{r['exact95_pct'][0]:.2f}--{r['exact95_pct'][1]:.2f}",
                                  f"{r['edits']:,}/{r['chars']:,}",f"{r['cer95_pct'][0]:.2f}--{r['cer95_pct'][1]:.2f}"]))
        lat=timing["tasks"][t]["methods"]
        time_table.append(row([title,str(lat["greedy"]["n"])]+[f"{lat[m]['p50_ms']:.1f}/{lat[m]['p95_ms']:.1f}" for m in METHODS]))
        for idx,method in enumerate(METHODS):
            v=ms[method]
            def absolute(point,interval):return f"{100*point:.2f} [{interval[0]:.2f}, {interval[1]:.2f}]"
            if idx==0 and t!=TASKS[0]:method_ci.append(r"\midrule")
            method_ci.append(row([title if not idx else "",LABELS[method],absolute(v["exact_rate"],v["exact95_pct"]),
                                  absolute(v["cer"],v["cer95_pct"]),fmt_ci(v["paired_vs"]["greedy"]["cer_delta_pp"])]))
    comparison_plots(out/"figures",current,timing)
    for key,n in [("names",41),("msds",17)]:
        assert len(groups[key])==n
    sig=winner("names")
    def correct_rows(rows,k):return sum(r[k]==r["text"] for r in rows)
    msds=groups["msds"]
    sub=[]; subtype_rows=[]; changes=[]
    for kind,title in [("genuine","论文真签"),("skilled_forgery","论文熟练摹仿"),("unspecified","官方界面")]:
        rows=[r for r in msds if (r["kind"] or "unspecified")==kind]
        assert len(rows)==(1 if kind=="unspecified" else 8)
        sub.append(title+f" {correct_rows(rows,sig)}/{len(rows)}")
        subtype_rows.append(row([title,len(rows)]+[correct_rows(rows,k) for k in METHODS]))
    for task,title in (("names","拼接姓名"),("msds","MSDS 公开图")):
        rows=groups[task]
        before="v4_"+winner(task,previous["winners"])
        after=winner(task); states=Counter((r[before]==r["text"],r[after]==r["text"]) for r in rows)
        changes.append(row([title,len(rows)]+[states[k] for k in [(True,True),(False,True),(True,False),(False,False)]]))
    # Only the original browser screenshot can supply evidence about the release UI.
    shot=source(V41+"/deployment/browser_progressive.png")
    browser=read(V41+"/deployment/browser_check.json")
    assert browser["screenshot"]["sha256"]==sha(shot) and browser["verified_requests"]==5
    assert browser["provenance"]["selection_sha256"]==lock["selection_sha256"]
    shutil.copyfile(shot,out/"figures/browser_progressive.png")
    imgcases,trace=case_assets(out,groups,sig,decisions)
    save_commands(out/"figures/case_values.tex",{"CasePanels":imgcases,"CaseTrace":trace})
    bridge=validation_bridge(out)
    save_commands(out/"figures/bridge_values.tex",{"BridgeCaption":bridge})
    paired_summary=("全对率的配对区间完全位于零一侧的结果为"+"、".join(resolved)+"。") if resolved else "六域的全对率配对区间均包含零。"
    if resolved and ambiguous:paired_summary+="其余域（"+"、".join(ambiguous)+"）的区间包含零。"
    objective=selection["modes"]
    by_width=objective["general"]["width_parameters"]
    signature=objective["signature"]["parameters"]
    assert by_width["line"]["lambda"]>0 and all(by_width["single"][k]==0 for k in ("alpha","gamma","lambda"))
    lines=models(current,"lines")
    fewest=min(lines[k]["edits"] for k in METHODS)
    most=max(lines[k]["correct"] for k in METHODS)
    low_names="、".join(label(k) for k in METHODS if lines[k]["edits"]==fewest)
    high_names="、".join(label(k) for k in METHODS if lines[k]["correct"]==most)
    general=winners["general"]
    historical_general="v4_"+previous["winners"]["general"]
    def width_change(task,bucket):
        groups=current["tasks"][task]["width_groups"][bucket]
        after,before=groups[general],groups[historical_general]
        return after["images"],after["correct"]-before["correct"],after["edits"]-before["edits"]
    ns,cs,es=width_change("full_gnt","single"); nm,cm,em=width_change("full_gnt","short")
    nl,cl,el=width_change("lines","line"); nt,ct,et=width_change("full_gnt","line")
    width_note=(f"原始单字按墨宽分层，$\\le52$ 像素的 {ns:,} 张新旧发布方法全对数与编辑数净差为 {cs:+d}、{es:+d}；"
                f"53--200 像素的 {nm:,} 张净差为 {cm:+d}、{em:+d}；$>200$ 像素仅 {nt} 张，净差为 {ct:+d}、{et:+d}。"
                f"正文中 $>200$ 像素的 {nl:,} 行净增 {cl:,} 个整对、少 {abs(el):,} 次编辑。"
                "这些是按预处理宽度核对的同图净变化。")
    comparison=(f"正文的最低 CER 出现在 {low_names}（{100*fewest/lines[general]['chars']:.2f}\\%），"
                f"整行全对数的最高值为 {high_names} 的 {most:,} 行。"
                f"验证选定的通用 {label(general)} 在正文整对 {lines[general]['correct']:,} 行；"
                f"在短串、排版单字上分别整对 {models(current,'short')[general]['correct']:,} 和 {models(current,'single')[general]['correct']:,} 张。"
                "发布设置沿用开发集的选择。")
    commands={
        "HistoryRows":"\n".join(hx),"ScoreRows":"\n".join(quality),"PairedRows":"\n".join(paired),
        "IntervalRows":"\n".join(err_intervals),"LatencyRows":"\n".join(time_table),"CasePanels":imgcases,"CaseTrace":trace,
        "PairedInterpretation":paired_summary,
        "TestContrasts":comparison,
        "WidthEvidence":width_note,
        "BridgeCaption":bridge,
        "SubtypeRows":"\n".join(subtype_rows),"ChangeRows":"\n".join(changes),
        "MethodCIRows":"\n".join(method_ci),
        "ValSearchRows":"\n".join([
            row(["通用三域等权错误率"]+[f"{100*objective['general']['objectives'][m]:.3f}" for m in METHODS]),
            row(["800 姓名全对数"]+[objective["signature"]["val_metrics"][m]["names"]["exact"] for m in METHODS])]),
        "GeneralWinner":label(winners["general"]),"SignWinner":label(sig),"MSKinds":"，".join(sub),
        "OfficialLineCER":f"{100*models(current,'lines')[winner('lines')]['cer']:.2f}",
        "FullCharExact":f"{100*models(current,'full_gnt')[winner('full_gnt')]['exact_rate']:.2f}",
        "ComposedExact":f"{correct_rows(groups['names'],sig)}/41","PublicExact":f"{correct_rows(msds,sig)}/17",
        "ModelShortHash":selection["checkpoint_sha256"][:12],
        "DecodeShortHash":SHA[V41+"/decode/selection.json"][:12],
        "SpanWidth":int(signature["min_span"]),"LocalWeight":f"{signature['local_weight']:g}",
        "ConsensusWeight":f"{signature['consensus_weight']:g}",
        "WidthParameters":"；".join(label+" "+"/".join(f"{params[k]:g}" for k in ("alpha","gamma","lambda"))
                         for label,params in [("单字",by_width["single"]),("短串",by_width["short"]),("长行",by_width["line"]),("签名",signature)]),
    }
    for t,tag in (("names","Composed"),("msds","Public")):
        methods=timing["tasks"][t]["methods"];r=methods[winner(t)]
        commands[tag+"Latency"]=f"{r['p50_ms']:.1f}/{r['p95_ms']:.1f}"
    save_commands(out/"final_values.tex",commands)
    for path in ("report/build_final_assets.py","report/final_report.tex","report/final_v4.tex"):
        source(path)
    out_json(out/"final_results_sources.json",{"input_sha256":SHA.copy(),"quality_primary_metrics":"line CER; all other historical columns exact match",
                                              "winning_methods":winners,"validation_modes":objective,"paired_bootstrap":current.get("bootstrap"),
                                              "bench_method":timing["timing"]})


def main():
    global ROOT
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--part",choices=("training","cases","bridge","results","all"),default="all")
    args=parser.parse_args();ROOT=args.root.resolve();sys.path.insert(0,str(ROOT))
    out=args.out.resolve() if args.out else ROOT/"report"
    (out/"figures").mkdir(parents=True,exist_ok=True)
    os.chdir(ROOT);plots_style()
    if args.part in ("training","all"):static_assets(out)
    SHA.clear()
    if args.part=="cases":
        selection=read(V41+"/decode/selection.json")
        assert selection["official"]
        groups=read(V41+"/test/signature_cases.json");decisions=read(V41+"/test/signature_decisions.json")
        fig,trace=case_assets(out,groups,selection["modes"]["signature"]["winner_algorithm"],decisions)
        save_commands(out/"figures/case_values.tex",{"CasePanels":fig,"CaseTrace":trace})
    if args.part=="bridge":
        save_commands(out/"figures/bridge_values.tex",{"BridgeCaption":validation_bridge(out)})
    if args.part in ("results","all"):result_assets(out)


if __name__=="__main__":
    main()
