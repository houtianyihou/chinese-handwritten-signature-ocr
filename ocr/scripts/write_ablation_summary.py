"""Render the locked six-model study from scored JSON, deployment receipts and training logs."""
import argparse
import hashlib
import html
import json
import math
from pathlib import Path

STAGES=("pretrained","hwdb2","mixed","stage1","stage3","stage4")
MODELS=dict(zip(STAGES,("公开预训练模型","HWDB2 正文适配","旧版 HWDB1+2 混合","Stage 1 预处理与 Beam","Stage 3 端到端编码","Stage 4 联合重打分")))
TASKS=("lines","short","single","names","msds","full_gnt")
TEST_NAMES=dict(zip(TASKS,("HWDB2 正文","HWDB1 拼接短串","HWDB1 排版单字","HWDB2 拼接姓名","MSDS 论文及界面签名","Full GNT 原始单字")))
VAL_NAMES={"lines":"HWDB2 正文","short":"HWDB1 拼接短串","single":"HWDB1 排版单字","names":"GNT 验证姓名"}
VCOUNT=(4114,2700,2700,600)
TCOUNT=(10449,2700,2700,41,17,776523)
FOLDERS={s:"stage0_baselines/"+s for s in STAGES[:3]}
FOLDERS.update(stage1="stage1_decode",stage3="stage3_e2e_transformer",stage4="stage4_hybrid_attn")
WEIGHTS=dict(zip(STAGES,("artifacts/model.pt","artifacts/model.pt","artifacts/hwdb12_mix/model.pt",
                        "artifacts/hwdb12_mix/model.pt","artifacts/sig_v2/stage3_e2e_transformer/model.pt",
                        "artifacts/sig_v2/stage4_hybrid_attn/model.pt")))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def n(x):
    return f"{int(x):,}"


def pc(x):
    return f"{100*x:.2f}%"


def sign(x):
    return f"{x:+.2f}" if abs(x)>=.005 else "0.00"


def raw_interval(bounds):
    return f"[{bounds[0]:.2f}, {bounds[1]:.2f}]"


def interval(bounds):
    return f"[{sign(bounds[0])}, {sign(bounds[1])}]"


def escape(x):
    return html.escape(str(x),quote=False).replace("\\","\\\\").replace("|","\\|").replace("\r"," ").replace("\n"," ")


def table(header, rows):
    cells=lambda r:"| "+" | ".join(escape(x) for x in r)+" |"
    return "\n".join([cells(header),cells(["---"]*len(header)),*(cells(r) for r in rows)])


def phrase_pair(m):
    return f"{pc(m['exact_rate'])} / {pc(m['cer'])}"


def same(a,b):
    return math.isclose(a,b,rel_tol=0,abs_tol=1e-12)


def validate_inputs(project,out):
    # The existence and validity of the final validation lock gate every test read.
    path=out/"protocol/evaluation_lock.json"
    lock=read(path)
    for rel,wanted in lock["code_sha256"].items():
        if digest(project/rel)!=wanted:
            raise ValueError("Locked code changed: "+rel)
    for s,rel in WEIGHTS.items():
        if digest(project/rel)!=lock["identities"][s]["checkpoint_sha256"]:
            raise ValueError("Locked checkpoint changed: "+rel)
    selectors={"priors_sha256":out/"priors_from_train.json",
               "stage1_decoder_sha256":out/FOLDERS["stage1"]/"selection.json",
               "stage4_decoder_sha256":out/FOLDERS["stage4"]/"decode_selection.json"}
    for identity in lock["identities"].values():
        if any(k in identity and digest(p)!=identity[k] for k,p in selectors.items()):
            raise ValueError("Decoding configuration changed after validation")
    val_paths={"lines":"data/processed/val.jsonl","short":"data/hwdb1/processed/val.jsonl",
               "single":"data/hwdb1/processed/val_single.jsonl","names":"data/sig_v2/val_names.jsonl"}
    if any(digest(project/p)!=lock["val_manifest_sha256"][k] for k,p in val_paths.items()):
        raise ValueError("Validation manifest changed after selection")
    val={}
    for s in STAGES:
        record=read(out/FOLDERS[s]/"ablation_val/metrics.json")
        if record["identity"]!=lock["identities"][s]:
            raise ValueError("validation identity mismatch: "+s)
        group=record["tasks"]
        if tuple(group[k]["images"] for k in VAL_NAMES)!=VCOUNT:
            raise ValueError("validation denominators changed")
        score=(group["lines"]["cer"]+group["short"]["cer"]+1-group["single"]["exact_rate"]+1-group["names"]["exact_rate"])/4
        if not same(score,lock["validation_objective"][s]):
            raise ValueError("validation decision mismatch")
        val[s]=group
    if lock["winner"]!=min(STAGES,key=lock["validation_objective"].get):
        raise ValueError("unexpected validation winner")
    full=read(out/"stage5_test/summary.json")
    cases=read(out/"stage5_test/signature_cases.json")
    for s in STAGES:
        record=read(out/FOLDERS[s]/"ablation_test/metrics.json")
        if record["identity"]!=lock["identities"][s]:
            raise ValueError("test identity mismatch: "+s)
        g=record["tasks"]
        for k,count in zip(TASKS,TCOUNT):
            a,b=g[k],full[k][s]
            if a["images"]!=count or any(a[field]!=b[field] for field in ("images","chars","correct","edits")):
                raise ValueError(f"test denominator or metric mismatch: {s}/{k}")
            if not same(b["exact_rate"],b["correct"]/b["images"]) or not same(b["cer"],b["edits"]/b["chars"]):
                raise ValueError("incorrect published rate")
        for k,count in (("names",41),("msds",17)):
            if len(cases[k])!=count or sum(row[s]==row["text"] for row in cases[k])!=full[k][s]["correct"]:
                raise ValueError(f"case roster mismatch: {s}/{k}")
    return lock,val,full,cases


def resource_rows(project,out):
    prior=read(project/"artifacts/training_run.json")
    lines=read(project/"artifacts/history.json")["epochs"]
    mix_dir=project/"artifacts/hwdb12_mix"
    mix=read(mix_dir/"selection.json")
    hist=read(mix_dir/"history.json")
    s1=read(out/FOLDERS["stage1"]/"selection.json")
    size=prior["model_parameters"]
    mib=lambda b:f"{b/2**20:,.1f}"
    sec=lambda x:f"{x:,.1f}"
    rows=[
        (MODELS["pretrained"],n(size-prior["trainable_parameters"]),"0","—","0","—","基线前向绕过残差适配器"),
        (MODELS["hwdb2"],n(size),n(prior["trainable_parameters"]),f"{prior['selected_epoch']} / {len(lines)}",
         sec(sum(i["seconds"] for i in lines)),mib(prior["peak_allocated_gpu_bytes"]),"轮时合计"),
        (MODELS["mixed"],n(size),n(prior["trainable_parameters"]),f"{mix['selected_epoch']} / {mix['completed_epochs']}",
         sec(sum(i["seconds"] for i in hist)),mib(mix["peak_allocated_gpu_bytes"]),"轮时合计"),
        (MODELS["stage1"],n(size),"0","验证选解码",sec(s1["elapsed_seconds"]),"未记录","仅验证网格搜索"),
    ]
    stage_logs={}
    for s in ("stage3","stage4"):
        folder=out/FOLDERS[s]
        select=read(folder/"selection.json")
        history=read(folder/"history.json")
        proto=read(folder/"protocol.json")
        if len(history)!=select["completed_epochs"] or not same(sum(i["train_seconds"] for i in history),select["train_seconds"]):
            raise ValueError("inconsistent training history: "+s)
        stage_logs[s]=(select,history,proto)
        active=sorted({x["active_parameters"] for x in history})
        rows.append((MODELS[s],n(select["model_parameters"])," → ".join(n(v) for v in active),
                     f"{select['selected_epoch']} / {select['completed_epochs']}",
                     sec(select["epoch_total_seconds"]),mib(select["peak_gpu_allocated_bytes"]),
                     f"训练 {sec(select['train_seconds'])} s，验证 {sec(select['validation_seconds'])} s"))
    return rows,stage_logs,s1


def changed_counts(cases,first,second):
    fixes=[r for r in cases if r[first]!=r["text"] and r[second]==r["text"]]
    regressions=[r for r in cases if r[first]==r["text"] and r[second]!=r["text"]]
    return fixes,regressions


def display_pred(val):
    return "〔空串〕" if val=="" else val


def examples_section(cases,winner):
    out=["## 纠错、回退及逐图记录"]
    heads=["对照","范围","原错变对","原对变错"]
    rows=[]; examples=[]
    for first,second in (("mixed",winner),("stage1","stage3"),("stage3","stage4")):
        if first==second:
            continue
        for k in ("names","msds"):
            fixed,broke=changed_counts(cases[k],first,second)
            rows.append((MODELS[first]+" → "+MODELS[second],TEST_NAMES[k],len(fixed),len(broke)))
            for label,items in (("纠正",fixed),("回退",broke)):
                if items:
                    r=min(items,key=lambda x:x["image"])
                    examples.append((label,TEST_NAMES[k],r["text"],display_pred(r[first]),display_pred(r[second]),
                                    first+" → "+second,Path(r["image"]).stem))
    out.append(table(heads,rows))
    if examples:
        out.extend(["下表对每类变化取图像路径排序的首例。完整记录保留同名异写和空串。",
                    table(["变化","任务","参考","此前","此后","阶段","样本"],examples)])
    for task in ("names","msds"):
        items=cases[task]
        detail=[(Path(r["image"]).stem,r["text"],*[display_pred(r[s]) for s in STAGES]) for r in items]
        out += [f"<details><summary>{TEST_NAMES[task]}，逐图对照 {len(items)} 张</summary>",
                table(["样本","参考",*MODELS.values()],detail),"</details>"]
    return out


def stage1_components(out,lock,val):
    body=read(out/FOLDERS["stage1"]/"validation_components.json")
    arithmetic=read(out/"protocol/beam_arithmetic.json")
    probes=read(out/FOLDERS["stage1"]/"preprocessing_checks.json")
    horizontal=probes["solid_horizontal_ink"]; flat=probes["long_line"]; faint=probes["two_faint_outer_glyphs"]
    if horizontal["v1"] is not None or not faint["retained_both"]:
        raise ValueError("Unexpected flat-stroke or low-contrast regression findings")
    if body["checkpoint_sha256"]!=lock["identities"]["stage1"]["checkpoint_sha256"] or body["control"]["tasks"]!=val["mixed"]:
        raise ValueError("Stage 1 component control differs from the evaluated model")
    common=body["control"]["tasks"]
    rows=[("旧预处理、贪心",pc(common["lines"]["cer"]),pc(common["short"]["cer"]),
           pc(common["single"]["exact_rate"]),pc(common["names"]["exact_rate"]),pc(body["control"]["objective"]))]
    choices=(("v2_greedy","V2 预处理、贪心"),("v2_beam","V2 预处理、无先验前缀 Beam"),
             ("v2_beam_prior","V2 预处理、带先验及长度补偿的 Beam"))
    for key,caption in choices:
        group=body["results"][key]
        m=group["val_metrics"]
        if tuple(m[k]["n"] for k in ("hwdb2","short","single","names"))!=VCOUNT:
            raise ValueError("Stage 1 component validation denominators differ")
        rows.append((caption,pc(m["hwdb2"]["cer"]),pc(m["short"]["cer"]),pc(m["single"]["accuracy"]),
                     pc(m["names"]["accuracy"]),pc(group["objective"])))
    if not same(body["results"]["v2_beam_prior"]["objective"],lock["validation_objective"]["stage1"]):
        raise ValueError("Unexpected Stage 1 selection")
    improves=body["results"]["v2_greedy"]["val_metrics"]; beam=body["results"]["v2_beam"]["val_metrics"]
    tuned=body["results"]["v2_beam_prior"]["val_metrics"]
    return ["### Stage 1 组件的四域验证",
            "四种配置都使用同一份旧混合权重，三种新预处理配置还共享同一次视觉前向。正文与随机短串列报告 CER，单字与姓名列报告全对率。",
            table(["配置","正文 CER","短串 CER","单字全对率","姓名全对率","验证目标"],rows),
            f"将旧预处理换成 V2 并保持贪心，单字全对率由 {pc(common['single']['exact_rate'])} 升至 {pc(improves['single']['accuracy'])}，正文 CER 由 {pc(common['lines']['cer'])} 升至 {pc(improves['hwdb2']['cer'])}。在前缀 Beam 上加验证选出的先验和长度补偿后，正文 CER 由 {pc(beam['hwdb2']['cer'])} 降至 {pc(tuned['hwdb2']['cer'])}，姓名全对率由 {pc(beam['names']['accuracy'])} 升至 {pc(tuned['names']['accuracy'])}，随机短串 CER 则由 {pc(beam['short']['cer'])} 升至 {pc(tuned['short']['cer'])}。详见 [组件回执](stage1_decode/validation_components.json)。",
            f"合成机制检查中，一幅 {horizontal['source_shape'][0]} × {horizontal['source_shape'][1]} 像素的实心横笔在旧处理中变成全白，新处理保留 {horizontal['v2'][3]-horizontal['v2'][1]} 像素墨迹高度。宽高比 {flat['source_aspect']:.2f} 的模拟正文保留 {flat['v2_ink_height']} 像素墨迹高度。两端浅墨值为 {faint['source_ink']} 的模拟文字保留左右两个浅字，有效画布宽从 {faint['v1_width']} 增至 {faint['v2_width']} 像素。详见 [合成机制检查](stage1_decode/preprocessing_checks.json)。",
            f"对 {arithmetic['distributions']} 组小词表帧分布穷举 CTC 对齐，与原生前缀 Beam 及固定文本动态规划逐一比对，共核验 {arithmetic['transcripts_checked']} 条文本得分，最大对数概率绝对误差为 {arithmetic['max_abs_logprob_error']:.2g}。详见 [解码数值核验](protocol/beam_arithmetic.json)。"]


def independent_audit(out,full):
    a=read(out/"stage5_test/independent_audit.json")
    if not a["protected_input_fingerprints_identical"] or a["evaluation_lock_sha256"]!=digest(out/"protocol/evaluation_lock.json"):
        raise ValueError("Independent audit: protected inputs or lock differ")
    for task in TASKS:
        for s in STAGES:
            m=full[task][s]
            if [m[k] for k in ("images","chars","correct","edits")]!=a["counts"][task][s]:
                raise ValueError("Independent recomputation differs")
    if a["historical_gnt_reference_rows_matched"]!=TCOUNT[-1]:
        raise ValueError("Historical GNT roster mismatch")
    rows=[]
    kinds=sorted(a["msds_by_kind"]["mixed"])
    for s in STAGES:
        m=a["msds_by_kind"][s]
        if [sum(v[i] for v in m.values()) for i in range(4)]!=a["counts"]["msds"][s]:
            raise ValueError("MSDS subgroup sum mismatch")
        rows.append([MODELS[s],*[f"{m[k][2]}/{m[k][0]}，{pc(m[k][3]/m[k][1])}" for k in kinds]])
    diff=a["different_old_predictions_vs_historical_gnt"]
    return ["### MSDS 的真签和摹仿子组",
            "每格依次为整名全对张数 / 子组图数、CER。子组沿用公开示例来源的标签。",
            table(["候选",*[{"genuine":"论文真签","skilled_forgery":"论文熟练摹仿","null":"界面示例（类型未标注）"}.get(k,k) for k in kinds]],rows),
            f"独立脚本逐条复算 36 组的图数、参考字符数、全对数与编辑数，并验证受保护输入的运行前后指纹一致。原始 GNT 的 {n(a['historical_gnt_reference_rows_matched'])} 条参考与历史分片逐条按版本、书写者成员和字节偏移匹配。相对历史推理，HWDB2 版与旧混合版分别有 {n(diff.get('hwdb2',0))}、{n(diff.get('mixed',0))} 个单字预测字符串发生变化。六模型表统一使用本轮锁定评测。详见 [独立复核](stage5_test/independent_audit.json)。"]


def confidence_tables(full):
    blocks=["## 配对差值与书写者不确定性",
            "表内单位为百分点，每格给出点估计和 95% 百分位区间。以同一组书写者为单位，有放回抽样 2,000 次，每次保留该作者的全部图像，并在同一抽样上计算两模型差值。全对率差值为正、CER 差值为负表示改善。MSDS 的五个簇由参考姓名形成，缺少摹仿者身份，不能据此估计真实签名人群的书写者区间。"]
    for k in TASKS:
        rows=[]
        for i,s in enumerate(STAGES):
            d=full[k][s]
            prev=STAGES[max(0,i-1)]
            if d["previous_stage"]!=prev:
                raise ValueError("unexpected comparator")
            def contrast(ref,rate,key):
                diff=100*(d[rate]-full[k][ref][rate])
                return f"{sign(diff)} {interval(d[key])}" if ref!=s else "自身"
            rows.append((MODELS[s],f"{pc(d['exact_rate'])} {raw_interval(d['exact_95_percent'])}",
                         f"{pc(d['cer'])} {raw_interval(d['cer_95_percent'])}",
                         contrast(prev,"exact_rate","exact_delta_95_pp_vs_previous"),
                         contrast(prev,"cer","cer_delta_95_pp_vs_previous"),
                         contrast("mixed","exact_rate","exact_delta_95_pp_vs_mixed"),
                         contrast("mixed","cer","cer_delta_95_pp_vs_mixed")))
        blocks.extend([f"### {TEST_NAMES[k]}（{full[k]['mixed']['clusters']} 个簇）",
                       table(["模型","全对率 [区间]","CER [区间]","全对率差，上阶段","CER差，上阶段","全对率差，旧混合","CER差，旧混合"],rows)])
    return blocks


def deployment_report(out,lock,cases):
    receipt=read(out/"deployment/metrics.json")
    stage=lock["winner"]
    if receipt["release_sha256"]!=digest(out/"protocol/evaluation_lock.json") or receipt["checkpoint_sha256"]!=lock["identities"][stage]["checkpoint_sha256"]:
        raise ValueError("Deployment did not use the locked winner")
    if receipt["split"]!="msds" or receipt["n"]!=len(cases["msds"]):
        raise ValueError("Unexpected deployment cohort")
    by_id={Path(row["image"]).stem:row for row in cases["msds"]}
    preds=receipt["predictions"]
    if len(preds)!=receipt["n"] or {p["id"] for p in preds}!=by_id.keys():
        raise ValueError("Deployment image roster differs from the independent evaluation")
    counted=sum(p["http_prediction"]==p["reference"] for p in preds)
    if counted!=receipt["exact"] or any(p["reference"]!=by_id[p["id"]]["text"] for p in preds):
        raise ValueError("Incorrect deployment reference or numerator")
    if not same(counted/len(preds),receipt["accuracy"]) or not same(receipt["edits"]/receipt["characters"],receipt["cer"]):
        raise ValueError("Deployment rate mismatch")
    mismatches=[p["id"] for p in preds if p["http_prediction"]!=p["batch_prediction"]]
    if mismatches!=receipt["single_batch_mismatches"]:
        raise ValueError("Incorrect HTTP/batch agreement count")
    paired_diff=sum(p["http_prediction"]!=by_id[p["id"]][stage] for p in preds)
    cold=receipt["cold_first_request"]
    att=receipt["stage4_attention"]
    def status(value,target):
        if value is None:
            return "未测得"
        return "达到" if value<target else "未达到"
    def latency(label,values,target):
        pretty=lambda value:"—" if value is None else f"{value:.2f}"
        return label,n(values["n"]),pretty(values["p50_ms"]),pretty(values["p95_ms"]),f"< {target:g}",status(values["p95_ms"],target)
    blocks=["## 网页、单张与批量推理",
            f"网页测试通过本机 HTTP 向 `/api/recognize` 逐张上传同一批 {len(preds)} 张 MSDS 图，使用验证选出的{MODELS[stage]}，模式为 `{receipt['mode']}`。整名全对 {counted}/{len(preds)}（{pc(receipt['accuracy'])}），CER 为 {pc(receipt['cer'])}（{receipt['edits']} 次编辑 / {receipt['characters']} 字）。逐张 HTTP 与独立批量 API 输出有 {len(mismatches)} 张不一致，与同一模型在锁定测试表中的逐图预测有 {paired_diff} 张不一致。此处检验网页上传链路，泛化样本数仍为同一批 {len(preds)} 张。",
            table(["计时边界","次数","P50，ms","P95，ms","目标，ms","按 P95 判断"],[
                latency("HTTP 请求到收到 JSON，预热后",receipt["warm_http"],50),
                latency("服务器返回的模型处理耗时，预热后",receipt["warm_model"],50),
                latency("Stage 4 强制 Top-10 重打分，CUDA 事件",att["forced_cuda_events"],3),
                latency("Stage 4 强制 Top-10 重打分，含主机调度与同步",att["forced_synchronized_wall"],3)]),
            f"首次请求的模型耗时 {cold['model_ms']:.2f} ms，HTTP 往返 {cold['http_ms']:.2f} ms。暖态计时按随机顺序重复三轮。Stage 4 生产配置中，{att['production_fast_exits']}/{att['domain_size']} 张由快速路径返回（{pc(att['production_fast_exit_rate'])}）。强制重打分只统计实际形成 10 个候选的 {att['examples_with_10_candidates']} 张图。硬件为训练所用的 RTX 4070 Ti SUPER，网页往返时延含本地网络和处理，不代表外网设备上传时延。详细输出见 [网页部署回执](deployment/metrics.json)。"]
    compat=read(out/"deployment/legacy_compatibility.json")
    compatibility=[]
    for s in ("hwdb2","mixed"):
        x=compat[WEIGHTS[s]]
        if x["sha256"]!=lock["identities"][s]["checkpoint_sha256"] or x["source"]!="val_names":
            raise ValueError("Legacy smoke used different weights or cohort")
        compatibility.append((WEIGHTS[s],x["mode"],x["reference"],x["cli_prediction"],x["api_prediction"],
                              "是" if x["backward_compatible_tuple"] else "否"))
    blocks+=["旧权重还分别在同一张独立验证姓名图上通过原 API 与更新后的命令行入口加载。该项抽检记录输入、输出及返回形式，覆盖情况见 [兼容性回执](deployment/legacy_compatibility.json)。",
             table(["权重","解码模式","参考","命令行","原 API","保留旧接口返回类型"],compatibility)]
    return blocks


def browser_evidence(out,lock):
    folder=out/"deployment"
    receipt=read(folder/"msds_browser.json")
    results=read(folder/"metrics.json")
    if receipt["checkpoint_sha256"]!=lock["identities"][lock["winner"]]["checkpoint_sha256"] or receipt["stage"]!=lock["winner"]:
        raise ValueError("The browser did not use the validation-selected checkpoint")
    linked=next(p for p in results["predictions"] if p["image_sha256"]==receipt["image_sha256"])
    if receipt["prediction"]!=linked["http_prediction"] or receipt["reference"]!=linked["reference"]:
        raise ValueError("Browser evidence differs from the photographed page or API result")
    if linked["http_prediction"]!=linked["batch_prediction"]:
        raise ValueError("Browser prediction was not reproduced by the frozen batch")
    for key,name in (("metrics_sha256","metrics.json"),("video_sha256","msds_browser.mp4"),("screenshot_sha256","msds_browser.png")):
        if key in receipt and digest(folder/name)!=receipt[key]:
            raise ValueError("Browser evidence changed: "+name)
    with (folder/"msds_browser.mp4").open("rb") as stream:
        if stream.read(12)[4:8]!=b"ftyp":
            raise ValueError("Browser recording must be an actual MP4")
    with (folder/"msds_browser.png").open("rb") as stream:
        if stream.read(8)!=bytes.fromhex("89504e470d0a1a0a"):
            raise ValueError("Expected a browser screenshot")
    dims=" × ".join(map(str,receipt["frame_size"]))
    text=display_pred(receipt["prediction"]);expected=receipt["reference"]
    match="整名正确" if receipt["prediction"]==expected else "整名识别错误"
    return ["## Chromium 页面录屏",
            f"在实际 Chromium 页面上传事前选定的 MSDS 真签，参考为“{expected}”，网页返回“{text}”，{match}。网页以 `{receipt['mode']}` 模式调用 PC 上锁定的{MODELS[lock['winner']]}。新进程首次调用耗时 {receipt['inference_ms']:.2f} ms。录屏为 {dims} 像素，时长 {receipt['duration_seconds']:.1f} 秒。该图按 SHA-256 与正式 HTTP、批量测试对齐，三种入口的输出相同。",
            "![Chromium 真实上传后的转写结果](deployment/msds_browser.png)",
            "该次操作保留 [浏览器实测回执](deployment/msds_browser.json)、[原分辨率截图](deployment/msds_browser.png) 和 [完整录屏](deployment/msds_browser.mp4)。"]


def build(project):
    out=project/"artifacts/sig_v2"
    lock,val,full,cases=validate_inputs(project,out)
    for figure in ("stage5_test/ablation.png","stage2_data/training_examples.png"):
        with (out/figure).open("rb") as f:
            if f.read(8)!=bytes.fromhex("89504e470d0a1a0a"):
                raise ValueError("Unexpected image format: "+figure)
    sample_meta=read(out/"stage2_data/training_examples.json")
    if any(not r["image"].startswith("data/sig_v2/images/train_") for r in sample_meta):
        raise ValueError("Expected images from the training set")
    winner=lock["winner"]
    resource,stage_logs,s1=resource_rows(project,out)
    data=read(out/"stage2_data/train_receipt.json")
    audit=read(out/"stage2_data/data_audit.json")
    valdata=read(out/"stage0_data/val_names_receipt.json")
    resc=read(out/FOLDERS["stage4"]/"decode_selection.json")
    decoder_grid=read(out/FOLDERS["stage4"]/"decode_grid.json")
    stage4_no_att=next(v for v in decoder_grid if v["parameters"]=={"lambda":0.0,"confidence_gap":resc["confidence_gap"]})
    stage4_yes_att=next(v for v in decoder_grid if v["parameters"]=={"lambda":resc["lambda"],"confidence_gap":resc["confidence_gap"]})
    if not same(stage4_yes_att["objective"],lock["validation_objective"]["stage4"]):
        raise ValueError("Stage 4 decoding search differs from the locked four-domain objective")
    a,b,c=(data[k] for k in ("train_signatures","train_phrases","train_chars"))
    w=full["names"][winner]; ms=full["msds"][winner]; lines=full["lines"][winner]
    base=full["names"]["mixed"]
    old_ms=full["msds"]["mixed"];groups=read(out/"stage5_test/independent_audit.json")["msds_by_kind"]
    genuine_old=groups["mixed"]["genuine"];genuine_new=groups[winner]["genuine"]
    chunks=["# 中文手写签名识别消融实验",
        f"六个候选在四项验证指标上比较后，选出 **{MODELS[winner]}**。本轮测试在锁定后运行。与旧混合模型相比，HWDB2 拼接姓名从 {base['correct']}/{base['images']} 提升至 {w['correct']}/{w['images']}，正文 CER 从 {pc(full['lines']['mixed']['cer'])} 降至 {pc(lines['cer'])}。**MSDS 公开签名从 {old_ms['correct']}/{old_ms['images']} 降至 {ms['correct']}/{ms['images']}（其中论文真签从 {genuine_old[2]}/{genuine_old[0]} 降至 {genuine_new[2]}/{genuine_new[0]}），随机拼接短串全对率从 {pc(full['short']['mixed']['exact_rate'])} 降至 {pc(full['short'][winner]['exact_rate'])}**。排版单字全对率也从 {pc(full['single']['mixed']['exact_rate'])} 降至 {pc(full['single'][winner]['exact_rate'])}。",
        f"与旧混合模型的配对差值中，正文 CER 为 {sign(100*(lines['cer']-full['lines']['mixed']['cer']))} 个百分点（95% 区间 {interval(lines['cer_delta_95_pp_vs_mixed'])}），原始 GNT 全对率为 {sign(100*(full['full_gnt'][winner]['exact_rate']-full['full_gnt']['mixed']['exact_rate']))} 个百分点（{interval(full['full_gnt'][winner]['exact_delta_95_pp_vs_mixed'])}），拼接姓名全对率为 {sign(100*(w['exact_rate']-base['exact_rate']))} 个百分点（{interval(w['exact_delta_95_pp_vs_mixed'])}）。",
        "## 实验范围与阶段",
        table(["候选","图像与解码","本阶段学习内容"],[
         (MODELS["pretrained"],"旧预处理、CTC 贪心","使用原始 PP-OCRv5 mobile 视觉编码器与分类头"),
         (MODELS["hwdb2"],"旧预处理、CTC 贪心","仅用 HWDB2 正文训练 1 层残差 Transformer"),
         (MODELS["mixed"],"旧预处理、CTC 贪心","HWDB2 正文与 HWDB1 单字构造的旧短串和长串"),
         (MODELS["stage1"],"V2 预处理、CTC 前缀 Beam","固定旧混合权重，在验证集选择解码参数"),
         (MODELS["stage3"],"V2 预处理、CTC 前缀 Beam","正文、拟真姓名、训练语料片段和温度重加权字串，4 层局部增强 Transformer，分组解冻"),
         (MODELS["stage4"],"V2 预处理、CTC 候选和因果注意力重打分","以 Stage 3 的最佳 EMA 为起点，2 层因果解码器，CTC 与平滑交叉熵联合训练")]),
        f"训练与验证分别使用 734、82 位书写者。HWDB2 官方测试有 203 位，HWDB1 另有仅出现在单字测试中的第 371 号书写者。Stage 2 的 {n(a['rows'])} 张姓名图中，{n(a['rows_with_negative_gap'])} 张采用负间距，{n(a['rows_with_bridges'])} 张含细灰色连接线，{n(a['compound_surnames'])} 张为复姓。字形灰度按逐像素最小值叠加，连接线端点从字块边缘笔画位置估计。",
        f"{n(b['rows'])} 条短语逐条匹配 HWDB2 训练原文，其中 {n(b['rows_with_digit'])} 条含数字、{n(b['rows_with_latin'])} 条含英文字母、{n(b['rows_with_punctuation'])} 条含标点，三者可重叠。{n(c['rows'])} 张单字或短串按 HWDB1.0/1.1/1.2 的 55%、30%、15% 采样，覆盖训练 GNT 中可由固定词表输出的 {n(c['han_classes'])} 类汉字和 {c['non_han_classes']} 类其他字符。验证姓名含 {valdata['samples']} 张、{valdata['distinct_names']} 个姓名，姓名全文与训练合成姓名交集为 {audit['exact_signature_text_overlap_train_vs_val']}。",
        "![合成训练集的单字、正常间距和紧凑游丝姓名、含符号的语料片段](stage2_data/training_examples.png)",
        "图中为预先按图像路径哈希选取的训练排版样例，依次为"+"、".join("“"+r["text"]+"”" for r in sample_meta)+"。每一格的书写者、GNT 版本和源记录偏移均见 [样例来源](stage2_data/training_examples.json)。",
        "## 验证与选型",
        "每格依次为整串全对率和字符错误率（CER）。CER 的分子是对每幅图求得的最小编辑距离之和，分母是参考字符总数。验证目标为正文 CER、短串 CER、排版单字错误率、验证姓名整串错误率的算术平均，越低越好。同分时取事先排列靠前的候选。",
        table(["候选",*[f"{v}（{n(m)}）" for v,m in zip(VAL_NAMES.values(),VCOUNT)],"验证目标"],
              [(MODELS[s],*[phrase_pair(val[s][k]) for k in VAL_NAMES],pc(lock["validation_objective"][s])) for s in STAGES]),
        *stage1_components(out,lock,val),
        "### 同一 Stage 4 权重上的注意力重打分",
        "两行固定相同的视觉模型、CTC 先验、候选数和置信差阈值，仅改变注意力项权重。正文与短串列报告 CER，单字及姓名列报告全对率。",
        table(["注意力系数","正文 CER","短串 CER","单字全对率","姓名全对率","综合错误率"],
              [(str(y["parameters"]["lambda"]),pc(y["val_metrics"]["hwdb2"]["cer"]),pc(y["val_metrics"]["short"]["cer"]),
                pc(y["val_metrics"]["single"]["accuracy"]),pc(y["val_metrics"]["names"]["accuracy"]),pc(y["objective"]))
               for y in (stage4_no_att,stage4_yes_att)]),
        "## 锁定后的完整测试",
        "每格仍为整串全对率 / CER。短串与排版单字是从官方测试作者中抽出的重新排版图像。Full GNT 直接使用原始单字位图，涵盖汉字、拉丁字母、数字及符号，允许模型输出任意长度。官方共 776,658 条原始测试记录，HWDB1.2 有 135 条零尺寸记录，独立评分使用余下全部 776,523 幅。",
        table(["候选",*[f"{TEST_NAMES[k]}（{n(m)}）" for k,m in zip(TASKS,TCOUNT)]],
              [(MODELS[s],*[phrase_pair(full[k][s]) for k in TASKS]) for s in STAGES]),
        "![左图为各轮验证综合错误率和所选轮次，右图为六模型的六项测试全对率](stage5_test/ablation.png)"]
    developments=[]
    for s,prior in (("stage1","mixed"),("stage3","stage1"),("stage4","stage3")):
        def delta(task,key):
            return sign(100*(full[task][s][key]-full[task][prior][key]))
        g0,g1=full["msds"][prior],full["msds"][s]
        developments.append((MODELS[prior]+" → "+MODELS[s],delta("lines","cer"),delta("full_gnt","exact_rate"),
                             delta("names","exact_rate"),f"{g0['correct']} → {g1['correct']}"))
    chunks.extend(["### 相邻阶段的变化",
                   table(["阶段","正文 CER 变化，百分点","原始单字全对率变化，百分点","拼接姓名全对率变化，百分点","MSDS 全对张数"],developments),
                   "Stage 3 同时改变合成语料、编码器与可训练参数，Stage 4 同时引入联合训练和重打分。相邻阶段的配对差值不能单独归因到其中某个组件。"])
    by_ver={s:read(out/FOLDERS[s]/"ablation_test/full_gnt.json")["by_version"] for s in STAGES}
    chunks.extend(["### 原始 GNT 分版本结果",
                   table(["候选",*[f"HWDB{v}（{n(by_ver['mixed'][v]['images'])}）" for v in ("1.0","1.1","1.2")]],
                         [(MODELS[s],*[phrase_pair(by_ver[s][v]) for v in ("1.0","1.1","1.2")]) for s in STAGES])])
    chunks.extend(independent_audit(out,full))
    chunks.extend(confidence_tables(full))
    chunks.extend(["## 训练成本及锁定依据",
                   table(["候选","推理参数量","本阶段可训练参数","选中轮 / 总轮","阶段秒数","峰值已分配显存 MiB","计时范围"],resource),
                   "旧适配模型的轮时合计包括轮内验证，不含预先计算的视觉特征。Stage 1 的时间为验证网格搜索。Stage 3/4 的显存为 PyTorch 已分配张量峰值，阶段秒数为各轮训练及验证用时之和，不含数据合成、全量最终测试及外部预训练。",
                   f"Stage 1 从训练语料构造 unigram/bigram 先验，在验证网格选出参数 `{json.dumps(s1['parameters'],ensure_ascii=False)}`。原始图像的背景平坦化、温和前景阈值和基于笔画游程的留白处理同时启用，因此该阶段的总体差值反映整套推理变更。",
                   f"Stage 4 保留 Top-10 候选，验证选取注意力系数 {resc['lambda']:g}、置信差阈值 {resc['confidence_gap']:g}，验证网格耗时 {resc['elapsed_seconds']:.1f} s。具体参数和候选依据见 [重打分选择记录](stage4_hybrid_attn/decode_selection.json)。"])
    if resc["lambda"]==0:
        chunks.append("验证选中零注意力权重，因此部署时直接返回 Stage 4 的 CTC 与先验候选。该阶段的测试差值来自联合训练后的视觉模型，强制注意力前向的耗时单列报告。")
    for s,(sel,hist,proto) in stage_logs.items():
        dom="、".join(f"{k} {n(v)}" for k,v in sel["domain_exposures"].items())
        chunks.append(f"**{MODELS[s]}** 共进行 {n(sel['optimizer_updates'])} 次更新，每步 {proto['batch']} 张。各域累计呈现次数为 {dom}。EMA 衰减为 {proto['ema_decay']}。各轮结束时用完整四域验证上的贪心 CTC 指标选择权重，统一消融表随后使用该候选的锁定解码配置。")
        if s=="stage3":
            coverage=proto["character_first_cycle_coverage_prefix"]
            chunks.append(f"配置采用 256 维、8 头注意力和核宽 3 的深度卷积。每批依次分配 16 张正文、12 个签名、8 个短语、4 个单字或短串。字符域采用分层顺序，其首个循环的前 {n(coverage['rows'])} 张覆盖 {n(coverage['classes'])} 类。同一合成数据可跨轮重复呈现。模型保持 FP32 参数，视觉前向采用 BF16，CTC 损失以 FP32 计算。")
        if s=="stage4":
            chunks.append(f"注意力解码器参数为 {n(sel['decoder_parameters'])}。联合训练采用 0.7 倍 CTC 与 0.3 倍平滑交叉熵。同分时使用验证姓名的 teacher-forced NLL，再取较早轮次。")
        chunks+=[f"<details><summary>{MODELS[s]} 逐轮记录</summary>",
                 table(["轮次","训练 CTC","正文 CER","短串 CER","单字全对率","姓名 CER","姓名全对率","综合错误率","轮时 s"],
                       [(r['epoch'],f"{r['train_ctc']:.3f}",pc(r['validation']['lines']['cer']),pc(r['validation']['short']['cer']),
                         pc(r['validation']['single']['exact_rate']),pc(r['validation']['names']['cer']),pc(r['validation']['names']['exact_rate']),
                         pc(r['score']),f"{r['elapsed_seconds']:.1f}") for r in hist]),"</details>"]
    memory=read(out/"deployment/validation_memory.json")
    if memory["evaluation_lock_sha256"]!=digest(out/"protocol/evaluation_lock.json") or memory["sample_count"]!=17:
        raise ValueError("Inconsistent deployment memory cohort or lock")
    chunks+=["### 相同验证图像上的单张推理显存",
             f"每个模型在独立进程中顺序处理相同的 {memory['sample_count']} 张验证姓名图，下表列出 {memory['gpu']} 上 PyTorch 已分配张量和缓存分配器预留显存的峰值。峰值从加载模型前开始记录，包含模型权重和前向中间张量。详见 [部署显存回执](deployment/validation_memory.json)。",
             table(["候选","峰值已分配 MiB","峰值预留 MiB"],[(MODELS[s],f"{memory['stages'][s]['peak_allocated_bytes']/2**20:.1f}",
                                               f"{memory['stages'][s]['peak_reserved_bytes']/2**20:.1f}") for s in STAGES])]
    chunks+=deployment_report(out,lock,cases)
    chunks+=examples_section(cases,winner)
    chunks+=["## 结果适用范围",
             "这批官方测试、HWDB2 拼接姓名和 MSDS 公开图在项目的历史实验中已经评测，任务描述也列出过若干历史错误例。本轮把它们保留到四域验证选模与解码锁定之后，训练字频、合成文本、选轮和调参仅使用本轮训练或验证划分。历史样例曾参与问题定义，因而这些结果反映预先固定基准上的改进，仍需从未参与课题设计的新采集签名验证泛化能力。",
             "训练、验证和官方测试的书写者隔离可在本项目的适配阶段逐条复核。上游 PP-OCRv5 预训练数据缺少可与这些图逐页核对的清单，无法从本实验验证上游是否见过相关文档。",
             "HWDB2 正文和拼接姓名保留真实手写笔画，姓名组合由字块排版生成。离线单字缺少真实签名的笔顺，合成游丝是基于几何位置的近似。MSDS 的 17 张公开图只有 5 个参考姓名，其中 16 张论文图由独立人工转写，1 张用采集界面的印刷姓名确认。样本为作者挑选的示例，不能外推整套 MSDS、全部真实签名或其他相机条件。每阶段仅有一个训练种子，配对区间描述评测书写者抽样波动，未包含重新训练的随机性。",
             "## 复核与复现",
             "以下为 PC 上从干净实验副本重跑的主要入口，需备好原始数据、旧基线和预训练权重。训练、验证和测试结果写入副本的独立目录。仅复核已发表的结果时，可直接运行末尾的独立审计与报告脚本，保留本次权重、时钟记录和锁定指纹。",
             "```bash\n.venv/bin/python scripts/check_sig_v2_inputs.py before\n.venv/bin/python scripts/build_val_names.py\n.venv/bin/python scripts/build_sig_v2_data.py\n.venv/bin/python scripts/audit_sig_v2_data.py\n.venv/bin/python scripts/build_sig_priors.py\n.venv/bin/python scripts/tune_sig_decode.py --stage stage1\n.venv/bin/python train_sig_v2.py --stage both\n.venv/bin/python scripts/tune_sig_decode.py --stage stage4\n.venv/bin/python scripts/eval_ablation.py --split val\n.venv/bin/python scripts/check_decode_components.py\n.venv/bin/python scripts/verify_sig_preprocessing.py\n.venv/bin/python scripts/verify_sig_beam.py\n.venv/bin/python scripts/check_sig_batch_shapes.py --checkpoint artifacts/sig_v2/stage3_e2e_transformer/model.pt --out artifacts/sig_v2/deployment/stage3_shape_final.json\n.venv/bin/python scripts/check_sig_batch_shapes.py --checkpoint artifacts/sig_v2/stage4_hybrid_attn/model.pt --out artifacts/sig_v2/deployment/stage4_shape_final.json\n.venv/bin/python scripts/eval_ablation.py --split val --lock\n.venv/bin/python scripts/eval_ablation.py --split test\n"
             f".venv/bin/python scripts/check_sig_v2_deploy.py --split msds --checkpoint {WEIGHTS[winner]} --mode {'legacy' if winner in STAGES[:3] else 'signature'} --attention-checkpoint {WEIGHTS['stage4']}\n"
             ".venv/bin/python scripts/check_sig_legacy_compat.py\n.venv/bin/python scripts/measure_sig_deployment_memory.py\n.venv/bin/python scripts/check_sig_v2_inputs.py after\n.venv/bin/python scripts/verify_sig_v2_results.py\n.venv/bin/python scripts/plot_sig_v2_examples.py\n.venv/bin/python scripts/plot_sig_v2.py\n```",
             "验证目标、解码身份、各权重及代码校验和见 [全局锁](protocol/evaluation_lock.json)。配对点估计和区间见 [测试统计](stage5_test/summary.json)，逐个姓名输出见 [签名预测](stage5_test/signature_cases.json)，来源逐字节复核见 [合成数据审计](stage2_data/data_audit.json)。"]
    chunks.append("录屏在安装了 Chromium 与 FFmpeg 的录制端运行。以下相对路径以该端的项目副本为基准，浏览器通过 SSH 转发访问 PC 上的服务。将产出的 JSON、MP4 和 PNG 同步到 PC 的同一相对目录，再运行报告脚本。")
    browser=read(out/"deployment/msds_browser.json")
    clip="artifacts/sig_v2/deployment/msds_browser"
    chunks.append(f"```bash\nbash demo/record_on_pc.sh --checkpoint best --source msds --mode signature --reference {browser['reference']} --image data/msds_public_figure/crops/{browser['image']} --output {clip}.mp4 --metadata {clip}.json\nffmpeg -v error -sseof -2 -i {clip}.mp4 -frames:v 1 {clip}.png\nffmpeg -v error -i {clip}.mp4 -f null -\n```")
    chunks.append("在 PC 上核对回执并生成最终 Markdown。")
    chunks.append("```bash\n.venv/bin/python scripts/write_ablation_summary.py\n```")
    chunks+=browser_evidence(out,lock)
    return "\n\n".join(chunks)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=Path(__file__).resolve().parents[1])
    args=p.parse_args()
    report=build(args.project)
    dest=args.project/"artifacts/sig_v2/ABLATION_SUMMARY.md"
    tmp=dest.with_suffix(".md.tmp")
    tmp.write_text(report,encoding="utf-8")
    tmp.replace(dest)
    print(dest)


if __name__=="__main__":
    main()
