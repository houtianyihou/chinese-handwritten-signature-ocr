"""Build the LaTeX tables from the locked experiment and independent score audit."""
from collections import Counter, defaultdict
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "artifacts/hwdb12_mix"
DATA = ROOT / "results/hwdb1"
VERSIONS = ("1.0", "1.1", "1.2")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(n):
    return f"{n:,}"


def pct(x):
    return f"{100*x:.2f}\\%"


def tex_rows(rows):
    return "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows)


def points(x):
    if abs(x) < 0.005:
        return "持平"
    return ("提高" if x > 0 else "降低") + f"{abs(x):.2f} 个百分点"


def ci(pair):
    return f"[{pair[0]:+.2f}, {pair[1]:+.2f}]"


def main():
    dataset = load(DATA/"stats.json")
    audit = load(DATA/"audit.json")
    stats = dataset["split_stats"]
    selectors = load(EXP/"selection.json")
    training = load(EXP/"training_eligibility.json")
    history = load(EXP/"history.json")
    pair = load(EXP/"experiment_audit.json")
    scores = load(EXP/"eval_metrics.json")
    full = load(EXP/"full_gnt.json")
    groups = full["groups"]
    msds_result = load(EXP/"msds/metrics.json")
    msds = msds_result["groups"]
    demo = load(EXP/"demo_public.json")
    receipts = [json.loads(line) for line in (DATA/"index.jsonl").read_text().splitlines()]
    records = defaultdict(Counter)
    for row in receipts:
        key = "test" if "Test.zip" in row["source_archive"] else "train"
        records[row["version"]][key] += row["all_records"]
    assert sum(sum(v.values()) for v in records.values()) == audit["full_source_index_count"]
    evals = ("test_hwdb2", "test_hwdb1_short", "test_hwdb1_single", "test_name_probe")
    lines, short, single, names = [scores[k]["all"] for k in evals]
    deployed = load(EXP/"deployment_hwdb2.json")["metrics"]["all"]
    whole = groups["readable_reference"]
    m = msds["all_public_examples"]
    names_count = names["old"]["lines"]
    values = {}
    values["headlineResult"] = (
        f"官方单字识别正确率从 {pct(whole['old']['accuracy'])} 变为 {pct(whole['new']['accuracy'])}，"
        f"正文 CER 从 {pct(lines['old']['cer'])} 变为 {pct(lines['new']['cer'])}。"
        f"固定的 17 张 MSDS 公开示例上，整名全对数从 {m['previous']['exact']} 变为 {m['new']['exact']}。")
    rows = [("HWDB"+v, fmt(records[v]["train"]), fmt(records[v]["test"]), fmt(sum(records[v].values()))) for v in VERSIONS]
    totals = sum(records.values(), Counter())
    rows += [("合计", fmt(totals["train"]), fmt(totals["test"]), fmt(sum(totals.values())))]
    values["gntTable"] = tex_rows(rows)
    empty = sum(v["zero_area_records"] for v in stats.values())
    values["coverageText"] = (f"原始记录中有 {fmt(empty)} 条仅有记录头、位图面积为零。"
                              f"训练划分内，图像有效且属于输出词表的汉字有 {fmt(audit['train_eligible_records'])} 个，"
                              f"覆盖 {fmt(audit['train_union_classes'])} 类。另有 {len(stats['train']['unsupported_han'])} 类共 "
                              f"{fmt(sum(stats['train']['unsupported_han'].values()))} 个训练汉字不在固定词表中。拼接训练仅使用有图且在词表内的汉字。")
    values["writerText"] = (f"单字总共 {fmt(dataset['roster_count'])} 人，"
                            f"其中 {fmt(dataset['matched_hwdb2_writers'])} 人能够与正文对应。"
                            f"单字独有的 {len(dataset['hwdb1_only_writers'])} 人归入官方测试集。"
                            "两系列合并后，训练书写者与验证、测试书写者的交集为零。")
    manifests = dataset["manifests"]
    values["compositionText"] = (f"从同一书写者的真实单字中裁去白边、保持宽高比，在 48 像素高的白底上按顺序摆放，随机调整字间距和基线。"
        f"每个版本构造 15,000 条 2～4 字短串，共 {fmt(manifests['train']['rows'])} 条。剩余单字排成 "
        f"{fmt(manifests['train_full']['rows'])} 条 8～10 字串。每个合格训练字形仅归属一条拼接图，保留源文件与字节偏移。短串是随机字串。")
    nline = sum(v["rows"] for v in training["lines"]["eligible_by_version"].values())
    assert 1 == len({r["steps"] for r in history})
    values["trainingText"] = (f"在 RTX 4070 Ti SUPER 上从相同的公开权重重新初始化，使用 AdamW、学习率 "
        r"$5\times10^{-4}$、权重衰减 0.01、梯度裁剪 2，种子 2026。"
        f"每轮 {fmt(history[0]['steps'])} 步，正文批大小 32。每步 CTC 损失按正文 50\\%、短串 30\\%、长串 20\\% 加权。"
        f"每轮使用全部 {fmt(nline)} 条可训练的正文和全部核心短串，长串每轮轮换五分之一。")
    seen = selectors["selection_exposure_remainder"]
    values["selectionText"] = (f"完成 {selectors['completed_epochs']} 轮，以独立验证集正文和短串 CER 的等权平均选取第 "
        f"{selectors['selected_epoch']} 轮，分别为 {pct(selectors['validation_lines']['cer'])}、"
        f"{pct(selectors['validation_shorts']['cer'])}。截至该权重，累计看过 {fmt(sum(v['rows'] for v in seen.values()))} 条不同长串。")
    for key, domain in (("lineCurve","validation_lines"),("shortCurve","validation_shorts")):
        values[key] = " ".join(f"({r['epoch']},{100*r[domain]['cer']:.4f})" for r in history)
    char_rows = []
    for label, group in [(v, groups[f"HWDB{v}_readable_reference"]) for v in VERSIONS] + [("全部可计分单字",whole), ("其中汉字",groups["han"])]:
        char_rows.append((label,fmt(group["samples"]),pct(group["old"]["accuracy"]),pct(group["new"]["accuracy"])))
    values["charRows"] = tex_rows(char_rows)
    total_test = stats["test"]["all_records"]
    missing = groups.get("unreadable_reference",{}).get("samples",0)
    assert total_test == stats["test"]["zero_area_records"] + missing + whole["samples"]
    delta = 100*(whole["new"]["accuracy"]-whole["old"]["accuracy"])
    checks = list(full["deployment_spotcheck"].values())
    nchecks = sum(x["checked_per_model"] for x in checks)
    values["charText"] = (f"官方测试包有 {fmt(total_test)} 条记录，其中 {fmt(stats['test']['zero_area_records'])} 条无位图，"
                          f"{fmt(missing)} 条有图但参考标签无法解码。新模型在可计分记录上的正确率{points(delta)}。"
                          f"逐模型抽查 {nchecks} 个原图调用实际推理入口，原、新权重分别有 "
                          f"{sum(x['old_matches'] for x in checks)}、{sum(x['new_matches'] for x in checks)} 个输出与批量评估一致。")
    values["lineShortRows"] = tex_rows([
        (label,fmt(item["old"]["lines"]), *(f"{100*item[mode][field]:.2f}" for field in ("exact_rate","cer") for mode in ("old","new")))
        for label,item in (("HWDB2 官方正文",lines),("HWDB1 拼接短串",short),("HWDB1 排版单字",single))])
    d = pair["test_hwdb2"]
    values["sequenceText"] = (f"逐行对照，正文从错到对 {fmt(d['fixed'])} 行，从对到错 {fmt(d['regressed'])} 行。"
        f"按书写者成组自助抽样 2,000 次，新减旧的正文 CER 差为 {d['delta_cer_pp']:+.2f} 个百分点"
        f"（95\\% 区间 {ci(d['writer_bootstrap_delta_cer_95_pp'])}）。排版单字和短串来自相同测试书写者，"
        "各自使用不同的原始字形。排版单字是完整单字测试中经抽样、重新排版的一部分。")
    values["deployText"] = (f"按部署入口以每批 16 张重跑全部正文，旧、新模型 CER 分别为 "
                            f"{pct(deployed['old']['cer'])}、{pct(deployed['new']['cer'])}。"
                            f"与表中缓存推理相比，旧、新模型分别有 {deployed['old']['differing_texts_from_cached']}、"
                            f"{deployed['new']['differing_texts_from_cached']} 行的预测文字不同。")
    def as_fraction(n,d):
        return f"{n}/{d}（{pct(n/d)}）"
    name_rows = [("HWDB2 拼接姓名",names_count,*[as_fraction(names[t]["exact_lines"],names_count) for t in ("old","new")])]
    for key,label in (("all_public_examples","MSDS 公开图"),
                      ("paper_genuine","　论文中的真签"),
                      ("paper_skilled_imitation","　论文中的摹仿"),
                      ("gui_printed_reference","　采集界面示例")):
        g = msds[key]
        name_rows.append((label,g["n"],*[as_fraction(g[t]["exact"],g["n"]) for t in ("previous","new")]))
    values["nameRows"] = tex_rows(name_rows)
    n = pair["test_name_probe"]
    values["nameText"] = (f"在拼接姓名中，新模型纠正 {n['fixed']} 个原来整名识别错误的样本，"
                          f"同时有 {n['regressed']} 个原本全对的样本出现错误。")
    changed = []
    for ref, result in msds_result["by_reference"].items():
        before, after = result["previous"]["exact"], result["new"]["exact"]
        if before != after:
            changed.append(f"“{ref}”从 {before}/{result['n']} 变为 {after}/{result['n']}")
    examples = "，".join(changed)
    values["msdsText"] = (f"MSDS 公开图的 CER 从 {pct(m['previous']['cer'])} 变为 {pct(m['new']['cer'])}。"
        f"17 张图中，有 {len(m['gained_exact'])} 张由错变对，{len(m['lost_exact'])} 张由对变错。"
        f"{examples}。同名图像重复且来自作者挑选的示例，这一结果仅描述这 17 张。完整 MSDS 的访问需申请，任务原始标签面向签名核验。")
    values["demoPred"] = "“"+demo["prediction"]+"”" if demo["prediction"] else "空字符串"
    output = "\n".join("\\newcommand{\\"+k+"}{"+v+"}" for k,v in values.items())+"\n"
    (ROOT/"report/mixed_values.tex").write_text(output,encoding="utf-8")


if __name__ == "__main__":
    main()
