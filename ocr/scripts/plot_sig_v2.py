"""Render the locked ablation and real validation curves as a course-report figure."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"artifacts/sig_v2"


def read(path):
    return json.loads(path.read_text())


def main():
    for filename in ("/mnt/c/Windows/Fonts/msyh.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                     "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(filename).is_file():
            font_manager.fontManager.addfont(filename)
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=filename).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus":False,"font.size":10,"axes.titleweight":"bold"})
    summary=read(OUT/"stage5_test/summary.json")
    stages=["pretrained","hwdb2","mixed","stage1","stage3","stage4"]
    tasks=["lines","short","single","names","msds","full_gnt"]
    fig,(curve,table)=plt.subplots(1,2,figsize=(14,5.2),gridspec_kw={"width_ratios":[1,1.65]},layout="constrained")
    for label,folder,color,offset in [("Stage 3","stage3_e2e_transformer","#087268",0),
                                      ("Stage 4","stage4_hybrid_attn","#b05b2f",14)]:
        hist=read(OUT/folder/"history.json")
        epoch=read(OUT/folder/"selection.json")["selected_epoch"]
        xx=[r["epoch"]+offset for r in hist]
        yy=[100*r["score"] for r in hist]
        curve.plot(xx,yy,"o-",ms=3,color=color,label=label,lw=1.7)
        curve.scatter([offset+epoch],[yy[epoch-1]],s=95,marker="*",color=color,zorder=3)
    curve.set(xlabel="累计训练轮数",ylabel="四域验证平均错误（%）",xticks=[1,4,7,10,14,17,21])
    curve.set_title("逐轮验证与 EMA 权重选择",loc="left",pad=14)
    curve.grid(axis="y",color="#d9e2e1",linewidth=.7)
    curve.spines[["right","top"]].set_visible(False)
    curve.legend(frameon=False)
    v=np.array([[100*summary[t][s]["exact_rate"] for t in tasks] for s in stages])
    palette=LinearSegmentedColormap.from_list("accuracy",["#f3f8f7","#9ecbc2","#006d65"])
    table.imshow(v,vmin=0,vmax=100,cmap=palette,aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            table.text(j,i,f"{v[i,j]:.1f}",ha="center",va="center",color="white" if v[i,j]>73 else "#102c2c")
    table.set_xticks(range(6),["正文行\n10,449","拼接短串\n2,700","排版单字\n2,700","拼接姓名\n41","MSDS\n17","原始单字\n776,523"])
    table.set_yticks(range(6),["预训练","仅正文","旧混合","Stage 1","Stage 3","Stage 4"])
    table.tick_params(length=0,pad=6)
    for spine in table.spines.values():
        spine.set_visible(False)
    table.set_title("六组独立测试的完整转写正确率（%）",loc="left",pad=14)
    fig.savefig(OUT/"stage5_test/ablation.png",dpi=165,bbox_inches="tight",facecolor="white")
    plt.close(fig)

if __name__=="__main__":
    main()
