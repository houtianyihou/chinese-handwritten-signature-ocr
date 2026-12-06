"""Plot the locked decoder accuracy differences and measured single-image latencies."""
import os
from pathlib import Path
from sig_v3_protocol import METHODS,V3,read

os.environ.setdefault("MPLCONFIGDIR",str(V3/"runtime/mpl_cache"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager,pyplot as plt
import numpy as np

def main():
    for path in ("/mnt/c/Windows/Fonts/msyh.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        if Path(path).is_file():
            font_manager.fontManager.addfont(path)
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams.update({"font.size":10,"axes.unicode_minus":False})
    result=read(V3/"test/summary.json")["tasks"]
    latency=read(V3/"benchmark/latency.json")["tasks"]
    tasks=["lines","short","single","full_gnt","names","msds"]
    names=["正文行","随机短串","排版单字","原始单字","拼接姓名","MSDS 签名"]
    labels=["Greedy","Beam","Best-of-8","Best-of-16"]
    colors=["#74817c","#3c79ab","#e18942","#086653"]
    fig,(left,right)=plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={"width_ratios":[1.1,1]},
                                  sharey=True,layout="constrained")
    y=np.arange(len(names))
    left.axvline(0,color="#8b9690",lw=1)
    for j,m in enumerate(METHODS[1:],1):
        yy=y+0.15*(j-2)
        est=np.array([result[t]["models"][m]["paired_vs"]["greedy"]["exact_delta_pp"] for t in tasks])
        left.hlines(yy,est[:,1],est[:,2],color=colors[j],linewidth=1.35)
        left.scatter(est[:,0],yy,s=24,color=colors[j],label=labels[j],zorder=3)
    for j,m in enumerate(METHODS):
        timed=[latency[t]["methods"][m]["mean_ms"] for t in tasks]
        right.scatter(timed,y+0.12*(j-1.5),label=labels[j],s=26,color=colors[j],zorder=3)
    left.set_yticks(y,names)
    left.invert_yaxis()
    left.set_title("各解码器相对 Greedy 的整串正确率变化",loc="left")
    left.set_xlabel("百分点，横线为配对 95% 区间")
    right.set_title("同一权重的平均单图推理耗时",loc="left")
    right.set_xlabel("毫秒，预热后单张调用")
    right.set_xlim(left=0)
    for ax in (left,right):
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="x",color="#e1e5e1",linewidth=.7)
    right.legend(loc="upper left",fontsize=8,frameon=False)
    fig.savefig(V3/"test/decoders.png",facecolor="white",dpi=160)
    plt.close(fig)
if __name__=="__main__":
    main()
