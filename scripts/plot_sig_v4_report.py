"""Plot six matched V4 domains using paired differences and measured singleton latency."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(path, summary, latency, names):
    tasks = ("lines","short","single","full_gnt","names","msds")
    display = ("HWDB2 lines","HWDB1 short strings","HWDB1 laid-out glyphs","Full GNT","Composed names","MSDS signatures")
    fig, axes = plt.subplots(2,3,figsize=(12.5,7.4),layout="constrained")
    colors = ("#405a70","#247e77","#bd6a2a","#5b55a0","#8e3e65")
    for ax, k, caption in zip(axes.flat,tasks,display,strict=True):
        methods = summary["tasks"][k]["models"]
        for j, (m, label) in enumerate(names.items()):
            delta, low, high = methods[m]["paired_vs"]["greedy"]["exact_delta_pp"]
            ax.plot((low,high),(j,j),color=colors[j],lw=2)
            ax.plot(delta,j,"o",color=colors[j],ms=5)
            ax.text(1.01,j,f"{latency['tasks'][k]['methods'][m]['mean_ms']:.1f} ms",
                    va="center",transform=ax.get_yaxis_transform(),fontsize=8)
        ax.axvline(0,lw=.9,color="#a2a9ad",ls="--",zorder=0)
        ax.set_title(f"{caption} (n = {methods['greedy']['images']:,})", fontsize=11,weight="bold",loc="left")
        ax.set_yticks(range(len(names)),list(names.values()),fontsize=8.5)
        ax.set_ylim(len(names)-.45,-.55)
        ax.tick_params(axis="x",labelsize=8)
        ax.grid(axis="x",alpha=.15)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.set_xlabel("Exact-match difference vs greedy (pp)",fontsize=9)
    fig.suptitle("Fixed V4 weights: exact-match differences, paired 95% intervals, and mean latency",weight="bold",fontsize=14)
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    from lock_sig_v4 import verify
    from sig_v4_protocol import V4, LOCK, METHODS, read, sha
    verify()
    s, latency = read(V4/"test/summary.json"), read(V4/"benchmark/latency.json")
    assert s["lock_sha256"] == latency["lock_sha256"] == sha(LOCK)
    labels = dict(zip(METHODS, ("Greedy","Beam","Progressive","Best-of-8","Best-of-16"), strict=True))
    plot(V4/"test/decoders.png", s, latency, labels)
