"""Five recovery-sweep figures from GRPO histories; no training or checkpoint loading."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from length_gen2.plot import load, mean_se
from length_gen2.sweep import PATTERNS, CONTROLS


def figure_data(runs, init="primary"):
    groups=defaultdict(list)
    for r in runs:
        rid=r["cfg"].get("sweep_run")
        if rid and r["name"].startswith(f"sweep_{init}_"):
            groups[rid].append(r)
    return dict(groups)


def stat(rs,key,mode="sampled",h=8):
    return mean_se([r["evals"][-1][mode].get(f"uniform_H{h}",{}).get(key) for r in rs])


def series(rs,key,mode):
    its=sorted({e["iter"] for r in rs for e in r["evals"]})
    stats=[mean_se([e[mode]["uniform_H8"].get(key) for r in rs for e in r["evals"] if e["iter"]==it and "uniform_H8" in e[mode]]) for it in its]
    return its,*np.array(stats).T


def render(groups,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    colors={"T":"#2463A6","M":"#C04C36"}
    pattern_families=[("Beginning",[f"B{k}" for k in range(1,5)]),
                      ("Middle",[f"M{k}" for k in range(1,5)]),
                      ("Spread",[p for p in PATTERNS if p.startswith("S")])]
    def finish(fig,name):
        fig.tight_layout();fig.savefig(out/name,dpi=180,bbox_inches="tight");plt.close(fig)
    def axis(ax,x="",y="",pct=True):
        ax.set_xlabel(x);ax.set_ylabel(y);ax.grid(alpha=.22);ax.spines[["top","right"]].set_visible(False)
        if pct: ax.set_ylim(-.035,1.035);ax.yaxis.set_major_formatter(PercentFormatter(1))
    # 1. Final success curves, grouped by credit and decoding type; controls shown separately.
    fig,axs=plt.subplots(4,2,figsize=(13,13),sharex=True,sharey=True)
    for row,(family,patterns) in enumerate(pattern_families+[("Controls + local comparison",[])]):
        for col,mode in enumerate(("greedy","sampled")):
            ax=axs[row,col];ax.set_title(f"{family} — {mode}")
            ids=[f"{p}-{c}" for p in patterns for c in ("T","M")] if patterns else [*CONTROLS,"L-B1-T","L-B1-M"]
            for rid in ids:
                if rid not in groups: continue
                its,mu,se=series(groups[rid],"final_acc",mode)
                ax.plot(its,mu,label=rid,ls="--" if rid.endswith("-M") else "-",lw=1.6)
                ax.fill_between(its,mu-se,mu+se,alpha=.08)
            axis(ax,"GRPO iteration" if row==3 else "","Final accuracy")
            if ax.lines: ax.legend(fontsize=7,ncol=2)
    fig.suptitle("Eight-swap success vs GRPO iteration (mean ± SE)");finish(fig,"success_vs_iteration.png")
    # 2. Contiguous blocks: number of corruptions vs results.
    fig,axs=plt.subplots(2,2,figsize=(10,7),sharey=True)
    for row,(family,prefix) in enumerate((("Beginning","B"),("Middle","M"))):
        for col,(key,title) in enumerate((("block_next_recovery","Next clean state correct"),("final_acc","Final answer correct"))):
            ax=axs[row,col];ax.set_title(f"{family}: {title}")
            for c in ("T","M"):
                xs=[k for k in range(1,5) if f"{prefix}{k}-{c}" in groups]
                if xs:
                    mu,se=np.array([stat(groups[f"{prefix}{k}-{c}"],key) for k in xs]).T
                    ax.errorbar(xs,mu,yerr=se,marker="o",color=colors[c],label="Trajectory" if c=="T" else "Myopic")
            axis(ax,"Consecutive corrupted steps",title);ax.set_xticks(range(1,5))
            if ax.lines: ax.legend()
    fig.suptitle("Consecutive corruption (sampled)");finish(fig,"consecutive_corruption.png")
    # 3. Matched gap/count comparisons.
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for ax,(key,title) in zip(axs,(("gap_recovery","Recovery before next corruption"),("final_acc","Final answer correct"))):
        for count in (2,3,4):
            for c in ("T","M"):
                xs=[gap for gap in (1,2,3) if f"S{count}G{gap}-{c}" in groups]
                if xs:
                    mu,se=np.array([stat(groups[f"S{count}G{gap}-{c}"],key) for gap in xs]).T
                    ax.errorbar(xs,mu,yerr=se,marker={2:"o",3:"s",4:"^"}[count],ls="-" if c=="T" else "--",color=colors[c],label=f"{count} errors / {c}")
        axis(ax,"Clean steps between corruptions",title);ax.set_xticks([1,2,3])
        if ax.lines: ax.legend(fontsize=8)
    fig.suptitle("Spacing with corruption count held fixed (sampled)");finish(fig,"spaced_corruption.png")
    # 4. Natural exploitation and true rejoin, not final-only correctness.
    fig,ax=plt.subplots(figsize=(10,6))
    for rid,rs in groups.items():
        if rid in CONTROLS: continue
        x,xe=stat(rs,"exploit_rate");y,ye=stat(rs,"trace_recover_given_exploit")
        if np.isfinite(x) and np.isfinite(y):
            ax.errorbar(x,y,xerr=xe,yerr=ye,marker="o",color=colors[rid[-1]],ls="none")
            ax.annotate(rid,(x,y),fontsize=8,xytext=(4,4),textcoords="offset points")
    axis(ax,"Exploitation rate","Trace rejoin conditional on exploitation")
    ax.set_xlim(-.035,1.035);ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Exploit and recover (sampled); undefined conditional rates omitted")
    finish(fig,"exploit_vs_recovery.png")
    # 5. Identical forced prefixes at every nonterminal position (controls + pilot).
    fig,axs=plt.subplots(2,2,figsize=(13,8),sharey=True,sharex=True)
    for row,variant in enumerate(("inject","inject_unseen")):
        for col,temp in enumerate((0.,1.)):
            ax=axs[row,col]
            for rid,rs in groups.items():
                if rid not in CONTROLS and rid not in ("B1-T","B1-M","B3-T","B3-M","M1-T","M1-M","S3G1-T","S3G1-M","L-B1-T","L-B1-M"): continue
                vals=[]
                for t in range(7):
                    xs=[p["rejoin"] for r in rs for p in r["evals"][-1].get("probe",{}).get("uniform_H8",[]) if p["t"]==t and p["variant"]==variant and p.get("temperature",0.)==temp]
                    vals.append(mean_se(xs))
                mu,se=np.array(vals).T
                ax.plot(range(1,8),mu,marker="o",ms=3,label=rid);ax.fill_between(range(1,8),mu-se,mu+se,alpha=.08)
            ax.set_title(("Targeted" if row==0 else "Unseen")+" error / "+("greedy" if col==0 else "sampled"))
            axis(ax,"Injected error position","Trace rejoin")
            if ax.lines: ax.legend(fontsize=7,ncol=2)
    fig.suptitle("Recovery from matched forced-error prefixes (last evaluation)");finish(fig,"forced_error_recovery.png")


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir",default="length_gen2/results/recovery_v2/runs")
    ap.add_argument("--out-dir",default="length_gen2/results/recovery_v2/figs/sweep")
    ap.add_argument("--init",default="primary_h64")
    a=ap.parse_args(argv)
    groups=figure_data(load(a.runs_dir),a.init)
    if not groups: raise SystemExit("No recovery sweep histories found")
    render(groups,a.out_dir)

if __name__=="__main__": main()
