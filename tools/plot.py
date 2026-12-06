"""Regenerate the report's vector figures from repository inputs."""
from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "data" / "tables"
OUT = ROOT / "figures"
BLUE, GRAY, ORANGE = "#1f77b4", "#555b60", "#ba5408"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.labelcolor": "#222222", "text.color": "#222222"})


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def worked_comparison():
    # Exactly the illustrative probabilities specified in Section 1.
    matrix = np.array([[.5,.51,.51],[.49,.5,.99],[.49,.01,.5]])
    fig, (left, right) = plt.subplots(1, 2, figsize=(6,1.75), width_ratios=[1,1.38],
                                    layout="constrained")
    left.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for (i,j), value in np.ndenumerate(matrix):
        left.text(j, i, f"{value:.2f}", ha="center", va="center",
                  color="white" if value > .68 else "black", fontsize=9)
    left.set(xticks=range(3), xticklabels=list("ABC"), yticks=range(3), yticklabels=list("ABC"),
             xlabel="Opponent", ylabel="Answer")
    y = np.arange(3)
    right.barh(y, matrix.mean(axis=1), color=[GRAY, BLUE, GRAY], height=.51)
    right.set(yticks=y, yticklabels=list("ABC"), xlim=(0, .86), ylim=(2.55,-.55),
              xlabel="Win probability vs. uniform opponent")
    for i, value in enumerate(matrix.mean(axis=1)):
        right.text(value+.025, i, f"{value:.3f}", va="center")
    save(fig, "worked-comparison")


def speed_window():
    u = np.geomspace(1/16, 16, 600)
    strength = 2.5
    fig, ax = plt.subplots(figsize=(5.7,1.85), layout="constrained")
    ax.axvspan(.25, 4, facecolor="#f6e4d6")
    ax.plot(u, u+2+1/u, color=BLUE, lw=2)
    ax.axhline(strength**2, color=GRAY, ls="--", lw=1.2)
    ax.text(.074, 6.7, r"$\Omega^2=6.25$", fontsize=9)
    ax.text(1, 7.7, "Unstable", ha="center", color=ORANGE, fontweight="bold")
    ax.scatter([.25,4], [6.25]*2, c=ORANGE, s=25, zorder=5)
    ax.set(xscale="log", xlim=(1/16,16), ylim=(3.3,11.2),
           ylabel="Squared strength", xlabel=r"Normalized reward speed $u=\alpha/(4n)$")
    ax.set_xticks([1/16,.25,1,4,16], ["1/16","1/4","1","4","16"])
    ax.minorticks_off()
    save(fig, "speed-window")


def intro_reward_window():
    # Dominant root of (z + u)(z + 1) = i u Omega in Theorem 9.
    strength = 2.5
    u = np.geomspace(1/12, 8, 600)
    growth = (np.sqrt((u - 1)**2 + 4j * u * strength).real - (u + 1)) / 2
    fig, ax = plt.subplots(figsize=(5.7, 1.72), layout="constrained")
    ax.axvspan(1/4, 4, color="#f8ebe2")
    ax.axhline(0, color=GRAY, lw=0.9, ls="--")
    ax.plot(u, growth, color=BLUE, lw=2)
    ax.scatter([1/4, 4], [0, 0], color=ORANGE, s=22, zorder=3)
    for x, text, color in [(0.145, "Stable", GRAY), (1, "Unstable", ORANGE),
                           (5.65, "Stable", GRAY)]:
        ax.text(x, 0.17, text, color=color, ha="center", va="center", fontsize=10)
    ax.set(xscale="log", xlim=(u[0], u[-1]), ylim=(-0.29, 0.2),
           ylabel="Local growth rate", xlabel="Reward speed relative to policy (normalized)")
    ax.set_xticks([1/8, 1/4, 1, 4, 8], ["1/8", "1/4", "1", "4", "8"])
    ax.set_yticks([-0.2, -0.1, 0, 0.1])
    ax.minorticks_off()
    save(fig, "intro-reward-window")


def resolution():
    source = json.loads((TABLES / "agreement.json").read_text())
    groups = [("Synthetic, with extensions", "with_derived_extensions"),
              ("Real matrices", "real_P_dynamics"), ("All", "all_theorem_cells")]
    fig, ax = plt.subplots(figsize=(5.9,1.82), layout="constrained")
    for i, (label,key) in enumerate(groups):
        row=source[key]
        strict, conditional=(100*row[k] for k in ("strict","resolved_only"))
        ax.plot([strict,conditional],[i,i],color="#b6bbbd",zorder=1)
        ax.plot(strict,i,"s",color=GRAY,label="All cells" if i==0 else None)
        ax.plot(conditional,i,"o",color=BLUE,label="Resolved cells" if i==0 else None)
        ax.annotate(f"{strict:.1f}",(strict,i),(-7,0),textcoords="offset points",ha="right",va="center")
        ax.annotate(f"{conditional:.1f}",(conditional,i),(6,0),textcoords="offset points",va="center")
    ax.set(xlim=(70,106),ylim=(2.5,-.55),yticks=range(3),yticklabels=[g[0] for g in groups],
           xticks=[75,80,85,90,95,100],xlabel="Agreement with predicted stability (%)")
    ax.grid(axis="x",linestyle=":",alpha=.35);ax.set_axisbelow(True)
    ax.legend(loc="lower center",bbox_to_anchor=(.54,1),ncols=2,frameon=False,fontsize=9)
    save(fig, "resolution")


def judge_cycles():
    rows=[r for r in csv.DictReader((TABLES / "rewardbench2.csv").open())
          if r["subset"]=="all" and r["metric"]=="cycle"]
    fig,ax=plt.subplots(figsize=(5.7,2.85),layout="constrained")
    labels=[]
    for i,r in enumerate(rows):
        name=r["configuration"].replace(" (CPU fp32)","").replace(" (primary)","")
        labels.append(name)
        v,lo,hi=[100*float(r[k]) for k in ("mean","low","high")]
        primary="primary" in r["configuration"]
        ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt="D" if primary else "o",
                    color=ORANGE if primary else BLUE,ms=5 if primary else 4,capsize=2)
    ax.set(yticks=range(len(rows)),yticklabels=labels,xlim=(0,12),
           xlabel="Prompts with a directed cycle (%)")
    ax.tick_params(axis="y",labelsize=8.4);ax.invert_yaxis()
    ax.grid(axis="x",linestyle=":",alpha=.45);ax.set_axisbelow(True)
    save(fig, "judge-cycles")


def inference_pipelines():
    m = json.loads((TABLES / "precision-panel.json").read_text())["metrics"]
    pipelines = [("CPU · Hugging Face · fp32", "vs_cpu_hf_fp32_share_no_condorcet_ref"),
                 ("H100 · Hugging Face · bf16", "vs_h100_hf_bf16_share_no_condorcet_ref"),
                 ("H100 · vLLM · bf16", "this_share_no_condorcet")]
    fig, ax = plt.subplots(figsize=(5.8,1.65),layout="constrained")
    for i, (name, key) in enumerate(pipelines):
        value = m[key]
        ax.barh(i,100*value,color=BLUE if i==2 else GRAY,height=.46)
        ax.text(100*value+1.2,i,f"{round(value*m['items'])}/{m['items']}",va="center")
    ax.set(yticks=range(3),yticklabels=[name for name,_ in pipelines],xlim=(0,57),
           xticks=range(0,51,10),xlabel="Items without a strict winner (%)")
    ax.invert_yaxis()
    save(fig,"inference-pipelines")


def trajectory_outcomes():
    g = json.loads((TABLES / "trajectory-outcomes.json").read_text())["groups"]
    rows = [("Small start\n(local score)", g["small"]),
            ("Large start\n(separate)", g["large"])]
    keys = [("fixed_point_convergence", "Fixed-point convergence", BLUE),
            ("local_growth_evidence", "Local growth only", "#e69f00"),
            ("sustained_nonlinear_fates", "Sustained oscillation", "#009e73"),
            ("unresolved", "Unresolved", "#9aa0a6")]
    fig, ax = plt.subplots(figsize=(6.2, 1.85), layout="constrained")
    for i, (_, counts) in enumerate(rows):
        total = sum(counts.values())
        left = 0.0
        for k, label, color in keys:
            w = counts[k] / total
            ax.barh(i, w, left=left, height=0.52, color=color,
                    label=label if i == 0 else None)
            left += w
    ax.set(xlim=(0, 1), yticks=range(len(rows)), yticklabels=[r[0] for r in rows],
           xlabel="Share of tested cells (unresolved cells retained)")
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.02), ncols=2,
              frameon=False, fontsize=8.8)
    save(fig, "n99-pooled-four-groups")


def heldout_gains():
    labels_map = {
        ("arena", "prompt"): "Chatbot Arena (prompt)",
        ("rapidata-style", "prompt"): "Rapidata style (prompt)",
        ("rapidata-coherence", "prompt"): "Rapidata coherence (prompt)",
        ("rapidata-alignment", "prompt"): "Rapidata alignment (prompt)",
        ("r6", "prompt"): "Aspect-panel control (prompt)",
        ("prism", "prompt"): "PRISM (prompt)",
        ("summarize", "rater"): "Summarize (rater)",
        ("axis", "rater"): "Summarize axis (rater)",
        ("multipref", "rater"): "MultiPref (rater)",
        ("prism", "rater"): "PRISM (rater)",
    }
    rows = [r for r in csv.DictReader((TABLES / "heldout-gains.csv").open())
            if r["model"] == "best_cyclic" and r["strict"] == "True"]
    fig, ax = plt.subplots(figsize=(6.2, 2.7), layout="constrained")
    ax.axvline(0.0, color="#8a8f94", lw=1.0, zorder=1)
    y_labels = []
    for i, r in enumerate(rows):
        y_labels.append(labels_map[(r["dataset"], r["scheme"])])
        v = float(r["gain_per_vote"])
        lo = float(r["ci_low"])
        hi = float(r["ci_high"])
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o",
                    color=ORANGE if lo > 0 else BLUE, ms=4.5, lw=1.4, zorder=3)
    ax.set(yticks=range(len(rows)), yticklabels=y_labels,
           xlabel="Held-out log-likelihood gain per vote (nats, 95% group bootstrap)")
    ax.tick_params(axis="y", labelsize=8.6)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.set_axisbelow(True)
    save(fig, "n21-heldout-gains-r21135")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    worked_comparison()
    speed_window()
    intro_reward_window()
    resolution()
    judge_cycles()
    inference_pipelines()
    trajectory_outcomes()
    heldout_gains()
