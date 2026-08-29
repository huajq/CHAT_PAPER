#!/usr/bin/env python3
"""Write-path protocol evidence (6.2.3), single panel.

Protocol events per operation (log y): ART-OLC restarts and write-lock
upgrades vs CHAT minimal-lock restarts and CAS retries, for YCSB LOAD
(uniform insert) and YCSB A (50/50 mix).

Data: bench/unified/results/pmu-write (3 reps, gated phase windows,
CHAT_MBD counters on both trees).

Style: aligned with the numa_line strip — full thin box frame, dashed
light-grey y grid below the bars, legend strip above, rotated value
labels to avoid collisions, plain-weight workload group labels.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# (group, metric, artolc, chat)
ROWS = [("YCSB LOAD", "restarts", 0.0, 1.1e-6),
        ("YCSB LOAD", "lockUpg/\nretry", 0.55, 5.7e-6),
        ("YCSB A", "restarts", 0.198, 1.1e-5),
        ("YCSB A", "lockUpg/\nretry", 1.48, 5.1e-6)]
GROUPS = ["YCSB LOAD", "YCSB A"]

C_ART = "#EFC5C0"
C_CHAT = "#C0C5EF"
FLOOR = 1e-6


def fmt(v):
    if v <= 0:
        return "0"
    s = "%.2g" % v
    return s.replace("e-0", "e-").replace("e+0", "e+")


plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 9,
                     "xtick.labelsize": 8, "ytick.labelsize": 8.5,
                     "pdf.fonttype": 42, "ps.fonttype": 42})

fig, ax = plt.subplots(figsize=(3.0, 2.05))
# cluster positions with a wider gap between workload groups
pos, xt, xl = [], [], []
for gi in range(2):
    for mi in range(2):
        pos.append(gi * 5.0 + mi * 2.0)
for p, (g, m, av, cv) in zip(pos, ROWS):
    for xi, (val, col, hat) in enumerate(
            [(av, C_ART, "//"), (cv, C_CHAT, "xx")]):
        if val <= 0:
            continue
        x = p + (-0.26 if xi == 0 else 0.26)
        ax.bar([x], [val], 0.52, color=col, hatch=hat,
               edgecolor="black", linewidth=0.8)
    xt.append(p)
    xl.append(m)
ax.set_xticks(xt)
ax.set_xticklabels(xl)
for gi, g in enumerate(GROUPS):
    ax.text(gi * 5.0 + 1.0, -0.26, g, transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=9, clip_on=False)

ax.set_yscale("log")
ax.set_ylim(1e-6, 10)
ax.set_yticks([1e-6, 1e-4, 1e-2, 1e0])
ax.set_ylabel("events per op (log)")
ax.set_xlim(-1.05, pos[-1] + 1.05)
ax.grid(axis="y", which="major", linestyle="--", color="#b3b3b3",
        linewidth=0.6)
ax.set_axisbelow(True)
for side in ("top", "right", "left", "bottom"):
    ax.spines[side].set_linewidth(0.8)
ax.tick_params(width=0.8, length=3)
ax.tick_params(which="minor", left=False)

handles = [Patch(facecolor=C_ART, hatch="//", edgecolor="black",
                 linewidth=0.7, label="ARTOLC"),
           Patch(facecolor=C_CHAT, hatch="xx", edgecolor="black",
                 linewidth=0.7, label="CHAT")]
ax.legend(handles=handles, loc="upper left", frameon=False,
          fontsize=8, handlelength=1.4, handletextpad=0.4,
          borderaxespad=0, labelspacing=0.35, bbox_to_anchor=(0.005, 1.0))
fig.subplots_adjust(left=0.21, bottom=0.24, right=0.97, top=0.93)
fig.savefig("pmu_write.pdf")
fig.savefig("pmu_write.png", dpi=300)
print("wrote pmu_write.pdf/png")
