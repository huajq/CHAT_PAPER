#!/usr/bin/env python3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# CHAT values are the final values supplied by the user on 2026-11-02.
# Baselines use the short-scan (1..100) results; BTree uses official pair-layout.
DATA = {
    "CHAT": [12.239, 11.819, 23.891, 48.588],
    "ART-OLC": [21.106, 34.192, 47.874, 28.701],
    "HydraList": [48.561, 66.268, 70.617, 68.682],
    "Wormhole": [15.558, 29.874, 54.554, 65.932],
    "B+tree-OLC": [47.991, 91.252, 145.596, 122.197],
}
STYLE = {
    "CHAT": {"color": "#4C72B0", "marker": "o"},
    "ART-OLC": {"color": "#DD8452", "marker": "s"},
    "HydraList": {"color": "#55A868", "marker": "^"},
    "Wormhole": {"color": "#4CB6C9", "marker": "D"},
    "B+tree-OLC": {"color": "#882255", "marker": "X"},
}
plt.rcParams.update({
    "font.size": 7.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 6.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(2.45, 2.1))
xs = np.arange(4)
for name, values in DATA.items():
    style = STYLE[name]
    solid = name == "CHAT"
    ax.plot(xs, values, label=name, color=style["color"], marker=style["marker"],
            linewidth=1.9 if solid else 1.3, markersize=6.5 if solid else 5.5,
            markerfacecolor=style["color"] if solid else "none",
            markeredgecolor=style["color"], markeredgewidth=1.0,
            zorder=4 if solid else 3)
ax.set_xticks(xs)
ax.set_xticklabels(["1", "2", "4", "8"])
ax.set_xlim(-0.15, 3.15)
ax.set_ylim(bottom=0)
ax.set_yticks([0, 50, 100, 150])
ax.set_facecolor("white")
ax.set_xlabel("NUMA domains", fontsize=7.5)
ax.grid(True, linestyle=":", alpha=0.5, linewidth=0.5)
fig.tight_layout()
out = "bench/unified/results/numa-line/numa_line_e"
fig.savefig(out + ".pdf", bbox_inches="tight")
fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
print(out + ".pdf")
print(out + ".png")
