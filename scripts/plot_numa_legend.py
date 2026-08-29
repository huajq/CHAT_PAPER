#!/usr/bin/env python3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

items = [
    ("CHAT", "#4C72B0", "o"),
    ("ARTOLC", "#DD8452", "s"),
    ("HydraList", "#55A868", "^"),
    ("Wormhole", "#4CB6C9", "D"),
    ("BTreeOLC", "#882255", "X"),
]
handles = []
for name, color, marker in items:
    solid = name == "CHAT"
    handles.append(Line2D([0], [0], color=color, marker=marker,
                          linewidth=1.9 if solid else 1.3,
                          markersize=7 if solid else 6,
                          markerfacecolor=color if solid else "none",
                          markeredgecolor=color, markeredgewidth=1.0,
                          label=name))
fig, ax = plt.subplots(figsize=(10, 0.55))
ax.axis("off")
ax.legend(handles=handles, loc="center", ncol=5, frameon=False,
          handlelength=1.8, handletextpad=0.5, columnspacing=1.8,
          fontsize=10)
fig.tight_layout()
out = "bench/unified/results/numa-line/numa_line_legend"
fig.savefig(out + ".pdf", bbox_inches="tight", transparent=False)
fig.savefig(out + ".png", dpi=300, bbox_inches="tight", transparent=False)
print(out + ".pdf")
print(out + ".png")
