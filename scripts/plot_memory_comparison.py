#!/usr/bin/env python3
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = {
    "CHAT": 3823693376 / 1e9,
    "ART-OLC": 1789601912 / 1e9,
    "HydraList": (2905511304 + 2904156624) / 2 / 1e9,
    "Wormhole": 4635880224 / 1e9,
    "B+tree-OLC": 2368368640 / 1e9,
}
STYLE = {
    "CHAT": {"color": "#A9B4E8", "hatch": "x"},
    "ART-OLC": {"color": "#E9B8A9", "hatch": "/"},
    "HydraList": {"color": "#A8D1B1", "hatch": "\\"},
    "Wormhole": {"color": "#A9D9E2", "hatch": "-"},
    "B+tree-OLC": {"color": "#DDD9A6", "hatch": "|"},
}
plt.rcParams.update({
    "font.size": 8.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(5.4, 2.65))
x = np.arange(len(DATA))
for i, (name, value) in enumerate(DATA.items()):
    st = STYLE[name]
    bar = ax.bar(i, value, width=0.58, color=st["color"], hatch=st["hatch"],
                 edgecolor="#333333", linewidth=0.75, zorder=3)[0]
    ax.text(bar.get_x() + bar.get_width() / 2, value + 0.07,
            f"{value:.2f}", ha="center", va="bottom", fontsize=8, color="#333333", zorder=4)
ax.set_xticks(x)
ax.set_xticklabels(list(DATA))
ax.set_ylabel("Memory consumption (GB)")
ax.set_ylim(0, 5.2)
ax.set_yticks(np.arange(0, 5.1, 1.0))
ax.grid(axis="y", linestyle=":", linewidth=0.65, alpha=0.45, zorder=0)
ax.set_axisbelow(True)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
fig.tight_layout()
out = "bench/unified/results/memory_comparison_100M"
fig.savefig(out + ".pdf", bbox_inches="tight")
fig.savefig(out + ".png", dpi=300, bbox_inches="tight")
print(out + ".pdf")
print(out + ".png")
