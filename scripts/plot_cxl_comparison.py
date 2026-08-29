#!/usr/bin/env python3
"""CXL comparison figures (CHAT_OLD bar style: pastel + black edges + hatches).

Data: cxl/ Insert + Transaction MOPS tables (7 systems x YCSB A/B/C/D).
Outputs cxl_insert.{pdf,png} and cxl_txn.{pdf,png}.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORKLOADS = ["YCSB\nLOAD", "YCSB\nA", "YCSB\nB", "YCSB\nC", "YCSB\nD"]

# Single representative insert value per system (the four insert columns
# are nearly flat; use their mean) followed by the four txn columns.
def merged():
    out = {}
    for name in INSERT:
        ins = sum(INSERT[name]) / len(INSERT[name])
        out[name] = [ins] + TXN[name]
    return out

INSERT = {
    "CHAT":       [55.324, 55.119, 54.635, 55.072],
    "ARTOLC":    [25.075, 25.098, 25.041, 25.038],
    "HydraList":  [31.956, 31.625, 31.809, 31.796],
    "Wormhole":   [5.467, 5.324, 5.498, 5.609],
    "BTreeOLC": [5.717, 5.689, 5.702, 5.722],
    "HOT":        [12.229, 12.154, 12.061, 12.142],
    "Masstree":   [7.275, 7.353, 6.764, 6.881],
}
TXN = {
    "CHAT":       [81.512, 113.789, 118.128, 201.615],
    "ARTOLC":    [2.981, 82.199, 99.086, 98.225],
    "HydraList":  [13.175, 38.211, 40.816, 44.572],
    "Wormhole":   [4.106, 16.624, 26.178, 22.371],
    "BTreeOLC": [5.431, 29.654, 31.735, 29.110],
    "HOT":        [64.430, 64.614, 66.595, 53.631],
    "Masstree":   [4.375, 16.547, 19.188, 20.286],
}
DATA = merged()

# CHAT_OLD house style (draw2.py/draw5.py): pastel fills, black edges,
# per-system hatches (same palette as plot_q1_comparison.py).
STYLE = {
    "CHAT":       {"color": "#C0C5EF", "hatch": "x"},
    "ARTOLC":    {"color": "#EFC5C0", "hatch": "//"},
    "HydraList":  {"color": "#A8D1B1", "dark": "#7aab89", "hatch": "\\\\"},
    "Wormhole":   {"color": "#A9DFE5", "hatch": "-"},
    "BTreeOLC": {"color": "#E8E8A8", "hatch": "|"},
}
SYSTEMS = ["CHAT", "ARTOLC", "HydraList", "Wormhole", "BTreeOLC"]


def draw(data, ylabel, out_base, legend):
    x = np.arange(len(WORKLOADS))
    n_sys = len(SYSTEMS)
    width = 0.8 / n_sys
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    for i, name in enumerate(SYSTEMS):
        vals = data[name]
        pos = x - 0.4 + width / 2 + i * width
        st = STYLE[name]
        bars = ax.bar(pos, vals, width * 0.92, label=name,
                      color=st["color"], hatch=st["hatch"],
                      edgecolor="black", linewidth=1.0, zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(WORKLOADS)
    ax.set_ylim(0, 225)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    if legend:
        hs, ls = ax.get_legend_handles_labels()
        fig.legend(hs, ls, loc="upper center", bbox_to_anchor=(0.545, 0.995),
                   ncol=3, frameon=False, columnspacing=0.8,
                   handlelength=1.0, handletextpad=0.35, labelspacing=0.35)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.subplots_adjust(left=0.156, bottom=0.18, right=0.935, top=0.86)
    fig.savefig(out_base + ".pdf")
    fig.savefig(out_base + ".png", dpi=300)
    plt.close(fig)
    print("wrote", out_base + ".pdf/png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cxl")
    args = ap.parse_args()
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": 0.5,
    })
    draw(DATA, "Throughput (Mops/s)", args.out, legend=True)


if __name__ == "__main__":
    main()
