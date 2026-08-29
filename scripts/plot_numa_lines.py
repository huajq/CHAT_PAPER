#!/usr/bin/env python3
"""NUMA scale-up strip: 1x5 panels (LOAD, A, B, C, D) sharing one page.

Data: bench/unified/results/consolidated_results.json
  - numa_line: d1/2/4 cells, mean over reps
  - eval_q1:   d8 cells (384T; CHAT = deleg192c4; CHAT C drops stalled rep)

Layout rules (aligned with ARCTIC/CHIME small-panel style):
  - no per-panel legend; a separate horizontal legend strip
    (numa_line_legend.pdf) is placed above the panels in LaTeX;
  - no gridlines, light spines, <=4 y ticks, x ticks 1/2/4/8;
  - taller-than-wide panels (~1:1.15) so fonts stay readable when
    LaTeX scales panels to ~0.19\textwidth;
  - y label only on the first panel; x label on every panel;
  - CHAT: solid filled markers, thicker line;
    baselines: open markers, thinner line.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CONSOLIDATED = "/home/huajq/CHAT/bench/unified/results/consolidated_results.json"
DOMS = [1, 2, 4]

SYSTEMS = ["CHAT", "ARTOLC", "HydraList", "Wormhole", "BTreeOLC"]
IDX = {"CHAT": "chat", "ARTOLC": "artolc", "HydraList": "hydralist",
       "Wormhole": "wormhole", "BTreeOLC": "btreeolc"}
STYLE = {
    "CHAT":       {"color": "#2E5C8A", "marker": "o"},
    "ARTOLC":    {"color": "#C87D4A", "marker": "s"},
    "HydraList":  {"color": "#4F9350", "marker": "^"},
    "Wormhole":   {"color": "#3F93A3", "marker": "D"},
    "BTreeOLC": {"color": "#882255", "marker": "X"},
}

FIGS = [("LOAD", 0, "insert", "loadc"),
        ("A", 1, "txn", "loada"),
        ("B", 2, "txn", "loadb"),
        ("C", 3, "txn", "loadc"),
        ("D", 4, "txn", "loadd")]

_DATA = json.load(open(CONSOLIDATED))
D8_PREFIX = {"CHAT": "deleg192c4", "ARTOLC": "artolc",
             "HydraList": "hydralist", "Wormhole": "wormhole",
             "BTreeOLC": "btreeolc"}


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def cell_value(idx, dom, wl, phase):
    cell = _DATA["numa_line"].get(f"{idx}_d{dom}_{wl}")
    if cell is None or phase not in cell:
        return None
    return _mean(cell[phase]["mops"])


def d8_value(name, wi, phase, wl):
    cell = _DATA["eval_q1"].get(f"{D8_PREFIX[name]}_{wl}")
    if cell is None or phase not in cell:
        return None
    vals = cell[phase]["mops"]
    if name == "CHAT" and wl == "loadc" and phase == "txn":
        vals = [v for v in vals if v is None or v > 100]
    return _mean(vals)


DOM8 = {name: [d8_value(name, wi, phase, wl)
               for wi, (_, _, phase, wl) in enumerate(FIGS)]
        for name in SYSTEMS}


def _style_ax(ax):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(width=0.8, length=3)


def main():
    plt.rcParams.update({
        "font.size": 15,
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    xs = np.arange(4)
    for pi, (title, wi, phase, wl) in enumerate(FIGS):
        fig, ax = plt.subplots(figsize=(3.0, 2.6))
        for name in SYSTEMS:
            ys = [cell_value(IDX[name], dom, wl, phase) for dom in DOMS]
            ys.append(DOM8[name][wi])
            if all(v is None for v in ys):
                continue
            st = STYLE[name]
            solid = name == "CHAT"
            ax.plot(xs, [v if v is not None else np.nan for v in ys],
                    label=name, color=st["color"], marker=st["marker"],
                    linestyle=st.get("ls", "-"),
                    linewidth=2.6 if solid else 1.8,
                    markersize=8.5 if solid else 7.0,
                    markerfacecolor=st["color"] if solid else "none",
                    markeredgecolor=st["color"], markeredgewidth=1.5,
                    zorder=4 if solid else 3)
        ax.set_xticks(xs)
        ax.set_xticklabels(["1", "2", "4", "8"])
        ax.yaxis.set_major_locator(plt.MaxNLocator(4))
        ax.grid(True, which="major", linestyle="--", color="#b3b3b3",
                linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.15, 3.15)
        ax.set_ylim(bottom=0)
        if pi == 0:
            ax.set_ylabel("Throughput (Mops/s)")
        ax.set_xlabel("NUMA domains")
        _style_ax(ax)
        fig.subplots_adjust(left=0.25, bottom=0.21, right=0.975, top=0.96)
        tag = title.lower()
        fig.savefig(f"numa_line_{tag}.pdf")
        fig.savefig(f"numa_line_{tag}.png", dpi=300)
        plt.close(fig)
        print("wrote", f"numa_line_{tag}.pdf/png")

    # horizontal legend strip, placed above the panels in LaTeX
    fig = plt.figure(figsize=(6.6, 0.38))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    handles = []
    for name in SYSTEMS:
        st = STYLE[name]
        solid = name == "CHAT"
        (h,) = ax.plot([], [], label=name, color=st["color"],
                       marker=st["marker"], linestyle=st.get("ls", "-"),
                       linewidth=2.6 if solid else 1.8,
                       markersize=8.5 if solid else 7.0,
                       markerfacecolor=st["color"] if solid else "none",
                       markeredgecolor=st["color"], markeredgewidth=1.4)
        handles.append(h)
    ax.legend(handles=handles, loc="center", ncol=len(SYSTEMS),
              frameon=False, fontsize=12.5, handlelength=1.6,
              handletextpad=0.5, columnspacing=1.4, borderaxespad=0)
    fig.savefig("numa_line_legend.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig("numa_line_legend.png", dpi=300, bbox_inches="tight",
                pad_inches=0.02)
    plt.close(fig)
    print("wrote numa_line_legend.pdf/png")


if __name__ == "__main__":
    main()
