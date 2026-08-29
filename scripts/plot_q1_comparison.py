#!/usr/bin/env python3
"""Q1 end-to-end comparison figures (CHAT vs baselines, grouped bars).

Data: mean over all available 384T samples (eval-q1 Matrix A reps +
numa-line sweep5 reps); CHAT C excludes the known-stalled 31.8 rep
(flagged in eval-q1 progress.md). 192 WN + 192 CN, socket44.
  YCSB LOAD = insert phase of the loadc corpus; A/B/C/D = txn phases.
CHAT column = deleg192c4. HOT/Masstree not reported.

Outputs <out>_load_a.{pdf,png} (LOAD + A) and <out>_bcd.{pdf,png}
(B + C + D), linear y axes, CHAT_OLD house style (pastel + black edges
+ hatches).

Usage: python3 plot_q1_comparison.py [--out q1_bar_d8]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import json

CONSOLIDATED = "/home/huajq/CHAT/bench/unified/results/consolidated_results.json"
Q1_PREFIX = {"CHAT": "deleg192c4", "ART-OLC": "artolc",
             "HydraList": "hydralist", "Masstree": "masstree", "HOT": "hot",
             "Wormhole": "wormhole", "B+tree-OLC": "btreeolc"}


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else float('nan')


def _build_data():
    cells = json.load(open(CONSOLIDATED))['eval_q1']
    data = {}
    for name, prefix in Q1_PREFIX.items():
        load = _mean(cells[f'{prefix}_loadc']['insert']['mops'])
        row = [load]
        for wl in ('loada', 'loadb', 'loadc', 'loadd'):
            vals = cells[f'{prefix}_{wl}']['txn']['mops']
            if name == 'CHAT' and wl == 'loadc':
                vals = [v for v in vals if v is None or v > 100]
            row.append(_mean(vals))
        data[name] = row
    return data


#                     LOAD      A       B       C        D
DATA = _build_data()
WORKLOADS = ["LOAD", "A", "B", "C", "D"]

# House style (CHAT_OLD/scripts/draw2.py,draw5.py): pastel fills, black
# edges, per-system hatches. Palette extended to seven systems.
STYLE = {
    "CHAT":       {"color": "#C0C5EF", "hatch": "x"},
    "ART-OLC":    {"color": "#EFC5C0", "hatch": "//"},
    "HydraList":  {"color": "#A8D1B1", "hatch": "\\\\"},
    "Masstree":   {"color": "#F4D7A8", "hatch": "||"},
    "HOT":        {"color": "#D5C2E8", "hatch": "++"},
    "Wormhole":   {"color": "#A9DFE5", "hatch": "--"},
    "B+tree-OLC": {"color": "#E8E8A8", "hatch": ".."},
}

# Systems shown in the figures (subset of DATA; full matrix stays in DATA
# so baselines can be re-enabled without re-collecting numbers).
SYSTEMS = ["CHAT", "ART-OLC", "HydraList", "Wormhole", "B+tree-OLC"]


def draw(names, wl_idx, ylim, out_base, legend):
    x = np.arange(len(wl_idx))
    n_sys = len(names)
    width = 0.8 / n_sys
    fig, ax = plt.subplots(figsize=(2.4 + 0.9 * len(wl_idx), 2.5))
    for i, name in enumerate(names):
        vals = [DATA[name][j] for j in wl_idx]
        pos = x - 0.4 + width / 2 + i * width
        st = STYLE[name]
        bars = ax.bar(pos, vals, width * 0.92, label=name,
                      color=st["color"], hatch=st["hatch"],
                      edgecolor="black", linewidth=1.0, zorder=3)
        if name == "CHAT":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + ylim * 0.015,
                        f"{v:.0f}", ha="center", va="bottom",
                        fontsize=7, fontweight="bold", zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(["YCSB " + WORKLOADS[j] for j in wl_idx])
    ax.set_ylabel("Throughput (Mops/s)")
    ax.set_ylim(0, ylim)
    ax.grid(axis="y", linestyle="--", alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    if legend:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.28),
                  ncol=4, frameon=False, columnspacing=1.0,
                  handlelength=1.2, handletextpad=0.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_base + ".pdf", bbox_inches="tight")
    fig.savefig(out_base + ".png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_base + ".pdf", "and", out_base + ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="q1_comparison",
                    help="output basename prefix")
    args = ap.parse_args()

    plt.rcParams.update({
        "font.size": 8.5,
        "axes.labelsize": 9,
        "legend.fontsize": 7,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    names = SYSTEMS
    draw(names, [0, 1], 470, args.out + "_load_a", legend=True)
    draw(names, [2, 3, 4], 1500, args.out + "_bcd", legend=False)


if __name__ == "__main__":
    main()
