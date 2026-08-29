#!/usr/bin/env python3
"""Consolidate benchmark jsons into one file (throughput + latency only).

Sources:
  CHAT_ABL/bench/unified/results/factor8   (ablation ladder)
  CHAT/bench/unified/results/numa-line     (NUMA scale-up)
  CHAT/bench/unified/results/2026-08-26/eval-q1/A (baseline matrix)

Output: CHAT/bench/unified/results/consolidated_results.json
  {group: {cell: {phase: {"mops": [reps], "p50": [...], "p99": [...],
                           "p999": [...]}}}}
"""
import glob
import json
import os

SOURCES = {
    "factor8": "/home/huajq/CHAT_ABL/bench/unified/results/factor8/rung*.json",
    "numa_line": "/home/huajq/CHAT/bench/unified/results/numa-line/*.json",
    "eval_q1": "/home/huajq/CHAT/bench/unified/results/2026-08-26/eval-q1/A/*.json",
}
LAT_KEYS = ["p50", "p99", "p999", "avg"]


def cell_name(path, group):
    n = os.path.basename(path)[:-5]
    if group == "factor8":
        return n.rsplit("_r", 1)[0]
    if group == "numa_line":
        return n.rsplit("_r", 1)[0]
    return n.rsplit("_r", 1)[0]


def main():
    out = {}
    for group, pattern in SOURCES.items():
        cells = {}
        for f in sorted(glob.glob(pattern)):
            try:
                d = json.load(open(f))
            except Exception:
                continue
            cell = cell_name(f, group)
            entry = cells.setdefault(cell, {})
            for phase in ("insert", "txn"):
                ph = d.get("phases", {}).get(phase)
                if not ph:
                    continue
                tgt = entry.setdefault(phase, {"mops": [], "p50": [], "p99": [],
                                               "p999": [], "avg": []})
                tgt["mops"].append(ph.get("throughput_mops"))
                lat = ph.get("latency_ns", {}) or {}
                for k in LAT_KEYS:
                    tgt[k].append(lat.get(k))
        out[group] = cells
    dst = "/home/huajq/CHAT/bench/unified/results/consolidated_results.json"
    json.dump(out, open(dst, "w"), indent=1, sort_keys=True)
    counts = {g: len(c) for g, c in out.items()}
    print("wrote", dst, counts)


if __name__ == "__main__":
    main()
