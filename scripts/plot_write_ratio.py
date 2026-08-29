#!/usr/bin/env python3
"""Throughput + P99 latency vs write ratio (CHAT_OLD draw5.py layout).

Bars: throughput per system per write ratio (left y, linear).
Lines: p99 latency per system connected within each ratio group
(right y, log), open markers, black connecting lines.

Data: bench/unified/results/write-ratio (3-rep means/medians).
  throughput = txn Mops/s; latency: CHAT = stream_lat p99 (sampled buckets,
  100% = local write path p99); baselines = latency_ns p99 (median).
  ART-OLC/B+tree p99 at 100% are lock-convoy tails with 2-4x rep
  variance; medians shown (see RESULTS.md sec. 5/8).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

write_ratios_str = ['5%', '10%', '25%', '50%', '100%']
systems = ['CHAT', 'BTreeOLC', 'ARTOLC', 'HydraList', 'Wormhole']

throughput = {
    'CHAT':       np.array([669.3, 636.7, 479.5, 505.7, 353.9]),
    'ARTOLC':    np.array([337.9, 285.5, 173.8, 107.3, 7.4]),
    'HydraList':  np.array([302.5, 250.7, 203.3, 168.5, 56.4]),
    'Wormhole':   np.array([37.6, 27.4, 16.0, 10.8, 10.9]),
    'BTreeOLC': np.array([105.5, 83.0, 52.6, 28.9, 11.2]),
}
latency_p99 = {
    'CHAT':       np.array([13.2, 13.2, 12.1, 10.5, 1.3]),
    'ARTOLC':    np.array([8.1, 7.6, 11.1, 15.2, 616.8]),
    'HydraList':  np.array([3.9, 9.6, 11.6, 9.0, 139.1]),
    'Wormhole':   np.array([2.2, 2.3, 2.9, 3.8, 5.7]),
    'BTreeOLC': np.array([7.2, 10.6, 83.6, 355.2, 1008.6]),
}

sys_colors = {
    'CHAT': '#C0C5EF', 'ARTOLC': '#EFC5C0', 'HydraList': '#A8D1B1',
    'Wormhole': '#A9DFE5', 'BTreeOLC': '#E8E8A8',
}
# darker shade of each system's fill, used for its p99 latency line so
# bars (pastel) and lines (deep, same hue) read as one system
sys_dark = {
    'CHAT': '#6d74b8', 'ARTOLC': '#c17a70', 'HydraList': '#5f9370',
    'Wormhole': '#5fa8b8', 'BTreeOLC': '#9a9a4e',
}
hatch_patterns = {'CHAT': 'x', 'ARTOLC': '//', 'HydraList': '\\',
                  'Wormhole': '-', 'BTreeOLC': '|'}
p99_markers = {'CHAT': 'o', 'ARTOLC': 's', 'HydraList': '^',
               'Wormhole': 'D', 'BTreeOLC': 'X'}

n_systems = len(systems)
n_groups = len(write_ratios_str)
index = np.arange(n_groups)

fig, ax1 = plt.subplots(figsize=(9, 4.4))
ax2 = ax1.twinx()

bar_width = 0.14
bar_offset_multiplier = 1.15
group_positions = index

bar_handles, bar_labels = [], []
bar_center_positions = {}
for i, system in enumerate(systems):
    pos_offset = (i - (n_systems - 1) / 2.0) * bar_width * bar_offset_multiplier
    bar_positions = group_positions + pos_offset
    bar_center_positions[system] = bar_positions
    bars = ax1.bar(bar_positions, throughput[system], bar_width,
                   label=system, color=sys_colors[system],
                   edgecolor='black', linewidth=1.0,
                   hatch=hatch_patterns[system])
    bar_handles.append(bars[0])
    bar_labels.append(system)

# within each ratio group, connect the systems p99 markers (in the new
# system order) with a thin black line; markers stay open/system-dark
for j in range(n_groups):
    xs = [bar_center_positions[sys][j] for sys in systems]
    ys = [latency_p99[sys][j] for sys in systems]
    ax2.plot(xs, ys, color='#999999', linestyle='-', linewidth=1.1,
             marker='None', zorder=4, alpha=0.9)
for system in systems:
    ax2.plot(bar_center_positions[system], latency_p99[system],
             color=sys_dark[system], marker=p99_markers[system],
             linestyle='None', markersize=7,
             markerfacecolor='white', markeredgecolor=sys_dark[system],
             markeredgewidth=1.3, zorder=5)

p99_leg_handle, = ax2.plot([], [], color='black', marker='o',
                           markerfacecolor='white', linestyle='None',
                           label='P99 Latency')
ax1.set_ylabel('Throughput (Mops/s)', fontsize=12)
ax1.tick_params(axis='y', labelsize=10)
ax1.set_ylim(0, max(max(v) for v in throughput.values()) * 1.15)
ax1.grid(True, axis='y', linestyle=':', alpha=0.7)
ax1.set_axisbelow(True)

ax2.set_ylabel('P99 Latency (us)', fontsize=12)
ax2.set_yscale('log')
ax2.tick_params(axis='y', labelsize=10)
ax2.set_ylim(0.5, 3000)
ax2.grid(False)

ax1.set_xlabel('Write Ratio', fontsize=12)
ax1.set_xticks(group_positions)
ax1.set_xticklabels(write_ratios_str, fontsize=11)
ax1.tick_params(axis='x', which='both', bottom=False, top=False)

fig.legend(bar_handles + [p99_leg_handle], bar_labels + ['P99 Latency'],
           loc='upper center', bbox_to_anchor=(0.5, 1.07), ncol=3,
           fontsize=20, frameon=False, columnspacing=1.1,
           handlelength=1.5, handletextpad=0.5, labelspacing=0.4)

fig.tight_layout(rect=[0, 0.02, 1, 0.90])
fig.savefig('write_ratio.pdf', bbox_inches='tight')
fig.savefig('write_ratio.png', dpi=300, bbox_inches='tight')
print("wrote write_ratio.pdf/png")
