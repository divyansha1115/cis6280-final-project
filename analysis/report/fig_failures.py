"""Report Fig. `failures` (Section 6.1): where our planner still fails (first 100 val scenes, seed 0).

(a) How the episodes that stack fewer than four boxes end: the failure label of ``analysis/failure_analysis.py``,
    i.e. what happens after the tower reaches its highest point (collapse > drop > box beside the stack >
    two or more failed grasps > idle, the first that applies).
(b) Short (55 mm) vs tall (85 mm) boxes: share of grasp attempts that lift the box, share of lifts that end in a
    placement, and tower collapses per placement (``funnel_by_height`` of ``analysis/deep_analysis.py``).

Both use privileged simulator state, for analysis only. The other Section 6.1 numbers are printed by
analysis_numbers.py.

Inputs: ``TRACES/trace-path-warm-val100-s0/analysis/{metrics,deep_metrics}.json``, written by
``python analysis/failure_analysis.py TRACE --goals GOALS`` and ``python analysis/deep_analysis.py TRACE --goals GOALS``.

Usage:
  python analysis/report/fig_failures.py --traces TRACES [--out runs/report]
  # writes OUT/fig_failures.{pdf,png} and OUT/fig_failures.json
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np

from common import parser, dump, trace_dirs

DARK, LIGHT, GRAY = '#1f4e8c', '#9cc0e6', '#8a8a8a'
INK, INK2 = '#222222', '#555555'
NAMES = [('drop', 'Dropped a carried box'), ('idle', 'Idle (no further attempt)'),
         ('collapse', 'Tower collapsed'), ('grasp_failure', 'Repeated failed grasps')]
STATS = [('Lifted\n(of grasp attempts)', 'lift_given_attempt'), ('Placed\n(of lifts)', 'placement_given_lift'),
         ('Collapse\n(per placement)', 'collapse_per_placement')]
plt.rcParams.update({
    'font.family': 'Liberation Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'grid.color': '#ececec', 'grid.linewidth': 0.5,
    'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02})


def main():
    args = parser(__doc__).parse_args()
    a = trace_dirs(args.traces)['warmpath']/'analysis'
    m = json.load(open(a/'metrics.json'))
    dm = json.load(open(a/'deep_metrics.json'))
    labels = m['failure_labels']
    failed = sum(labels.values())
    fh = dm['funnel_by_height']

    fig = plt.figure(figsize=(5.5, 1.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.35)
    ax_a, ax_b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # (a) how failed episodes end
    for yi, (k, name) in enumerate(reversed(NAMES)):
        v = labels.get(k, 0)
        ax_a.barh(yi, v, height=0.42, color=DARK if k in ('drop', 'idle') else GRAY, lw=0)
        ax_a.text(v+0.8, yi, f'{v}', va='center', fontsize=7.5, color=INK)
        ax_a.text(0, yi+0.27, name, va='bottom', ha='left', fontsize=7.5, color=INK)
    ax_a.set_ylim(-0.4, len(NAMES)-0.15)
    ax_a.set_yticks([])
    ax_a.spines['left'].set_visible(False)
    ax_a.grid(axis='y', visible=False)
    ax_a.set_xlim(0, 45)
    ax_a.set_xticks([0, 10, 20, 30, 40])
    ax_a.set_xlabel(f'Episodes (of the {failed} that stack fewer than 4)')
    ax_a.set_title('(a) How failed episodes end', loc='left', pad=3)
    ax_a.spines['bottom'].set_position(('outward', 3))

    # (b) short vs tall boxes
    x = np.arange(len(STATS))
    for dx, h, c in [(-0.17, '55', LIGHT), (0.17, '85', DARK)]:
        v = [fh[h][k] for _, k in STATS]
        ax_b.bar(x+dx, v, width=0.32, color=c, lw=0)
        for xi, vi in zip(x, v):
            ax_b.text(xi+dx, vi+0.02, f'{vi:.0%}', ha='center', va='bottom', fontsize=7, color=INK)
    ax_b.set_xticks(x, [s for s, _ in STATS])
    ax_b.tick_params(axis='x', length=0)
    ax_b.set_ylim(0, 1.25)
    ax_b.set_yticks([0, 0.5, 1])
    ax_b.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax_b.grid(axis='x', visible=False)
    ax_b.set_title('(b) Short vs tall boxes', loc='left', pad=3)
    ax_b.legend(handles=[Patch(color=LIGHT, lw=0), Patch(color=DARK, lw=0)], labels=['55mm', '85mm'],
                loc='upper right', ncol=2, handlelength=1, columnspacing=1, handletextpad=0.4, borderaxespad=0)
    ax_b.spines['left'].set_position(('outward', 3))
    for ext in ['pdf', 'png']:
        fig.savefig(args.out/f'fig_failures.{ext}', dpi=300)
    dump(dict(failure_labels=labels, failed_episodes=failed,
              by_height={h: {k: round(fh[h][k], 3) for _, k in STATS} for h in ('55', '85')}),
         args.out/'fig_failures.json')


if __name__ == '__main__':
    main()
