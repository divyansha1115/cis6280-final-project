"""Report Fig. `compute` (Section 5, Experiment B): mean boxes against planning time as the number of new
candidates N varies, for the baseline and ours (first 100 val scenes, seed 0, each run alone on both GPUs).

Planning time is the mean ``agent_s`` per episode relative to the baseline at N = 16. N = 1 is the policy alone
for both planners. Also prints the numbers Section 5 quotes (the points, the N = 16 -> 32 changes, the best
baseline point and our cheapest point that beats it).

Input: ``curve.json`` from ``analysis/plot_compute_curve.py`` (one row per run: kind, n, mean, se, ratio).

Usage:
  python analysis/report/fig_compute.py --curve CURVE_JSON [--out runs/report]
  # writes OUT/fig_compute.{pdf,png} and OUT/fig_compute.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import REPO, parser, dump

NAME = {'goal': 'Baseline', 'warmpath': 'Ours'}
COLOR = {'goal': '#8a8a8a', 'warmpath': '#1f4e8c'}
MARKER = {'goal': 'o', 'warmpath': 's'}
INK, INK2 = '#222222', '#555555'
# (kind, N) -> N-label offset in points, chosen so no label sits on a mark, a line or another label
OFFSET = {('goal', 4): (2, 3), ('goal', 8): (3, -9), ('goal', 16): (-2, 5), ('goal', 32): (2, -9),
          ('warmpath', 2): (-9, 3), ('warmpath', 4): (-9, 2), ('warmpath', 8): (3, -9),
          ('warmpath', 16): (-10, 2), ('warmpath', 32): (3, -9)}
plt.rcParams.update({
    'font.family': 'Liberation Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#ececec', 'grid.linewidth': 0.5,
    'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02})


def main():
    p = parser(__doc__, traces=False)
    p.add_argument('--curve', type=Path, default=REPO/'results'/'curve'/'curve.json')
    args = p.parse_args()
    rows = json.load(open(args.curve))
    pts = {(q['kind'], q['n']): q for q in rows}

    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    for kind in ['goal', 'warmpath']:
        r = sorted((q for q in rows if q['kind'] == kind), key=lambda q: q['n'])
        x, y, e = (np.array([q[k] for q in r]) for k in ('ratio', 'mean', 'se'))
        ax.fill_between(x, y-e, y+e, color=COLOR[kind], alpha=0.15, lw=0)
        ax.plot(x, y, color=COLOR[kind], lw=1.6 if kind == 'warmpath' else 1.3, zorder=3)
        ax.plot(x[1:], y[1:], ls='none', marker=MARKER[kind], ms=3.8, color=COLOR[kind], mec='white', mew=0.8,
                zorder=4)
        for q in r[1:]:
            ax.annotate(f"{q['n']}", (q['ratio'], q['mean']), xytext=OFFSET[(kind, q['n'])],
                        textcoords='offset points', fontsize=7, color=INK2)
    # series labels next to each planner's N = 32 point (ratio rounded as in the report's figure)
    for kind, dx, dy in [('warmpath', 8, -1), ('goal', 8, 0)]:
        q = pts[(kind, 32)]
        ax.annotate(NAME[kind], (round(q['ratio'], 3), q['mean']), xytext=(dx, dy), textcoords='offset points', fontsize=8,
                    color=COLOR[kind], va='center')
    one = next(q for q in rows if q['n'] == 1)
    ax.plot([one['ratio']], [one['mean']], marker='D', ms=3.6, color=INK2, mec='white', mew=0.8, zorder=5)
    ax.annotate('Policy alone (N = 1)', (one['ratio'], one['mean']), xytext=(-4, -10),
                textcoords='offset points', fontsize=7, color=INK2, ha='left')
    ax.text(0.01, 0.99, 'Labels: number of new candidates N', transform=ax.transAxes, fontsize=7, color=INK2,
            va='top')
    ax.set_xlim(0.2, 1.75)
    ax.set_ylim(0.9, 2.5)
    ax.set_xticks([0.25, 0.5, 0.75, 1.0, 1.25, 1.5], ['0.25×', '0.5×', '0.75×', '1×', '1.25×', '1.5×'])
    ax.set_yticks([1.0, 1.5, 2.0, 2.5])
    ax.set_xlabel('Planning time per episode\n(relative to the baseline with N = 16)')
    ax.set_ylabel('Mean boxes stacked')
    for sp in ['left', 'bottom']:
        ax.spines[sp].set_position(('outward', 3))
    for ext in ['pdf', 'png']:
        fig.savefig(args.out/f'fig_compute.{ext}', dpi=300)

    best_base = max((q for q in rows if q['kind'] == 'goal'), key=lambda q: q['mean'])
    beats = sorted((q for q in rows if q['kind'] == 'warmpath' and q['mean'] > best_base['mean']), key=lambda q: q['n'])
    num = dict(points=[dict(kind=q['kind'], n=q['n'], mean=q['mean'], se=round(q['se'], 3),
                            time_ratio=round(q['ratio'], 3)) for q in sorted(rows, key=lambda q: (q['kind'], q['n']))],
               policy_alone=one['mean'],
               baseline_best=dict(n=best_base['n'], mean=best_base['mean']),
               ours_cheapest_above_baseline_best=dict(n=beats[0]['n'], mean=beats[0]['mean'],
                                                      time_ratio=round(beats[0]['ratio'], 3)),
               n16_to_n32=dict(baseline=round(pts[('goal', 32)]['mean']-pts[('goal', 16)]['mean'], 2),
                               ours=round(pts[('warmpath', 32)]['mean']-pts[('warmpath', 16)]['mean'], 2)),
               ours_max_time_ratio=round(max(q['ratio'] for q in rows if q['kind'] == 'warmpath'), 3))
    dump(num, args.out/'fig_compute.json')


if __name__ == '__main__':
    main()
