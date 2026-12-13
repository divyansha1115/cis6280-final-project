"""Report Fig. `paired` (Section 3): paired outcomes of the 900 official episodes, baseline vs ours.

Each cell counts the episodes (same scene and policy seed) that stack x boxes with the baseline and y boxes with
ours, so cells above the diagonal are episodes where ours stacks more. Also prints the numbers Section 3 quotes
from the same reports that ``analysis/compare_official.py`` doesn't: the better / same / worse counts and the
mean ``agent_s`` per episode (seconds) of each planner.

Input: the official ``evaluate.py`` reports in ``results/official300/`` (``baseline/`` = baseline, ``path_warm/`` = ours;
one JSON per policy seed 0, 2, 3), made by ``scripts/experiments/official300.sh``.

Usage:
  python analysis/report/fig_paired.py [--official results/official300] [--out runs/report]
  # writes OUT/fig12_paired_transitions_ours.{pdf,png} and OUT/fig_paired.json
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import REPO, parser, dump

INK = '#191919'
plt.rcParams.update({
    'font.size': 10, 'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': INK, 'xtick.color': '#666666',
    'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.8,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 11,
    'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'legend.frameon': False,
    'axes.axisbelow': True, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})


def episodes(folder):
    """{(policy seed, scene seed): episode} over the official reports in folder."""
    out = {}
    for f in sorted(Path(folder).glob('*.json')):
        j = json.load(open(f))
        out.update({(j['sample_seed'], e['scene_seed']): e for e in j['episodes']})
    return out


def main():
    p = parser(__doc__, traces=False)
    p.add_argument('--official', type=Path, default=REPO/'results'/'official300')
    args = p.parse_args()
    base, ours = episodes(args.official/'baseline'), episodes(args.official/'path_warm')
    assert base.keys() == ours.keys() and len(base) == 900
    M = np.zeros((5, 5), int)  # rows (y) = ours, columns (x) = baseline
    for k in base:
        M[ours[k]['max_placed'], base[k]['max_placed']] += 1

    with plt.rc_context({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8}):
        fig, ax = plt.subplots(figsize=(1.9, 1.8))
        cmap = matplotlib.colors.LinearSegmentedColormap.from_list('b', ['#f4f8fe', '#9cc5f4', '#2370cd', '#0e3d7e'])
        v = np.sqrt(M)
        ax.pcolormesh(np.arange(6)-0.5, np.arange(6)-0.5, v, cmap=cmap, vmin=0, vmax=v.max(),
                      edgecolor='white', linewidth=1.2)
        for i in range(5):
            ax.add_patch(plt.Rectangle((i-0.5, i-0.5), 1, 1, fill=False, edgecolor=INK, lw=0.8, zorder=3))
            for j in range(5):
                ax.text(j, i, M[i, j], ha='center', va='center', fontsize=7.5,
                        color='white' if v[i, j] > 0.55*v.max() else INK)
        ax.set_xlim(-0.5, 4.5)
        ax.set_ylim(-0.5, 4.5)
        ax.set_aspect('equal')
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.tick_params(length=0, pad=2)
        ax.set_xlabel('boxes stacked, baseline', labelpad=2)
        ax.set_ylabel('boxes stacked, ours', labelpad=2)
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        fig.savefig(args.out/'fig12_paired_transitions_ours.png', dpi=300)
        fig.savefig(args.out/'fig12_paired_transitions_ours.pdf')
        plt.close(fig)

    agent_s = {k: float(np.mean([e['agent_s'] for e in eps.values()])) for k, eps in [('baseline', base), ('ours', ours)]}
    dump(dict(episodes=len(base), ours_better=int(np.tril(M, -1).sum()), same=int(np.trace(M)),
              ours_worse=int(np.triu(M, 1).sum()), matrix_rows_ours_cols_baseline=M.tolist(),
              mean_boxes={'baseline': round(float(np.mean([e['max_placed'] for e in base.values()])), 3),
                          'ours': round(float(np.mean([e['max_placed'] for e in ours.values()])), 3)},
              agent_s_per_episode={k: round(x, 1) for k, x in agent_s.items()},
              agent_s_ratio=round(agent_s['ours']/agent_s['baseline'], 3)),
         args.out/'fig_paired.json')


if __name__ == '__main__':
    main()
