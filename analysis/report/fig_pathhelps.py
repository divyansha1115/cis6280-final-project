"""Report Fig. `pathhelps` (Section 4.2): why the whole-path score helps.

(a) Baseline decisions (first 100 val scenes, seed 0), grouped by the predicted path of the plan the baseline
    ran: never within tau of the subgoal, within tau at its last block, or within tau only at an earlier block.
    Bar: share of decisions after which the real frames got within tau of the same subgoal in the next 8 s.
(b) Three decisions of the whole-path planner, with every candidate's predicted distance to the subgoal,
    ``||z - g_m||^2 / ||g_m - g_{m-1}||^2``. Titles give the whole-path pick's rank under the baseline's
    (endpoint) score. These come from a 16-scene CPU trace that also saves every candidate's predicted path:
    ``analysis/run_traced.py ... --scenes 16 --device cpu --save-paths --config '{"path": true}'``.

Prints the numbers Section 4.2 quotes: 3%, 66% and 83% in (a), and the ranks 14, 14 and 3 in (b).

Inputs: OUT/decisions.npz from extract_decisions.py, and the CPU trace (``--cpu-trace``).

Usage:
  python analysis/report/fig_pathhelps.py --cpu-trace TRACES/trace-path-cpu-val16-s0 [--out runs/report]
  # writes OUT/fig_pathhelps.{pdf,png} and OUT/fig_pathhelps.json
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from common import REPO, TAU, parser, dump

EXAMPLES = [(100057, 168), (100166, 81), (100102, 170)]   # (scene, decision)
YMAX = 1.3
PATH, BASE, OTHER = '#2f6aad', '#7d7d7d', '#d4d4d4'
INK, INK2 = '#222222', '#555555'
plt.rcParams.update({
    'font.family': 'Liberation Sans', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7.5,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 7,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#ececec', 'grid.linewidth': 0.5,
    'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans',
    'mathtext.it': 'Liberation Sans:italic', 'mathtext.cal': 'Liberation Sans'})


def main():
    p = parser(__doc__, traces=False)
    p.add_argument('--cpu-trace', type=Path, default=REPO/'runs'/'trace-path-cpu-val16-s0',
                   help='run_traced.py --save-paths trace of the whole-path planner (default: runs/trace-path-cpu-val16-s0)')
    args = p.parse_args()
    num = {}

    fig = plt.figure(figsize=(5.5, 1.25))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.05, 0.72, 1, 1, 1], wspace=0.1)
    ax_a = fig.add_subplot(gs[0])
    axes_b = [fig.add_subplot(gs[2])]
    axes_b += [fig.add_subplot(gs[i], sharey=axes_b[0]) for i in (3, 4)]

    # (a) baseline decisions
    d = np.load(args.out/'decisions.npz')
    m = (d['run'] == list(d['runs']).index('baseline')) & ~np.isnan(d['real']).any(1) & \
        (d['goal_index'] < d['n_goals']-1)
    pred, real = d['pred'][m], d['real'][m]
    reached = (real < TAU).any(1)
    cross, end_in = (pred < TAU).any(1), pred[:, -1] < TAU
    groups = [(r'Never within $\tau$', 'never within tau', ~cross, OTHER),
              (r'Ends within $\tau$', 'ends within tau', end_in, BASE),
              ('Passes through only', 'passes through only', cross & ~end_in, PATH)]
    ax_a.grid(axis='y', visible=False)
    ax_a.grid(axis='x', visible=True)
    for i, (name, _, g, col) in enumerate(groups):
        yi, v = len(groups)-1-i, reached[g].mean()
        ax_a.barh(yi, v, height=0.42, color=col, lw=0)
        ax_a.text(v+0.03, yi, f'{v:.0%}', va='center', fontsize=7, color=INK)
        ax_a.text(0, yi+0.27, name, va='bottom', ha='left', fontsize=7, color=INK)
    ax_a.set_ylim(-0.4, len(groups)-0.15)
    ax_a.set_yticks([])
    ax_a.spines['left'].set_visible(False)
    ax_a.set_xlim(0, 1)
    ax_a.set_xticks([0, 0.5, 1])
    ax_a.xaxis.set_major_formatter(PercentFormatter(1))
    ax_a.set_xlabel('Reached within 8s')
    ax_a.set_title('(a) Baseline decisions', loc='left', pad=3)
    ax_a.spines['bottom'].set_position(('outward', 3))
    num['a'] = {key: dict(reached=round(float(reached[g].mean()), 4), share=round(float(g.mean()), 4))
                for _, key, g, _ in groups}
    num['a']['decisions'] = int(m.sum())

    # (b) whole-path decisions
    x = np.arange(1, 17)*0.5
    num['b'] = []
    for i, (ax, (scene, t)) in enumerate(zip(axes_b, EXAMPLES)):
        f = np.load(args.cpu_trace/f'ep-{scene}-s0.npz')
        gi = int(f['goal_index'][t])
        g, gap = f['goals'][gi].astype(np.float32), float(f['gap'][gi])
        dall = ((f['pred_all'][t].astype(np.float32)-g)**2).sum(-1)/gap
        real_t = ((f['z'][t+1:t+17].astype(np.float32)-g)**2).sum(-1)/gap
        best, w = int(f['best'][t]), int(dall[:, -1].argmin())
        assert best == int(dall.min(1).argmin()) and w == int(f['cand_dist'][t].argmin()) and best != w
        rank = int((dall[:, -1] < dall[best, -1]).sum())+1
        ax.axhspan(0, TAU, color='#f4f4f4', lw=0, zorder=0)
        ax.axhline(TAU, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
        for c in range(len(dall)):
            if c not in (best, w):
                ax.plot(x, dall[c], color=OTHER, lw=0.5, zorder=1)
        ax.plot(x, dall[w], color=BASE, lw=1.2, marker='o', ms=2, mew=0, zorder=3)
        ax.plot(x, dall[best], color=PATH, lw=1.4, marker='o', ms=2, mew=0, zorder=4)
        ax.set_xlim(0, 8.4)
        ax.set_ylim(0, YMAX)
        ax.set_xticks([0, 4, 8])
        ax.set_title(('(b) ' if i == 0 else '')+f'Rank {rank}/16', loc='left', pad=3)
        ax.spines['bottom'].set_position(('outward', 3))
        if i == 0:
            ax.spines['left'].set_position(('outward', 3))
            ax.set_yticks([0, TAU, 0.5, 1.0])
            ax.set_yticklabels(['0', r'$\tau$', '0.5', '1'])
            ax.set_ylabel('Relative distance\nto subgoal')
        else:
            ax.spines['left'].set_visible(False)
            ax.tick_params(axis='y', length=0, labelleft=False)
        num['b'].append(dict(scene=scene, t=t, time_s=t*0.5, subgoal=gi, endpoint_rank=rank,
                             candidates_within_tau=int((dall.min(1) < TAU).sum()),
                             path_pick_crosses_s=(int(np.argmax(dall[best] < TAU))+1)*0.5,
                             real_crosses_s=(int(np.argmax(real_t < TAU))+1)*0.5,
                             path_pick_min=round(float(dall[best].min()), 3),
                             endpoint_pick_min=round(float(dall[w].min()), 3)))
    axes_b[1].set_xlabel('Time into the plan (s)')
    handles = [Line2D([], [], color=PATH, lw=1.4, marker='o', ms=2, mew=0),
               Line2D([], [], color=BASE, lw=1.2, marker='o', ms=2, mew=0),
               Line2D([], [], color=OTHER, lw=0.8)]
    fig.legend(handles, ['Whole-path pick', 'Baseline pick', 'Other candidates'], loc='upper center', ncol=3,
               handlelength=1.8, columnspacing=1.4,
               bbox_to_anchor=(0.5*(axes_b[0].get_position().x0+axes_b[-1].get_position().x1), -0.2))
    for ext in ['pdf', 'png']:
        fig.savefig(args.out/f'fig_pathhelps.{ext}', dpi=300)
    dump(num, args.out/'fig_pathhelps.json')


if __name__ == '__main__':
    main()
