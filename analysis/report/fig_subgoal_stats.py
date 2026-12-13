"""Report Fig. `subgoal` (Sections 1, 4.2 and 4.3): progress through the subgoals, per planner
(first 100 val scenes, seed 0).

(a) Share of decisions after which the real frames reach the active subgoal (within tau) in the next 8 s.
    Only decisions with a full 8 s ahead and a subgoal that can still advance count.
(b) Share of episodes that stay on one subgoal for 400 control steps (40 s) or more. Time on the last subgoal
    doesn't count, since there is nothing to advance to.

Prints both, which are the numbers Sections 1 (98% for the baseline), 4.2 (29% -> 42%, 98% -> 82%) and
4.3 (42% -> 58%, 82% -> 51%) quote.

Input: OUT/decisions.npz from extract_decisions.py.

Usage:
  python analysis/report/fig_subgoal_stats.py [--out runs/report]
  # writes OUT/fig_subgoal_stats.{pdf,png} and OUT/fig_subgoal_stats.json
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from common import TAU, parser, dump

ORDER = ['warmpath', 'path', 'baseline']   # top to bottom
NAME = {'baseline': 'Baseline', 'path': 'Whole path only', 'warmpath': 'Ours (whole path + warm start)'}
COLOR = {'baseline': '#8a8a8a', 'path': '#8fb3d9', 'warmpath': '#1f4e8c'}
INK, INK2 = '#222222', '#555555'

plt.rcParams.update({
    'font.family': 'Liberation Sans', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7.5,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 7,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'x', 'grid.color': '#ececec', 'grid.linewidth': 0.5,
    'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02})


def reach_8s(d, run_id):
    """Share of usable decisions after which the real frames get within tau of the active subgoal in 8 s."""
    m = (d['run'] == run_id) & ~np.isnan(d['real']).any(1) & (d['goal_index'] < d['n_goals']-1)
    return float((d['real'][m] < TAU).any(1).mean()), int(m.sum())


def stall_400(d, run_id):
    """Share of episodes whose longest stay on one subgoal (not the last) is 400 control steps or more."""
    dwell = []
    for r, n in zip(d['ep_goal_index'][d['ep_run'] == run_id], d['ep_n_goals'][d['ep_run'] == run_id]):
        r = r[r >= 0]
        runs_ = [x for x in np.split(r, np.where(np.diff(r))[0]+1) if x[0] < n-1]
        dwell.append(max(len(x) for x in runs_) if runs_ else 0)
    return float((np.array(dwell)*5 >= 400).mean())


def main():
    args = parser(__doc__, traces=False).parse_args()
    d = np.load(args.out/'decisions.npz')
    runs = list(d['runs'])
    num = {}
    for k in ORDER:
        p, n = reach_8s(d, runs.index(k))
        num[k] = dict(reach_within_8s=round(p, 4), decisions=n, stuck_40s_episodes=stall_400(d, runs.index(k)))
    panels = [('(a) Subgoal reached within the next 8s', 'Share of decisions',
               {k: num[k]['reach_within_8s'] for k in ORDER}),
              ('(b) Stuck on one subgoal for 40s or more', 'Share of episodes',
               {k: num[k]['stuck_40s_episodes'] for k in ORDER})]

    fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.05), gridspec_kw=dict(wspace=0.12))
    for ax, (title, xlabel, v) in zip(axs, panels):
        for yi, k in enumerate(reversed(ORDER)):
            ax.barh(yi, v[k], height=0.42, color=COLOR[k], lw=0)
            ax.text(v[k]+0.02, yi, f'{v[k]:.0%}', va='center', fontsize=7, color=INK)
            ax.text(0, yi+0.27, NAME[k], va='bottom', ha='left', fontsize=7, color=INK)
        ax.set_ylim(-0.4, len(ORDER)-0.15)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc='left', pad=3)
        ax.spines['bottom'].set_position(('outward', 3))
    for ext in ['pdf', 'png']:
        fig.savefig(args.out/f'fig_subgoal_stats.{ext}', dpi=300)
    dump(num, args.out/'fig_subgoal_stats.json')


if __name__ == '__main__':
    main()
