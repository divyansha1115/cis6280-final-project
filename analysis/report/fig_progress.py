"""Report Fig. `timeline` (Section 4.1): boxes stacked and active subgoal over the episode, for the baseline,
the whole-path planner and ours (first 100 val scenes, seed 0).

Also prints the numbers Section 4.1 quotes from it: the mean subgoal index at the end of the episode (ours gets
through almost twice as many subgoals as the baseline) and boxes stacked at 60 s and at the end.

Input: OUT/decisions.npz from extract_decisions.py.

Usage:
  python analysis/report/fig_progress.py [--out runs/report]
  # writes OUT/fig6_progress_over_time.{pdf,png} and OUT/fig_progress.json
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import parser, dump

ORDER = ['baseline', 'path', 'warmpath']
NAME = {'baseline': 'Baseline', 'path': 'Whole path only', 'warmpath': 'Ours (whole path + warm start)'}
COLOR = {'baseline': '#8a8a8a', 'path': '#8fb3d9', 'warmpath': '#1f4e8c'}
LW = {'baseline': 1.2, 'path': 1.2, 'warmpath': 1.6}
INK, INK2 = '#222222', '#555555'

plt.rcParams.update({
    'font.family': 'Liberation Sans', 'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7.5,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 7,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#e5e5e5', 'grid.linewidth': 0.5,
    'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02})


def ffill(a):
    """Carry the last value forward over the -1 padding after an episode ends."""
    a = a.astype(float)
    for r in a:
        bad = r < 0
        if bad.any():
            r[bad] = r[~bad][-1]
    return a


def main():
    args = parser(__doc__, traces=False).parse_args()
    d = np.load(args.out/'decisions.npz')
    runs = list(d['runs'])
    num = {}
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 1.15), gridspec_kw=dict(wspace=0.28))
    for nm in ORDER:
        e = d['ep_run'] == runs.index(nm)
        pl, gi = ffill(d['ep_placed'][e]), ffill(d['ep_goal_index'][e])
        for ax, y, dt in [(a, pl, 0.1), (b, gi, 0.5)]:
            t = np.arange(y.shape[1])*dt
            m, se = y.mean(0), y.std(0, ddof=1)/np.sqrt(len(y))
            ax.fill_between(t, m-se, m+se, color=COLOR[nm], alpha=0.18, lw=0)
            ax.plot(t, m, color=COLOR[nm], lw=LW[nm], label=NAME[nm], zorder=3 if nm == 'warmpath' else 2)
        num[nm] = dict(episodes=int(e.sum()), final_subgoal_index=round(float(gi[:, -1].mean()), 2),
                       boxes_stacked_at_60s=round(float(pl[:, 600].mean()), 2),
                       boxes_stacked_at_end=round(float(pl[:, -1].mean()), 2),
                       mean_max_boxes=round(float(pl.max(1).mean()), 2))
    num['final_subgoal_ratio_ours_vs_baseline'] = round(num['warmpath']['final_subgoal_index'] /
                                                        num['baseline']['final_subgoal_index'], 2)

    a.set_ylabel('Mean boxes stacked')
    a.set_ylim(0, 2.2)
    a.set_yticks([0, 0.5, 1, 1.5, 2])
    b.set_ylabel('Mean subgoal index')
    b.set_ylim(0, 15)
    b.set_yticks([0, 5, 10, 15])
    for ax, title in [(a, '(a) Boxes stacked'), (b, '(b) Progress through the subgoals')]:
        ax.set_xlim(0, 180)
        ax.set_xticks([0, 30, 60, 90, 120, 150, 180])
        ax.set_xlabel('Time (s)')
        ax.set_title(title, loc='left', pad=3)
        ax.spines['left'].set_position(('outward', 3))
        ax.spines['bottom'].set_position(('outward', 3))
    h, lab = a.get_legend_handles_labels()
    fig.legend(h, lab, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=3, handlelength=1.8, columnspacing=1.6)
    for ext in ['pdf', 'png']:
        fig.savefig(args.out/f'fig6_progress_over_time.{ext}', dpi=300)
    dump(num, args.out/'fig_progress.json')


if __name__ == '__main__':
    main()
