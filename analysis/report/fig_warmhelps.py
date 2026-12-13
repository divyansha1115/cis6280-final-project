"""Report Fig. `warmhelps` (Section 4.3): why the warm start helps on top of the whole-path score.

(a) How long plans run with the warm start: share of time (first 100 val scenes, seed 0) spent running plans
    that ran for 0.5 s, [1, 2) s, [2, 4) s, [4, 8) s or 8 s or more in total. A plan runs from the decision that
    chose it until it is replaced; a kept plan gets a new last block at every decision, so it can run past 8 s.
    Without the warm start, every plan runs for exactly 0.5 s.
(b, c) One subgoal of one scene (100728, subgoal 4): the real distance to the subgoal and the predicted path
    of the plan chosen at every other decision, whole path only vs ours.

Also prints the other numbers Section 4.3 quotes:

- how often the warm start keeps the previous plan (54% of decisions);
- among decisions whose chosen plan predicts reaching the subgoal within 8 s, how often the real frames get
  there (83% whole path only, 95% ours);
- median time from first contact to lift in successful grasps (2.6 s), and from lift to release (18 s), in the
  whole-path traces (privileged hand events, for analysis only).

Inputs: OUT/decisions.npz (extract_decisions.py), OUT/warm.pkl (extract_warm.py), and the whole-path and our
traces in ``--traces``.

Usage:
  python analysis/report/fig_warmhelps.py --traces TRACES [--out runs/report]
  # writes OUT/fig_warmhelps.{pdf,png} and OUT/fig_warmhelps.json
"""
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from common import TAU, parser, dump, trace_dirs

SCENE, M, SPAN = 100728, 4, 70
NAME = {'path': 'Whole path only', 'warmpath': 'Ours'}
COLOR = {'path': '#8fb3d9', 'warmpath': '#1f4e8c'}
INK, INK2 = '#222222', '#555555'
EDGES = [0.5, 1, 2, 4, 8, np.inf]
LABELS = ['0.5', '1–2', '2–4', '4–8', '≥8']     # half-open bins [1, 2), [2, 4), [4, 8)
plt.rcParams.update({
    'font.family': 'Liberation Sans', 'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
    'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
    'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#ececec', 'grid.linewidth': 0.5,
    'axes.axisbelow': True, 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans',
    'mathtext.it': 'Liberation Sans:italic', 'mathtext.cal': 'Liberation Sans'})


def plan_seconds(x):
    """Seconds each executed plan ran for: decisions sharing (episode, adopting decision)."""
    key = np.asarray(x['ep'])*1000+np.asarray(x['adopt'])
    return np.unique(key, return_counts=True)[1]*0.5


def predictions_come_true(d, run_id):
    """Of the usable decisions whose chosen plan is predicted to get within tau, the share that really does."""
    m = (d['run'] == run_id) & ~np.isnan(d['real']).any(1) & (d['goal_index'] < d['n_goals']-1)
    cross = (d['pred'][m] < TAU).any(1)
    return dict(promise=round(float(cross.mean()), 4), come_true=round(float((d['real'][m][cross] < TAU).any(1).mean()), 4))


def task_times(eps, run='path'):
    """Median seconds from grasp attempt to lift (successful grasps) and from lift to release (privileged events)."""
    grasp, carry = [], []
    for e in eps:
        if e['run'] != run:
            continue
        ev = sorted(e['events'], key=lambda x: x['step'])
        for i, x in enumerate(ev):
            def nxt(kinds):
                return next((y for y in ev[i+1:] if y['object'] == x['object'] and y['event'] in kinds), None)
            if x['event'] == 'grasp_attempt':
                y = nxt(('lift', 'regrasp', 'grasp_failure'))
                if y and y['event'] != 'grasp_failure':
                    grasp.append(y['step']-x['step'])
            if x['event'] in ('lift', 'regrasp'):
                y = nxt(('placement', 'drop'))
                if y:
                    carry.append(y['step']-x['step'])
    return dict(grasp_contact_to_lift_s=float(np.median(grasp))/10, carry_lift_to_release_s=float(np.median(carry))/10,
                grasps=len(grasp), carries=len(carry))


def main():
    args = parser(__doc__).parse_args()
    trace = trace_dirs(args.traces)
    d = np.load(args.out/'decisions.npz')
    runs = list(d['runs'])
    with open(args.out/'warm.pkl', 'rb') as fh:
        W = pickle.load(fh)
    dec = W['dec']
    num = {}

    assert (plan_seconds(dec['path']) == 0.5).all()       # without the warm start, every plan runs 0.5 s
    sec = plan_seconds(dec['warmpath'])
    share = np.array([sec[(sec >= a) & (sec < b)].sum() for a, b in zip(EDGES[:-1], EDGES[1:])])/sec.sum()
    w = dec['warmpath']
    kept = (np.asarray(w['t'])-np.asarray(w['adopt'])) > 0
    num['plan_time'] = dict(bins_s=LABELS, share_of_time=share.round(3).tolist(),
                            share_of_time_1s_or_more=round(float(share[1:].sum()), 3),
                            share_of_time_4s_or_more=round(float(share[3:].sum()), 3),
                            plans=int(len(sec)), share_of_plans_0p5s=round(float((sec == 0.5).mean()), 3),
                            max_s=float(sec.max()), kept_share=round(float(kept[np.asarray(w['t']) > 0].mean()), 4))
    num['predictions_come_true'] = {r: predictions_come_true(d, runs.index(r)) for r in ['path', 'warmpath']}
    num['task_times_whole_path'] = task_times(W['eps'])

    fig = plt.figure(figsize=(5.5, 1.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05, 0.38, 1.2, 1.2], wspace=0.12, left=0.08, right=0.995)
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[2])
    ax_c = fig.add_subplot(gs[3], sharey=ax_b)

    # (a) how long each plan runs
    x = np.arange(len(share))
    ax_a.bar(x, share, width=0.62, color=COLOR['warmpath'], lw=0)
    for xi, v in zip(x, share):
        ax_a.text(xi, v+0.008, f'{v:.0%}', ha='center', va='bottom', fontsize=7, color=INK)
    ax_a.text(len(share)-0.5, 0.41, 'Without warm start:\nevery plan runs 0.5s', ha='right', va='top', fontsize=7,
              color=INK2, linespacing=1.1)
    ax_a.set_xticks(x, LABELS)
    ax_a.set_xlim(-0.5, len(share)-0.5)
    ax_a.set_ylim(0, 0.42)
    ax_a.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax_a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax_a.tick_params(axis='x', length=0)
    ax_a.set_xlabel('Plan use duration (s)')
    ax_a.set_ylabel('Share of time')
    ax_a.set_title('(a) How long plans run', loc='left', pad=3)
    ax_a.spines['left'].set_position(('outward', 3))

    # (b, c) one subgoal, two planners
    num['example'] = dict(scene=SCENE, subgoal=M)
    for ax, r, tag in [(ax_b, 'path', '(b)'), (ax_c, 'warmpath', '(c)')]:
        f = np.load(trace[r]/f'ep-{SCENE}-s0.npz')
        z, g, gap = f['z'].astype(np.float32), f['goals'][M].astype(np.float32), float(f['gap'][M])
        gi, pb = f['goal_index'], f['pred_best'].astype(np.float32)
        t0, t_adv = int(np.argmax(gi >= M)), int(np.argmax(gi > M))
        real = ((z-g)**2).sum(-1)/gap
        active = np.arange(t0, t_adv)
        preds = np.array([((pb[t]-g)**2).sum(-1)/gap for t in active])
        ax.axhspan(0, TAU, color='#f4f4f4', zorder=0, lw=0)
        ax.axhline(TAU, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1)
        for t, pr in zip(active[::2], preds[::2]):
            ax.plot((t+1+np.arange(16)-t0)*0.5, pr, color=COLOR[r], alpha=0.55, lw=0.7, zorder=2)
        ts = np.arange(t0, min(t_adv+1, t0+SPAN+1, len(z)))
        ax.plot((ts-t0)*0.5, real[ts], color=INK, lw=1.4, zorder=3)
        dwell = (t_adv-t0)*0.5
        ax.axvline(dwell, color=INK2, lw=0.7, ls=(0, (1, 1.5)), zorder=1)
        num['example'][r] = dict(activated_s=t0*0.5, dwell_s=dwell, plans=len(active),
                                 plans_predicting_reach=int((preds < TAU).any(1).sum()))
        ax.set_xlim(0, SPAN*0.5)
        ax.set_xticks([0, 10, 20, 30])
        ax.set_ylim(0, 1.3)
        left = dwell > 0.6*SPAN*0.5     # put the note on the side of the line with room
        ax.text(dwell+(-0.6 if left else 0.6), 1.25, f'reached\nafter {dwell:.0f}s', ha='right' if left else 'left',
                va='top', fontsize=7, color=INK2, linespacing=1.1)
        ax.set_title(f'{tag} {NAME[r]}', loc='left', pad=3)
        ax.spines['bottom'].set_position(('outward', 3))
    ax_b.set_yticks([0, TAU, 0.5, 1], ['0', r'$\tau$', '0.5', '1'])
    ax_b.set_ylabel('Relative distance\nto subgoal', labelpad=2)
    ax_b.spines['left'].set_position(('outward', 3))
    plt.setp(ax_c.get_yticklabels(), visible=False)
    ax_c.tick_params(axis='y', length=0)
    ax_c.spines['left'].set_visible(False)
    xc = (ax_b.get_position().x0+ax_c.get_position().x1)/2      # centre of panels (b, c)
    fig.text(xc, -0.1, 'Time since the subgoal became active (s)', ha='center', fontsize=8, color=INK)
    handles = [Line2D([], [], color=INK, lw=1.4), Line2D([], [], color=INK2, lw=0.7, alpha=0.7)]
    fig.legend(handles, ['Real distance', 'Predicted path of the chosen plan'],
               loc='lower center', bbox_to_anchor=(xc, 0.99), ncol=2, handlelength=1.8, columnspacing=1.4)
    for ext in ['pdf', 'png']:
        fig.savefig(args.out/f'fig_warmhelps.{ext}', dpi=300)
    dump(num, args.out/'fig_warmhelps.json')


if __name__ == '__main__':
    main()
