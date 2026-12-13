"""Failure-mode analysis of traced planner episodes (output of analysis/run_traced.py).

Uses privileged simulator state for labelling only. Writes to <trace dir>/analysis/:
  metrics.json      aggregate numbers quoted in the report
  episodes.csv      one row per episode (outcome, events, failure label, subgoal stats)
  fig_*.png         figures
  videos/*.mp4      selected failure episodes (live view above, active subgoal below)

  python analysis/failure_analysis.py runs/trace-baseline-val100-s0 --goals dataset/goals/scripted-val300-every80/goals.npz
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assignment.training.data.signals import STAGES, events, stages, structure  # noqa: E402

STRIDE = 5
# Reference categorical palette (dataviz skill, light mode) and neutral inks.
BLUE, ORANGE, AQUA, YELLOW, VIOLET = '#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2'
INK, INK2, GRID = '#191919', '#666666', '#e5e5e5'
FAILURES = ('collapse', 'drop', 'side_by_side', 'grasp_failure', 'idle')
FAILURE_TEXT = {'collapse': 'stack collapsed', 'drop': 'dropped a carried box',
                'side_by_side': 'box set beside the stack', 'grasp_failure': 'repeated failed grasps',
                'idle': 'no further attempt'}


def load(path):
    d = np.load(path)
    out = {k: d[k] for k in d.files if not k.startswith('truth_') and k != 'frames'}
    out['truth'] = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    return out, d


def analyse_episode(ep, stage_steps_ref):
    truth, goal_xy, half = ep['truth'], ep['goal_xy'], float(ep['half_width'])
    T = len(ep['actions'])
    placed = np.concatenate([[0], ep['placed'].astype(int)])          # (T+1,) aligned with truth rows
    stage = stages(truth)                                              # (T+1,) index into STAGES
    members = np.array([structure({k: v[t] for k, v in truth.items()}, goal_xy, half)[0].sum()
                        for t in range(T+1)])
    evs = events(truth, goal_xy, half)
    max_placed = int(placed.max())
    peak = int(np.argmax(placed == max_placed)) if max_placed else 0

    # Boxes resting in the goal-zone structure but not part of the counted tower, persisting >= 20 steps.
    extra = (members - placed) > 0
    run, side = 0, np.zeros(T+1, bool)
    for t in range(T+1):
        run = run+1 if extra[t] else 0
        side[t] = run >= 20
    after = [e for e in evs if e['step'] >= peak]
    n_after = Counter(e['event'] for e in after)
    label = None
    if max_placed < 4:
        if n_after['collapse']:
            label = 'collapse'
        elif n_after['drop']:
            label = 'drop'
        elif side[peak:].any():
            label = 'side_by_side'
        elif n_after['grasp_failure'] >= 2:
            label = 'grasp_failure'
        else:
            label = 'idle'

    # Subgoals. Scripted boxes at each subgoal: stages of the reference run reached by its step.
    gi = ep['goal_index'].astype(int)
    ref_steps = stage_steps_ref[stage_steps_ref >= 0]
    sub_steps = ep['sub_steps']
    ref_boxes = np.array([(ref_steps <= s).sum() for s in sub_steps])
    B = len(gi)
    actual = placed[np.minimum(np.arange(B)*STRIDE, T)]
    reached_boxes = np.where(gi > 0, ref_boxes[np.maximum(gi-1, 0)], 0)   # boxes in the last subgoal "reached"
    ahead = reached_boxes - actual
    behind = actual - ref_boxes[gi]   # >= 1: chasing a subgoal with fewer boxes than already stacked
    adv = np.flatnonzero(np.diff(gi) > 0)+1
    advances = [dict(block=int(b), step=int(b*STRIDE), goal=int(gi[b]), ref_boxes=int(ref_boxes[gi[b]-1]),
                     actual=int(actual[b])) for b in adv]
    dwell = np.diff(np.concatenate([[0], adv, [B]]))*STRIDE
    # Longest stay on one subgoal: how close it came to the advance threshold, what the hand did.
    starts, ends = np.concatenate([[0], adv]), np.concatenate([adv, [B]])

    def stall_stats(k):
        s0, s1 = int(starts[k]), int(ends[k])
        ratio = ep['goal_dist'][s0:s1]/ep['gap'][gi[s0]]
        return dict(start=s0*STRIDE, steps=(s1-s0)*STRIDE, min_ratio=float(ratio.min()),
                    median_ratio=float(np.median(ratio)), free_hand=float((stage[s0*STRIDE:s1*STRIDE] == 0).mean()),
                    attempts=sum(e['event'] == 'grasp_attempt' and s0*STRIDE <= e['step'] < s1*STRIDE for e in evs),
                    goal_vs_real=int(np.sign(ref_boxes[gi[s0]]-actual[s0])))
    stall = stall_stats(int(np.argmax(ends-starts)))
    # The same, leaving out stays on the last subgoal (nothing to advance to), as in report Fig. `subgoal`.
    not_last = np.flatnonzero(gi[starts] < len(sub_steps)-1)
    stall_not_last = stall_stats(int(not_last[np.argmax((ends-starts)[not_last])])) if len(not_last) else None
    lag = [a['step']-int(sub_steps[a['goal']-1]) for a in advances]

    # World model: 1-step error of the chosen candidate vs a copy-last baseline, and 16-block optimism.
    z = ep['z'].astype(np.float32)
    wm = {}
    if 'pred_best' in ep:
        pb = ep['pred_best'].astype(np.float32)
        e1 = ((pb[:-1, 0]-z[1:])**2).sum(-1)
        copy = ((z[:-1]-z[1:])**2).sum(-1)
        goals = ep['goals'].astype(np.float32)
        H = pb.shape[1]
        g = goals[gi[:-H]]
        now = ((z[:-H]-g)**2).sum(-1)
        pred_final = ep['cand_dist'][:-H].min(-1)
        real_final = ((z[H:]-g)**2).sum(-1)
        cd = ep['cand_dist']
        srt = np.sort(cd, -1)
        wm = dict(e1=e1, copy=copy, stage_b=stage[np.arange(B-1)*STRIDE],
                  now=now, pred_final=pred_final, real_final=real_final, stage_h=stage[np.arange(B-H)*STRIDE],
                  spread=(np.median(cd, -1)-srt[:, 0])/np.median(cd, -1),
                  gap12=(srt[:, 1]-srt[:, 0])/srt[:, 0], stage_c=stage[np.arange(B)*STRIDE])
    return dict(max_placed=max_placed, final_placed=int(placed[-1]), peak=peak, label=label, events=evs,
                counts=Counter(e['event'] for e in evs), n_after=n_after, side_any=bool(side.any()),
                placed=placed, stage=stage, gi=gi, actual=actual, reached_boxes=reached_boxes, ahead=ahead, behind=behind,
                advances=advances, dwell=dwell, stall=stall, stall_not_last=stall_not_last, lag=lag, ref_boxes=ref_boxes, n_goals=len(sub_steps), wm=wm)


def style(ax, title=None, xlabel=None, ylabel=None):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis='y', color=GRID, lw=.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc='left', color=INK, fontsize=11)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def bar_labels(ax, bars, fmt='{:.0f}'):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x()+b.get_width()/2, b.get_height()),
                    xytext=(0, 2), textcoords='offset points', ha='center', va='bottom', fontsize=8, color=INK)


def write_video(path, frames, goal_frames, gi, placed, stage, title):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(path, fps=6, macro_block_size=1)
    for b, f in enumerate(frames):
        img = np.concatenate([f, goal_frames[min(gi[b], len(goal_frames)-1)]], 0)
        img = np.asarray(Image.fromarray(img).resize((512, 512), Image.NEAREST))
        bar = Image.new('RGB', (512, 40), (255, 255, 255))
        draw = ImageDraw.Draw(bar)
        step = b*STRIDE
        draw.text((6, 4), title, fill=(25, 25, 25))
        draw.text((6, 22), f'step {step:4d}  subgoal {gi[b]+1}/{len(goal_frames)}  stacked {placed[min(step, len(placed)-1)]}'
                  f'  hand: {STAGES[stage[min(step, len(stage)-1)]]}', fill=(102, 102, 102))
        writer.append_data(np.concatenate([np.asarray(bar), img], 0))
    writer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('trace_dir', type=Path)
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--videos', type=int, default=2, help='videos per failure label')
    args = p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'figure.dpi': 130})

    out = args.trace_dir/'analysis'
    out.mkdir(exist_ok=True)
    report = json.loads((args.trace_dir/'summary.json').read_text())
    goals = np.load(args.goals)
    row = {s: i for i, s in enumerate(goals['seeds'].tolist())}
    eps = []
    for r in report['episodes']:
        ep, _ = load(args.trace_dir/r['trace'])
        a = analyse_episode(ep, goals['steps'][row[r['scene_seed']]])
        a.update(seed=r['scene_seed'], trace=r['trace'], agent_s=r['agent_s'])
        eps.append(a)
        print(f"{r['scene_seed']}: placed {a['max_placed']} label {a['label']} events {dict(a['counts'])}", flush=True)
    n = len(eps)

    # ---------- metrics ----------
    labels = Counter(e['label'] for e in eps if e['label'])
    ev_tot = Counter()
    for e in eps:
        ev_tot.update(e['counts'])
    placements = ev_tot['placement']
    stacked_total = sum(e['max_placed'] for e in eps)
    adv = [a for e in eps for a in e['advances']]
    early = [a for a in adv if a['actual'] < a['ref_boxes']]
    dwell = np.concatenate([e['dwell'] for e in eps])
    ahead_frac = np.mean(np.concatenate([e['ahead'] >= 1 for e in eps]))
    behind_frac = np.mean(np.concatenate([e['behind'] >= 1 for e in eps]))
    def stall_summary(st):
        return dict(
            episodes=len(st), start_step_median=float(np.median([x['start'] for x in st])),
            length_steps_median=float(np.median([x['steps'] for x in st])),
            closest_ratio_quartiles=np.percentile([x['min_ratio'] for x in st], [25, 50, 75]).round(3).tolist(),
            median_ratio_quartiles=np.percentile([x['median_ratio'] for x in st], [25, 50, 75]).round(3).tolist(),
            closest_below_0_35=float(np.mean([x['min_ratio'] < .35 for x in st])),
            closest_below_0_5=float(np.mean([x['min_ratio'] < .5 for x in st])),
            free_hand_fraction=float(np.mean([x['free_hand'] for x in st])),
            zero_grasp_attempts=float(np.mean([x['attempts'] == 0 for x in st])),
            subgoal_vs_real_boxes=dict(Counter({1: 'subgoal_more', 0: 'same', -1: 'subgoal_fewer'}[x['goal_vs_real']]
                                               for x in st)))
    stuck = [e for e in eps if e['dwell'].max() >= 400]
    stalls = stall_summary([e['stall'] for e in stuck])
    # Leaving out the last subgoal (report Fig. `subgoal`, Sec. 4.3 and 6.1).
    st_nl = [e['stall_not_last'] for e in eps if e['stall_not_last'] and e['stall_not_last']['steps'] >= 400]
    stalls_not_last = stall_summary(st_nl)
    m = dict(
        episodes=n, mean_max_placed=float(np.mean([e['max_placed'] for e in eps])),
        max_placed_hist={k: sum(e['max_placed'] == k for e in eps) for k in range(5)},
        mean_final_placed=float(np.mean([e['final_placed'] for e in eps])),
        episodes_losing_boxes_by_end=sum(e['final_placed'] < e['max_placed'] for e in eps),
        failure_labels=dict(labels), event_totals=dict(ev_tot),
        grasp_attempts_per_placement=ev_tot['grasp_attempt']/max(placements, 1),
        grasp_failure_rate=ev_tot['grasp_failure']/max(ev_tot['grasp_attempt'], 1),
        placement_events_vs_stacked=dict(placement_events=placements, counted_boxes=stacked_total),
        episodes_with_side_by_side=sum(e['side_any'] for e in eps),
        mean_first_stack_step=float(np.mean([np.argmax(e['placed'] >= 1) for e in eps if e['max_placed']])),
        subgoals=dict(
            mean_goals_per_scene=float(np.mean([e['n_goals'] for e in eps])),
            mean_final_goal=float(np.mean([e['gi'][-1]+1 for e in eps])),
            reached_last_goal=sum(e['gi'][-1] == e['n_goals']-1 for e in eps),
            advances=len(adv), early_advances=len(early),
            early_advance_frac=len(early)/max(len(adv), 1),
            decisions_with_goal_ahead_of_reality=float(ahead_frac),
            decisions_chasing_goal_behind_reality=float(behind_frac),
            episodes_ever_behind=sum(bool((e['behind'] >= 1).any()) for e in eps),
            dwell_steps_median=float(np.median(dwell)), dwell_steps_p90=float(np.percentile(dwell, 90)),
            episodes_stuck_400plus_steps=len(stuck), longest_stall=stalls,
            episodes_stuck_400plus_steps_not_last=len(st_nl), longest_stall_not_last=stalls_not_last,
            mean_advance_lag_steps=float(np.mean([l for e in eps for l in e['lag']]))),
    )
    if eps[0]['wm']:
        cat = lambda k: np.concatenate([e['wm'][k] for e in eps])  # noqa: E731
        e1, copy, sb = cat('e1'), cat('copy'), cat('stage_b')
        now, pf, rf, sh = cat('now'), cat('pred_final'), cat('real_final'), cat('stage_h')
        spread, gap12, sc = cat('spread'), cat('gap12'), cat('stage_c')
        moving = copy > np.percentile(copy, 25)
        per_stage = {}
        for i, s in enumerate(STAGES):
            k, kh, kc = (sb == i) & moving, sh == i, sc == i
            per_stage[s] = dict(
                decisions=int((sc == i).sum()),
                wm_err_over_copy_median=float(np.median(e1[k]/copy[k])) if k.any() else None,
                predicted_improvement_median=float(np.median((now[kh]-pf[kh])/now[kh])) if kh.any() else None,
                real_improvement_median=float(np.median((now[kh]-rf[kh])/now[kh])) if kh.any() else None,
                candidate_spread_median=float(np.median(spread[kc])) if kc.any() else None,
                best_vs_second_gap_median=float(np.median(gap12[kc])) if kc.any() else None)
        m['world_model'] = dict(
            wm_err_over_copy_median=float(np.median(e1[moving]/copy[moving])),
            predicted_improvement_median=float(np.median((now-pf)/now)),
            real_improvement_median=float(np.median((now-rf)/now)),
            candidate_spread_median=float(np.median(spread)),
            best_vs_second_gap_median=float(np.median(gap12)),
            per_stage=per_stage)
    (out/'metrics.json').write_text(json.dumps(m, indent=1, default=lambda o: o.item()))

    with open(out/'episodes.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'max_placed', 'final_placed', 'peak_step', 'label', 'grasp_attempt', 'grasp_failure',
                    'lift', 'placement', 'drop', 'collapse', 'ground_fall', 'side_by_side', 'final_goal', 'n_goals',
                    'max_dwell_steps', 'early_advances', 'agent_s'])
        for e in eps:
            c = e['counts']
            w.writerow([e['seed'], e['max_placed'], e['final_placed'], e['peak'], e['label'] or 'success',
                        c['grasp_attempt'], c['grasp_failure'], c['lift'], c['placement'], c['drop'], c['collapse'],
                        c['ground_fall'], int(e['side_any']), e['gi'][-1]+1, e['n_goals'], int(e['dwell'].max()),
                        sum(a['actual'] < a['ref_boxes'] for a in e['advances']), e['agent_s']])

    # ---------- figures ----------
    # 1. Outcomes and what ended progress.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1, 1.4]))
    hist = [m['max_placed_hist'][k] for k in range(5)]
    bars = axes[0].bar(range(5), hist, color=BLUE, width=.7)
    bar_labels(axes[0], bars)
    style(axes[0], f'Highest stack per episode (n={n})', 'boxes stacked', 'episodes')
    order = [k for k in FAILURES if labels[k]]
    vals = [labels[k] for k in order]
    hb = axes[1].barh(range(len(order)), vals, color=ORANGE, height=.6)
    axes[1].set_yticks(range(len(order)), [FAILURE_TEXT[k] for k in order])
    axes[1].invert_yaxis()
    for b, v in zip(hb, vals):
        axes[1].annotate(f'{v}', (v, b.get_y()+b.get_height()/2), xytext=(3, 0), textcoords='offset points',
                         va='center', fontsize=8, color=INK)
    style(axes[1], 'After the best stack (episodes with < 4)', 'episodes')
    axes[1].grid(axis='x', color=GRID, lw=.8)
    axes[1].grid(axis='y', visible=False)
    fig.tight_layout()
    fig.savefig(out/'fig_outcomes.png')
    plt.close(fig)

    # 2. Timelines: actual stacked boxes vs boxes in the subgoal the planner believes it has reached.
    pick = sorted(eps, key=lambda e: (e['max_placed'], e['seed']))
    pick = [pick[int(i)] for i in np.linspace(0, n-1, min(12, n))]
    fig, axes = plt.subplots(3, 4, figsize=(12, 7), sharex=True, sharey=True)
    for ax, e in zip(axes.flat, pick):
        steps = np.arange(len(e['placed']))
        ax.plot(steps, e['placed'], color=BLUE, lw=2, label='actually stacked')
        ax.step(np.arange(len(e['gi']))*STRIDE, e['ref_boxes'][e['gi']], where='post', color=ORANGE, lw=2,
                label='stacked in the active subgoal image')
        for ev in e['events']:
            if ev['event'] in ('collapse', 'drop'):
                ax.axvline(ev['step'], color=INK2, lw=.8, ls=':')
        style(ax, f"scene {e['seed']}  ({e['label'] or 'success'})")
        ax.title.set_fontsize(9)
        ax.set_yticks(range(5))
    for ax in axes[-1]:
        ax.set_xlabel('control step', color=INK2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel('boxes', color=INK2, fontsize=9)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper right', frameon=False, ncol=2, fontsize=9)
    fig.suptitle('Real progress vs where the planner thinks it is (dotted: drop / collapse)', x=.01, ha='left',
                 color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(out/'fig_timelines.png')
    plt.close(fig)

    # 3. Subgoal pace vs the scripted schedule.
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for e in eps:
        axes[0].plot(np.arange(len(e['gi']))*STRIDE, e['gi']+1, color=BLUE, alpha=.15, lw=1)
    xs = np.arange(0, 1796, 5)
    axes[0].plot(xs, np.minimum(xs//80+1, 19), color=ORANGE, lw=2)
    axes[0].annotate('scripted reference pace', (560, 560//80+1), xytext=(-8, 6), textcoords='offset points',
                     ha='right', color=INK, fontsize=8)
    axes[0].annotate('planner, one line per episode', (1000, 2.2), color=INK, fontsize=8)
    style(axes[0], 'Active subgoal over time', 'control step', 'subgoal index')
    axes[1].hist(np.minimum(dwell, 800), bins=np.arange(0, 820, 20), color=BLUE)
    axes[1].axvline(80, color=ORANGE, lw=2)
    axes[1].annotate('subgoal spacing (80)', (80, axes[1].get_ylim()[1]*.9), xytext=(4, 0),
                     textcoords='offset points', color=INK, fontsize=8)
    style(axes[1], 'Time spent on each subgoal (capped at 800)', 'control steps', 'subgoals')
    fig.tight_layout()
    fig.savefig(out/'fig_subgoals.png')
    plt.close(fig)

    # 4. World model and candidate spread, by hand stage.
    if 'world_model' in m:
        ps = m['world_model']['per_stage']
        names = [s for s in STAGES if ps[s]['decisions'] > 50]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
        v = [ps[s]['wm_err_over_copy_median'] for s in names]
        bars = axes[0].bar(names, v, color=BLUE, width=.6)
        bar_labels(axes[0], bars, '{:.2f}')
        axes[0].axhline(1, color=INK2, lw=1, ls='--')
        axes[0].annotate('= no better than "nothing moves"', (len(names)-.5, 1), xytext=(-2, 3),
                         textcoords='offset points', ha='right', fontsize=8, color=INK2)
        style(axes[0], '1-block error vs "nothing moves"', 'hand stage', 'median ratio (lower is better)')
        x = np.arange(len(names))
        b1 = axes[1].bar(x-.18, [ps[s]['predicted_improvement_median'] for s in names], .34, color=BLUE,
                         label='predicted by world model')
        b2 = axes[1].bar(x+.18, [ps[s]['real_improvement_median'] for s in names], .34, color=ORANGE,
                         label='what actually happened')
        bar_labels(axes[1], list(b1)+list(b2), '{:.2f}')
        axes[1].set_xticks(x, names)
        axes[1].axhline(0, color=INK2, lw=.8)
        axes[1].set_ylim(top=axes[1].get_ylim()[1]*1.3)
        axes[1].legend(frameon=False, fontsize=8, loc='upper left', ncol=2)
        style(axes[1], 'Progress toward subgoal over 8 s', 'hand stage', 'fraction of distance closed (median)')
        bars = axes[2].bar(names, [ps[s]['candidate_spread_median'] for s in names], color=AQUA, width=.6)
        bar_labels(axes[2], bars, '{:.2f}')
        style(axes[2], 'Spread of the 16 candidate scores', 'hand stage', '(median - best) / median score')
        fig.tight_layout()
        fig.savefig(out/'fig_world_model.png')
        plt.close(fig)

    # ---------- videos ----------
    if args.videos:
        for lab in FAILURES:
            chosen = [e for e in eps if e['label'] == lab][:args.videos]
            for e in chosen:
                _, d = load(args.trace_dir/e['trace'])
                gf = goals['sub_frames'][row[e['seed']], :e['n_goals']]
                write_video(out/'videos'/f'{lab}-{e["seed"]}.mp4', d['frames'], gf, e['gi'], e['placed'], e['stage'],
                            f'scene {e["seed"]}: best {e["max_placed"]}, {FAILURE_TEXT[lab]}')
    print(json.dumps(m, indent=1, default=lambda o: o.item()))


if __name__ == '__main__':
    main()
