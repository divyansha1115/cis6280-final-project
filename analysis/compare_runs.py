"""Paired comparison of traced planner runs (analysis/run_traced.py outputs) against a baseline run.

Each run directory holds summary.json and ep-<scene>-s<seed>.npz traces for the same scenes and
sample seed as the baseline. Prints a markdown table and writes <out>.json.

  python analysis/compare_runs.py runs/trace-baseline-val100-s0 runs/screen1/* \
      --goals dataset/goals/scripted-val300-every80/goals.npz --out runs/screen1/compare
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

STRIDE = 5
REASONS = ('none', 'threshold', 'lookahead', 'timeout', 'patience')


def run_stats(run_dir, goals):
    report = json.loads((run_dir/'summary.json').read_text())
    row = {s: i for i, s in enumerate(goals['seeds'].tolist())}
    per_scene, stall, final_goal, n_goals, adv, early, ahead, behind, reasons = {}, [], [], [], 0, 0, [], [], Counter()
    for r in report['episodes']:
        per_scene[r['scene_seed']] = r['max_placed']
        d = np.load(run_dir/r['trace'])
        gi = d['goal_index'].astype(int)
        placed = np.concatenate([[0], d['placed'].astype(int)])
        steps = goals['steps'][row[r['scene_seed']]]
        ref = (steps[steps >= 0][:, None] <= d['sub_steps'][None]).sum(0)     # boxes in each subgoal image
        actual = placed[np.minimum(np.arange(len(gi))*STRIDE, len(placed)-1)]
        changes = np.flatnonzero(np.diff(gi) > 0)+1
        dwell = np.diff(np.concatenate([[0], changes, [len(gi)]]))*STRIDE
        if gi[-1] == len(d['goals'])-1:
            dwell = dwell[:-1]   # waiting on the last subgoal is not a stall: there is nothing to advance to
        stall.append(len(dwell) > 0 and dwell.max() >= 400)
        final_goal.append(gi[-1]+1)
        n_goals.append(len(d['goals']))
        adv += len(changes)
        early += int(sum(actual[b] < ref[gi[b]-1] for b in changes))
        passed = np.where(gi > 0, ref[np.maximum(gi-1, 0)], 0)
        ahead.append(np.mean(passed > actual))
        behind.append(np.mean(ref[gi] < actual))
        if 'advance_reason' in d.files:
            reasons.update(REASONS[k] for k in d['advance_reason'][d['advance_reason'] > 0].tolist())
    n = len(per_scene)
    boxes = np.array(list(per_scene.values()))
    return dict(name=run_dir.name, config=report['config'], n=n, per_scene=per_scene,
                mean=float(boxes.mean()), ge2=float((boxes >= 2).mean()), ge3=float((boxes >= 3).mean()),
                eq4=float((boxes >= 4).mean()), stall=float(np.mean(stall)), final_goal=float(np.mean(final_goal)),
                n_goals=float(np.mean(n_goals)), early=early/max(adv, 1), advances_per_ep=adv/n,
                ahead=float(np.mean(ahead)), behind=float(np.mean(behind)),
                reasons_per_ep={k: v/n for k, v in reasons.items()},
                agent_s=float(np.mean([r['agent_s'] for r in report['episodes']])))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('baseline', type=Path)
    p.add_argument('runs', type=Path, nargs='+')
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--out', type=Path, default=None)
    args = p.parse_args()
    goals = np.load(args.goals)
    base = run_stats(args.baseline, goals)
    rows = [base]
    for run in args.runs:
        if run.resolve() == args.baseline.resolve() or not (run/'summary.json').exists():
            continue
        s = run_stats(run, goals)
        common = sorted(set(s['per_scene']) & set(base['per_scene']))
        if len(common) != len(base['per_scene']) or len(common) != s['n']:
            raise SystemExit(f'{run}: scenes differ from the baseline ({len(common)} shared)')
        diff = np.array([s['per_scene'][k]-base['per_scene'][k] for k in common])
        s.update(delta=float(diff.mean()), se=float(diff.std(ddof=1)/np.sqrt(len(diff))),
                 better=int((diff > 0).sum()), same=int((diff == 0).sum()), worse=int((diff < 0).sum()))
        rows.append(s)
    base.update(delta=0., se=0., better=0, same=base['n'], worse=0)

    print(f"| run | mean boxes | Δ vs base ± SE | better/same/worse | ≥2 | ≥3 | 4 | stall eps | final subgoal | "
          f"early adv | time ahead | time behind | advances/ep by rule | agent_s ratio |")
    print('|'+'---|'*14)
    for s in rows:
        rules = ', '.join(f'{k} {v:.1f}' for k, v in sorted(s['reasons_per_ep'].items())) or '-'
        print(f"| {s['name']} | {s['mean']:.2f} | {s['delta']:+.2f} ± {s['se']:.2f} | {s['better']}/{s['same']}/{s['worse']} | "
              f"{s['ge2']:.0%} | {s['ge3']:.0%} | {s['eq4']:.0%} | {s['stall']:.0%} | {s['final_goal']:.1f}/{s['n_goals']:.1f} | "
              f"{s['early']:.0%} | {s['ahead']:.0%} | {s['behind']:.0%} | {rules} | {s['agent_s']/base['agent_s']:.2f} |")
    if args.out:
        for s in rows:
            s['per_scene'] = {str(k): v for k, v in s['per_scene'].items()}
        args.out.with_suffix('.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
