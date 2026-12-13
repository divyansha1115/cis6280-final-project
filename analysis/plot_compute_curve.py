"""Experiment B: mean boxes vs planning compute as the number of candidates N varies (CPU only).

Reads the run_traced.py summaries in runs/curve/{goal,warmpath}-n<N>-val100-s0/summary.json (N = 16 are
symlinks to runs/trace-baseline-val100-s0 and runs/trace-path-warm-val100-s0), all on the first 100 val
scenes with sample seed 0, each run alone on both GPUs. Compute is mean agent_s per episode relative to
the baseline at N = 16. Writes <curve dir>/curve.json and figures/exp_b_score_vs_compute.{png,pdf}.
At N = 1 neither planner plans (GoalPlanningAgent.step skips the world model and the warm start when
candidates == 1): it is the policy alone, the same for both, so one N = 1 run (of either kind) is plotted
as the shared start of both curves.

  python analysis/plot_compute_curve.py [--curve runs/curve] [--out figures/exp_b_score_vs_compute]
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[1]
C = {'goal': '#257de0', 'warmpath': '#f47230'}
NAME = {'goal': 'Baseline GoalPlanningAgent', 'warmpath': 'Ours: whole path + warm start'}
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
# points labelled up-left (their right side is crowded); the rest are labelled down-right
LEFT = {('goal', 16), ('warmpath', 2), ('warmpath', 4), ('warmpath', 16)}


def load(curve):
    runs = {}
    for d in sorted(curve.glob('*-n*-val100-s0')):
        m = re.match(r'(goal|warmpath)-n(\d+)-val100-s0$', d.name)
        if not m or not (d/'summary.json').exists():
            continue
        s = json.load(open(d/'summary.json'))
        runs[(m[1], int(m[2]))] = {e['scene_seed']: e for e in s['episodes']}
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--curve', type=Path, default=REPO/'runs'/'curve')
    ap.add_argument('--out', type=Path, default=REPO/'figures'/'exp_b_score_vs_compute')
    a = ap.parse_args()
    runs = load(a.curve)
    one = runs.get(('goal', 1)) or runs.get(('warmpath', 1))
    if one is not None:   # policy alone: identical for both planners
        runs[('goal', 1)] = runs[('warmpath', 1)] = one
    ref = runs[('goal', 16)]
    scenes = sorted(ref)
    ref_s = np.mean([ref[s]['agent_s'] for s in scenes])
    ref_p = np.array([ref[s]['max_placed'] for s in scenes], float)
    rows = []
    for (kind, n), eps in sorted(runs.items()):
        assert sorted(eps) == scenes, f'{kind} N={n} covers different scenes'
        p = np.array([eps[s]['max_placed'] for s in scenes], float)
        d = p-ref_p
        rows.append(dict(kind=kind, n=n, mean=float(p.mean()), se=float(p.std(ddof=1)/np.sqrt(len(p))),
                         ge3=float((p >= 3).mean()), eq4=float((p == 4).mean()), d=float(d.mean()),
                         dse=float(d.std(ddof=1)/np.sqrt(len(d))),
                         ratio=float(np.mean([eps[s]['agent_s'] for s in scenes])/ref_s)))
    json.dump(rows, open(a.curve/'curve.json', 'w'), indent=1)

    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': INK, 'xtick.color': INK2,
                         'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.titlelocation': 'left', 'axes.axisbelow': True,
                         'savefig.dpi': 200, 'savefig.bbox': 'tight', 'figure.facecolor': 'white'})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.grid(axis='x', visible=False)
    for kind, marker in (('goal', 'o'), ('warmpath', 's')):
        r = [x for x in rows if x['kind'] == kind]
        x, y, e = [q['ratio'] for q in r], [q['mean'] for q in r], [q['se'] for q in r]
        ax.errorbar(x, y, yerr=e, color=C[kind], marker=marker, ms=6, lw=2, capsize=0, elinewidth=1.2,
                    mec='white', mew=1.2)
        for q in r:
            if q['n'] == 1 and kind == 'warmpath':
                continue                                  # shared point, labelled once
            left = (kind, q['n']) in LEFT
            if q['n'] == 1:
                ax.annotate('N=1 (policy alone)', (q['ratio'], q['mean']), (0, 14), textcoords='offset points',
                            ha='center', fontsize=8.5, color=INK2)
                continue
            ax.annotate(f"N={q['n']}", (q['ratio'], q['mean']), (-9, 4) if left else (7, -13),
                        textcoords='offset points', ha='right' if left else 'left', fontsize=8.5, color=INK2)
        ax.annotate(NAME[kind], (x[-1], y[-1]), (12, 12) if kind == 'warmpath' else (45, -3),
                    textcoords='offset points', fontsize=10, color=INK)
    ax.axvline(3.0, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(2.96, ax.get_ylim()[0]+0.05, '3× compute cap', rotation=90, ha='right', va='bottom', fontsize=8.5, color=INK2)
    ax.set_xlim(0, 3.15)
    ax.set_xlabel('Planning time per episode, relative to the baseline at N = 16 (agent_s)')
    ax.set_ylabel('Mean peak stacked boxes')
    ax.set_title(f"Mean boxes vs planning compute, N = {min(q['n'] for q in rows)}–{max(q['n'] for q in rows)} candidates")
    fig.text(0.01, -0.06, 'First 100 val scenes, policy seed 0, each run alone on 2 GPUs. Bars: ±1 SE over scenes.'
             + ('\nN = 1 is the policy alone (no world model, no warm start), the same for both planners.'
                if one is not None else ''),
             fontsize=8, color=INK2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out.with_suffix('.png'))
    fig.savefig(a.out.with_suffix('.pdf'))
    for q in rows:
        print(f"{q['kind']:9s} N={q['n']:2d}  {q['mean']:.2f} ± {q['se']:.2f}  compute {q['ratio']:.2f}x")


if __name__ == '__main__':
    main()
