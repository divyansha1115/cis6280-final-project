"""Benchmark table and paired comparison from official evaluate.py reports.

Each argument is a directory of evaluate.py JSON reports for one planner, one report per sample seed
(e.g. written with --out-dir). The first directory is the reference. Prints, in the format of the
planning README's benchmark table, each planner's per-seed and seed-averaged results, then each
planner's paired difference in peak stacked boxes against the reference over the same scenes and
seeds, and its mean agent_s per episode relative to the reference.

  python analysis/compare_official.py results/official300/baseline results/official300/path_warm
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

LEVELS = ('placed>=1', 'placed>=2', 'placed>=3', 'placed>=4')


def load(directory):
    """{sample_seed: (summary, {scene_seed: episode})} for the reports in a directory."""
    out = {}
    for path in sorted(glob.glob(str(Path(directory)/'*.json'))):
        report = json.load(open(path))
        episodes = next(v for v in report.values() if isinstance(v, list) and v and isinstance(v[0], dict))
        out[report['sample_seed']] = (report['summary'], {e['scene_seed']: e for e in episodes})
    if not out:
        raise SystemExit(f'no evaluate.py reports in {directory}')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dirs', nargs='+', type=Path, help='report directories; the first is the reference')
    args = ap.parse_args()
    runs = {d.name: load(d) for d in args.dirs}
    ref_name, ref = next(iter(runs.items()))
    seeds = sorted(set.intersection(*(set(r) for r in runs.values())))

    print(f'Seeds {seeds}. Columns as in the planning README benchmark table.\n')
    print('| Planner | seed | ≥1 | ≥2 | ≥3 | 4 | Grasp | Mean boxes |')
    print('|---|---|---|---|---|---|---|---|')
    for name, run in runs.items():
        rows = []
        for s in seeds:
            summ = run[s][0]
            rows.append([100*summ['reached'][k] for k in LEVELS]+[100*summ['grasped'], summ['mean_max_placed']])
            print(f'| {name} | {s} | '+' | '.join(f'{v:.1f}%' for v in rows[-1][:5])+f' | {rows[-1][5]:.2f} |')
        avg = np.mean(rows, 0)
        print(f'| **{name}** | **mean** | '+' | '.join(f'**{v:.1f}%**' for v in avg[:5])+f' | **{avg[5]:.2f}** |')

    print(f'\nPaired against {ref_name} (same scenes and seeds; ± is the SE over scenes of the seed-averaged '
          f'difference):\n')
    for name, run in list(runs.items())[1:]:
        scenes = sorted(set.intersection(*(set(run[s][1]) & set(ref[s][1]) for s in seeds)))
        diff = np.array([[run[s][1][x]['max_placed']-ref[s][1][x]['max_placed'] for s in seeds] for x in scenes])
        per_scene = diff.mean(1)
        se = per_scene.std(ddof=1)/np.sqrt(len(scenes))
        flat = diff.ravel()
        agent_s = np.mean([run[s][1][x]['agent_s'] for s in seeds for x in scenes]) / \
            np.mean([ref[s][1][x]['agent_s'] for s in seeds for x in scenes])
        by_seed = ' / '.join(f'{d:+.2f}' for d in diff.mean(0))
        print(f'- {name}: {per_scene.mean():+.2f} ± {se:.2f} boxes (95% CI {per_scene.mean()-1.96*se:+.2f} to '
              f'{per_scene.mean()+1.96*se:+.2f}); by seed {by_seed}; episodes better / same / worse '
              f'{(flat > 0).sum()} / {(flat == 0).sum()} / {(flat < 0).sum()}; agent_s ratio {agent_s:.2f}')


if __name__ == '__main__':
    main()
