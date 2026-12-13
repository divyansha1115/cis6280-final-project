"""Does a kept plan come true? Predicted vs real 8-s progress of the chosen plan, kept vs fresh (CPU only).

For warm-start traces (made by analysis/run_traced.py with warm on), the warm candidate is index 16, so
best == 16 means the previous plan was kept. Per decision t, with g the subgoal active at t and d(x) the
squared latent distance ||x - g||^2:
  predicted improvement = (d(z_t) - d(pred_best[t, -1])) / d(z_t)    chosen plan's final predicted latent
  real improvement      = (d(z_t) - d(z_{t+16})) / d(z_t)            frame latent 8 s later
Reports the share of decisions and the median of both, over all, kept and fresh decisions.

Usage: .venv/bin/python analysis/kept_vs_fresh.py TRACE_DIR [TRACE_DIR ...] [--out FILE.json]
Report numbers (Experiment A): runs/trace-warmonly-val100-s0 and runs/trace-path-warm-val100-s0.
"""
import argparse
import json
from pathlib import Path

import numpy as np

H = 16  # predicted blocks per plan (8 s)


def decisions(trace):
    """(n, 3) array of [kept, predicted improvement, real improvement] over all episodes of a trace."""
    rows = []
    for f in sorted(Path(trace).glob('ep-*.npz')):
        e = np.load(f)
        z, pb = e['z'].astype(np.float32), e['pred_best'].astype(np.float32)
        B = len(z)-H
        g = e['goals'].astype(np.float32)[e['goal_index'][:B]]
        now = ((z[:B]-g)**2).sum(-1)
        pred = ((pb[:B, -1]-g)**2).sum(-1)
        real = ((z[H:H+B]-g)**2).sum(-1)
        rows.append(np.stack([e['best'][:B] == 16, (now-pred)/now, (now-real)/now], 1))
    return np.concatenate(rows)


def summarize(r):
    out = {}
    for name, m in [('all', np.ones(len(r), bool)), ('kept', r[:, 0] == 1), ('fresh', r[:, 0] == 0)]:
        out[name] = dict(share=round(float(m.mean()), 3),
                         predicted=round(float(np.median(r[m, 1])), 3) if m.any() else None,
                         real=round(float(np.median(r[m, 2])), 3) if m.any() else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('traces', nargs='+', type=Path)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    res = {}
    for t in a.traces:
        s = json.loads((t/'summary.json').read_text())['summary']
        res[t.name] = dict(mean_boxes=s['mean_max_placed'], **summarize(decisions(t)))
    text = json.dumps(res, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text+'\n')


if __name__ == '__main__':
    main()
