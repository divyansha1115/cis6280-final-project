"""Collect plan-commitment signals and hand events from the three val100 seed-0 traces (CPU, numpy only).

Per decision t of each run:

- ``adopt[t]``: the decision at which the running plan was first chosen (t itself, unless the warm candidate,
  index 16, won: then the previous plan continues);
- ``head_cos[t]``, ``head_mag[t]``: agreement of the previous and the new plan's wrist motion;
- ``warm_ep[t]``, ``warm_rank_ep[t]``: for warm runs, whether the warm candidate also wins under the endpoint
  score, and its rank there;
- ``free[t]``: no box touches the hand (privileged, for labels only).

Per episode: the commanded wrist path, hand-free flags per control step, and the object events of
``assignment.training.data.signals.events`` (privileged, for labels only).
fig_warmhelps.py reads this file.

Usage:
  python analysis/report/extract_warm.py --traces TRACES [--out runs/report]   # writes OUT/warm.pkl
"""
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import RUNS, parser, trace_dirs

WRIST = np.r_[0:125:25, 1:125:25, 2:125:25].reshape(3, 5).T     # (5 steps, xyz) indices in a block
LOW, HIGH = np.array([-.5, -.5, .03]), np.array([.5, .5, .75])
START = np.array([-.284, -.150, .205])                          # nominal reset wrist target


def planned(blocks):
    """Wrist displacement (m) of raw action blocks (..., n, 125)."""
    return np.clip(blocks[..., WRIST], -1, 1).sum((-3, -2))*.015


def one(args):
    run, p = args
    from assignment.training.data.signals import events
    f = np.load(p)
    best = f['best'].astype(int)
    cd = f['cand_dist'].astype(np.float32)             # (B, K) endpoint score
    B, K = cd.shape
    warm = K == 17
    kept = (best == 16) if warm else np.zeros(B, bool)
    adopt = np.arange(B)
    for t in range(1, B):
        if kept[t]:
            adopt[t] = adopt[t-1]
    cos = np.full(B, np.nan, np.float32)
    mag = np.full((B, 2), np.nan, np.float32)
    if 'cand_actions' in f.files:                       # (B, K, 8, 125) raw actions; not in the baseline trace
        ca = f['cand_actions'].astype(np.float32)
        prev = planned(ca[np.arange(B-1), best[:-1], 1:8])
        now = planned(ca[np.arange(1, B), best[1:], 0:7])
        cos[1:] = (prev*now).sum(-1)/(np.linalg.norm(prev, axis=-1)*np.linalg.norm(now, axis=-1)+1e-9)
        mag[1:, 0], mag[1:, 1] = np.linalg.norm(prev, axis=-1), np.linalg.norm(now, axis=-1)
    out = dict(adopt=adopt, head_cos=cos, head_mag=mag)
    if warm:
        # the warm candidate's rank among all 17 under the endpoint score (the whole-path rank needs every
        # candidate's predicted path, which the traces don't keep)
        out['warm_ep'] = cd.argmin(1) == 16
        out['warm_rank_ep'] = (cd < cd[:, 16:17]).sum(1)
        out['warm_rank_ep'][0] = -1
    a = f['actions'].astype(np.float32)
    w = START.copy()
    wp = np.empty((len(a)+1, 3), np.float32)
    wp[0] = w
    for t in range(len(a)):
        w = np.clip(w+np.clip(a[t, :3], -1, 1)*.015, LOW, HIGH)
        wp[t+1] = w
    truth = {k[6:]: f[k] for k in f.files if k.startswith('truth_')}
    free = ~(truth['object_hand_contacts'] > 0).any(1)          # (T+1,)
    evs = events(truth, f['goal_xy'], float(f['half_width']))
    out['free'] = free[np.minimum(np.arange(B)*5, len(free)-1)]
    ep = dict(run=run, scene=int(Path(p).stem.split('-')[1]), wrist=wp, free=free, events=evs,
              placed=f['placed'].astype(np.int8))
    return out, ep


def main():
    p = parser(__doc__)
    p.add_argument('--workers', type=int, default=24)
    args = p.parse_args()
    dirs = trace_dirs(args.traces)
    jobs = [(r, str(q)) for r in RUNS for q in sorted(dirs[r].glob('ep-*-s0.npz'))]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, jobs))
    dec = {}
    for r in RUNS:
        parts = [o for (o, e) in res if e['run'] == r]
        dec[r] = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        dec[r]['ep'] = np.concatenate([np.full(len(q['adopt']), j) for j, q in enumerate(parts)])
        dec[r]['t'] = np.concatenate([np.arange(len(q['adopt'])) for q in parts])
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out/'warm.pkl', 'wb') as fh:
        pickle.dump(dict(dec=dec, eps=[e for _, e in res]), fh)
    print({r: len(v['adopt']) for r, v in dec.items()}, '->', args.out/'warm.pkl')


if __name__ == '__main__':
    main()
