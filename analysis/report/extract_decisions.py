"""Collect per-decision planner signals from the three val100 seed-0 traces into one file (CPU, numpy only).

For each run and decision t, with g the active subgoal latent and gap its squared distance to the previous one:

- ``pred[t, k] = ||pred_best[t, k] - g||^2 / gap``: predicted distance of the chosen plan after block k+1;
- ``real[t, k] = ||z[t+k+1] - g||^2 / gap``: what really happened, same subgoal (NaN past the episode end);
- ``perr[t, k]``, ``copy[t, k]``: prediction error, and the "nothing changes" baseline for it;
- the subgoal index, the chosen candidate, its rank under the endpoint (final-latent) score, and boxes placed.

Per episode (``ep_*``): boxes placed per control step and subgoal index per decision.
The figure scripts (fig_progress.py, fig_pathhelps.py, fig_subgoal_stats.py, fig_warmhelps.py) read this file.

Usage:
  python analysis/report/extract_decisions.py --traces TRACES [--out runs/report]   # writes OUT/decisions.npz
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from common import RUNS, parser, trace_dirs

H = 16


def one(args):
    run_id, p = args
    f = np.load(p)
    z = f['z'].astype(np.float32)
    goals = f['goals'].astype(np.float32)
    gap = f['gap'].astype(np.float32)
    gi = f['goal_index'].astype(np.int64)
    pb = f['pred_best'].astype(np.float32)
    cd = f['cand_dist'].astype(np.float32)
    best = f['best'].astype(np.int64)
    placed = f['placed']
    B = len(z)
    g = goals[gi]
    sc = gap[gi][:, None]
    pred = ((pb - g[:, None]) ** 2).sum(-1) / sc
    real = np.full((B, H), np.nan, np.float32)
    perr = np.full((B, H), np.nan, np.float32)
    copy = np.full((B, H), np.nan, np.float32)
    for k in range(H):
        n = B - (k + 1)
        if n <= 0:
            continue
        zf = z[k + 1:]
        real[:n, k] = ((zf - g[:n]) ** 2).sum(-1) / sc[:n, 0]
        perr[:n, k] = ((pb[:n, k] - zf) ** 2).sum(-1) / sc[:n, 0]
        copy[:n, k] = ((z[:n] - zf) ** 2).sum(-1) / sc[:n, 0]
    rank = (cd < cd[np.arange(B), best][:, None]).sum(1)  # 0 = also the endpoint-score winner
    allfinal = cd / sc
    scene = int(Path(p).stem.split('-')[1])
    tl = dict(placed=placed.astype(np.int8), goal_index=gi.astype(np.int16), n_goals=len(goals))
    return tl, dict(run=np.full(B, run_id, np.int8), scene=np.full(B, scene, np.int32),
                    t=np.arange(B, dtype=np.int16), goal_index=gi.astype(np.int16),
                    n_goals=np.full(B, len(goals), np.int16), dist_now=(f['goal_dist'] / gap[gi]).astype(np.float32),
                    pred=pred.astype(np.float32), real=real, perr=perr, copy=copy,
                    rank=rank.astype(np.int8), best=best.astype(np.int8), ncand=np.full(B, cd.shape[1], np.int8),
                    cand_final_min=allfinal.min(1).astype(np.float32),
                    placed=placed[np.minimum(np.arange(B) * 5, len(placed) - 1)].astype(np.int8))


def main():
    p = parser(__doc__)
    p.add_argument('--workers', type=int, default=24)
    args = p.parse_args()
    dirs = trace_dirs(args.traces)
    jobs = [(i, str(q)) for i, r in enumerate(RUNS) for q in sorted(dirs[r].glob('ep-*-s0.npz'))]
    assert all(any(j[0] == i for j in jobs) for i in range(len(RUNS))), f'missing traces in {args.traces}'
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, jobs))
    cat = {k: np.concatenate([r[1][k] for r in res]) for k in res[0][1]}
    # per-episode timelines, padded: placed per control step (1795), subgoal index per decision (359)
    pl = np.full((len(res), 1795), -1, np.int8)
    gt = np.full((len(res), 359), -1, np.int16)
    for i, (tl, _) in enumerate(res):
        pl[i, :len(tl['placed'])] = tl['placed']
        gt[i, :len(tl['goal_index'])] = tl['goal_index']
    ep_run = np.array([i for i, _ in jobs], np.int8)
    ep_scene = np.array([int(Path(q).stem.split('-')[1]) for _, q in jobs], np.int32)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/'decisions.npz', runs=np.array(RUNS), ep_run=ep_run, ep_scene=ep_scene,
                        ep_placed=pl, ep_goal_index=gt, ep_n_goals=np.array([tl['n_goals'] for tl, _ in res]), **cat)
    print({r: int((cat['run'] == i).sum()) for i, r in enumerate(RUNS)}, '->', args.out/'decisions.npz')


if __name__ == '__main__':
    main()
