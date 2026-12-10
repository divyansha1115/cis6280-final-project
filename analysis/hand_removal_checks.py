"""Offline checks: would removing hand information from the latent make the planner's distance more useful?
Analysis only, never used by an agent. Uses baseline traces from run_traced.py.

Hand removal maps and probes are fit on the even-numbered episodes; every number is computed on the odd ones.
Distances compared:
  raw      ||a - b||^2                       the baseline score
  linear   ||P(a - b)||^2                    P projects out the latent directions a linear hand -> z map uses
  resid    ||r(a) - r(b)||^2                 r(z) = z - f(h(z)): h reads the hand pose from z (ridge), f predicts
                                             the hand-explained latent from that pose (MLP); works on any latent
Checks:
  0  removal: how much variance is left, and are the hand and the task progress still readable?
  1  do the world model's predicted latents carry progress (held / stack count / top box height)?
  2  does each distance fall when real progress happens, and does the choice react to the right goal?
  3  subgoal advance replayed offline along the real latents with each distance: stalls and alignment

  .venv/bin/python analysis/hand_removal_checks.py runs/trace-baseline-val100-s0
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

from probe_latents import episode_features, fit_mlp, r2

PROGRESS = {'boxes: a box is held': 'held', 'boxes: stack count (placed)': 'stack count',
            'boxes: highest box z': 'top box z'}
LATENTS = ('z', 'goals', 'pred_final', 'pred_best')      # every latent array a distance is applied to
WINDOW = 16                                              # decisions per 8 s
DWELL = 400//5                                           # a 400-control-step dwell, in decisions


def ridge_fit(X, Y, a=1.):
    """Ridge regression on standardized X; returns (predict, weights without the bias row)."""
    m, s = X.mean(0), X.std(0)+1e-6
    one = lambda Q: np.c_[(Q-m)/s, np.ones(len(Q))]
    W = np.linalg.solve(one(X).T@one(X)+a*np.eye(X.shape[1]+1), one(X).T@Y)
    return lambda Q: one(Q)@W, W[:-1]


def auroc(score, label):
    label = label.astype(bool)
    if label.all() or not label.any():
        return float('nan')
    rank = np.argsort(np.argsort(score))+1
    return float((rank[label].sum()-label.sum()*(label.sum()+1)/2)/(label.sum()*(~label).sum()))


def load(path):
    z, feats, groups = episode_features(path)
    d = np.load(path)
    return dict(z=z, hand=groups['hand'], prog=np.stack([feats[k] for k in PROGRESS], 1),
                goals=d['goals'].astype(np.float32), gi=d['goal_index'].astype(int), best=d['best'].astype(int),
                pred_final=d['pred_final'].astype(np.float32), pred_best=d['pred_best'].astype(np.float32))


def check_removal(maps, tr, te):
    Z_tr, Z_te = (np.concatenate([e['z'] for e in es]) for es in (tr, te))
    H_tr, H_te = (np.concatenate([e['hand'][:, :4] for e in es]) for es in (tr, te))   # wrist xyz + 1st finger
    P_tr, P_te = (np.concatenate([e['prog'] for e in es]) for es in (tr, te))
    total = (Z_te-Z_te.mean(0)).var(0).sum()
    out = {}
    for name, m in maps.items():
        X_tr, X_te = m(Z_tr), m(Z_te)
        out[name] = dict(variance_left=float(X_te.var(0).sum()/total),
                         hand_r2=float(r2(H_te, fit_mlp(X_tr, H_tr)(X_te)).mean()),
                         **dict(zip(PROGRESS.values(), map(float, r2(P_te, fit_mlp(X_tr, P_tr)(X_te))))))
    return out


def check_predictions(probe, te):
    out = {}
    for h in (1, 4, 8, 16):
        n = [len(e['z'])-h for e in te]
        pred = probe(np.concatenate([e['pred_best'][:k, h-1] for e, k in zip(te, n)]))   # chosen plan, h blocks on
        now = probe(np.concatenate([e['z'][:k] for e, k in zip(te, n)]))                  # persistence baseline
        truth = np.concatenate([e['prog'][h:] for e in te])
        out[f'{h} blocks ({h/2:g} s)'] = {lab: dict(predicted=float(a), persistence=float(b)) for lab, a, b
                                         in zip(PROGRESS.values(), r2(truth, pred), r2(truth, now))}
        if h == 16:
            empty = np.concatenate([e['prog'][:k, 0] for e, k in zip(te, n)]) < .5
            out['grasp within 8 s, AUROC of predicted held (hand empty now)'] = auroc(pred[empty, 0],
                                                                                     truth[empty, 0] > .5)
            out['share predicted held at 8 s (hand empty now)'] = float((pred[empty, 0] > .5).mean())
            out['share actually held at 8 s (hand empty now)'] = float((truth[empty, 0] > .5).mean())
    cand = np.concatenate([e['pred_final'] for e in te])                                   # (N, 16, 192)
    pc = probe(cand.reshape(-1, cand.shape[-1])).reshape(*cand.shape[:2], -1)
    spread = np.concatenate([e['prog'] for e in te]).std(0)
    out['candidate spread / spread over time'] = dict(zip(PROGRESS.values(), map(float, pc.std(1).mean(0)/spread)))
    return out


def check_distance(T, te, rng):
    out = {}
    for name, eps in T.items():
        drop, progress, agree, ch_next, ch_rand = [], [], [], [], []
        for i, (e, t) in enumerate(zip(te, eps)):
            # 2a: change in distance to the active subgoal over 8 s of the real episode, vs real progress
            n = len(e['z'])-WINDOW
            g = t['goals'][e['gi'][:n]]
            dist = lambda zz: ((zz-g)**2).sum(-1)
            drop.append(dist(t['z'][:n])-dist(t['z'][WINDOW:]))
            p = e['prog']
            progress.append((p[WINDOW:, 1] > p[:n, 1]) | ((p[WINDOW:, 0] > .5) & (p[:n, 0] < .5)))
            # 2b: does the chosen candidate change with the next subgoal, or with a random other scene's?
            other = eps[(i+1+rng.integers(len(te)-1)) % len(te)]['goals']
            M = len(t['goals'])
            choose = lambda goal: ((t['pred_final']-goal[:, None])**2).sum(-1).argmin(1)
            c = choose(t['goals'][e['gi']])
            agree.append(c == e['best'])
            ch_next.append(choose(t['goals'][np.minimum(e['gi']+1, M-1)]) != c)
            ch_rand.append(choose(other[np.minimum(e['gi'], len(other)-1)]) != c)
        mean = lambda xs: float(np.concatenate(xs).mean())
        out[name] = dict(progress_auroc=auroc(np.concatenate(drop), np.concatenate(progress)),
                         choice_same_as_baseline=mean(agree), change_with_next_goal=mean(ch_next),
                         change_with_random_scene_goal=mean(ch_rand))
    return out


def check_subgoal_advance(T, te, probe):
    ref_stack = [probe(e['goals'])[:, 1] for e in te]          # reference stack count shown by each subgoal
    out = {}
    for name, eps in T.items():
        for tau in (.25, .5):
            stall, final, corr, ahead = [], [], [], []
            for e, t, ref in zip(te, eps, ref_stack):
                g = t['goals']
                gap = ((g-np.concatenate([t['z'][:1], g[:-1]]))**2).sum(-1)   # first gap: from the first frame
                idx, run, longest, seq = 0, 0, 0, []
                for zz in t['z']:
                    while idx < len(g)-1 and ((zz-g[idx])**2).sum() < tau*gap[idx]:
                        idx, run = idx+1, 0
                    run += 1
                    longest = max(longest, run)
                    seq.append(idx)
                seq, placed = np.array(seq), e['prog'][:, 1]
                stall.append(longest >= DWELL)
                final.append(seq[-1])
                if seq.std() > 0 and placed.std() > 0:
                    corr.append(np.corrcoef(seq, placed)[0, 1])
                ahead.append((ref[seq]-placed).mean())
            out[f'{name} tau={tau}'] = dict(episodes_with_400_step_dwell=float(np.mean(stall)),
                                            mean_final_subgoal=float(np.mean(final)),
                                            corr_subgoal_vs_stack_count=float(np.mean(corr)) if corr else float('nan'),
                                            mean_reference_minus_actual_stack=float(np.mean(ahead)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trace_dir', type=Path)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    eps = [load(f) for f in sorted(glob.glob(str(args.trace_dir/'ep-*.npz')))]
    tr, te = eps[0::2], eps[1::2]
    Z_tr = np.concatenate([e['z'] for e in tr])
    H_tr = np.concatenate([e['hand'] for e in tr])
    P_tr = np.concatenate([e['prog'] for e in tr])

    # Hand removal maps, fit on the training episodes.
    z_mean = Z_tr.mean(0)
    _, W = ridge_fit(H_tr, Z_tr)                              # hand -> z, linear
    Q = np.linalg.svd(W, full_matrices=False)[2]              # orthonormal latent directions the hand uses
    read_hand, _ = ridge_fit(Z_tr, H_tr)                      # z -> hand
    hand_to_z = fit_mlp(H_tr, Z_tr)                           # hand -> z, nonlinear

    def flat(fn):
        return lambda a: fn(a.reshape(-1, a.shape[-1])).reshape(a.shape)
    maps = {'raw': flat(lambda z: z-z_mean),
            'linear': flat(lambda z: (z-z_mean)-(z-z_mean)@Q.T@Q),
            'resid': flat(lambda z: z-hand_to_z(read_hand(z)))}
    T = {name: [{k: m(e[k]) for k in LATENTS} for e in te] for name, m in maps.items()}
    probe = fit_mlp(Z_tr, P_tr)                               # progress probe on real frame latents

    out = dict(check0_removal=check_removal(maps, tr, te),
               check1_predicted_latents=check_predictions(probe, te),
               check2_progress_and_goal_swap=check_distance(T, te, np.random.default_rng(0)),
               check3_subgoal_advance=check_subgoal_advance(T, te, probe))
    print(json.dumps(out, indent=1))
    path = args.out or args.trace_dir/'analysis'/'hand_removal_checks.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
