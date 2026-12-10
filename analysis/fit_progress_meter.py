"""Fit the progress planner's latent progress meter from camera-only labels.

The meter is a linear readout z -> (held, stacked) of the world model's 192-D latent. Labels use only what
the agent itself has: the camera frames (box detector) and its own commanded actions.
  held     a detected box within HOLD_RADIUS of the commanded grasp point is above LIFT_Z
  stacked  detected boxes inside the goal zone, not counting a held one

Fit on traces of training-split scenes (ridge on standardized latents); quality is reported with 5-fold
cross-validation by episode. With --check-truth the camera labels are compared with the simulator's
privileged record: that measures label quality only, and nothing privileged enters the fit.

  .venv/bin/python analysis/fit_progress_meter.py runs/trace-baseline-train64-s0 --check-truth
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assignment.training.data.cache import STRIDE  # noqa: E402
from assignment.training.planning.reach_agent import (GOAL_HALF, GOAL_XY, GRASP_POINT, HOLD_RADIUS, START,  # noqa: E402
                                                      detect_boxes, replay_targets)

LIFT_Z = .075          # box centre height (m) that counts as lifted, as in fit_close_dir.py
ALPHA = 10.            # ridge strength on standardized latents
OUT = Path(__file__).resolve().parents[1]/'assignment/training/planning/progress_meter.npz'


def episode(path, check_truth):
    d = np.load(path)
    n = len(d['z'])
    steps = np.arange(n)*STRIDE
    targets = np.concatenate([START[None], replay_targets(START, d['actions'][None])[0]])
    frames = d['frames']
    held, stacked = np.zeros(n), np.zeros(n)
    for k in range(n):
        boxes = detect_boxes(frames[k])
        if not len(boxes):
            continue
        near = np.linalg.norm(boxes-(targets[steps[k], :3]+GRASP_POINT), axis=1) < HOLD_RADIUS
        lifted = near & (boxes[:, 2] > LIFT_Z)
        held[k] = lifted.any()
        in_zone = np.abs(boxes[:, :2]-GOAL_XY).max(1) <= GOAL_HALF
        stacked[k] = (in_zone & ~lifted).sum()
    out = dict(z=d['z'].astype(np.float32), y=np.stack([held, stacked], 1))
    if check_truth:   # analysis only
        z = d['truth_object_pose'][steps, :, 2]
        rest = (d['truth_object_bounds'][0, :, 1, 2]-d['truth_object_bounds'][0, :, 0, 2])/2
        out['true'] = np.stack([((z > rest+.02) & (d['truth_object_hand_contacts'][steps] > 0)).any(1),
                                d['placed'][steps]], 1).astype(float)
    return out


def fit(Z, Y, alpha=ALPHA):
    mean, std = Z.mean(0), Z.std(0)+1e-6
    X = np.c_[(Z-mean)/std, np.ones(len(Z))]
    W = np.linalg.solve(X.T@X+alpha*np.eye(X.shape[1]), X.T@Y)
    return dict(mean=mean, std=std, weight=W[:-1], bias=W[-1])


def apply(m, Z):
    return ((Z-m['mean'])/m['std'])@m['weight']+m['bias']


def r2(y, p):
    return 1-((y-p)**2).sum(0)/((y-y.mean(0))**2).sum(0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trace_dir', type=Path)
    ap.add_argument('--check-truth', action='store_true', help='compare camera labels with privileged state')
    ap.add_argument('--out', type=Path, default=OUT)
    args = ap.parse_args()
    eps = [episode(f, args.check_truth) for f in sorted(glob.glob(str(args.trace_dir/'ep-*.npz')))]
    folds = np.arange(len(eps)) % 5
    pred = [None]*len(eps)
    for f in range(5):
        m = fit(np.concatenate([e['z'] for e, k in zip(eps, folds) if k != f]),
                np.concatenate([e['y'] for e, k in zip(eps, folds) if k != f]))
        for i in np.flatnonzero(folds == f):
            pred[i] = apply(m, eps[i]['z'])
    Y, P = np.concatenate([e['y'] for e in eps]), np.concatenate(pred)
    res = dict(episodes=len(eps), frames=len(Y), labels=['held', 'stacked'],
               camera_label_mean=np.round(Y.mean(0), 3).tolist(),
               cv_r2_vs_camera_labels=np.round(r2(Y, P), 3).tolist())
    if args.check_truth:
        T = np.concatenate([e['true'] for e in eps])
        res['camera_label_vs_truth'] = dict(held_agreement=round(float((Y[:, 0] == T[:, 0]).mean()), 3),
                                            stacked_exact=round(float((Y[:, 1] == T[:, 1]).mean()), 3),
                                            stacked_corr=round(float(np.corrcoef(Y[:, 1], T[:, 1])[0, 1]), 3))
        res['cv_r2_vs_truth'] = np.round(r2(T, P), 3).tolist()
    m = fit(np.concatenate([e['z'] for e in eps]), Y)
    np.savez(args.out, **{k: v.astype(np.float32) for k, v in m.items()})
    res['saved'] = str(args.out)
    print(json.dumps(res, indent=1))
    path = args.trace_dir/'analysis'/'fit_progress_meter.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
