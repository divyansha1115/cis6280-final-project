"""Fit the reach planner's "hand closed" detector (CLOSE_DIR, CLOSED) from camera-only lift labels.

The labels use only what the agent itself has: the camera frames (box detector) and its own commanded
actions. A lift onset is the first frame where a detected box next to the commanded grasp point is above
LIFT_Z after a box next to the hand was resting (below REST_Z) within the previous LOOKBACK frames.

CLOSE_DIR: unit vector of the mean finger-target offset from the reset pose over the PRE control steps
before each lift onset. CLOSED: the closure that best separates camera-held frames (a lifted box next to
the hand) from camera-empty frames (no box next to the hand), by balanced accuracy.

Fit on traces of training-split scenes, not validation scenes. With --check-truth the camera labels are
compared with the simulator's privileged lift record: that measures label quality only, and nothing
privileged enters the fit.

  .venv/bin/python analysis/fit_close_dir.py runs/trace-baseline-train64-s0 --check-truth
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assignment.training.data.cache import STRIDE  # noqa: E402
from assignment.training.planning.reach_agent import (CLOSE_DIR, CLOSED, GRASP_POINT, HOLD_RADIUS, START,  # noqa: E402
                                                      detect_boxes, replay_targets)

LIFT_Z, REST_Z = .075, .06   # box centre heights (m): clearly lifted / resting on the table
LOOKBACK = 4                 # frames (2 s) in which the box must have been resting before the lift
PRE = 10                     # control steps before the onset averaged into CLOSE_DIR


def episode(path, check_truth):
    d = np.load(path)
    frames = d['frames']
    n = len(frames)
    steps = np.arange(n)*STRIDE
    targets = np.concatenate([START[None], replay_targets(START, d['actions'][None])[0]])   # after s actions
    near_z = np.full(n, np.nan)     # height of the highest detected box within HOLD_RADIUS of the grasp point
    for k in range(n):
        boxes = detect_boxes(frames[k])
        near = np.linalg.norm(boxes-(targets[steps[k], :3]+GRASP_POINT), axis=1) < HOLD_RADIUS
        if near.any():
            near_z[k] = boxes[near, 2].max()
    lifted = near_z > LIFT_Z        # NaN compares False
    onsets = [k for k in range(1, n) if lifted[k] and not lifted[k-1]
              and (near_z[max(0, k-LOOKBACK):k] < REST_Z).any()]
    out = dict(onsets=onsets, closure=targets[steps, 3:]-START[3:], held=lifted, empty=np.isnan(near_z),
               pre=[targets[steps[k]-PRE:steps[k], 3:].mean(0)-START[3:] for k in onsets if steps[k] >= PRE])
    if check_truth:   # analysis only: a box leaves the table while touching the hand
        z = d['truth_object_pose'][steps, :, 2]
        bounds = d['truth_object_bounds'][0]
        true_lift = ((z > (bounds[:, 1, 2]-bounds[:, 0, 2])/2+.02) & (d['truth_object_hand_contacts'][steps] > 0)).any(1)
        out['true_onsets'] = [k for k in range(1, n) if true_lift[k] and not true_lift[k-1]]
    return out


def balanced_accuracy(eps, direction, cut):
    held = np.concatenate([e['closure'][e['held']]@direction for e in eps])
    empty = np.concatenate([e['closure'][e['empty']]@direction for e in eps])
    return ((held > cut).mean()+(empty <= cut).mean())/2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trace_dir', type=Path)
    ap.add_argument('--check-truth', action='store_true', help='compare camera lift labels with privileged lifts')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    eps = [episode(f, args.check_truth) for f in sorted(glob.glob(str(args.trace_dir/'ep-*.npz')))]
    pre = np.array([p for e in eps for p in e['pre']])
    direction = pre.mean(0)/np.linalg.norm(pre.mean(0))
    cuts = np.linspace(0, 3, 301)
    scores = [balanced_accuracy(eps, direction, c) for c in cuts]
    cut = float(cuts[int(np.argmax(scores))])
    res = dict(episodes=len(eps), lift_onsets=len(pre), close_dir=np.round(direction, 2).tolist(), closed=round(cut, 2),
               balanced_accuracy=round(float(max(scores)), 3),
               cosine_with_current_close_dir=round(float(direction@CLOSE_DIR), 3),
               current_detector_balanced_accuracy=round(float(balanced_accuracy(eps, CLOSE_DIR, CLOSED)), 3))
    if args.check_truth:
        match = lambda k, ts: any(abs(k-t) <= 2 for t in ts)          # within 1 s
        n_cam, n_true = sum(len(e['onsets']) for e in eps), sum(len(e['true_onsets']) for e in eps)
        res['label_check'] = dict(
            camera_onsets=n_cam, true_onsets=n_true,
            precision=round(sum(match(k, e['true_onsets']) for e in eps for k in e['onsets'])/max(n_cam, 1), 3),
            recall=round(sum(match(t, e['onsets']) for e in eps for t in e['true_onsets'])/max(n_true, 1), 3))
    print(json.dumps(res, indent=1))
    path = args.out or args.trace_dir/'analysis'/'fit_close_dir.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
