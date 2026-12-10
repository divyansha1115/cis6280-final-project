"""Why do grasps fail? Compares failed and successful grasp attempts. Analysis only, never used by an agent.

For every grasp attempt that signals.events() labels (>= 2 hand parts press a free box) it records, at the
first contact and at the end of the attempt:
  - offset of the commanded grasp point (replayed from the agent's actions) from the box centre: XY and Z.
    The commanded point leads the real hand once fingers press the box, so the first-contact value is the
    meaningful one;
  - how far the box was pushed during the attempt (XY);
  - box yaw relative to the hand (the wrist only translates, so the hand's yaw is fixed), folded to [0, 45] deg;
  - which hand parts touched (thumb, four fingers, palm/other) and the commanded finger closure;
  - box size and material, attempt duration;
  - the agent's own estimate of the XY offset 0.5 s before contact (detect_boxes on the last frame before
    contact vs the commanded grasp point): can the agent see the misalignment it would have to fix?

  .venv/bin/python analysis/grasp_diagnosis.py runs/trace-reach-camclose-val100-s0
"""
import argparse
import csv
import glob
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assignment.training.data.signals import CONTACT_FORCE_N, events  # noqa: E402
from assignment.training.planning.reach_agent import (CLOSE_DIR, GRASP_POINT, START, detect_boxes,  # noqa: E402
                                                      replay_targets)
from cube_pick.varied_boxes import varied_box_scene  # noqa: E402

PARTS = ('thumb', 'index', 'middle', 'ring', 'little', 'palm/other')


def yaw(q):
    w, x, y, z = q
    return np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def episode(path):
    d = np.load(path)
    seed = int(Path(path).stem.split('-')[1])
    truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    evs = events(truth, d['goal_xy'], float(d['half_width']))
    specs = varied_box_scene(seed).objects
    tg = np.concatenate([START[None], replay_targets(START, d['actions'][None])[0]])    # (T+1, 25)
    grasp = tg[:, :3]+GRASP_POINT
    pose, force = truth['object_pose'], truth['object_hand_normal_force']
    rows, open_ = [], {}
    for e in evs:
        i, t = e['object'], e['step']
        if e['event'] == 'grasp_attempt':
            open_[i] = t
        elif e['event'] in ('lift', 'regrasp', 'grasp_failure') and i in open_:
            t0 = open_.pop(i)
            span = slice(t0, t+1)
            touched = (force[span, i] > CONTACT_FORCE_N).any(0)
            off0 = grasp[t0]-pose[t0, i, :3]
            sp = specs[i]
            k = max(t0//5-1, 0)                                 # last frame before first contact
            seen = detect_boxes(d['frames'][k])
            agent_xy = 100*float(np.linalg.norm(seen[:, :2]-grasp[k*5, :2], axis=1).min()) if len(seen) else np.nan
            rows.append(dict(
                scene=seed, object=i, step=t0, success=e['event'] != 'grasp_failure', retry=e['event'] == 'regrasp',
                height_mm=round(sp.size[2]*1000), edge_mm=round(sp.size[0]*1000), material=sp.material,
                duration_steps=t-t0, xy_offset_cm=100*float(np.linalg.norm(off0[:2])),
                agent_xy_offset_cm=agent_xy, x_offset_cm=100*float(off0[0]), y_offset_cm=100*float(off0[1]), z_offset_cm=100*float(off0[2]),
                grasp_height_frac=float((grasp[t0, 2]-truth['object_bounds'][t0, i, 0, 2])/sp.size[2]),
                push_cm=100*float(np.linalg.norm(pose[t, i, :2]-pose[t0, i, :2])),
                yaw_deg=float(abs((yaw(pose[t0, i, 3:])+45) % 90-45)),
                closure_at_contact=float((tg[t0, 3:]-START[3:])@CLOSE_DIR),
                closure_change=float((tg[t, 3:]-tg[t0, 3:])@CLOSE_DIR),
                n_parts=int(touched.sum()), thumb=bool(touched[0]), palm=bool(touched[5])))
    return rows


def auroc(score, label):
    label = np.asarray(label, bool)
    rank = np.argsort(np.argsort(score))+1
    return float((rank[label].sum()-label.sum()*(label.sum()+1)/2)/(label.sum()*(~label).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trace_dir', type=Path)
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    rows = [r for f in sorted(glob.glob(str(args.trace_dir/'ep-*.npz'))) for r in episode(f)]
    ok = np.array([r['success'] for r in rows])
    fail = ~ok
    num = ['xy_offset_cm', 'agent_xy_offset_cm', 'x_offset_cm', 'y_offset_cm', 'z_offset_cm', 'grasp_height_frac', 'push_cm', 'yaw_deg',
           'closure_at_contact', 'closure_change', 'duration_steps', 'n_parts']
    res = dict(attempts=len(rows), failures=int(fail.sum()), failure_rate=float(fail.mean()), features={})
    print(f'{len(rows)} grasp attempts, {fail.sum()} failed ({fail.mean():.0%})\n')
    print(f'{"feature":22s} {"failed: median [IQR]":>24s} {"succeeded: median [IQR]":>26s} {"AUROC fail":>11s}')
    for k in num:
        v = np.array([r[k] for r in rows], float)
        m_ok = ~np.isnan(v)
        q = lambda m: np.percentile(v[m & m_ok], [25, 50, 75])
        a = auroc(v[m_ok], fail[m_ok])
        res['features'][k] = dict(failed=q(fail).tolist(), succeeded=q(ok).tolist(), auroc_failure=a)
        f_, s_ = q(fail), q(ok)
        print(f'{k:22s} {f_[1]:8.2f} [{f_[0]:6.2f},{f_[2]:6.2f}] {s_[1]:10.2f} [{s_[0]:6.2f},{s_[2]:6.2f}] {a:11.2f}')

    def rate(name, groups):
        out = {}
        print(f'\nfailure rate by {name}')
        for lab, m in groups:
            if m.sum():
                out[lab] = dict(n=int(m.sum()), failure_rate=float(fail[m].mean()))
                print(f'  {lab:28s} n={m.sum():4d}  failed {fail[m].mean():5.0%}')
        res[f'by_{name}'] = out
    xy = np.array([r['xy_offset_cm'] for r in rows])
    rate('xy_offset', [(f'{a}-{b} cm', (xy >= a) & (xy < b)) for a, b in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 99))])
    ag = np.array([r['agent_xy_offset_cm'] for r in rows])
    rate('agent_xy_offset', [(f'agent sees {a}-{b} cm', (ag >= a) & (ag < b)) for a, b in ((0, 1), (1, 2), (2, 3), (3, 99))])
    h = np.array([r['height_mm'] for r in rows])
    rate('box_height', [(f'{v} mm', h == v) for v in sorted(set(h))])
    mat = np.array([r['material'] for r in rows])
    rate('material', [(m, mat == m) for m in sorted(set(mat))])
    th = np.array([r['thumb'] for r in rows])
    rate('thumb_contact', [('thumb touched', th), ('no thumb', ~th)])
    push = np.array([r['push_cm'] for r in rows])
    rate('push', [('pushed < 1 cm', push < 1), ('pushed 1-3 cm', (push >= 1) & (push < 3)), ('pushed >= 3 cm', push >= 3)])

    out = args.out or args.trace_dir/'analysis'/'grasp_diagnosis'
    out.mkdir(parents=True, exist_ok=True)
    (out/'summary.json').write_text(json.dumps(res, indent=1))
    with open(out/'attempts.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'\nwrote {out}')


if __name__ == '__main__':
    main()
