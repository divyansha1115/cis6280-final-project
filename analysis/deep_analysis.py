"""Deeper analysis of traced planner episodes: per-box funnel, drop geometry, time budget,
plan consistency and action smoothness. Privileged state and scene specs are used for
offline labelling only.

  python analysis/deep_analysis.py runs/trace-baseline-val100-s0 --goals dataset/goals/scripted-val300-every80/goals.npz
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assignment.training.data.signals import events, in_goal_zone, row_lifted  # noqa: E402
from cube_pick.varied_boxes import varied_box_scene  # noqa: E402

STRIDE = 5


def episode(args):
    path, seed = args
    d = np.load(path)
    truth = {k[6:]: d[k] for k in d.files if k.startswith('truth_')}
    goal_xy, half = d['goal_xy'], float(d['half_width'])
    specs = varied_box_scene(seed).objects
    evs = events(truth, goal_xy, half)
    T = len(d['actions'])
    placed = np.concatenate([[0], d['placed'].astype(int)])
    bounds = truth['object_bounds']                       # (T+1, 4, 2, 3) min/max corners

    # ---- per-object funnel: attempts, lifts, placements, drops, collapses, and box properties
    objs = []
    for i, sp in enumerate(specs):
        c = Counter(e['event'] for e in evs if e['object'] == i)
        objs.append(dict(material=sp.material, height=round(sp.size[2]*1000), edge=round(sp.size[0]*1000), **c))

    # ---- drops: where was the box when it left the hand?
    drops = []
    for e in evs:
        if e['event'] != 'drop':
            continue
        t, i = e['step'], e['object']
        b = bounds[t, i]
        centre = b.mean(0)
        others = [j for j in range(4) if j != i]
        top_other = max(bounds[t, j, 1, 2] for j in others)
        drops.append(dict(object=i, material=specs[i].material, height_above_table=float(b[0, 2]),
                          dist_to_goal=float(np.linalg.norm(centre[:2]-goal_xy)),
                          in_zone=bool(in_goal_zone(b, goal_xy, half)), placed_before=int(placed[t]),
                          above_stack=bool(b[0, 2] > top_other-.01 and placed[t] > 0)))

    # ---- placement accuracy on top of another box: XY offset from the supporting box
    offsets = []
    for e in evs:
        if e['event'] != 'placement':
            continue
        t, i = min(e['step']+20, T), e['object']
        sup = np.flatnonzero(truth['object_support'][t][:, i]) if truth['object_support'][t].shape else []
        for j in sup:
            offsets.append(float(np.linalg.norm(bounds[t, i].mean(0)[:2]-bounds[t, j].mean(0)[:2])))

    # ---- time budget per tower level: step each level was first reached
    first = [int(np.argmax(placed >= k)) if placed.max() >= k else None for k in range(1, 5)]

    # ---- plan consistency: consecutive chosen plans, predicted latent at the same future time
    pb = d['pred_best'].astype(np.float32)                 # (B, H, D): prediction after blocks 1..H
    pf = d['pred_final'].astype(np.float32)                # (B, K, D)
    H = pb.shape[1]
    consec = np.linalg.norm(pb[:-1, 1:]-pb[1:, :-1], axis=-1)[:, -1]   # same absolute time t+H
    K = pf.shape[1]
    iu = np.triu_indices(K, 1)
    pair = np.array([np.linalg.norm(p[:, None]-p[None], axis=-1)[iu].mean() for p in pf[1:]])
    z = d['z'].astype(np.float32)
    step_motion = np.linalg.norm(z[1:]-z[:-1], axis=-1)

    # ---- action smoothness: change in wrist command at block boundaries vs within blocks
    a = d['actions']
    da = np.linalg.norm(np.diff(a[:, :3], axis=0), axis=-1)
    boundary = (np.arange(1, T) % STRIDE) == 0
    hand_free = ~np.array([(truth['object_hand_contacts'][t] > 0).any() for t in range(1, T)])
    return dict(seed=seed, max_placed=int(placed.max()), objs=objs, drops=drops, offsets=offsets, first=first,
                consec=consec, pair=pair, step_motion=step_motion,
                da_boundary=float(da[boundary].mean()), da_within=float(da[~boundary].mean()),
                wrist_mean=float(np.linalg.norm(a[:, :3], axis=-1).mean()),
                reversal=float(np.mean((a[STRIDE:, :3]*a[:-STRIDE, :3]).sum(-1)[hand_free[STRIDE-1:]] < 0)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('trace_dir', type=Path)
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--workers', type=int, default=48)
    args = p.parse_args()
    rep = json.loads((args.trace_dir/'summary.json').read_text())
    goals = np.load(args.goals)
    row = {s: i for i, s in enumerate(goals['seeds'].tolist())}
    with ProcessPoolExecutor(args.workers) as pool:
        eps = list(pool.map(episode, [(args.trace_dir/r['trace'], r['scene_seed']) for r in rep['episodes']]))
    out = {}

    # 1. Funnel by material and by height.
    for key in ('material', 'height', 'edge'):
        g = defaultdict(Counter)
        for e in eps:
            for o in e['objs']:
                g[o[key]].update({k: v for k, v in o.items() if isinstance(v, int) and k not in ('height', 'edge')})
                g[o[key]]['boxes'] += 1
        out[f'funnel_by_{key}'] = {
            str(k): dict(boxes=c['boxes'], attempts_per_box=c['grasp_attempt']/c['boxes'],
                         lift_given_attempt=c['lift']/max(c['grasp_attempt'], 1),
                         placement_given_lift=c['placement']/max(c['lift'], 1),
                         drop_given_lift=c['drop']/max(c['lift'], 1),
                         collapse_per_placement=c['collapse']/max(c['placement'], 1))
            for k, c in sorted(g.items())}

    # 2. Drops.
    drops = [x for e in eps for x in e['drops']]
    out['drops'] = dict(
        n=len(drops),
        in_goal_zone=float(np.mean([x['in_zone'] for x in drops])),
        released_above_stack_height=float(np.mean([x['above_stack'] for x in drops])),
        dist_to_goal_quartiles_mm=(np.percentile([x['dist_to_goal'] for x in drops], [25, 50, 75])*1000).round(0).tolist(),
        height_above_table_quartiles_mm=(np.percentile([x['height_above_table'] for x in drops], [25, 50, 75])*1000).round(0).tolist(),
        by_material=dict(Counter(x['material'] for x in drops)),
        with_stack_already=float(np.mean([x['placed_before'] > 0 for x in drops])))

    # 3. Stacking offsets.
    off = np.array([x for e in eps for x in e['offsets']])*1000
    out['stack_offset_mm'] = dict(n=len(off), quartiles=np.percentile(off, [25, 50, 75]).round(1).tolist() if len(off) else None)

    # 4. Time budget per level vs the scripted reference.
    lvl = {}
    for k in range(4):
        mine = [e['first'][k] for e in eps if e['first'][k] is not None]
        ref = [goals['steps'][row[e['seed']], k] for e in eps if goals['steps'][row[e['seed']], k] >= 0]
        lvl[f'level{k+1}'] = dict(reached=len(mine), median_step=float(np.median(mine)) if mine else None,
                                  scripted_median_step=float(np.median(ref)))
    gaps = [e['first'][k+1]-e['first'][k] for e in eps for k in range(3) if e['first'][k+1] is not None]
    lvl['steps_between_levels_median'] = float(np.median(gaps)) if gaps else None
    out['levels'] = lvl

    # 5. Plan consistency.
    consec = np.concatenate([e['consec'] for e in eps])
    pair = np.concatenate([e['pair'] for e in eps])
    motion = np.concatenate([e['step_motion'] for e in eps])
    out['plan_consistency'] = dict(
        consecutive_plans_same_time_dist_median=float(np.median(consec)),
        candidate_pairwise_dist_median=float(np.median(pair)),
        ratio_median=float(np.median(consec/pair)),
        one_block_real_motion_median=float(np.median(motion)))

    # 6. Action smoothness.
    out['actions'] = dict(
        wrist_change_at_block_boundary=float(np.mean([e['da_boundary'] for e in eps])),
        wrist_change_within_block=float(np.mean([e['da_within'] for e in eps])),
        wrist_command_magnitude=float(np.mean([e['wrist_mean'] for e in eps])),
        free_hand_wrist_reversal_rate_next_block=float(np.mean([e['reversal'] for e in eps])))

    # 7. Scene difficulty: outcome vs number of slippery (purple) boxes.
    by_purple = defaultdict(list)
    for e in eps:
        by_purple[sum(o['material'] == 'purple' for o in e['objs'])].append(e['max_placed'])
    out['mean_boxes_by_purple_count'] = {str(k): dict(n=len(v), mean=float(np.mean(v))) for k, v in sorted(by_purple.items())}

    (args.trace_dir/'analysis').mkdir(exist_ok=True)
    (args.trace_dir/'analysis'/'deep_metrics.json').write_text(json.dumps(out, indent=1, default=lambda o: o.item()))
    print(json.dumps(out, indent=1, default=lambda o: o.item()))


if __name__ == '__main__':
    main()
