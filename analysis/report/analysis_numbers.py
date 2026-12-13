"""Print the report numbers that come from the trace analyses (Sections 4.2, 4.3 and 6.1).

These numbers are read from the JSON files that the analysis tools write into each trace's ``analysis/`` folder,
all on the first 100 val scenes, seed 0, with privileged simulator state used for labels only:

- ``metrics.json``: ``python analysis/failure_analysis.py TRACE --goals GOALS``
  (failure labels, hand events, grasp failure rate, subgoal advances and stalls, world-model optimism);
- ``deep_metrics.json``: ``python analysis/deep_analysis.py TRACE --goals GOALS``
  (per-box funnel by box height, drops, when each tower level is reached);
- ``probe_latents.json`` (baseline trace only): ``python analysis/probe_latents.py TRACE``
  (latent variance explained by hand and box features).

Usage:
  python analysis/report/analysis_numbers.py --traces TRACES [--out runs/report]   # writes OUT/analysis_numbers.json
"""
import json

from common import parser, dump, trace_dirs


def r(x, n=3):
    return round(float(x), n)


def main():
    args = parser(__doc__).parse_args()
    dirs = trace_dirs(args.traces)
    met = {k: json.load(open(d/'analysis'/'metrics.json')) for k, d in dirs.items()}
    deep = json.load(open(dirs['warmpath']/'analysis'/'deep_metrics.json'))
    probe = json.load(open(dirs['baseline']/'analysis'/'probe_latents.json'))

    wm = {k: m['world_model'] for k, m in met.items()}
    num = {}
    num['4.2 world model: predicted vs real share of the gap closed in 8 s (median)'] = {
        k: dict(predicted=r(wm[k]['predicted_improvement_median']), real=r(wm[k]['real_improvement_median']))
        for k in ('baseline', 'path')}
    num['4.3 grasp attempts that fail'] = {k: r(met[k]['grasp_failure_rate']) for k in ('path', 'warmpath')}
    num['4.3 subgoal advances that come before the boxes are in place'] = {
        k: r(met[k]['subgoals']['early_advance_frac']) for k in ('path', 'warmpath')}

    w = met['warmpath']
    stall = w['subgoals']['longest_stall_not_last']  # stays on subgoals that can still advance (Fig. subgoal)
    fh = deep['funnel_by_height']
    num['6.1 ours'] = dict(
        mean_boxes=w['mean_max_placed'],
        failed_episodes=sum(w['failure_labels'].values()),
        failure_labels=w['failure_labels'],
        second_box_median_step=dict(ours=deep['levels']['level2']['median_step'],
                                    scripted=deep['levels']['level2']['scripted_median_step']),
        grasp_failure_rate=dict(ours=r(w['grasp_failure_rate']), baseline=r(met['baseline']['grasp_failure_rate'])),
        drops=dict(n=deep['drops']['n'], with_a_tower_already=r(deep['drops']['with_stack_already']),
                   released_above_tower_height=r(deep['drops']['released_above_stack_height'])),
        lift_given_attempt={h: r(fh[h]['lift_given_attempt']) for h in ('55', '85')},
        placement_given_lift={h: r(fh[h]['placement_given_lift']) for h in ('55', '85')},
        collapse_per_placement={h: r(fh[h]['collapse_per_placement']) for h in ('55', '85')},
        episodes_ending_below_peak=w['episodes_losing_boxes_by_end'],
        episodes_stuck_400_steps=dict(ours=w['subgoals']['episodes_stuck_400plus_steps_not_last'],
                                      baseline=met['baseline']['subgoals']['episodes_stuck_400plus_steps_not_last']),
        longest_stall=dict(hand_empty=r(stall['free_hand_fraction']), no_grasp_attempt=r(stall['zero_grasp_attempts']),
                           subgoal_shows_more_boxes=stall['subgoal_vs_real_boxes']['subgoal_more'],
                           of=stall['episodes']))
    es = probe['encode_share']
    num['6.1 latent variance explained (baseline frames, MLP)'] = dict(
        hand=r(es['hand']['mlp']), boxes=r(es['boxes']['mlp']), hand_plus_boxes=r(es['hand + boxes']['mlp']),
        boxes_add_beyond_hand=r(es['hand + boxes']['mlp']-es['hand']['mlp']))
    dump(num, args.out/'analysis_numbers.json')


if __name__ == '__main__':
    main()
