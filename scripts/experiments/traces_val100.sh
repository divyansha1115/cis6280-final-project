#!/usr/bin/env bash
# Traced runs (analysis/run_traced.py: same episodes as evaluate.py, plus a per-episode .npz with frames,
# latents, candidate scores and privileged simulator state for analysis only) on the first 100 val scenes.
# These feed the failure analysis, the figures and Experiment B. Run each alone on the GPUs.
#
#   bash scripts/experiments/traces_val100.sh main     # baseline, whole path, ours, warm only (seed 0)
#   bash scripts/experiments/traces_val100.sh warmonly # warm only, seeds 2 and 3
#   bash scripts/experiments/traces_val100.sh curve    # Experiment B: N candidates for baseline and ours
#
# Folder names are those of the traces used in the report: traj-min = whole path only, path-warm and
# warmpath = ours (whole path + warm start), warmonly = warm start only.
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
run() {  # out seed config
  if [ -f $1/summary.json ]; then echo "skip $1 (done)"; return; fi
  echo "=== $(date '+%F %T') $3 seed $2 -> $1"
  .venv/bin/python analysis/run_traced.py checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
    --world-model checkpoints/jepa/smwm-c3/model.pt --goals dataset/goals/scripted-val300-every80/goals.npz \
    --scenes 100 --workers 48 --sample-seed $2 --config "$3" --out $1
}
cfg() {  # candidates path warm
  echo "{\"candidates\":$1,\"generate\":16,\"execute\":1,\"tau\":0.25,\"path\":$2,\"warm\":$3}"
}
for part in ${@:-main warmonly curve}; do
  case $part in
    main)
      run runs/trace-baseline-val100-s0  0 "$(cfg 16 false false)"
      run runs/trace-traj-min-val100-s0  0 "$(cfg 16 true false)"
      run runs/trace-path-warm-val100-s0 0 "$(cfg 16 true true)"
      run runs/trace-warmonly-val100-s0  0 "$(cfg 16 false true)" ;;
    warmonly)
      for seed in 2 3; do run runs/trace-warmonly-val100-s$seed $seed "$(cfg 16 false true)"; done ;;
    curve)  # N = 16 are the main traces; N = 1 is the policy alone (same for both planners)
      mkdir -p runs/curve
      ln -sfn ../trace-baseline-val100-s0 runs/curve/goal-n16-val100-s0
      ln -sfn ../trace-path-warm-val100-s0 runs/curve/warmpath-n16-val100-s0
      for n in 1 2 4 8 32; do
        run runs/curve/warmpath-n$n-val100-s0 0 "$(cfg $n true true)"
        if [ $n -ge 4 ]; then run runs/curve/goal-n$n-val100-s0 0 "$(cfg $n false false)"; fi
      done ;;
    *) echo "unknown part $part"; exit 1 ;;
  esac
done
