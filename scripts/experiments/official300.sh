#!/usr/bin/env bash
# Official benchmark (Stage 5 of assignment/training/README.md): 300 val scenes x sample seeds 0, 2, 3 for the
# baseline, each change alone and our planner. Writes runs/official300/<name>-s<seed>/*.json; the reports we
# got are in results/official300/. Run each alone on the GPUs so agent_s ratios are comparable (3x cap).
#
#   bash scripts/experiments/official300.sh            # all four planners
#   bash scripts/experiments/official300.sh path_warm  # only ours
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
BASE='"candidates":16,"generate":16,"execute":1,"tau":0.25'
declare -A CONFIG=(
  [baseline]="{$BASE}"                              # baseline GoalPlanningAgent
  [path_only]="{$BASE,\"path\":true}"               # whole-path score only
  [warm_only]="{$BASE,\"warm\":true}"               # warm start only
  [path_warm]="{$BASE,\"path\":true,\"warm\":true}" # ours: whole path + warm start
)
for name in ${@:-baseline path_only warm_only path_warm}; do
  for seed in 0 2 3; do
    out=runs/official300/$name-s$seed
    if compgen -G "$out/*.json" > /dev/null; then echo "skip $out (done)"; continue; fi
    echo "=== $(date '+%F %T') $name seed $seed -> $out"
    .venv/bin/python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
      --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal \
      --goals dataset/goals/scripted-val300-every80/goals.npz \
      --scenes 300 --target-count 4 --horizon 1795 --sample-seeds $seed --configs "${CONFIG[$name]}" \
      --gpus 0,1 --workers 48 --out-dir $out
  done
done
