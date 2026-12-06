#!/usr/bin/env bash
# Round 1 screen of subgoal-advance rules: first 100 val scenes, sample seed 0, traced.
# Baseline for comparison: runs/trace-baseline-val100-s0 (same scenes and seed, default config).
set -euo pipefail
cd "$(dirname "$0")/../.."
export MUJOCO_GL=egl
BASE='"candidates":16,"generate":16,"execute":1'
declare -A RUNS=(
  [v1-tau035]="{$BASE,\"tau\":0.35}"
  [v2-tau050]="{$BASE,\"tau\":0.5}"
  [v3-timeout240]="{$BASE,\"tau\":0.25,\"timeout\":240}"
  [v4-timeout480]="{$BASE,\"tau\":0.25,\"timeout\":480}"
  [v5-pat100-r050]="{$BASE,\"tau\":0.25,\"patience\":100,\"patience_tau\":0.5}"
  [v6-pat100-r100]="{$BASE,\"tau\":0.25,\"patience\":100,\"patience_tau\":1.0}"
  [v7-look2]="{$BASE,\"tau\":0.25,\"lookahead\":2}"
)
for name in v1-tau035 v2-tau050 v3-timeout240 v4-timeout480 v5-pat100-r050 v6-pat100-r100 v7-look2; do
  out=runs/screen1/$name
  if [[ -f $out/summary.json ]]; then echo "skip $name (done)"; continue; fi
  echo "=== $name ${RUNS[$name]}"
  .venv/bin/python analysis/run_traced.py checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
    --world-model checkpoints/jepa/smwm-c3/model.pt --goals dataset/goals/scripted-val300-every80/goals.npz \
    --scenes 100 --sample-seed 0 --gpus 0,1 --workers 48 --config "${RUNS[$name]}" --out "$out" | tail -1
done
.venv/bin/python analysis/compare_runs.py runs/trace-baseline-val100-s0 runs/screen1/* \
  --goals dataset/goals/scripted-val300-every80/goals.npz --out runs/screen1/compare | tee runs/screen1/compare.md
