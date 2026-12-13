# Official benchmark reports (evaluate.py JSONs)

Official `python -m assignment.training.planning.evaluate` reports: 300 validation scenes × sample seeds
{0, 2, 3}, horizon 1795, target count 4, world model `smwm-c3`, policy `df-smwm-c1-sigma04`, subgoals
`scripted-val300-every80`. Each run was made alone on 2× RTX 5090 (`--gpus 0,1 --workers 48`), so the
`agent_s` ratios are comparable. One folder per planner, one JSON per seed (`*.json` = seed 0,
`*.sample2.json`, `*.sample3.json`).

| Folder | Planner | Mean boxes (seeds 0 / 2 / 3) | vs baseline (paired, ± SE) | `agent_s` vs baseline |
|---|---|---|---|---|
| `baseline/` | Baseline `GoalPlanningAgent` | **1.39** (1.40 / 1.38 / 1.39) | — | 1.00× |
| `path_only/` | Whole-path score only | **1.73** (1.73 / 1.72 / 1.73) | +0.33 ± 0.04 | 0.99× |
| `warm_only/` | Warm start only | **1.17** (1.16 / 1.21 / 1.14) | −0.22 ± 0.04 | 1.38× |
| `path_warm/` | **Final planner: whole path + warm start** | **2.14** (2.19 / 2.17 / 2.08) | **+0.75 ± 0.06** | 1.33× |

`compare-ablation.md` has the full table (≥1/≥2/≥3/4 boxes, grasp rate, per-seed differences,
better/same/worse counts). Regenerate it with:

    python analysis/compare_official.py results/official300/baseline results/official300/path_only \
        results/official300/warm_only results/official300/path_warm

## Reproducing each folder with this code

Every planner here is `GoalPlanningAgent` with its two switches, `path` and `warm`, run as `--kind goal`.
`bash scripts/experiments/official300.sh` runs all four; the configs are:

| Folder | Config (all also `"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25`) |
|---|---|
| `baseline/` | `{}` |
| `path_only/` | `{"path": true}` |
| `warm_only/` | `{"warm": true}` |
| `path_warm/` | `{"path": true, "warm": true}` |

Command for one seed (replace `CONFIG`, `SEED`, `OUT`):

    MUJOCO_GL=egl python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
        --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal \
        --goals dataset/goals/scripted-val300-every80/goals.npz \
        --scenes 300 --target-count 4 --horizon 1795 --sample-seeds SEED --configs 'CONFIG' \
        --gpus 0,1 --workers 48 --out-dir OUT
