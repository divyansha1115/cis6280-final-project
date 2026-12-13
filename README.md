# World Model Gym

This repository contains the MuJoCo dexterous manipulation simulator and the **CIS 6280 course assignment on four-box stacking with a latent world model**. A simulated 22-joint Sharpa Wave five-finger hand mounted on a 3-DoF wrist stage must grasp and stack four boxes (two 55 mm and two 85 mm tall) in a goal zone using only two wrist-camera RGB views.

<p align="center">
  <img src="docs/env_demo.gif" width="480" alt="Four-box stacking in VariedBoxEnv (front and side views)" />
</p>

## Course Assignment

Start with **[`assignment/README.md`](assignment/README.md)** for an overview of the task. The assignment offers two tracks:

- **[Planning Track (`assignment/planning/`)](assignment/planning/README.md)** — Keep our pretrained latent world model and action-chunk policy frozen, and design a test-time planner that scores candidate action chunks against visual subgoals. You can run and edit the entire baseline in Google Colab through [`assignment/planning/colab.ipynb`](assignment/planning/colab.ipynb) without local setup.
- **[Training Track (`assignment/training/`)](assignment/training/README.md)** — Build the five-stage pipeline from scratch, covering demonstration collection, world-model pretraining, diffusion-forcing policy training, on-policy predictor finetuning, and parallel closed-loop evaluation. Every stage has a pretrained artifact on Hugging Face so that you can start at whichever stage you want to explore.

## Our Planning-Track Planner: Whole-Path Score + Warm Start

The planner is `GoalPlanningAgent` itself ([`assignment/training/planning/agent.py`](assignment/training/planning/agent.py), the same code in [`colab.ipynb`](assignment/planning/colab.ipynb)), with two switches, `path` and `warm`. Both are off by default, which is exactly the baseline. The notebook's evaluation cell turns both on. The world model, policy and subgoals stay frozen. The planner uses only camera frames, subgoal images and the first frame: no simulator state, colour thresholds, scripted control or extra data.

- **`path`, whole-path score:** the baseline scores a candidate chunk only by its last predicted latent, 8 s ahead. With `path`, the candidate whose predicted latent comes closest to the active subgoal at *any* of its 16 blocks is executed:
  ```
  baseline:  cost = ||z_hat_16 - g_m||^2
  path:      cost = min over t = 1..16 of ||z_hat_t - g_m||^2
  ```
  It reuses the rollouts the baseline already computes. This is the planning README's "score the whole predicted trajectory".
- **`warm`, warm start:** one extra candidate continues the plan executed at the previous decision. Its blocks not yet executed are kept unchanged (given to the policy as clean, noise level 0), and the diffusion-forcing policy fills in only the new last block. The old plan runs again only if it still scores best. This lets a reach or grasp that takes several seconds finish, instead of being replaced by one of 16 new plans every 0.5 s.

### Results (300 validation scenes × policy seeds 0, 2, 3)

| Planner | `path` | `warm` | ≥1 | ≥2 | ≥3 | 4 | Grasp | Mean boxes | Δ vs baseline (95% CI) | Planning time |
|---|---|---|---|---|---|---|---|---|---|---|
| `GoalPlanningAgent` (baseline, rerun here) | off | off | 85.6% | 41.3% | 9.9% | 2.3% | 99.4% | 1.39 | — | 1.00× |
| warm start only | off | on | 78.1% | 31.8% | 6.4% | 0.8% | 96.7% | 1.17 | −0.22 (−0.29 to −0.15) | 1.38× |
| whole path only | on | off | 86.3% | 54.7% | 23.6% | 8.0% | 99.6% | 1.73 | +0.33 (+0.25 to +0.42) | 0.99× |
| **ours (both)** | **on** | **on** | **85.2%** | **70.1%** | **40.9%** | **18.1%** | **97.9%** | **2.14** | **+0.75 (+0.64 to +0.86)** | **1.33×** |

Ours scores 2.19 / 2.17 / 2.08 by seed. The baseline rerun matches the planning README's 1.41 within noise. Δ is paired over the same scenes and seeds. Planning time is mean `agent_s` per episode relative to the baseline, on the same GPUs. The two changes interact: the warm start alone hurts, because the baseline's end-point score is where the world model is most optimistic, so it keeps plans that look good at the end and don't do the work. On top of the whole-path score it adds +0.42 (95% CI +0.32 to +0.52).

The `evaluate.py` reports behind this table are in [`results/official300/`](results/official300/).

### Reproducing

```bash
bash scripts/setup.sh
export MUJOCO_GL=egl
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset --include "goals/*"

# Our planner on the official benchmark: the standard command with --kind goal and both switches on.
.venv/bin/python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --kind goal \
  --goals dataset/goals/scripted-val300-every80/goals.npz \
  --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
  --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25,"path":true,"warm":true}' \
  --gpus 0,1 --workers 48 --out-dir runs/official300/path_warm
```

[`scripts/experiments/official300.sh`](scripts/experiments/official300.sh) runs all four rows of the table, and `python analysis/compare_official.py results/official300/baseline results/official300/path_only results/official300/warm_only results/official300/path_warm` prints the table and paired differences. Run one evaluation at a time on an otherwise idle machine. GPU contention slows `agent_s` and can change individual episodes. On 2× RTX 5090 with 48 workers, a seed takes about 30 minutes, and each worker needs about 1.2 GB of GPU memory.

### Score vs compute (number of candidates N)

First 100 validation scenes, seed 0, each run alone. Planning time is relative to the baseline at N = 16. Commands: `bash scripts/experiments/traces_val100.sh main curve`, then `python analysis/plot_compute_curve.py --curve runs/curve` (or `--curve results/curve`, the committed summaries).

| N | Baseline: mean boxes (± SE) | planning time | Ours: mean boxes (± SE) | planning time |
|---|---|---|---|---|
| 1 | 1.15 ± 0.09 (policy alone) | 0.33× | same run | 0.33× |
| 2 | — | — | 1.37 ± 0.12 | 0.89× |
| 4 | 1.12 ± 0.09 | 0.61× | 1.75 ± 0.14 | 0.92× |
| 8 | 1.37 ± 0.09 | 0.91× | 1.84 ± 0.12 | 1.24× |
| 16 | 1.53 ± 0.09 | 1.00× | 2.28 ± 0.13 | 1.34× |
| 32 | 1.43 ± 0.10 | 1.17× | 2.29 ± 0.12 | 1.46× |

Our planner at N = 4 already beats the baseline at every N, with less planning time than the baseline at N = 16. Both level off after N = 16.

### Analysis tools

[`analysis/`](analysis/) is for analysis only. No agent uses it.

- `run_traced.py`: runs the `evaluate.py` episode loop with any `GoalPlanningAgent` config and saves a per-episode trace: frames, latents, candidate scores and predictions, actions, and the privileged simulator history for offline labelling. [`scripts/experiments/traces_val100.sh`](scripts/experiments/traces_val100.sh) makes every trace used in the report.
- `failure_analysis.py`, `deep_analysis.py`: failure modes, grasp/lift/drop events, subgoal stalls and world-model calibration per trace.
- `compare_runs.py`: scene-by-scene paired comparison of traced runs. `compare_official.py`: the same for `evaluate.py` reports.
- `kept_vs_fresh.py`: how plans kept by the warm start compare with fresh ones.
- `probe_latents.py`: what the frame latents encode (latent variance explained by hand vs box features).
- `plot_compute_curve.py`: the score-vs-compute table above (`curve.json`).
- [`analysis/report/`](analysis/report/): the scripts behind every figure and number in the report; see its README.

## Local Installation

If you are running the training track or evaluating planners locally on Linux or macOS, create the Python environment and download the Sharpa Wave hand meshes with the setup script:

```bash
bash scripts/setup.sh
```

For headless GPU rendering on Linux servers, set `export MUJOCO_GL=egl` before running data collection or evaluation. Interactive viewer scripts and the full simulator specification are documented in:

- **[Simulator Guide (`docs/SIMULATOR.md`)](docs/SIMULATOR.md)** — Local installation, interactive macOS and Linux playback, observation and action spaces, and offscreen rendering.
- **Task and Data Specification ([`docs/SHARPA_BOX_STACKING.md`](docs/SHARPA_BOX_STACKING.md), [`docs/SHARPA_VARIED_BOXES.md`](docs/SHARPA_VARIED_BOXES.md))** — Scene generation, 25-DoF action semantics, support-graph tower scoring, and per-step contact labels.
