# World Model Gym

This repository contains the MuJoCo dexterous manipulation simulator and the **CIS 6280 course assignment on four-box stacking with a latent world model**. A simulated 22-joint Sharpa Wave five-finger hand mounted on a 3-DoF wrist stage must grasp and stack four boxes (two 55 mm and two 85 mm tall) in a goal zone using only two wrist-camera RGB views.

<p align="center">
  <img src="docs/env_demo.gif" width="480" alt="Four-box stacking in VariedBoxEnv (front and side views)" />
</p>

## Course Assignment

Start with **[`assignment/README.md`](assignment/README.md)** for an overview of the task. The assignment offers two tracks:

- **[Planning Track (`assignment/planning/`)](assignment/planning/README.md)** — Keep our pretrained latent world model and action-chunk policy frozen, and design a test-time planner that scores candidate action chunks against visual subgoals. You can run and edit the entire baseline in Google Colab through [`assignment/planning/colab.ipynb`](assignment/planning/colab.ipynb) without local setup.
- **[Training Track (`assignment/training/`)](assignment/training/README.md)** — Build the five-stage pipeline from scratch, covering demonstration collection, world-model pretraining, diffusion-forcing policy training, on-policy predictor finetuning, and parallel closed-loop evaluation. Every stage has a pretrained artifact on Hugging Face so that you can start at whichever stage you want to explore.

## Our Planning-Track Planner: Reach-Aware Selection

`ReachPlanningAgent` ([`assignment/training/planning/reach_agent.py`](assignment/training/planning/reach_agent.py)) keeps the world model, policy and subgoals frozen and changes only which of the policy's 16 candidate chunks runs. Each decision it detects the boxes in the two camera views (colour thresholds, triangulated with the fixed cameras) and tracks its own commanded hand position by replaying its executed actions through the documented target update (`target = clip(target + action * scale, low, high)`). While the hand is empty and a free box is in view, it runs the candidate whose commanded hand path over the next 4 s passes closest to a free box, with the world model breaking ties within 1 cm. Otherwise it chooses exactly like the baseline `GoalPlanningAgent`. It reads no simulator state and adds no scripted control.

Official benchmark (300 validation scenes × policy seeds 0, 2, 3, the evaluation command from the planning README):

| Planner | ≥1 | ≥2 | ≥3 | 4 | Grasp | Mean boxes |
|---|---|---|---|---|---|---|
| `GoalPlanningAgent` (baseline, rerun here) | 85.4% | 41.3% | 9.8% | 2.3% | 99.4% | 1.39 |
| **`ReachPlanningAgent`** | **96.2%** | **71.8%** | **28.4%** | **5.9%** | **100.0%** | **2.02** |

Paired over the same scenes and seeds: **+0.63 boxes** (95% CI +0.57 to +0.70; +0.64 / +0.67 / +0.60 by seed), better in 487, same in 293 and worse in 120 of 900 episodes, at 0.99× the baseline's planning time (`agent_s`). The baseline rerun matches the README's 1.41.

### Reproducing these numbers

1. Set up the environment and download the frozen models and subgoals:

   ```bash
   bash scripts/setup.sh
   export MUJOCO_GL=egl
   hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints
   hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset --include "goals/*"
   ```

2. Run both planners on the benchmark. The commands differ only in `--kind` and `--out-dir`. Run them one at a time on an otherwise idle machine, because GPU contention slows `agent_s` and can change individual episodes. On 2× RTX 5090 with `--workers 48`, each planner takes about 28 minutes per seed; set `--gpus` and `--workers` for your machine (each worker needs about 1.2 GB of GPU memory).

   ```bash
   for kind in goal reach; do
     .venv/bin/python -m assignment.training.planning.evaluate checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
       --world-model checkpoints/jepa/smwm-c3/model.pt --kind $kind \
       --goals dataset/goals/scripted-val300-every80/goals.npz \
       --scenes 300 --target-count 4 --horizon 1795 --sample-seeds 0 2 3 \
       --configs '{"candidates":16,"generate":16,"execute":1,"tau":0.25}' \
       --gpus 0,1 --workers 48 --out-dir runs/official300/$kind
   done
   ```

3. Print the table and the paired comparison:

   ```bash
   .venv/bin/python analysis/compare_official.py runs/official300/goal runs/official300/reach
   ```

Episodes are seeded per scene and policy seed, so both planners behave identically until their first different decision. They are bit-reproducible only on the same GPU model with nothing else running; elsewhere individual episodes can differ, but the averages should agree within the error above.

### Closed-hand detector constants (optional)

`ReachPlanningAgent` treats the hand as holding a box when its commanded finger closure along `CLOSE_DIR` exceeds `CLOSED` (or a detected box is within 6 cm of the hand). Both constants are fitted offline on **training-split** scenes from **camera-only** labels (a detected box rising next to the hand), so no privileged state and no validation scene is used. To refit them:

```bash
.venv/bin/python -m assignment.training.planning.goals --out dataset/goals/scripted-train64-every80 \
  --split train --scenes 64 --every 80 --workers 32
.venv/bin/python analysis/run_traced.py checkpoints/policy/df-smwm-c1-sigma04/policy.pt \
  --world-model checkpoints/jepa/smwm-c3/model.pt --goals dataset/goals/scripted-train64-every80/goals.npz \
  --split train --scenes 64 --workers 48 --out runs/trace-baseline-train64-s0
.venv/bin/python analysis/fit_close_dir.py runs/trace-baseline-train64-s0 --check-truth
```

This gives `CLOSE_DIR` and `CLOSED = 1.28` as in `reach_agent.py`. `--check-truth` only compares the camera labels with the simulator's lift record (93% precision, 83% recall); it does not affect the fit.

### What the planner uses (for the Method section)

- Inputs: camera frames, subgoal images, the first frame, and the agent's own executed actions (the baseline also keeps these). The episode seed only seeds the policy sampler, as in the baseline.
- Task-wide constants, identical in every scene: camera poses and field of view, action scale and actuator limits, the nominal reset pose, the goal zone (0.16, 0) ± 0.085 m, the three box colours, and the table height.
- `CLOSE_DIR` and `CLOSED`, fitted offline as described above.
- No simulator state at test time, no simulator inside the agent, nothing per scene, no scripted controller. (`ApproachPlanningAgent`, `--kind approach`, adds a scripted wrist move; it is an ablation, not part of the submission.)

### Analysis tools

The tools in [`analysis/`](analysis/) are for analysis only; none is used by an agent. `run_traced.py` replays the `evaluate.py` loop with any planner (`--kind`) and saves per-episode traces including the privileged simulator history; `compare_runs.py` compares traced runs scene by scene. Using them on the first 100 validation scenes (`--scenes 100`, seed 0):

- `probe_latents.py` shows the world model's latent is about 95% hand pose and does not encode where the boxes sit on the table, which is why box positions come from the cameras.
- `hand_removal_checks.py` shows that projecting the hand out of the latent distance makes the subgoal score worse.
- `grasp_diagnosis.py` shows that grasps fail mostly when the hand closes off-centre (under 1 cm: 15% fail; over 4 cm: 84%).

### Colour-free alternative: whole-path score

`PathPlanningAgent` ([`assignment/training/planning/path_agent.py`](assignment/training/planning/path_agent.py), `--kind path`) uses no perception at all: no colour thresholds, no box detector, no fitted constants. It changes one thing in the baseline `GoalPlanningAgent`, the score of each candidate chunk. The baseline compares only the chunk's **last** predicted latent (8 s ahead) with the active subgoal; `PathPlanningAgent` runs the chunk whose predicted latent comes **closest to the subgoal at any of its 16 blocks**:

```
baseline:  cost = ||z_hat_16 - g_m||^2
path:      cost = min over t = 1..16 of ||z_hat_t - g_m||^2
```

A chunk that passes through the subgoal state part-way and then moves on no longer loses, although only its first block is executed before replanning. The rollouts are the ones the baseline already computes, so planning time is unchanged. This is the planning README's suggestion to "score the whole predicted trajectory instead of only its last latent".

| Planner (300 validation scenes × seeds 0, 2, 3) | ≥1 | ≥2 | ≥3 | 4 | Grasp | Mean boxes |
|---|---|---|---|---|---|---|
| `GoalPlanningAgent` (baseline, rerun here) | 85.4% | 41.3% | 9.8% | 2.3% | 99.4% | 1.39 |
| **`PathPlanningAgent`** | **86.3%** | **54.7%** | **23.4%** | **7.9%** | **99.6%** | **1.72** |

Paired over the same scenes and seeds: **+0.33 boxes** (95% CI +0.25 to +0.42; +0.31 / +0.35 / +0.34 by seed), better in 369, same in 311 and worse in 220 of 900 episodes, at **0.99×** the baseline's planning time. To reproduce, run the benchmark command above with `--kind path` (same `--configs`) and compare with `analysis/compare_official.py runs/official300/goal runs/official300/path`. These runs were made with an earlier experimental class that computed the same score; see `CLAUDE.md`.

### Colour-free planner: whole path + warm start (best without colour)

As the assignment asks, the planner is in `GoalPlanningAgent` itself ([`assignment/training/planning/agent.py`](assignment/training/planning/agent.py), same code in [`colab.ipynb`](assignment/planning/colab.ipynb)), as two switches, `path` and `warm`. Both are off by default, which is exactly the baseline, and the notebook's evaluation cell turns both on. `WarmPathPlanningAgent` ([`warm_path_agent.py`](assignment/training/planning/warm_path_agent.py), `--kind warmpath`) is the same class with both switches on by default. Each switch can be turned off separately, so the contribution of each can be measured. Like `PathPlanningAgent`, it uses only camera frames, subgoal images and the frozen models.

- **`path`, the whole-path score:** run the candidate whose predicted path comes closest to the subgoal, as `PathPlanningAgent` does above.
- **`warm`, the warm start:** add one candidate that continues the plan executed at the previous decision. Its blocks not yet executed are kept unchanged (given to the policy as clean, noise level 0), and the diffusion-forcing policy fills in only the new last block. The old plan is kept only when it still scores best. This is the planning README's suggestion to "warm-start from the previous plan".

Without the warm start, the planner draws 16 new plans every 0.5 s and nothing carries over, so a reach or grasp that takes several seconds is often dropped halfway for an unrelated plan.

| Planner (300 validation scenes × seeds 0, 2, 3) | `path` | `warm` | ≥1 | ≥2 | ≥3 | 4 | Grasp | Mean boxes | Δ vs baseline (95% CI) | Planning time |
|---|---|---|---|---|---|---|---|---|---|---|
| `GoalPlanningAgent` (baseline, rerun here) | off | off | 85.4% | 41.3% | 9.8% | 2.3% | 99.4% | 1.39 | — | 1.00× |
| warm start only | off | on | 78.1% | 31.8% | 6.4% | 0.8% | 96.7% | 1.17 | −0.22 (−0.29 to −0.15) | 1.37× |
| whole path only (`PathPlanningAgent`) | on | off | 86.3% | 54.7% | 23.4% | 7.9% | 99.6% | 1.72 | +0.33 (+0.25 to +0.42) | 0.99× |
| **`WarmPathPlanningAgent`** | **on** | **on** | **85.2%** | **70.1%** | **40.9%** | **18.1%** | **97.9%** | **2.14** | **+0.75 (+0.64 to +0.86)** | **1.33×** |

`WarmPathPlanningAgent` scores 2.19 / 2.17 / 2.08 by seed. Against the whole path alone it gains +0.42 (95% CI +0.32 to +0.52; 417 better / 256 same / 227 worse of 900 episodes).

The two changes interact. The warm start alone hurts, but on top of the whole-path score it gives most of the gain. With the baseline's score, a plan is judged only by its last predicted latent, 8 s ahead, where the world model is most optimistic, so the warm start keeps committing to plans that look good at the end and don't do the work. The whole-path score judges a plan by its closest approach along the way, which is a sounder basis for keeping it.

To reproduce, run the benchmark command above with `--kind warmpath` and `--configs '{"candidates": 16, "generate": 16, "execute": 1, "tau": 0.25}'`; add `"path": false` or `"warm": false` for the ablation rows. Then compare with `analysis/compare_official.py`. `--kind goal` with `"path": true, "warm": true` runs the same planner. The full-planner rows were made with the same logic as an experimental option of `PathPlanningAgent`; the current code takes identical actions (see `CLAUDE.md`).

### Exploratory: grasp-precision mode

`GraspPlanningAgent` ([`assignment/training/planning/grasp_agent.py`](assignment/training/planning/grasp_agent.py), `--kind grasp`) adds one rule to the reach planner: when the fingers are open next to a resting box, run the candidate whose fingers close nearest the box centre. On the first 100 validation scenes with seed 0 it scored 2.16 against 1.98 for the reach planner (+0.18 ± 0.09). This is not yet confirmed on the full benchmark and is not part of the numbers above.

## Local Installation

If you are running the training track or evaluating planners locally on Linux or macOS, create the Python environment and download the Sharpa Wave hand meshes with the setup script:

```bash
bash scripts/setup.sh
```

For headless GPU rendering on Linux servers, set `export MUJOCO_GL=egl` before running data collection or evaluation. Interactive viewer scripts and the full simulator specification are documented in:

- **[Simulator Guide (`docs/SIMULATOR.md`)](docs/SIMULATOR.md)** — Local installation, interactive macOS and Linux playback, observation and action spaces, and offscreen rendering.
- **Task and Data Specification ([`docs/SHARPA_BOX_STACKING.md`](docs/SHARPA_BOX_STACKING.md), [`docs/SHARPA_VARIED_BOXES.md`](docs/SHARPA_VARIED_BOXES.md))** — Scene generation, 25-DoF action semantics, support-graph tower scoring, and per-step contact labels.
