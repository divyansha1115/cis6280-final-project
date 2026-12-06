# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

MuJoCo simulator plus the CIS 6280 assignment on stacking four boxes with a latent world model. A 22-joint Sharpa Wave hand on a 3-DoF wrist stage stacks four boxes (two 55 mm tall, two 85 mm tall) in a goal zone using only two wrist-camera RGB views. The assignment has two tracks:
- **Planning track** (`assignment/planning/`): the world model and policy stay frozen; you improve `GoalPlanningAgent` in `assignment/training/planning/agent.py`. Its code is duplicated in `assignment/planning/colab.ipynb`, so keep the two in sync.
- **Training track** (`assignment/training/`): a five-stage pipeline (data, world model, policy, on-policy finetuning, evaluation). Every stage's output is on Hugging Face (`YongYong/cis6280-stack-world-models-v2`, `YongYong/cis6280-stack-datasets-v2`).

## Commands

```bash
bash scripts/setup.sh              # creates .venv (python3.12), installs requirements-worldmodel-lock.txt, pip install -e ., fetches hand meshes
bash scripts/setup.sh --minimal    # simulator-only deps (requirements-lock.txt)
export MUJOCO_GL=egl               # headless GPU rendering (CI uses osmesa)

.venv/bin/python -m unittest discover -s tests -v                       # all tests
.venv/bin/python -m unittest tests.test_varied_boxes -v                 # one file
.venv/bin/python -m unittest tests.test_varied_boxes.VariedBoxes.test_scene_pairs_never_cross_splits  # one test

.venv/bin/python scripts/play_varied_boxes.py --seed 1000 --headless    # physics-only rollout (on macOS use .venv/bin/mjpython for the viewer)
```

`tests/test_recording_v2.py::CollectorCLI::test_all_errors_are_bounded_and_resume_does_not_repeat` times out (45 s limit) on this workstation even on a clean checkout. That is a pre-existing problem, unrelated to planner work.

There is no linter config. CI (`.github/workflows/smoke.yml`) runs the unit tests and `--help` for every stage module (`python -m assignment.training.<stage> --help` for `data.collect`, `data.cache`, `data.encode`, `data.collect_onpolicy`, `training.train_jepa`, `training.train_policy`, `training.finetune_onpolicy`, `planning.goals`, `planning.evaluate`). It also runs small box and varied-box dataset collections. Any change to a stage's argparse or imports must keep `--help` working.

Pipeline commands with their full arguments are in `assignment/training/README.md`. Run them from the repo root. Downloads and outputs (`dataset/`, `checkpoints/`, `smwm-c3*/`, …) are gitignored.

## Architecture

- **`cube_pick/`**: the simulator. Environments build on each other: `box_stacking.py` (`BoxStackEnv`, `BoxStackController`, same-footprint boxes) → `varied_boxes.py` (`VariedBoxEnv`, `VariedBoxController`, varied footprints and materials, used by the assignment). `support_score.py` scores the support-graph tower (`placed` ∈ 0..4). Objects move only through contact physics; nothing teleports or welds them. Object poses and contact data are privileged state and must not reach visual policies or planners.
- **`assignment/training/`**: the canonical pipeline code.
  - `data/`: `task.py` (`StackTaskEnv`, `TaskConfig`, the 1795-step four-box task with privileged features), `scripted.py` and `teacher.py` (scripted controller and the privileged BC teacher that produce demonstrations), `signals.py` (action noise, rewards, events), `recording.py` (v0.3 trajectory format), `cache.py` (frame and action cache, which defines `STRIDE = 5` and `RAW_ACTION_DIM = 25`), `encode.py` (latent memmap).
  - `training/`: `jepa.py` (`StackJEPA`: encoder to a 192-D latent, a predictor with context 3, and an inverse-dynamics term or LeWM SIGReg), `policy.py` (`DFPolicy`, a diffusion-forcing policy over 16 action blocks), `finetune_onpolicy.py` (finetunes only the predictor and action encoder; the encoder stays frozen so the latents, the policy and the subgoals stay valid).
  - `planning/`: `agent.py` (`LatentPolicyAgent`, `GoalPlanningAgent`), `goals.py` (subgoal rendering), `evaluate.py` (parallel closed-loop evaluation, one JSON report per (checkpoint, config, seed)).
- **Compatibility layers**: most `cube_pick/stack_*.py` files (for example `stack_jepa.py`, `stack_bc.py`) and many `scripts/*.py` files are thin re-exports or wrappers of `assignment.training.*`. Edit the `assignment/` module, not the wrapper. `assignment/training/_cli.py` runs a `scripts/` file as a module and registers it in `sys.modules` so that worker processes can unpickle its functions.

### Key conventions
- Raw action: 25-D in `[-1, 1]`. The first 3 entries are wrist XYZ increments (up to 15 mm per step) and the other 22 are finger increments (up to 0.15 rad per step). Control runs at 10 Hz.
- The agent sees a frame every `STRIDE = 5` control steps. The front and side 128×128 views are tiled into a `(128, 256, 3)` uint8 frame. An action block is 5×25 = 125-D. Agent interface: `reset(goal_frames, init_frame, seed)` and `step(frame) -> (5, 25) float32`.
- Subgoals come every 80 control steps (16 blocks). Benchmark: 300 val scenes × policy seeds {0, 2, 3}. Compare planners on the same scenes and seeds, because results vary noticeably with the policy seed.
- Detailed specs: `docs/SIMULATOR.md`, `docs/SHARPA_BOX_STACKING.md`, `docs/SHARPA_VARIED_BOXES.md`.

## Planner evaluation and analysis workflow

The planning-track models and subgoals go in gitignored folders:
```bash
hf download YongYong/cis6280-stack-world-models-v2 jepa/smwm-c3/model.pt policy/df-smwm-c1-sigma04/policy.pt --local-dir checkpoints
hf download YongYong/cis6280-stack-datasets-v2 --repo-type dataset --local-dir dataset --include "goals/*"
```
`goals/scripted-val100-every80` holds exactly the first 100 scenes of `goals/scripted-val300-every80`.

The official evaluation is `python -m assignment.training.planning.evaluate` (Stage 5 in `assignment/training/README.md`). Agent settings go in as `--configs` JSON, which becomes the agent's constructor keyword arguments.

The `analysis/` tools (analysis only, not part of the agent):
- `run_traced.py`: replays the `evaluate.py` episode loop with `GoalPlanningAgent` (any `--config`) and saves one `.npz` per episode. Each holds frames, latents, subgoal index, all candidate scores and predicted latents, actions, and the full privileged simulator history, plus a `summary.json` in the `evaluate.py` format. It reproduces `evaluate.py` results exactly; that was checked field by field.
- `failure_analysis.py <trace dir> --goals ...`: labels failure modes with `signals.events()` and analyses subgoal stalls, world-model optimism and candidate spread. It writes `metrics.json`, `episodes.csv`, figures and failure videos.
- `compare_runs.py <baseline trace dir> <trace dirs...> --goals ...`: compares runs on the same scenes and seed, scene by scene. It reports the change ± paired SE, scenes better/same/worse, the box-count rates, and subgoal diagnostics.

Gotchas:
- `env.env.history` is a `deque(maxlen=31)` (`cube_pick/mixed_stacking.py`). To keep the full privileged history, copy each row as the episode runs.
- One evaluation already uses both GPUs fully (about 10 episodes/min with `--workers 48` on 2× RTX 5090). Run one experiment at a time.
- `agent_s` grows with GPU contention. Compare it only between runs with the same `--gpus`/`--workers` on an otherwise idle machine.
- Each episode is seeded with `scene_seed + 1e6 * sample_seed`, so two planner variants behave identically until their decisions first differ. That makes scene-by-scene comparison effective. Even so, a 100-episode screen has a paired SE of about 0.05–0.10 boxes.

## Course grading constraints (planning track)

- The world model (`model.pt`), policy (`policy.pt`) and `goals.npz` stay frozen. Changing any of them means the work is graded as the training track.
- The agent may use only frames, subgoal images and the first frame. No simulator state, no simulator inside the agent, no rebuilding scenes from seeds, no per-scene hard-coding.
- A config counts only if its mean `agent_s` per episode is at most 3× the baseline planner's on the same GPU.
- Official numbers use 300 val scenes × sample seeds 0, 2, 3. Don't change scenes, seeds, horizon, target count or the metric. Performance points are computed on held-out scenes, so avoid tuning to the validation scenes.

## What has been tried

- **Baseline diagnosis** (100 val scenes, seed 0, mean 1.53): in 98% of episodes the planner stays 400+ steps on one subgoal, with its closest approach at about 0.31 × the gap against the 0.25 threshold. The world model's 8-s predictions are optimistic: it predicts 43% of the distance to the subgoal closed, but only 12% is. About 35% of grasp attempts fail.
- **Subgoal advance rules gave no gain and were reverted.** Tested: looser `tau` (0.35, 0.5), a dwell timeout, a stagnation/patience rule and a lookahead jump; the code is in commit `ab69435`. They remove the stalls but leave mean boxes unchanged or worse (lookahead −0.59), and grasp/lift behaviour doesn't change. The chosen candidate depends on the goal, but a random other-scene goal changes it about as often as the correct next subgoal. The selection signal is only weakly tied to real outcomes.
- **Untested ideas:** committing to a plan longer (`execute` > 1), warm-starting from the previous plan, and more candidates (also needed for a score-vs-compute curve).

