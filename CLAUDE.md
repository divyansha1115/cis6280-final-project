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
