# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

MuJoCo simulator plus the CIS 6280 assignment on stacking four boxes with a latent world model. A 22-joint Sharpa Wave hand on a 3-DoF wrist stage stacks four boxes (two 55 mm tall, two 85 mm tall) in a goal zone using only two wrist-camera RGB views. The assignment has two tracks:
- **Planning track** (`assignment/planning/`): the world model and policy stay frozen; you improve `GoalPlanningAgent` in `assignment/training/planning/agent.py`. Its code is duplicated in `assignment/planning/colab.ipynb` (cell 7, copied verbatim from `agent.py`), so keep the two in sync. Our planner is `GoalPlanningAgent`'s `path` and `warm` switches (off by default = baseline; the notebook's evaluation cell turns both on).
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
  - `planning/`: `agent.py` (`LatentPolicyAgent`, `GoalPlanningAgent`), `goals.py` (subgoal rendering), `evaluate.py` (parallel closed-loop evaluation, one JSON report per (checkpoint, config, seed); `AGENTS` maps each `--kind` to its class, and `run_traced.py` uses the same table). `GoalPlanningAgent` has two switches, `path` and `warm`, both off by default (the README baseline). Our planners: `warm_path_agent.py` (best colour-free; both switches on) and `path_agent.py` (`path` on) are thin subclasses that only set the switches; `reach_agent.py` and `grasp_agent.py` (colour) build on `select()`.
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
- `probe_latents.py <trace dir>`: what the frame latents encode (decode probes with a hand + time control, and latent variance explained by hand vs box features). `hand_removal_checks.py` builds on it (`fit_mlp`, `episode_features`).
- `hand_removal_checks.py <trace dir>`: offline checks of removing hand information from the latent distance.
- `fit_close_dir.py <trace dir> [--check-truth]`: fits the reach planner's `CLOSE_DIR`/`CLOSED` from camera-only lift labels. Run it on training-scene traces.

Gotchas:
- `env.env.history` is a `deque(maxlen=31)` (`cube_pick/mixed_stacking.py`). To keep the full privileged history, copy each row as the episode runs.
- One evaluation already uses both GPUs fully (about 10 episodes/min with `--workers 48` on 2× RTX 5090). Run one experiment at a time.
- `agent_s` grows with GPU contention. Compare it only between runs with the same `--gpus`/`--workers` on an otherwise idle machine.
- Each episode is seeded with `scene_seed + 1e6 * sample_seed`, so two planner variants behave identically until their decisions first differ. That makes scene-by-scene comparison effective. Episodes are bit-reproducible only on the same GPU with nothing else on it: another run sharing the GPU, or a different GPU, shifts the floating-point results enough to change an episode, e.g. scene 100287 went from 3 boxes to 2 under contention. Even so, a 100-episode screen has a paired SE of about 0.05–0.10 boxes.

## Shared traces: baseline vs whole-path planner

A shared copy of the traces is on the workstation (ws) in `/mnt/ws01hdd1/shared/cis6280-traces/`. Everyone in the `users` group can read and write it, so analysis outputs can go next to the traces. It holds the baseline, whole-path and whole-path + warm-start (`trace-path-warm-val100-s0`, added 2026-12-12) trace folders, each with its `analysis/` (failure and deep analysis), the comparisons (`compare-warm-vs-base.json`: all three on 100 scenes; `compare-ablation.md`: the official 300 × 3 ablation) and the val300 subgoals (`goals/scripted-val300-every80/goals.npz`). Copied on 2026-12-11.

The originals stay in div11's checkout under `runs/`, which is gitignored. To use the repo's tools, work in your own clone (`git clone -b reach-planner /mnt/nvme1n1p1/home/div11/world_model_class/cis6280-final-project`, then `bash scripts/setup.sh`) and pass paths in the shared folder. Reading the traces doesn't need the model checkpoints or the dataset.

All three runs cover the first 100 val scenes with policy seed 0. Episodes are paired by scene: same scene, same seed, so the planners behave identically until their first different decision.
- `trace-baseline-val100-s0`: `GoalPlanningAgent`, 1.53 mean boxes.
- `trace-traj-min-val100-s0`: whole-path score, 1.86 mean boxes. It was recorded as `--kind traj --config '{"score":"min"}'`, which makes the same decisions as today's `PathPlanningAgent` (`--kind path`).
- `trace-path-warm-val100-s0`: whole path + warm start, 2.28 mean boxes. It was recorded with the warm option then on `PathPlanningAgent`; today's `GoalPlanningAgent(path=True, warm=True)` (`--kind warmpath`) takes identical actions. In its traces the warm candidate is index 16 (`best == 16` after the first decision).

Each run holds:
- `summary.json`: the `evaluate.py` report; per-episode results are under `episodes`.
- `ep-<scene>-s0.npz`: one per episode. Per decision (every 5 control steps, ~359 per episode):
  - `frames`: camera input (128×256×3);
  - `z`: frame latent;
  - `goal_index`, `goal_dist`: active subgoal and its latent distance;
  - `cand_dist`: the score of each of the 16 candidates;
  - `best`: the chosen candidate;
  - `cand_actions`: candidate action chunks;
  - `pred_final`: predicted final latents;
  - `pred_best`: the chosen plan's predicted latents.

  Per episode: `goals` (subgoal latents) and `gap`. Per control step:
  - `actions`;
  - `placed`: boxes stacked (0..4);
  - `truth_object_*`: privileged box poses, contacts and support, for analysis only.

  In both runs, `cand_dist` is the final-latent distance. That is the baseline's score, but not the whole-path run's. The traces keep the full predicted path only for the chosen candidate (`pred_best`), so the whole-path score of the other candidates can't be recovered from them.
- `analysis/`: output of `analysis/failure_analysis.py`:
  - `metrics.json`;
  - `episodes.csv`: one row per episode, with outcome, failure label and subgoal stats;
  - `fig_*.png`;
  - `videos/*.mp4`: failure episodes, live view above and active subgoal below.

  The baseline's `analysis/` also has the latent probe outputs.

Comparisons already made:
- `compare-trajmin-vs-base.json`: the 100-scene paired comparison.
- `compare-trajmin-official300.md`: the official 300 × {0, 2, 3} table. The official runs are `evaluate.py` reports only, without traces.

The checkout's copies are `runs/compare-trajmin-vs-base.json` and `runs/official300/compare-trajmin.md`.

To redo a comparison (S = the shared folder):

    python analysis/compare_runs.py $S/trace-baseline-val100-s0 $S/trace-traj-min-val100-s0 --goals $S/goals/scripted-val300-every80/goals.npz --out $S/<name>

`failure_analysis.py <trace dir>` writes into `<trace dir>/analysis/`, which already holds results for both runs.

## Course grading constraints (planning track)

- The world model (`model.pt`), policy (`policy.pt`) and `goals.npz` stay frozen. Changing any of them means the work is graded as the training track.
- The agent may use only frames, subgoal images and the first frame. No simulator state, no simulator inside the agent, no rebuilding scenes from seeds, no per-scene hard-coding.
- A config counts only if its mean `agent_s` per episode is at most 3× the baseline planner's on the same GPU.
- Official numbers use 300 val scenes × sample seeds 0, 2, 3. Don't change scenes, seeds, horizon, target count or the metric. Performance points are computed on held-out scenes, so avoid tuning to the validation scenes.
- The rubric's Method section must report any privileged state, scripted controllers or extra data used. the reach planners must disclose:
  - Task-wide constants, identical in every scene:
    - camera poses and field of view, from the scene XML;
    - action scale and limits, and the nominal reset pose;
    - goal zone (0.16, 0) ± 0.085;
    - box colour palette (three materials).
  - Constants fitted offline: `CLOSE_DIR`/`CLOSED`, the "hand closed" detector. Since 2026-12-10 they come from `analysis/fit_close_dir.py` on 64 baseline episodes on training-split scenes (`runs/trace-baseline-train64-s0`, subgoals `dataset/goals/scripted-train64-every80`), with camera-only lift labels (box detector + commanded hand), so no privileged data and no validation scenes are used. The old values had been fitted on validation traces with privileged lift labels. The agent never reads simulator state at test time.
  - The approach move (`ApproachPlanningAgent`), which is a scripted controller. `ReachPlanningAgent` contains none.
  - It does not use the episode seed or anything per scene.

## What has been tried

- **Baseline diagnosis** (100 val scenes, seed 0, mean 1.53): in 98% of episodes the planner stays 400+ steps on one subgoal, with its closest approach at about 0.31 × the gap against the 0.25 threshold. The world model's 8-s predictions are optimistic: it predicts 43% of the distance to the subgoal closed, but only 12% is. About 35% of grasp attempts fail.
- **Subgoal advance rules gave no gain and were reverted.** Tested: looser `tau` (0.35, 0.5), a dwell timeout, a stagnation/patience rule and a lookahead jump; the code is in commit `ab69435`. They remove the stalls but leave mean boxes unchanged or worse (lookahead −0.59), and grasp/lift behaviour doesn't change. The chosen candidate depends on the goal, but a random other-scene goal changes it about as often as the correct next subgoal. The selection signal is only weakly tied to real outcomes.
- **Failure ranking** (100-scene baseline traces). Share of episodes where each stage fails: failed grasp 53%, drop 34%, no attempt at all 30%, tower collapse 11%, box placed beside the stack 6%. They group into three themes:
  - **A, gives up (top priority):** 67% of all time is idle, with an empty hand and nothing attempted. After a failed grasp the robot never retries 44% of the time; after a drop, 40%.
  - **B, imprecise hand placement:** grasps miss.
  - **C, early release:** about half of the drops.
- **Why the latent score can't fix this:** the latent L2 distance is dominated by hand pose (R² 0.25) rather than box positions (R² 0.08).
- **Latent probe** (`analysis/probe_latents.py`, baseline val100 traces, 5-fold CV by scene, real-frame latents only; output in `runs/trace-baseline-val100-s0/analysis/probe_latents.json`):
  - Hand features (commanded targets) explain 95% of latent variance (MLP; ridge 84%); box features 10%, and add only ~1% beyond the hand. So squared L2 between latents is essentially a hand-pose distance.
  - Hand is fully decodable (wrist xyz, finger closure: R² 0.97–1.00).
  - Task progress is decodable beyond what hand + episode time give (control in parentheses): box held 0.87 (0.65), highest box z 0.90 (0.50), stack count 0.75 (0.44), free-box count 0.76 (0.43). Nearest-free-box distance 0.78 is mostly hand (0.69).
  - Individual box table positions are not: x/y R² ≤ 0.35 for short boxes (partly time), ≤ 0 for tall boxes. A latent box-position readout cost will not work; positions need the camera detector. A progress readout (held / stack count) or a hand-subspace projection might, but predicted latents were not probed yet.
- **Hand removal from the latent distance: rejected offline** (`analysis/hand_removal_checks.py`, maps fit on even val100 episodes, scored on odd; output `runs/trace-baseline-val100-s0/analysis/hand_removal_checks.json`). Tried a linear projection and a nonlinear residual z − f(h(z)).
  - Removal leaves 7% / 4% of latent variance and keeps progress readable, but the hand is still MLP-decodable from the remainder (R² 0.94 / 0.79).
  - Every distance-level check got worse. Distance drop vs real progress over 8 s (AUROC): raw 0.62, linear 0.61, resid 0.55. Choice change with the correct next goal vs a random-scene goal: raw 80% vs 57%, linear 79% vs 61%, resid 69% vs 62%. Offline subgoal-advance replay: 400-step dwell in 96% of episodes raw, 100% for both; subgoal index vs stack count correlation 0.80 raw, 0.76 / 0.52.
  - Positive: the world model's predicted latents do carry progress. Probes trained on real frames, applied to the chosen plan's prediction at 8 s: held R² 0.52 (persistence −0.10), top box z 0.65 (0.06). Among empty-hand frames, predicted held at 8 s ranks real grasps with AUROC 0.89; mild optimism (14% predicted vs 11% actual). But across the 16 candidates the decoded progress varies only 9–18% as much as over time, so there is little to select on. An explicit predicted-progress score is the remaining latent-side idea; its labels would have to come from the camera detector, not privileged state.
- **Theme-A diagnosis** (32 scenes, seed 0; mean boxes: `candidates=16` 1.72, `candidates=1` 0.91, `execute=4` 1.16):
  - When the hand is idle, only 22% of decisions have even one of the 16 candidates bring the hand within 4 cm of a free box.
  - The chosen candidate reaches a box 13% of the time, about the same as a random pick (14%).
  - P(any candidate reaches) barely grows with n: 14% at n = 1, 22% at n = 16.
  - So the cause is weak proposals (the policy rarely proposes a reach) and a score that doesn't care whether a plan reaches. Plan switching is not the cause, so `execute` > 1 hurts.
- **Reach-aware planner (in progress)**, `assignment/training/planning/reach_agent.py`, tests in `tests/test_reach_agent.py`. It has two classes, each with its own `--kind` in `evaluate.py` and `analysis/run_traced.py`:
  - `ReachPlanningAgent` (`--kind reach`): selection only. `reach=false` reproduces the baseline, for ablations.
  - `ApproachPlanningAgent` (`--kind approach`): adds the scripted approach move.
  They hook in through `GoalPlanningAgent.select()` and `ReachPlanningAgent.act()`. It uses only camera frames, with fixed camera intrinsics and extrinsics and HSV colour thresholds; it does not read simulator state.
  - **Box detection:** colour blobs, triangulated across the front and side views. Offline: 100% of resting boxes found, 0.9 cm 3D error.
  - **Hand position:** dead reckoning, by replaying the commanded actions through the action scale and clipping. Error 0.8–2.5 cm.
  - **"Holding" test:** commanded finger closure along a learned direction above 1.5, or a detected box within 6 cm of the hand.
  - **Option 1 (`ReachPlanningAgent`):** while the hand is empty, pick the candidate whose replayed hand path comes closest to a free box (a box outside the goal zone). The latent distance breaks ties within 1 cm. Offline, this picks a reaching candidate 22% of the time vs 13% for the baseline.
  - **Option 3 (`ApproachPlanningAgent`):** after `approach_wait_steps` = 30 control steps (3 s, 6 decisions) with an empty hand and no plan heading for a box, a scripted wrist move rises and then flies above the nearest free box. It only moves the wrist, not the fingers. It runs for at most `approach_max_steps` = 80 steps (8 s), followed by a cooldown of `approach_cooldown_steps` = 40 steps (4 s). All agent durations are in control steps, not decisions. A 3 s wait is a hair trigger: it fired 21 times in scene 100287, which got worse. A longer wait is untested. Because it is a scripted controller, it must be disclosed in the report, and we should check with the TAs that it is allowed.
  - **Hook:** `GoalPlanningAgent.select()` is a new hook. Its default reproduces the baseline exactly.
  - **First test:** `runs/diag/run_reach.sh` runs reach1 (option 1) and reach13 (options 1 + 3) on the same 32 scenes. Compare against `runs/diag/base16` with `compare_runs.py`.
  - **Result** (32 scenes, seed 0):
    - reach1: 2.06 (+0.34 ± 0.16, 13 better / 5 worse).
    - reach13: 2.12 (+0.41 ± 0.22, 15 better / 9 worse). Approach mode is 6.8% of decisions and triggers in 31 of 32 episodes.
    - Idle time drops from 71% to 56% (reach1) and 46% (reach13). Retry after a failed grasp rises from 39% to 73% / 84%.
    - `agent_s` ratio ≈ 1.6. This is measured under GPU contention (concurrent runs) and still needs a clean measurement.
- **Plan:**
  1. ~~Run the 32-scene screen.~~ Done; both options help.
  2. ~~Confirm on 100 scenes with seed 0.~~ Done (`runs/run_reach_val100.sh` → `runs/trace-reach-val100-s0`, against `runs/trace-baseline-val100-s0`; same tool and settings, each run alone on the GPUs):
     - `ReachPlanningAgent`: 1.95 vs 1.53 (+0.42 ± 0.09; 44 better / 42 same / 14 worse).
     - Share of episodes with ≥2 boxes 48% → 70%, ≥3 13% → 23%.
     - Idle time 71% → 54%. Retry after a failed grasp 56% → 80%, after a drop 60% → 84%.
     - `agent_s` ratio 1.07.
     - With the camera-fit `CLOSE_DIR`/`CLOSED` (`runs/trace-reach-camclose-val100-s0`): 1.98 (+0.45 ± 0.10 vs baseline; 46/39/15), +0.03 ± 0.05 vs the old constants (8 better / 86 same / 6 worse), ≥3 boxes 28%, `agent_s` ratio 1.06. Camera lift labels vs true lifts (analysis only): precision 93%, recall 83%; fitted direction has cosine 0.89 with the old one.
  3. ~~Check that `agent_s` stays under the 3× cap.~~ 0.99× on the official runs.
  4. ~~Do the official 300 × {0, 2, 3} runs.~~ Done 2026-12-10 (`runs/run_official300.sh` → `runs/official300/{reach,goal}-s{0,2,3}`, official evaluate.py command, each run alone on both GPUs, 48 workers, camera-fit constants):
     - Baseline `GoalPlanningAgent`: 1.39 mean boxes (seeds 1.40 / 1.37 / 1.39; README 1.41). ≥1 85.4%, ≥2 41.3%, ≥3 9.8%, 4 2.3%, grasp 99.4%.
     - `ReachPlanningAgent`: **2.02** (2.04 / 2.04 / 1.99). ≥1 96.2%, ≥2 71.8%, ≥3 28.4%, 4 5.9%, grasp 100%.
     - Paired: +0.63 ± 0.04 (95% CI 0.57–0.70, scene-level); per seed +0.64 / +0.67 / +0.60; 487 better / 293 same / 120 worse of 900 episodes. `agent_s` ratio 0.99.
- **Next themes:** B, grasp precision (servo the hand onto the detected box), then C, early release.
- **Theme-B diagnosis** (`analysis/grasp_diagnosis.py` on `runs/trace-reach-camclose-val100-s0`; 510 grasp attempts, 35% fail; output in its `analysis/grasp_diagnosis/`):
  - XY offset of the commanded grasp point from the box centre at first contact is the strongest predictor (AUROC 0.79): median 2.9 cm in failures vs 1.1 cm in successes. Failure rate by offset: <1 cm 15%, 1–2 cm 24%, 2–3 cm 41%, 3–4 cm 47%, >4 cm 84%.
  - Failures also grip higher on the box (2.2 vs 1.2 cm above centre), on more rotated boxes (6° vs 0.3°; the wrist only translates), and on tall boxes (41% vs 29% for short). No thumb contact means 77% failure. Material barely matters.
  - The agent can see the misalignment: its own estimate 0.5 s before contact (detector + commanded hand) has median error 0.5 cm and predicts failure nearly as well (AUROC 0.74 vs 0.76 for the true offset): it sees <1 cm → 14% fail, >3 cm → 73%.
  - Correlational. Next: oracle alignment ceiling run (diagnostic only), then selection-only precision rule.
- **Grasp mode**: `GraspPlanningAgent` in `assignment/training/planning/grasp_agent.py` (`--kind grasp` in `evaluate.py` and `run_traced.py`; tests in `tests/test_grasp_agent.py`), a subclass of `ReachPlanningAgent`; `grasp=false` reproduces the reach planner. Selection only, no scripted control. The 100-scene run below was made with the same logic before it moved out of `reach_agent.py` (as `--kind reach --config '{"grasp": true}'`); a rerun of 8 scenes with `--kind grasp` made identical decisions. When the fingers are open and a resting free box is within 8 cm (XY) of the grasp point, replay each candidate to the step its fingers close and run the one (world model breaks ties within 1 cm) whose grasp point is closest to the box centre (XY + 0.5 × height error from 1.2 cm above centre), if that is ≤ 2 cm; else the reach rule. Note: `hand_empty()` is False within 6 cm of a box, so before this the last approach was always chosen by the world model alone. `run_traced.py` now saves `select_mode` (0 world model, 1 reach, 2 grasp).
  - 100 val scenes, seed 0 (`runs/trace-grasp-val100-s0`): **2.16** vs reach 1.98 (+0.18 ± 0.09; 28 better / 55 same / 17 worse), vs baseline +0.63 ± 0.12. ≥2 78%, ≥3 34%, 4 boxes 10% (reach 3%). Grasp mode is 5.8% of decisions. Grasp failure rate 34.9% → 31.3%. `agent_s` ratio ≈ 1.0 (CPU-busy machine during the run). Not yet confirmed on 300 × 3.
  - Selection headroom is small (offline, reach-camclose traces, saved `cand_actions`): open fingers with a free box within 8 cm in 28% of decisions; only 55% of those have any candidate closing within 4 s, and the best closes within 2 cm in only 20%. Candidates close in nearly the same place (median vs best: 0.3 cm). Where a ≤2 cm candidate exists, the executed one was 1.6 cm vs 1.2 cm best. Bigger precision gains need steering the proposals, not selecting among them.
- **Progress-first planner: no gain, not adopted.** `ProgressPlanningAgent` (code removed; it is in commit `a4f168c`: `progress_agent.py`, `analysis/fit_progress_meter.py`, `progress_meter.npz`, tests) extended the grasp planner: a linear meter reads (held, stacked) off each candidate's predicted final latent (score stacked + 0.5 × held); if the best beats the current frame by `progress_margin`, only candidates within 0.15 of it stay, then the grasp rule, reach rule, world model. Meter fitted by `analysis/fit_progress_meter.py` on `runs/trace-baseline-train64-s0` with camera-only labels (held agrees with truth 96.5%, stacked exact 87%; CV R² 0.76 / 0.68). On training traces a predicted gain ≥ 0.5 precedes a real gain of +0.33 in 8 s. 100 val scenes, seed 0, vs the grasp planner (2.16): margin 0.5 → 2.13 (−0.03 ± 0.14; 38/23/39), filter active 19% of decisions; margin 0.3 → 2.10 (−0.06 ± 0.14; 38/28/34), active 36%. It changes most episodes but nets nothing.
- **Whole-path score (colour-free; README idea "score the whole predicted trajectory"): `PathPlanningAgent`** (`assignment/training/planning/path_agent.py`, `--kind path`, tests in `tests/test_path_agent.py`), a subclass of `GoalPlanningAgent`: it runs the candidate whose predicted latent comes closest to the active subgoal at any of its 16 blocks (`min_t ||z_hat_t - g_m||^2`) instead of at the last block. Everything else is the baseline's; `path=false` reproduces it. No colour thresholds, simulator state or extra data. The runs below were made with an earlier experimental class (`TrajectoryPlanningAgent`, `--kind traj --config '{"score": "min"}'`, removed; its `lookahead` option hurt). A rerun of 8 scenes with `--kind path` made identical decisions in 7 episodes; the 8th diverged at step 740 after its frame latents had already differed (GPU floating point, not the score).
  - 32-scene screen (`runs/screen2`, two runs sharing the GPUs, vs the first 32 scenes of the baseline trace, 1.69): `score=min` 1.84 (+0.16 ± 0.22); `score=min, lookahead=1` 1.03 (−0.66 ± 0.21, 2/13/17): pulls toward later subgoals too early, like the old lookahead rule. Dropped.
  - 100 val scenes, seed 0 (`runs/trace-traj-min-val100-s0`, alone): 1.86 vs 1.53 (+0.33 ± 0.13; 41/38/21); stall episodes 98% → 82%, advances/ep 7.1 → 10.2; `agent_s` 1.05×.
  - **Official 300 × {0, 2, 3}** (`runs/run_trajmin300.sh` → `runs/official300/trajmin-s*`, same command and settings as `goal-s*`, alone on both GPUs; table in `runs/official300/compare-trajmin.md`): **1.72** (1.72 / 1.72 / 1.73) vs baseline 1.39: paired **+0.33 ± 0.04** (95% CI 0.25–0.42; +0.31 / +0.35 / +0.34 by seed; 369 better / 311 same / 220 worse of 900). ≥1 86.3%, ≥2 54.7%, ≥3 23.4%, 4 7.9%. **`agent_s` ratio 0.99** (3× cap). The reach planner (colour detection) remains higher at 2.02.
  - **Tried on top of it and hurt (first 32 val scenes, seed 0, vs `PathPlanningAgent` on the same scenes, 1.84; `runs/screen3`):**
    - Lateness penalty, cost = min_t (d_t / gap_m + 0.2 · t / T): **1.25 (−0.59 ± 0.18; 4/13/15)**. Early subgoal advances 12% → 22%: it favours plans that copy the subgoal's hand pose quickly over the slower box work. Option removed.
    - CEM, one round (Gaussian fitted element-wise to the 4 best chunks, 16 new chunks clipped to valid actions, best of all 32 by the whole-path score): **1.28 (−0.56 ± 0.25; 5/11/16)**. A CEM chunk was chosen in 59% of decisions: off-policy chunks exploit the world model's optimism (they are predicted to reach the subgoal and don't); early advances 12% → 27%. Code removed (it needed a `predict()`/`refine()` split of `GoalPlanningAgent.step`, also reverted).
    - Near-path score, min over only the first k predicted blocks (`horizon` option, removed; two runs sharing the GPUs): **k = 4: 0.94 (−0.91 ± 0.20; 3/9/20); k = 8: 1.00 (−0.84 ± 0.22; 3/11/18)**; ≥3 boxes 22% → 0%, stall episodes 81% → 97%, early advances 12% → 22–24%. A short window rewards plans that match the subgoal's hand pose right away; the far end of the 8-s prediction is what carries the slower box work, so the full horizon is needed.
    - Confirm before advancing (`confirm` = 2: advance only after the threshold holds on 2 decisions in a row; two runs sharing the GPUs): **1.84 (+0.00 ± 0.17; 10/14/8)**; early advances unchanged at 12%, stall episodes 81% → 84%. Option removed.
    - Pattern: every change that favours plans which look like the subgoal sooner (lateness penalty, near-path score, lookahead to the next subgoal) or that searches harder against the world model (CEM) hurt, and each raised early subgoal advances. The full 8-s whole-path score is the one that helped.
  - **More candidates: no gain.** `candidates` = 32. On the 32-scene screen (two runs sharing the GPUs) it gave 2.03 (+0.19 ± 0.28; 13/8/11), but on 100 val scenes, seed 0, alone (`runs/run_path_cand32_val100.sh` → `runs/trace-path-cand32-val100-s0`) it gave **1.84 vs 1.86 (−0.02 ± 0.16; 34/31/35)**. ≥3 boxes 28% → 31%, stall episodes 82% → 75%, advances/ep 10.2 → 11.4, early advances 12% → 21%. `agent_s` 1.10× the 16-candidate run (1.16× baseline). It changes most episodes but nets nothing, like the progress planner. The 32-scene screen overstated it.
  - Now the `path` switch of `GoalPlanningAgent`; not yet tried together with the reach/grasp rules.
- **Stall analysis of the whole-path planner** (2026-12-11, offline, `runs/trace-traj-min-val100-s0` vs `runs/trace-baseline-val100-s0`; truth for labels only):
  - Stalls (≥400 steps on one subgoal, 99 in 100 episodes) are an empty-hand problem: the hand holds no box in 97 of 99.
  - In the 200 steps before a stall: no box picked up 45%, a box lost (drop or failed lift) 34%, a box just placed 20%.
  - Only 18% of stalled subgoals show more boxes stacked than reality, so the subgoal index is mostly right. Detecting an index that has run ahead from the latent is at chance (AUROC 0.50): earlier-subgoal distances don't tell.
  - Inside stalls the world model predicts the chosen plan closes 0.22 of the gap (normalized) in 8 s; reality closes 0.02. The agent can measure this shortfall itself, from its own prediction and the later frame latent. Only 6.5% of stall decisions have any candidate predicted below the threshold.
  - Candidates are similar: first-block action spread across the 16 candidates is ~40% of the spread over time.
  - Scoring the candidates against the previous subgoal instead of the stalled one changes the choice 74% of the time.
  - The executed plan's closest predicted block is in blocks 13–16 47% of the time, in blocks 1–4 21%.
- **Stall retry: no effect, option removed.** `PathPlanningAgent(retry_back=k)` (removed): after `retry_after` = 160 control steps on one subgoal, score candidates against the subgoal k earlier for `retry_steps` = 80 steps, then return. The subgoal index and its advance rule are unchanged; `select_mode` was 3 on retry decisions in its traces. It was first planned with a stall detector based on prediction shortfall (predicted subgoal distance 3 s ahead vs reached), but offline that detector is at chance (AUROC 0.46), so it uses a dwell timer. Once 160 steps are spent on a subgoal, 54% of dwells end in a 400+ stall.
  - 32-scene screen (two runs sharing the GPUs, vs 1.84): k = 1 → 2.00 (+0.16 ± 0.10; 6/24/2); k = 2 → 1.97 (+0.12 ± 0.10; 5/25/2; early advances 12% → 5%). Retry is 17–18% of decisions.
  - 100 val scenes, seed 0, alone, k = 1 (`runs/run_path_retry1_val100.sh` → `runs/trace-path-retry1-val100-s0`): **1.90 vs 1.86 (+0.04 ± 0.06; 14/77/9)**; vs baseline +0.37 ± 0.13. ≥2 boxes 60% → 66%, 4 boxes 10% → 7%. `agent_s` unchanged. The screen overstated it again.
  - **Official 300 × {0, 2, 3}** (`runs/run_retry1_300.sh` → `runs/official300/retry1-s*`, same command and settings as `trajmin-s*`; table in `runs/official300/compare-retry1.md`): **1.72** (1.75 / 1.69 / 1.73), vs the whole-path planner **+0.00 ± 0.02** (95% CI −0.04 to +0.04; 92 better / 704 same / 104 worse of 900), vs baseline +0.33 ± 0.04. `agent_s` 1.00×. No effect.
- **Subgoal threshold sweep for the whole-path planner** (`runs/run_tau_sweep_val100.sh` → `runs/trace-path-tau*-val100-s0`; 100 val scenes, seed 0, each alone; vs τ = 0.25, 1.86):
  - τ = 0.15: 1.77 (−0.09 ± 0.13);
  - τ = 0.2: 1.82 (−0.04 ± 0.12);
  - τ = 0.35: 1.73 (−0.13 ± 0.11);
  - τ = 0.5: 1.89 (+0.03 ± 0.12; 36/30/34).

  All within noise. A looser τ trades stalls for early advances: at 0.5, stall episodes fall 82% → 64%, final subgoal rises 11.2 → 14.6, and early advances rise 12% → 31%. τ = 0.5 (nominal best) went to the official benchmark: `runs/run_tau05_300.sh` → `runs/official300/tau05-s*`; table in `runs/official300/compare-tau05.md`. **1.70** (1.79 / 1.64 / 1.68) vs τ = 0.25 **−0.02 ± 0.05** (95% CI −0.11 to +0.07; 273/352/275). Keep τ = 0.25.
- **Warm start + whole path: the best colour-free planner.** It is `GoalPlanningAgent(path=True, warm=True)`, in `agent.py` and `colab.ipynb` as the assignment asks. `WarmPathPlanningAgent` (`warm_path_agent.py`, `--kind warmpath`, tests in `tests/test_warm_path_agent.py`) is the same class with both switches on by default. Either switch can be turned off for ablations; both off is the baseline.
  - Warm start: one extra candidate continues the previous plan. Its blocks not yet executed are kept clean (noise level 0), and the policy fills in only the new last block by diffusion-forcing inpainting. All candidates still come from the frozen policy, and the old plan wins only when it still scores best.
  - The benchmark runs used the same logic as experimental options on `PathPlanningAgent` (`warm`, `refine`; removed). With the real models on CPU over 6 decisions, the new class gives identical actions in all four switch settings, against `GoalPlanningAgent`, `PathPlanningAgent` and the old options.
  - When the switches moved into `GoalPlanningAgent` (2026-12-12), the baseline, path, warmpath (all three switch settings), reach and grasp planners gave identical actions before and after (same CPU check against commit `e4d8740`).
  - **100 val scenes**, seed 0, vs whole path (1.86; `runs/run_sampler_val100.sh`):
    - warm start: **2.28 (+0.42 ± 0.15; 47/26/27)**. It keeps the old plan in 54% of decisions; 4 boxes 10% → 22%, stall episodes 82% → 51%; `agent_s` 1.27×.
    - refinement (re-noise the 4 best candidates to t = 0.4 and denoise 3 policy variants of each): **1.67 (−0.19 ± 0.16)**. Removed.
    - warm + refine: stopped unfinished.
  - **Official 300 × {0, 2, 3}** (`runs/run_warm_300.sh` → `runs/official300/warm-s*`, then `PathPlanningAgent(warm=true)`; table in `runs/official300/compare-warm.md`): **2.14** (2.19 / 2.17 / 2.08). ≥1 85.2%, ≥2 70.1%, ≥3 40.9%, 4 18.1%, grasp 97.9%. vs baseline **+0.75 ± 0.06** (95% CI 0.64–0.86; 507/212/181); vs whole path alone **+0.42 ± 0.05** (95% CI 0.32–0.52; 417/256/227). **`agent_s` 1.33× baseline.** Above the colour-based reach planner (2.02) without colour.
  - **Ablation, official 300 × {0, 2, 3}** (warm start only via `--kind warmpath`, `path=false`: `runs/run_warmonly_300.sh` → `runs/official300/warmonly-s*`; full table in `runs/official300/compare-ablation.md`):
    - neither (baseline): 1.39;
    - warm only: **1.17** (1.16 / 1.21 / 1.14), **−0.22 ± 0.04** vs baseline (95% CI −0.29 to −0.15; 207/344/349); ≥3 boxes 6.4%, 4 boxes 0.8%; `agent_s` 1.37×;
    - path only: 1.72;
    - both: **2.14**.

    The changes interact: the warm start alone hurts, but on top of the whole-path score it adds +0.42. With the final-latent score, the old plan is judged only 8 s ahead, where the world model is most optimistic, so committing locks onto plans that look good at the end and don't do the work. The whole-path score is a sounder basis for keeping a plan.
  - **Analysis of the warm-start traces** (2026-12-12; `runs/trace-path-warm-val100-s0/analysis/` from `failure_analysis.py` and `deep_analysis.py`, which were also run on `runs/trace-traj-min-val100-s0`; three-way table in `runs/compare-warm-vs-base.json`). 100 val scenes, seed 0, values for baseline → whole path → whole path + warm:
    - Mean boxes 1.53 → 1.86 → 2.28. Levels reached: 2 boxes 48 → 60 → 74 episodes, 3 boxes 13 → 28 → 42, 4 boxes 2 → 10 → 22. First stack at step 351 → 328 → 292.
    - The gain is mostly grasping. Grasp failure rate 35% → 29% → 20%; attempts per placement 2.30 → 2.06 → 1.70. Lift given an attempt: short boxes 64% → 69% → 87%, tall boxes 48% → 66% → 68%. Lifts 188 → 230 → 273, placements 138 → 165 → 204.
    - Commitment: consecutive plans are now consistent. Plan change between decisions (same-time distance) 2.03 → 2.04 → 0.26; free-hand wrist reversals per block 31% → 28% → 21%. The old plan is kept in 54% of decisions, about equally with an empty hand (55%), touching a box (51%) or holding one (52%). Commitments are short: median 1.5 s, 90th percentile 4 s, longest 22 s. So it is steadier plans, not long open-loop runs.
    - World model: real 8-s improvement toward the subgoal (normalized) 0.12 → 0.20 → 0.38, against predicted 0.44 → 0.47 → 0.51. The plans it commits to are the ones whose predictions come true more often.
    - Remaining failures: drops (38 episodes labelled drop, 64 drop events, as for whole path). Tall boxes drop after half of their lifts (49%); short boxes only 8%. 58% of drops are released above stack height. Collapses 20 → 20 → 13 events. Idle episodes 39 → 29 → 28.
    - Stalls (400+ steps on a subgoal) 98 → 83 → 59 episodes, all with an empty hand. Downside: the subgoal index runs ahead of reality more (decisions ahead 9% → 13% → 25%; early advances 9% → 12% → 23%), and 38% of the remaining stalls are on a subgoal showing more boxes than are stacked, against 18% for whole path.
  - Why it works: stacking a box takes a reach–grasp–lift–place sequence of many seconds, but without the warm start the planner draws 16 new plans every 0.5 s and nothing carries over, so reaches are abandoned halfway. Committing to a plan until a better one appears lets them finish.
- **Summary of the colour-free work:** two changes helped: the whole-path score (official 1.72 vs 1.39) and the warm start on top of it (2.14), both in `WarmPathPlanningAgent`. Removed after failing, with results above:
  - lateness penalty: −0.59 on 32 scenes;
  - next-subgoal lookahead: −0.66 on 32 scenes;
  - near-path horizon: −0.84 to −0.91 on 32 scenes;
  - CEM: −0.56 on 32 scenes;
  - confirm before advancing: ±0 on 32 scenes;
  - 32 candidates: −0.02 on 100 scenes;
  - stall retry: +0.00 official;
  - subgoal threshold τ (0.15–0.5): within noise on 100 scenes; τ = 0.5 −0.02 official;
  - progress-first planner: −0.03 on 100 scenes;
  - policy-guided refinement: −0.19 on 100 scenes.

  32-scene screens overstated gains twice (+0.19 → −0.02; +0.16 → +0.04 → +0.00), so confirm any gain on 100 scenes before trusting it.
- **Still untested:** combining the warm start with the reach/grasp rules (colour).
- **GPU memory:** each evaluation worker needs about 1.2 GB per GPU. Two concurrent runs at 32 workers each ran out of memory; 24 each works.

