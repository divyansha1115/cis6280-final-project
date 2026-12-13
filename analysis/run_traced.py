"""Run GoalPlanningAgent (any --config, e.g. {"path": true, "warm": true}) like planning/evaluate.py,
but save a full trace per episode.

Analysis only: the agent's behaviour is unchanged (same episode loop, seeding and actions as
evaluate.py). Privileged simulator state is recorded for offline failure labelling and is never
shown to the agent.

Each episode writes <out>/ep-<scene>-s<sample_seed>.npz with:
  frames        (B, 128, 256, 3) uint8   frame given to the agent at each decision (B = 359)
  z             (B, 192) f16             encoded latent of that frame
  goal_index    (B,) int16               active subgoal index after the threshold rule
  goal_dist     (B,) f32                 ||z - g_active||^2
  goals         (M, 192) f16, gap (M,)   subgoal latents and ||g_m - g_{m-1}||^2
  cand_dist     (B, K) f32               predicted-final-latent distance to the subgoal, per candidate
  cand_actions  (B, K, 8, 125) f16       first 8 raw action blocks of every candidate (K = 1 without planning)
  best          (B,) int16               chosen candidate
  pred_final    (B, K, 192) f16          predicted final latent of every candidate
  pred_best     (B, H, 192) f16          predicted latent after each block of the chosen candidate
  actions       (T, 25) f32              executed raw actions
  placed        (T,) int8                info['placed'] after each control step
  truth_<key>   (T+1, ...)               privileged simulator history (object poses, contacts, support)
  sub_steps     (M,) int32               control step of each subgoal in the scripted reference run
  pred_all      (B, K, H, 192) f16       only with --save-paths: predicted latents of every candidate
plus <out>/summary.json in the evaluate.py report format (same per-episode fields).

--device cpu runs without the GPUs: the models run on CPU and MuJoCo renders through Mesa's software
EGL (llvmpipe). The agent and the episode loop are unchanged, but the random draws (CPU generator)
and floating point differ from a GPU run, so episodes don't match GPU traces of the same scenes.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from assignment.training.planning import evaluate as ev  # noqa: E402

_agent = {}
_opts = dict(device='cuda', save_paths=False)
CPU_ENV = dict(MUJOCO_GL='egl', EGL_PLATFORM='surfaceless', CUDA_VISIBLE_DEVICES='',
               __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json')


def init_cpu_worker(threads, save_paths):
    import os
    os.environ.update(CPU_ENV)
    os.environ.pop('MUJOCO_EGL_DEVICE_ID', None)
    import torch
    torch.set_num_threads(threads)
    _opts.update(device='cpu', save_paths=save_paths)


def init_gpu_worker(counter, gpus, save_paths):
    ev.init_worker(counter, gpus)
    _opts.update(save_paths=save_paths)


def tracing_agent_class():
    """GoalPlanningAgent subclass that records each decision without changing it: step() is the
    planner's own. The candidate chunks and their predicted latents are read off the agent's calls to
    the world model (action encoder input and rollout output); the chosen candidate is the one equal
    to the plan step() keeps."""
    import torch
    from assignment.training.planning.agent import GoalPlanningAgent

    def raw(blocks, agent):
        return np.clip(blocks[:, :8].float().cpu().numpy()*agent.a_std+agent.a_mean, -1, 1)

    class Tracing(GoalPlanningAgent):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._rec = {}
            rollout = self.encoder.rollout

            def record_actions(module, inputs):   # inputs[0]: (n, past + generate, 125) normalised blocks
                self._rec['blocks'] = inputs[0][:, -self.generate:]

            def record_rollout(*args, **kwargs):
                pred = rollout(*args, **kwargs)
                self._rec['pred'] = pred
                return pred

            self.encoder.action_encoder.register_forward_pre_hook(record_actions)
            self.encoder.rollout = record_rollout

        def reset(self, goal_frames=None, init_frame=None, seed=None):
            super().reset(goal_frames, init_frame, seed)
            self.trace, self._rec = [], {}

        @torch.no_grad()
        def step(self, frame):
            self._rec, plan = {}, self.plan
            block = super().step(frame)
            rec = {}
            if self.plan is not plan:   # a new decision was made at this step
                if 'pred' in self._rec:
                    blocks, pred = self._rec['blocks'], self._rec['pred']
                    best = next(i for i in range(len(blocks)) if torch.equal(blocks[i], self.plan))
                    rec = dict(best=best, cand_actions=raw(blocks, self),
                               cand_dist=self.last_distance.cpu().numpy(),
                               pred_final=pred[:, -1].half().cpu().numpy(),
                               pred_best=pred[best].half().cpu().numpy())
                    if _opts['save_paths']:
                        rec.update(pred_all=pred.half().cpu().numpy())
                else:                   # one candidate: the policy alone, no world model rollout
                    rec = dict(best=0, cand_actions=raw(self.plan[None], self))
            z = self.frames[-1]
            goal = self.goals[self.index]
            self.trace.append(dict(z=z.half().cpu().numpy(), goal_index=self.index,
                                   goal_dist=float((z-goal).square().sum()), **rec))
            return block

    return Tracing


def get_agent(checkpoint, world_model, config):
    key = json.dumps([checkpoint, world_model, config], sort_keys=True)
    if key not in _agent:
        _agent.clear()
        _agent[key] = tracing_agent_class()(checkpoint, _opts['device'], world_model=world_model, **config)
    return _agent[key]


def run_episode(job):
    checkpoint, world_model, config, seed, task_kwargs, resolution, goals, sample_seed, out = job
    from assignment.training.data.cache import STRIDE
    from assignment.training.data.signals import row_hand_parts, row_lifted
    from assignment.training.data.task import StackTaskEnv, TaskConfig
    agent = get_agent(checkpoint, world_model, config)
    episode_seed = seed + 1_000_000*sample_seed
    goal_frames, init_frame = ev.scene_goal_frames(goals, seed)
    agent.reset(goal_frames, init_frame, episode_seed)
    task = TaskConfig(**task_kwargs)
    env = StackTaskEnv(task, seed)
    env.reset(('init', seed))
    env.env.resolution = resolution
    history = [{k: np.copy(v) for k, v in env.env.history[-1].items()}]  # env keeps only 31 rows
    max_placed, first_placement, ground, info, success = 0, None, 0, {}, False
    touched = lifted = 0
    stage_steps, frames, actions, placed = [], [], [], []
    start, agent_s = time.time(), 0.
    for step in range(task.horizon):
        if step % STRIDE == 0:
            frame = np.concatenate(list(env.env.render()), axis=1)
            t0 = time.time()
            block = agent.step(frame)
            agent_s += time.time()-t0
            frames.append(frame)
        action = block[step % STRIDE]
        _, _, terminated, truncated, info = env.step(action)
        actions.append(action)
        placed.append(info['placed'])
        while len(stage_steps) < info['placed']:
            stage_steps.append(step+1)
        ground += info['ground']
        row = env.env.history[-1]
        history.append({k: np.copy(v) for k, v in row.items()})
        touched += bool((row_hand_parts(row)[0] >= 2).any())
        lifted += bool((row_lifted(row) & ~env.members).any())
        if info['placed'] > max_placed and first_placement is None:
            first_placement = step+1
        max_placed = max(max_placed, info['placed'])
        if terminated or truncated:
            success = bool(info['success'])
            break
    goal_xy, half = np.asarray(env.goal), float(env.half)
    env.close()

    tr = agent.trace
    arrays = dict(
        frames=np.stack(frames), z=np.stack([r['z'] for r in tr]),
        goal_index=np.array([r['goal_index'] for r in tr], np.int16),
        goal_dist=np.array([r['goal_dist'] for r in tr], np.float32),
        goals=agent.goals.half().cpu().numpy(), gap=agent.gap.float().cpu().numpy(),
        best=np.array([r.get('best', -1) for r in tr], np.int16),
        plan_block=np.array([b for b, r in enumerate(tr) if 'cand_actions' in r], np.int16),
        cand_actions=np.stack([r['cand_actions'] for r in tr if 'cand_actions' in r]).astype(np.float16),
        actions=np.asarray(actions, np.float32), placed=np.asarray(placed, np.int8),
        goal_xy=goal_xy, half_width=np.float32(half),
        sub_steps=ev._goals['data']['sub_steps'][ev._goals['row'][seed], :len(goal_frames)].astype(np.int32))
    if any('cand_dist' in r for r in tr):
        arrays.update(cand_dist=np.stack([r['cand_dist'] for r in tr if 'cand_dist' in r]),
                      pred_final=np.stack([r['pred_final'] for r in tr if 'cand_dist' in r]),
                      pred_best=np.stack([r['pred_best'] for r in tr if 'cand_dist' in r]))
    if any('pred_all' in r for r in tr):
        arrays.update(pred_all=np.stack([r['pred_all'] for r in tr if 'cand_dist' in r]))
    for key in history[0]:
        arrays['truth_'+key] = np.stack([h[key] for h in history])
    path = Path(out)/f'ep-{seed}-s{sample_seed}.npz'
    np.savez_compressed(path, **arrays)
    return dict(scene_seed=seed, success=success, steps=step+1, max_placed=int(max_placed),
                goal_index=agent.index, goals=len(goal_frames), final_count=int(info.get('count', 0)),
                first_placement_step=first_placement, ground_falls=int(ground), grasp_steps=int(touched),
                lifted_steps=int(lifted), stage_steps=stage_steps, agent_s=round(agent_s, 1),
                seconds=round(time.time()-start, 1), trace=path.name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('--world-model', type=Path, required=True)
    p.add_argument('--goals', type=Path, required=True)
    p.add_argument('--config', default='{"candidates":16,"generate":16,"execute":1,"tau":0.25}',
                   help='GoalPlanningAgent kwargs; add "path": true, "warm": true for our planner')
    p.add_argument('--split', default='val')
    p.add_argument('--start-seed', type=int, default=100000)
    p.add_argument('--scenes', type=int, default=100)
    p.add_argument('--target-count', type=int, default=4)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--sample-seed', type=int, default=0)
    p.add_argument('--gpus', default='0,1')
    p.add_argument('--workers', type=int, default=48)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--threads', type=int, default=4, help='torch threads per worker with --device cpu')
    p.add_argument('--save-paths', action='store_true', help='also save every candidate\'s predicted latents')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()

    from assignment.training.data.signals import scene_split
    seeds, seed = [], args.start_seed
    while len(seeds) < args.scenes:
        if scene_split(seed) == args.split:
            seeds.append(seed)
        seed += 1
    config = json.loads(args.config)
    task = dict(target_count=args.target_count, horizon=args.horizon, terminate_on_ground=False)
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context('spawn')
    jobs = [(str(args.checkpoint), str(args.world_model), config, s, task, args.resolution, str(args.goals),
             args.sample_seed, str(args.out)) for s in seeds]
    if args.device == 'cpu':
        init, initargs = init_cpu_worker, (args.threads, args.save_paths)
    else:
        init, initargs = init_gpu_worker, (ctx.Value('i', 0), [int(g) for g in args.gpus.split(',')], args.save_paths)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=init, initargs=initargs) as pool:
        results = list(pool.map(run_episode, jobs))
    summary = ev.summarize(results, args.target_count)
    summary['mean_max_placed'] = float(np.mean([r['max_placed'] for r in results]))
    summary['mean_agent_s'] = float(np.mean([r['agent_s'] for r in results]))
    report = dict(code=ev.code_version(), kind='goal-traced', device=args.device, policy=str(args.checkpoint),
                  world_model=str(args.world_model), config=config, split=args.split, goals=str(args.goals),
                  sample_seed=args.sample_seed, seeds=[seeds[0], seeds[-1]], task=task, summary=summary,
                  wall_s=round(time.time()-t0, 1), command=' '.join(sys.argv), episodes=results)
    (args.out/'summary.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(dict(**summary, wall_s=report['wall_s'])), flush=True)


if __name__ == '__main__':
    main()
