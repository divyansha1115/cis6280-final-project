"""Run GoalPlanningAgent (any --config) like planning/evaluate.py, but save a full trace per episode.

Analysis only: the agent's behaviour is unchanged (same episode loop, seeding and actions as
evaluate.py). Privileged simulator state is recorded for offline failure labelling and is never
shown to the agent.

Each episode writes <out>/ep-<scene>-s<sample_seed>.npz with:
  frames        (B, 128, 256, 3) uint8   frame given to the agent at each decision (B = 359)
  z             (B, 192) f16             encoded latent of that frame
  goal_index    (B,) int16               active subgoal index after the advance rules
  advance_reason (B,) int8               index into GoalPlanningAgent.ADVANCE_REASONS for this decision
  goal_dist     (B,) f32                 ||z - g_active||^2
  goals         (M, 192) f16, gap (M,)   subgoal latents and ||g_m - g_{m-1}||^2
  cand_dist     (B, K) f32               predicted-final-latent distance to the subgoal, per candidate
  best          (B,) int16               chosen candidate
  pred_final    (B, K, 192) f16          predicted final latent of every candidate
  pred_best     (B, H, 192) f16          predicted latent after each block of the chosen candidate
  actions       (T, 25) f32              executed raw actions
  placed        (T,) int8                info['placed'] after each control step
  truth_<key>   (T+1, ...)               privileged simulator history (object poses, contacts, support)
  sub_steps     (M,) int32               control step of each subgoal in the scripted reference run
plus <out>/summary.json in the evaluate.py report format (same per-episode fields).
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


def tracing_agent_class():
    import torch
    from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
    from assignment.training.planning.agent import GoalPlanningAgent

    class TracingGoalAgent(GoalPlanningAgent):
        """GoalPlanningAgent.step, copied verbatim, with its intermediate values recorded."""

        def reset(self, goal_frames=None, init_frame=None, seed=None):
            super().reset(goal_frames, init_frame, seed)
            self.trace = []

        @torch.no_grad()
        def step(self, frame):
            z = self._encode(frame[None])[0]
            ctx = self.encoder.cfg.context
            self.frames = (self.frames+[z])[-ctx:]
            self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
            goal = self.goals[self.goal_index(z)]
            rec = dict(z=z.half().cpu().numpy(), goal_index=self.index,
                       reason=self.ADVANCE_REASONS.index(self.last_reason),
                       goal_dist=float((z-goal).square().sum()))
            if not self.queue:
                pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
                n = self.candidates
                blocks = self.policy.sample(torch.stack(pctx)[None].expand(n, -1, -1), self.generate,
                                            self.n_steps, self.lag, self.generator)
                best = 0
                if n > 1:
                    past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
                    acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
                    with self._autocast():
                        pred = self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                                    self.encoder.action_encoder(acts), self.generate)
                    self.last_distance = (pred[:, -1].float()-goal).square().sum(-1)
                    best = int(self.last_distance.argmin())
                    rec.update(cand_dist=self.last_distance.cpu().numpy(),
                               pred_final=pred[:, -1].half().cpu().numpy(),
                               pred_best=pred[best].half().cpu().numpy())
                rec['best'] = best
                raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
                self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
            block = self.queue.pop(0)
            self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
            self.trace.append(rec)
            return block

    return TracingGoalAgent


def get_agent(checkpoint, world_model, config):
    key = json.dumps([checkpoint, world_model, config], sort_keys=True)
    if key not in _agent:
        _agent.clear()
        _agent[key] = tracing_agent_class()(checkpoint, 'cuda', world_model=world_model, **config)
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
        best=np.array([r['best'] for r in tr], np.int16),
        advance_reason=np.array([r['reason'] for r in tr], np.int8),
        actions=np.asarray(actions, np.float32), placed=np.asarray(placed, np.int8),
        goal_xy=goal_xy, half_width=np.float32(half),
        sub_steps=ev._goals['data']['sub_steps'][ev._goals['row'][seed], :len(goal_frames)].astype(np.int32))
    if 'cand_dist' in tr[0]:
        arrays.update(cand_dist=np.stack([r['cand_dist'] for r in tr]),
                      pred_final=np.stack([r['pred_final'] for r in tr]),
                      pred_best=np.stack([r['pred_best'] for r in tr]))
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
    p.add_argument('--config', default='{"candidates":16,"generate":16,"execute":1,"tau":0.25}')
    p.add_argument('--split', default='val')
    p.add_argument('--start-seed', type=int, default=100000)
    p.add_argument('--scenes', type=int, default=100)
    p.add_argument('--target-count', type=int, default=4)
    p.add_argument('--horizon', type=int, default=1795)
    p.add_argument('--resolution', type=int, default=128)
    p.add_argument('--sample-seed', type=int, default=0)
    p.add_argument('--gpus', default='0,1')
    p.add_argument('--workers', type=int, default=48)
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
    gpus = [int(g) for g in args.gpus.split(',')]
    jobs = [(str(args.checkpoint), str(args.world_model), config, s, task, args.resolution, str(args.goals),
             args.sample_seed, str(args.out)) for s in seeds]
    t0 = time.time()
    with ProcessPoolExecutor(args.workers, mp_context=ctx, initializer=ev.init_worker,
                             initargs=(ctx.Value('i', 0), gpus)) as pool:
        results = list(pool.map(run_episode, jobs))
    summary = ev.summarize(results, args.target_count)
    summary['mean_max_placed'] = float(np.mean([r['max_placed'] for r in results]))
    summary['mean_agent_s'] = float(np.mean([r['agent_s'] for r in results]))
    report = dict(code=ev.code_version(), kind='goal-traced', policy=str(args.checkpoint),
                  world_model=str(args.world_model), config=config, split=args.split, goals=str(args.goals),
                  sample_seed=args.sample_seed, seeds=[seeds[0], seeds[-1]], task=task, summary=summary,
                  wall_s=round(time.time()-t0, 1), command=' '.join(sys.argv), episodes=results)
    (args.out/'summary.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(dict(**summary, wall_s=report['wall_s'])), flush=True)


if __name__ == '__main__':
    main()
