"""Goal-conditioned planner with two switchable changes to GoalPlanningAgent, for ablations.

path (whole-path score): run the candidate whose predicted latent comes closest to the active subgoal at
any of its blocks, min_t ||z_hat_t - g_m||^2, instead of at its last block only.

warm (warm start): add one candidate that continues the previously executed plan. The plan's blocks not yet
executed are kept unchanged and the policy fills in only the new last block, by diffusion-forcing inpainting
(the kept blocks are given as clean, noise level 0). Every candidate still comes from the frozen policy, and
the old plan is kept only when it still scores best, so the planner can commit to a reach or grasp instead of
replacing its plan at every decision.

path=False, warm=False reproduces GoalPlanningAgent. Uses only camera frames, subgoal images, the first frame
and the frozen models: no colour thresholds, simulator state or extra data.
"""
import numpy as np
import torch

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent


class WarmPathPlanningAgent(GoalPlanningAgent):
    """GoalPlanningAgent with a whole-path score (path) and a warm-started candidate (warm)."""

    def __init__(self, policy_path, device='cuda', path=True, warm=True, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.path, self.warm = path, warm
        self.plan = None

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.plan = None

    def select(self, frame, blocks, pred, goal):
        if not self.path or pred is None:
            return super().select(frame, blocks, pred, goal)
        return int((pred.float()-goal).square().sum(-1).min(1).values.argmin())

    @torch.no_grad()
    def step(self, frame):
        if not self.warm or self.candidates < 2:
            return super().step(frame)
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        z = self._encode(frame[None])[0]
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        goal = self.goals[self.goal_index(z)]
        if not self.queue:
            pctx = [self.history[0]]*(self.policy.cfg.context-len(self.history))+self.history
            ctx = torch.stack(pctx)[None]
            # One more fresh sample when there is no plan to continue yet: the same number of candidates
            # at every decision.
            fresh = self.candidates+int(self.plan is None)
            blocks = self.policy.sample(ctx.expand(fresh, -1, -1), self.generate, self.n_steps, self.lag,
                                        self.generator)
            if self.plan is not None:
                blocks = torch.cat([blocks, self.continue_plan(ctx, self.plan)])
            pred = self.rollout(blocks)
            self.last_distance = (pred[:, -1].float()-goal).square().sum(-1)
            best = self.select(frame, blocks, pred, goal)
            self.plan = blocks[best]
            raw = np.clip(blocks[best, :self.execute].cpu().numpy()*self.a_std+self.a_mean, -1, 1)
            self.queue = list(raw.reshape(-1, STRIDE, RAW_ACTION_DIM))
        block = self.queue.pop(0)
        self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        return block

    def continue_plan(self, ctx, plan):
        """plan (h, A) without its executed blocks, plus new last blocks from the policy: (1, h, A)."""
        new = torch.randn((self.execute, plan.size(-1)), device=self.device, generator=self.generator)
        x = torch.cat([plan[self.execute:], new])[None]
        t = torch.zeros(1, len(plan), device=self.device)
        t[:, -self.execute:] = 1
        return self.denoise(ctx, x, t)

    def denoise(self, ctx, x, t):
        """Euler-integrate the policy from per-block noise levels t (n, h) to 0 with step 1/n_steps, as
        policy.sample does. Blocks at noise level 0 are clean context and stay unchanged."""
        while (t > 0).any():
            t_next = (t-1/self.n_steps).clamp(min=0)
            x = x+(t_next-t)[..., None]*self.policy(ctx, x, t).float()
            t = t_next
        return x

    def rollout(self, blocks):
        """Predicted latents (n, generate, D) of candidate chunks (n, generate, A), as GoalPlanningAgent.step."""
        n = len(blocks)
        past = self.executed[len(self.executed)-len(self.frames)+1:] if len(self.frames) > 1 else []
        acts = torch.cat([torch.stack(past)[None].expand(n, -1, -1), blocks], 1) if past else blocks
        with self._autocast():
            return self.encoder.rollout(torch.stack(self.frames)[None].expand(n, -1, -1),
                                        self.encoder.action_encoder(acts), self.generate)
