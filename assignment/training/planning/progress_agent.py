"""Progress-first goal-conditioned planner: task progress, then the hand rules, then the latent distance.

The latent subgoal distance is about 95% hand pose, so it rewards copying the reference run's hand
rather than making progress. ProgressPlanningAgent orders its criteria instead:

  1. progress: a linear meter reads (held, stacked) off each candidate's predicted final latent, scored
     as stacked + 0.5 * held. When the best candidate's predicted score beats the current frame's by
     at least `progress_margin`, only candidates within `progress_slack` of the best stay in the running.
  2. hand: among those, GraspPlanningAgent's grasp rule, then ReachPlanningAgent's reach rule.
  3. world model: the latent subgoal distance breaks the remaining ties, as in GoalPlanningAgent.

When no candidate is predicted to make progress it chooses exactly like GraspPlanningAgent.

The meter (progress_meter.npz) is fitted by analysis/fit_progress_meter.py on traces of training-split
scenes with camera-only labels (box detector + commanded hand); no simulator state, no validation
scenes. Selection only: every executed action is a policy candidate.
"""
from pathlib import Path

import numpy as np

from assignment.training.planning.grasp_agent import GraspPlanningAgent

METER = Path(__file__).with_name('progress_meter.npz')
HELD_WEIGHT = .5        # a held box is worth half a stacked one


class ProgressPlanningAgent(GraspPlanningAgent):
    """GraspPlanningAgent that first keeps only the candidates the world model predicts make progress.

    progress: False turns the progress filter off (reproduces GraspPlanningAgent, for ablations).
    progress_margin: predicted score gain over the current frame needed for the filter to apply.
    progress_slack: candidates within this much of the best predicted score stay in the running.
    """

    def __init__(self, policy_path, device='cuda', progress=True, progress_margin=.3, progress_slack=.15,
                 meter=None, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.progress, self.progress_margin, self.progress_slack = progress, progress_margin, progress_slack
        with np.load(meter or METER) as m:
            self.meter = {k: m[k] for k in m.files}

    def progress_score(self, z):
        """Score stacked + HELD_WEIGHT * held read off latents z (..., D) as a numpy array."""
        m = self.meter
        y = ((np.asarray(z, np.float32)-m['mean'])/m['std'])@m['weight']+m['bias']
        return y[..., 1]+HELD_WEIGHT*y[..., 0]

    def progress_mask(self, pred):
        """Boolean mask of candidates kept by the progress filter, or None when it does not apply."""
        if not self.progress or pred is None:
            return None
        score = self.progress_score(pred[:, -1].float().cpu().numpy())
        now = self.progress_score(self.frames[-1].float().cpu().numpy())
        if score.max()-now < self.progress_margin:
            return None
        mask = score >= score.max()-self.progress_slack
        return None if mask.all() else mask

    def select(self, frame, blocks, pred, goal):
        mask = self.progress_mask(pred)
        if mask is None:
            return super().select(frame, blocks, pred, goal)
        self.chosen_reach, self.select_mode = np.inf, 3
        raw = self.raw_chunks(blocks)
        if self.grasp:
            offset = self.grasp_offset(raw)
            if offset is not None:
                offset = np.where(mask, offset, np.inf)
                if offset.min() <= self.grasp_max_offset:
                    return self._tied_best(offset, pred)
        if self.reach and self.hand_empty():
            dist = self.reach_distance(raw)
            if dist is not None:
                return self._tied_best(np.where(mask, dist, np.inf), pred)
        latent = self.last_distance.cpu().numpy()
        return int(np.flatnonzero(mask)[np.argmin(latent[mask])])
