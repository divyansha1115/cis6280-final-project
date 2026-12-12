"""Whole-path goal-conditioned planner: GoalPlanningAgent with its `path` switch on.

GoalPlanningAgent scores a candidate chunk only by its final predicted latent, 16 blocks (8 s) ahead. A chunk
that passes through the subgoal state part-way and then moves on scores badly, although only its first block
is executed before replanning, and the world model's predictions are least reliable at the far end.
With `path`, it runs the chunk whose predicted latent comes closest to the active subgoal at any block,

    cost(chunk) = min over t of ||z_hat_t - g_m||^2,    t = 1 .. generate.

The rollouts are the ones the baseline already computes, so planning time does not change. This is the
planning README's suggestion to "score the whole predicted trajectory instead of only its last latent".
"""
from assignment.training.planning.agent import GoalPlanningAgent


class PathPlanningAgent(GoalPlanningAgent):
    """GoalPlanningAgent with the whole-path score (path=True); path=False is the baseline."""

    def __init__(self, policy_path, device='cuda', path=True, **kwargs):
        super().__init__(policy_path, device, path=path, **kwargs)
