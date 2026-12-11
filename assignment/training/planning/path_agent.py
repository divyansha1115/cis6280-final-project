"""Whole-path goal-conditioned planner: score each candidate by its closest predicted approach to the subgoal.

GoalPlanningAgent scores a candidate chunk only by its final predicted latent, 16 blocks (8 s) ahead, and
runs the chunk whose final latent is closest to the active subgoal. A chunk that passes through the
subgoal state part-way and then moves on scores badly, although only its first block is executed before
replanning, and the world model's predictions are least reliable at the far end of the chunk.

PathPlanningAgent changes only that score: it runs the chunk whose predicted latent comes closest to the
active subgoal at any of its blocks,

    cost(chunk) = min over t of ||z_hat_t - g_m||^2,    t = 1 .. generate.

Everything else is GoalPlanningAgent's: the same policy candidates, world-model rollouts, subgoal advance
rule and execution. The rollouts are the ones GoalPlanningAgent already computes, so planning time does not
change. It uses only camera frames, subgoal images, the first frame and the frozen models: no colour
thresholds, simulator state or extra data. This is the planning README's suggestion to "score the whole
predicted trajectory instead of only its last latent".
"""
from assignment.training.planning.agent import GoalPlanningAgent


class PathPlanningAgent(GoalPlanningAgent):
    """GoalPlanningAgent that runs the candidate whose predicted path comes closest to the active subgoal.

    path: False scores only the final predicted latent (reproduces GoalPlanningAgent, for ablations).
    horizon: if set, only the first `horizon` predicted blocks are scored (None: all of them).
    """

    def __init__(self, policy_path, device='cuda', path=True, horizon=None, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.path = path
        self.horizon = horizon

    def path_distance(self, pred, goal):
        """Closest squared latent distance to goal (D,) along each predicted path pred (n, T, D): (n,)."""
        if getattr(self, 'horizon', None):
            pred = pred[:, :self.horizon]
        return (pred.float()-goal).square().sum(-1).min(1).values

    def select(self, frame, blocks, pred, goal):
        if not self.path or pred is None:
            return super().select(frame, blocks, pred, goal)
        return int(self.path_distance(pred, goal).argmin())
