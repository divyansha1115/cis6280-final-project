"""Best colour-free planner: GoalPlanningAgent with both switches on, the whole-path score and the warm start.

path: run the candidate whose predicted path comes closest to the active subgoal, min_t ||z_hat_t - g_m||^2.
warm: add one candidate that continues the previously executed plan; its blocks not yet executed are kept and
      the policy fills in only the new last block. The old plan is kept only while it still scores best, so
      the planner can finish a reach or grasp instead of replacing its plan at every decision.

Both switches live in GoalPlanningAgent (assignment/training/planning/agent.py and colab.ipynb); this class
only turns them on, and either can be turned off for ablations. Uses only camera frames, subgoal images, the
first frame and the frozen models: no colour thresholds, simulator state or extra data.
"""
from assignment.training.planning.agent import GoalPlanningAgent


class WarmPathPlanningAgent(GoalPlanningAgent):
    """GoalPlanningAgent with the whole-path score and the warm start on by default."""

    def __init__(self, policy_path, device='cuda', path=True, warm=True, **kwargs):
        super().__init__(policy_path, device, path=path, warm=warm, **kwargs)
