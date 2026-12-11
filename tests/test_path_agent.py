"""Whole-path planner: candidates are scored by their closest predicted approach to the subgoal."""
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'torch is not installed')
class PathAgent(unittest.TestCase):
    def _choose(self, pred, goal, path=True, horizon=None):
        from assignment.training.planning.path_agent import PathPlanningAgent
        agent = PathPlanningAgent.__new__(PathPlanningAgent)
        agent.path = path
        agent.horizon = horizon
        agent.last_distance = (pred[:, -1]-goal).square().sum(-1)   # what GoalPlanningAgent.step computes
        return agent.select(None, None, pred, goal)

    def test_prefers_the_candidate_that_passes_through_the_subgoal(self):
        goal = torch.tensor([10., 0.])
        # candidate 0 reaches the subgoal at the first block and moves away; candidate 1 ends nearer
        pred = torch.tensor([[[10., 0.], [0., 0.]], [[5., 0.], [5., 0.]]])
        self.assertEqual(self._choose(pred, goal), 0)

    def test_path_false_reproduces_the_baseline_final_latent_score(self):
        goal = torch.tensor([10., 0.])
        pred = torch.tensor([[[10., 0.], [0., 0.]], [[5., 0.], [5., 0.]]])
        self.assertEqual(self._choose(pred, goal, path=False), 1)

    def test_same_choice_as_the_baseline_when_paths_only_approach(self):
        goal = torch.tensor([10., 0.])
        # both candidates move monotonically toward the subgoal: closest point = last point
        pred = torch.tensor([[[2., 0.], [6., 0.]], [[3., 0.], [8., 0.]]])
        self.assertEqual(self._choose(pred, goal), self._choose(pred, goal, path=False))

    def test_horizon_ignores_blocks_past_it(self):
        goal = torch.tensor([10., 0.])
        # candidate 0 reaches the subgoal only at the second block; candidate 1 is nearer at the first
        pred = torch.tensor([[[0., 0.], [10., 0.]], [[5., 0.], [5., 0.]]])
        self.assertEqual(self._choose(pred, goal), 0)
        self.assertEqual(self._choose(pred, goal, horizon=1), 1)

    def test_falls_back_to_the_baseline_with_a_single_candidate(self):
        from assignment.training.planning.path_agent import PathPlanningAgent
        agent = PathPlanningAgent.__new__(PathPlanningAgent)
        agent.path = True
        self.assertEqual(agent.select(None, None, None, torch.zeros(2)), 0)

    def test_registered_as_kind_path(self):
        from assignment.training.planning import evaluate
        from assignment.training.planning.path_agent import PathPlanningAgent
        self.assertIs(evaluate.agent_class('path'), PathPlanningAgent)
        self.assertIn('path', evaluate.GOAL_KINDS)
        self.assertNotIn('df', evaluate.GOAL_KINDS)


if __name__ == '__main__':
    unittest.main()
