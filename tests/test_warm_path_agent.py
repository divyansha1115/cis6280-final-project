"""Planner with a whole-path score (path) and a warm-started candidate (warm), each switchable."""
import unittest
from unittest import mock

try:
    import torch
except ImportError:
    torch = None


def bare_agent(path=True, warm=True, target=None):
    """Agent without models. With target, the policy returns the exact flow-matching velocity toward target
    (x_t = (1-t) a + t eps, so v = eps - a), and denoising must land on target."""
    from assignment.training.planning.warm_path_agent import WarmPathPlanningAgent
    agent = WarmPathPlanningAgent.__new__(WarmPathPlanningAgent)
    agent.path, agent.warm, agent.plan = path, warm, None
    agent.n_steps, agent.execute, agent.device = 10, 1, 'cpu'
    agent.generator = torch.Generator().manual_seed(0)
    if target is not None:
        def policy(ctx, x, t):
            t = t[..., None]
            eps = (x-(1-t)*target)/t.clamp(min=1e-6)
            return torch.where(t > 0, eps-target, torch.zeros_like(x))
        agent.policy = policy
    return agent


@unittest.skipIf(torch is None, 'torch is not installed')
class WarmPathAgent(unittest.TestCase):
    goal = None

    def setUp(self):
        self.goal = torch.tensor([10., 0.])
        # candidate 0 passes through the subgoal at its first block and moves away; candidate 1 ends nearer
        self.pred = torch.tensor([[[10., 0.], [0., 0.]], [[5., 0.], [5., 0.]]])

    def choose(self, path):
        agent = bare_agent(path=path)
        agent.last_distance = (self.pred[:, -1]-self.goal).square().sum(-1)   # as GoalPlanningAgent.step sets it
        return agent.select(None, None, self.pred, self.goal)

    def test_path_scores_the_closest_point_of_each_predicted_path(self):
        self.assertEqual(self.choose(path=True), 0)

    def test_path_off_scores_the_last_predicted_latent_as_the_baseline(self):
        self.assertEqual(self.choose(path=False), 1)

    def test_single_candidate_runs_it(self):
        self.assertEqual(bare_agent().select(None, None, None, self.goal), 0)

    def test_warm_off_uses_the_baseline_step(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        agent = bare_agent(warm=False)
        with mock.patch.object(GoalPlanningAgent, 'step', return_value='baseline step') as step:
            self.assertEqual(agent.step('frame'), 'baseline step')
        step.assert_called_once_with('frame')

    def test_denoise_lands_on_the_policy_target_and_keeps_clean_blocks(self):
        target = torch.randn(1, 4, 3)
        agent = bare_agent(target=target)
        x = torch.randn(1, 4, 3)
        out = agent.denoise(None, x.clone(), torch.tensor([[0., 0., 1., .4]]))
        self.assertTrue(torch.equal(out[:, :2], x[:, :2]))
        self.assertTrue(torch.allclose(out[:, 2:], target[:, 2:], atol=1e-5))

    def test_continue_plan_keeps_the_unexecuted_blocks_and_adds_a_policy_block(self):
        plan = torch.randn(4, 3)
        target = torch.cat([plan[1:], torch.randn(1, 3)])[None]
        out = bare_agent(target=target).continue_plan(None, plan)
        self.assertEqual(tuple(out.shape), (1, 4, 3))
        self.assertTrue(torch.equal(out[0, :3], plan[1:]))
        self.assertTrue(torch.allclose(out[0, 3], target[0, 3], atol=1e-5))

    def test_both_on_by_default(self):
        import inspect
        from assignment.training.planning.warm_path_agent import WarmPathPlanningAgent
        params = inspect.signature(WarmPathPlanningAgent.__init__).parameters
        self.assertTrue(params['path'].default)
        self.assertTrue(params['warm'].default)

    def test_registered_as_kind_warmpath(self):
        from assignment.training.planning import evaluate
        from assignment.training.planning.warm_path_agent import WarmPathPlanningAgent
        self.assertIs(evaluate.agent_class('warmpath'), WarmPathPlanningAgent)


if __name__ == '__main__':
    unittest.main()
