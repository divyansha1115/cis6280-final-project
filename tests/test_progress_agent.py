"""Progress-first planner: the progress filter on top of the grasp planner."""
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'torch is not installed')
class ProgressAgent(unittest.TestCase):
    def setUp(self):
        from assignment.training.planning import progress_agent as pa
        from assignment.training.planning import reach_agent as ra
        self.pa, self.ra = pa, ra

    def _agent(self, progress=True):
        """Agent with an empty hand, no boxes in view and an identity-like meter on latent dims 0 (held)
        and 1 (stacked)."""
        agent = self.pa.ProgressPlanningAgent.__new__(self.pa.ProgressPlanningAgent)
        agent.reach, agent.reach_blocks, agent.reach_slack = True, 2, .01
        agent.grasp, agent.grasp_radius, agent.grasp_max_offset, agent.grasp_z = True, .08, .02, .012
        agent.progress, agent.progress_margin, agent.progress_slack = progress, .3, .15
        weight = np.zeros((4, 2), np.float32)
        weight[0, 0] = weight[1, 1] = 1
        agent.meter = dict(mean=np.zeros(4, np.float32), std=np.ones(4, np.float32), weight=weight,
                           bias=np.zeros(2, np.float32))
        agent.a_mean, agent.a_std = np.zeros(125, np.float32), np.ones(125, np.float32)
        agent.targets = self.ra.START.copy()
        agent.boxes = np.zeros((0, 3))
        agent.frames = [torch.zeros(4)]
        return agent

    def _pred(self, finals):
        """Predicted latents (n, 2, 4) whose final step has the given (held, stacked) per candidate."""
        pred = torch.zeros(len(finals), 2, 4)
        pred[:, -1, :2] = torch.tensor(finals, dtype=torch.float32)
        return pred

    def test_keeps_only_candidates_predicted_to_make_progress(self):
        agent = self._agent()
        agent.last_distance = torch.tensor([0., 1., 2., 3.])          # world model prefers candidate 0
        pred = self._pred([[0, 0], [1, 0], [0, 1], [1, 1]])            # scores 0, .5, 1, 1.5
        self.assertEqual(agent.select(None, torch.zeros(4, 2, 125), pred, None), 3)
        self.assertEqual(agent.select_mode, 3)

    def test_world_model_breaks_ties_among_kept_candidates(self):
        agent = self._agent()
        agent.last_distance = torch.tensor([0., 5., 1., 3.])
        pred = self._pred([[0, 0], [0, 1], [0, 1], [0, 0]])
        self.assertEqual(agent.select(None, torch.zeros(4, 2, 125), pred, None), 2)

    def test_falls_back_to_the_world_model_when_no_candidate_makes_progress(self):
        agent = self._agent()
        agent.last_distance = torch.tensor([3., 0., 2., 1.])
        pred = self._pred([[0, 0], [.1, 0], [0, .2], [0, 0]])          # best gain .2 < margin .3
        self.assertEqual(agent.select(None, torch.zeros(4, 2, 125), pred, None), 1)
        self.assertEqual(agent.select_mode, 0)

    def test_progress_false_reproduces_the_grasp_planner(self):
        agent = self._agent(progress=False)
        agent.last_distance = torch.tensor([0., 1., 2., 3.])
        pred = self._pred([[0, 0], [1, 0], [0, 1], [1, 1]])
        self.assertEqual(agent.select(None, torch.zeros(4, 2, 125), pred, None), 0)


if __name__ == '__main__':
    unittest.main()
