"""Grasp-aware planner: the grasp-precision mode on top of the reach planner."""
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'torch is not installed')
class GraspAgent(unittest.TestCase):
    def setUp(self):
        from assignment.training.planning import grasp_agent as ga
        from assignment.training.planning import reach_agent as ra
        self.ga, self.ra = ga, ra

    def _agent(self, dx, grasp=True):
        """Agent whose open hand is at grasp height, with a resting free box dx metres along +x."""
        agent = self.ga.GraspPlanningAgent.__new__(self.ga.GraspPlanningAgent)
        agent.reach, agent.reach_blocks, agent.reach_slack = True, 2, .01
        agent.grasp, agent.grasp_radius, agent.grasp_max_offset, agent.grasp_z = grasp, .08, .02, .012
        agent.a_mean, agent.a_std = np.zeros(125, np.float32), np.ones(125, np.float32)
        agent.targets = self.ra.START.copy()
        agent.targets[2] = .03+.012-self.ra.GRASP_POINT[2]         # grasp point at the box's grasp height
        hand = agent.targets[:3]+self.ra.GRASP_POINT
        agent.boxes = np.array([[hand[0]+dx, hand[1], .03]])
        return agent

    def _closing_chunks(self, x_speeds):
        """Normalized blocks (n, 2, 125): the wrist moves along +x at the given levels while the fingers
        close along CLOSE_DIR on every step."""
        blocks = torch.zeros(len(x_speeds), 2, 125)
        for i, s in enumerate(x_speeds):
            blocks[i].view(2, 5, 25)[:, :, 0] = s
            blocks[i].view(2, 5, 25)[:, :, 3:] = torch.tensor(2*self.ra.CLOSE_DIR, dtype=torch.float32)
        return blocks

    def test_grasp_mode_runs_the_candidate_that_closes_over_the_box_centre(self):
        agent = self._agent(.03)
        agent.last_distance = torch.tensor([0., 5., 9.])           # the world model prefers candidate 0
        self.assertEqual(agent.select(None, self._closing_chunks([0., .5, 1.]), torch.zeros(3), None), 1)
        self.assertEqual(agent.select_mode, 2)

    def test_grasp_mode_falls_back_to_reach_when_no_candidate_closes_on_the_box(self):
        agent = self._agent(.07)                                   # every candidate closes 7 cm or more away
        agent.last_distance = torch.tensor([9., 5., 0.])
        self.assertEqual(agent.select(None, self._closing_chunks([0., -1., -1.]), torch.zeros(3), None), 0)
        self.assertEqual(agent.select_mode, 1)

    def test_grasp_off_reproduces_the_reach_planner(self):
        agent = self._agent(.03, grasp=False)
        agent.last_distance = torch.tensor([0., 5., 9.])
        reach = self.ra.ReachPlanningAgent.__new__(self.ra.ReachPlanningAgent)
        reach.__dict__.update({k: v for k, v in agent.__dict__.items() if not k.startswith('grasp')})
        blocks = self._closing_chunks([0., .5, 1.])
        self.assertEqual(agent.select(None, blocks, torch.zeros(3), None),
                         reach.select(None, blocks, torch.zeros(3), None))

    def test_grasp_agent_adds_no_scripted_control(self):
        self.assertTrue(issubclass(self.ga.GraspPlanningAgent, self.ra.ReachPlanningAgent))
        self.assertFalse(hasattr(self.ga.GraspPlanningAgent, 'approach_block'))
        self.assertIs(self.ga.GraspPlanningAgent.act, self.ra.ReachPlanningAgent.act)
