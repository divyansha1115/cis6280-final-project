"""Reach-aware planner: camera geometry, box detection, hand replay, selection rule, scripted approach."""
import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'torch is not installed')
class ReachAgent(unittest.TestCase):
    def setUp(self):
        from assignment.training.planning import reach_agent as ra
        self.ra = ra

    def test_pixel_rays_pass_through_the_projected_point(self):
        rng = np.random.default_rng(0)
        for cam in self.ra.CAMERAS:
            for _ in range(20):
                p = np.r_[rng.uniform(-.3, .4), rng.uniform(-.3, .3), rng.uniform(0, .2)]
                o, d = self.ra.pixel_ray(self.ra.project(p, cam), cam)
                self.assertLess(np.linalg.norm(np.cross(p-o, d)), 1e-9)

    def _frame_with_box(self, centre, rgb=(240, 120, 30)):
        frame = np.full((128, 256, 3), 30, np.uint8)
        for v, cam in enumerate(self.ra.CAMERAS):
            u, r = np.round(self.ra.project(centre, cam)).astype(int)
            frame[r-3:r+4, v*128+u-3:v*128+u+4] = rgb
        return frame

    def test_detection_triangulates_a_box_seen_in_both_views(self):
        centre = np.array([-.05, .12, .04])
        boxes = self.ra.detect_boxes(self._frame_with_box(centre))
        self.assertEqual(len(boxes), 1)
        self.assertLess(np.linalg.norm(boxes[0]-centre), .01)

    def test_free_boxes_exclude_the_goal_zone_and_raised_boxes(self):
        boxes = np.array([[-.05, .12, .03], [.16, 0., .03], [-.05, .12, .12]])
        np.testing.assert_allclose(self.ra.free_boxes(boxes), boxes[:1])

    def test_replay_follows_the_simulator_target_rule(self):
        rng = np.random.default_rng(1)
        acts = rng.uniform(-1, 1, (7, 25))
        acts[:, 2] = -1                                   # drive the wrist into its lower z limit
        expect, cur = [], self.ra.START.copy()
        for a in acts:
            cur = np.clip(cur+a*self.ra.ACTION_SCALE, self.ra.LOW, self.ra.HIGH)
            expect.append(cur)
        np.testing.assert_allclose(self.ra.replay_targets(self.ra.START, acts), np.array(expect))
        self.assertEqual(self.ra.replay_targets(self.ra.START, acts[None].repeat(3, 0)).shape, (3, 7, 25))

    def _agent(self, boxes, cls=None):
        cls = cls or self.ra.ReachPlanningAgent
        agent = cls.__new__(cls)
        agent.reach, agent.reach_blocks, agent.reach_slack = True, 2, .01
        agent.a_mean, agent.a_std = np.zeros(125, np.float32), np.ones(125, np.float32)
        agent.targets, agent.boxes = self.ra.START.copy(), np.asarray(boxes, float)
        return agent

    def _chunks(self, x_speeds):
        """Normalized blocks (n, 2, 125) moving the wrist along +x at the given action levels."""
        blocks = torch.zeros(len(x_speeds), 2, 125)
        for i, s in enumerate(x_speeds):
            blocks[i].view(2, 5, 25)[:, :, 0] = s
        return blocks

    def test_default_selection_is_the_subgoal_argmin(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        agent = GoalPlanningAgent.__new__(GoalPlanningAgent)
        agent.last_distance = torch.tensor([3., 1., 2.])
        self.assertEqual(agent.select(None, None, torch.zeros(3), None), 1)
        self.assertEqual(agent.select(None, None, None, None), 0)

    def test_empty_hand_prefers_the_candidate_heading_for_a_free_box(self):
        hand = self.ra.START[:3]+self.ra.GRASP_POINT
        box = np.r_[hand[0]+.15, hand[1], .03]             # 15 cm along +x; 10 steps at full speed reach it
        agent = self._agent([box])
        agent.last_distance = torch.tensor([0., 5., 9.])  # the world model prefers candidate 0
        choice = agent.select(None, self._chunks([0., .5, 1.]), torch.zeros(3), None)
        self.assertEqual(choice, 2)
        self.assertLess(agent.chosen_reach, .01)

    def test_world_model_breaks_ties_between_equally_reaching_candidates(self):
        hand = self.ra.START[:3]+self.ra.GRASP_POINT
        agent = self._agent([np.r_[hand[0]+.05, hand[1], .03]])   # every candidate passes within 1 cm
        agent.last_distance = torch.tensor([4., 1., 3.])
        self.assertEqual(agent.select(None, self._chunks([.4, .5, .6]), torch.zeros(3), None), 1)

    def test_a_closed_hand_keeps_the_world_model_choice(self):
        hand = self.ra.START[:3]+self.ra.GRASP_POINT
        agent = self._agent([np.r_[hand[0]+.15, hand[1], .03]])
        agent.targets = agent.targets.copy()
        agent.targets[3:] += 3*self.ra.CLOSE_DIR        # commanded closure 3 > CLOSED
        agent.last_distance = torch.tensor([0., 5., 9.])
        self.assertEqual(agent.select(None, self._chunks([0., .5, 1.]), torch.zeros(3), None), 0)

    def test_reach_off_keeps_the_world_model_choice(self):
        hand = self.ra.START[:3]+self.ra.GRASP_POINT
        agent = self._agent([np.r_[hand[0]+.15, hand[1], .03]])
        agent.reach = False
        agent.last_distance = torch.tensor([0., 5., 9.])
        self.assertEqual(agent.select(None, self._chunks([0., .5, 1.]), torch.zeros(3), None), 0)

    def test_reach_agent_has_no_scripted_approach(self):
        from assignment.training.planning.agent import GoalPlanningAgent
        self.assertFalse(hasattr(self.ra.ReachPlanningAgent, 'approach_block'))
        self.assertTrue(issubclass(self.ra.ApproachPlanningAgent, self.ra.ReachPlanningAgent))
        self.assertTrue(issubclass(self.ra.ReachPlanningAgent, GoalPlanningAgent))

    def test_approach_rises_first_then_moves_over_the_box(self):
        agent = self._agent([], self.ra.ApproachPlanningAgent)
        agent.approach_height = .13
        agent.targets = self.ra.START.copy()
        agent.targets[2] = .06                            # hand low near the table
        agent.approach_target = np.array([0., .1, .03])
        block = agent.approach_block()
        self.assertTrue(np.all(block[:, 2] > 0) and np.all(block[:, :2] == 0))
        agent.targets[2] = .13-self.ra.GRASP_POINT[2]     # at hover height
        block = agent.approach_block()
        hand = agent.targets[:3]+self.ra.GRASP_POINT
        self.assertGreater(block[0, 0]*(0-hand[0]), 0)
        self.assertGreater(block[0, 1]*(.1-hand[1]), 0)
        self.assertTrue(np.all(block[:, 3:] == 0))


if __name__ == '__main__':
    unittest.main()
