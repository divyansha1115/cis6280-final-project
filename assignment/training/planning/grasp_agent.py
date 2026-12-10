"""Grasp-aware goal-conditioned planner: the reach planner plus a grasp-precision mode.

Grasps mostly fail when the hand closes off-centre: below 1 cm offset about 15% fail, above 4 cm about
84% (analysis/grasp_diagnosis.py). ReachPlanningAgent hands the last few centimetres before a grasp back
to the world model, because hand_empty() turns false once a box is within HOLD_RADIUS of the hand.

GraspPlanningAgent covers that window. When the fingers are open and a free box rests within
`grasp_radius` (XY) of the grasp point, it replays each candidate to the step where its fingers close
and measures how far the grasp point is from that box's centre there. If the best candidate closes
within `grasp_max_offset`, it runs the best world-model score among the candidates within
`reach_slack` of that offset. Otherwise it chooses exactly like ReachPlanningAgent.

Selection only: every executed action is a policy candidate, and the agent adds no scripted control.
It uses the same inputs and constants as ReachPlanningAgent (camera frames, its own actions, task-wide
constants); no simulator state.
"""
import numpy as np

from assignment.training.planning.reach_agent import (CLOSE_DIR, CLOSED, GRASP_POINT, START, ReachPlanningAgent,
                                                      free_boxes, replay_targets)


class GraspPlanningAgent(ReachPlanningAgent):
    """ReachPlanningAgent that, about to grasp, runs the candidate closing nearest the box centre.

    grasp: False turns the grasp mode off (reproduces ReachPlanningAgent, for ablations).
    grasp_radius: the mode applies when a free box rests within this XY distance of the grasp point (m).
    grasp_max_offset: the best candidate must close within this offset for the mode to choose (m).
    grasp_z: target grasp height above the box centre (m); successful grasps contact about 1.2 cm above.
    The offset is the XY distance plus half the height error.
    """

    def __init__(self, policy_path, device='cuda', grasp=True, grasp_radius=.08, grasp_max_offset=.02,
                 grasp_z=.012, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.grasp, self.grasp_radius, self.grasp_max_offset, self.grasp_z = grasp, grasp_radius, grasp_max_offset, grasp_z

    def grasp_offset(self, raw_chunks):
        """For raw action chunks (n, T, 25), when the fingers are open and a free box rests within
        grasp_radius of the grasp point: each candidate's grasp-point offset from that box's centre at
        the step its fingers close (inf if they don't close within the chunk). None otherwise."""
        free = free_boxes(self.boxes)
        if not len(free) or (self.targets[3:]-START[3:])@CLOSE_DIR > CLOSED:
            return None
        near = np.linalg.norm(free[:, :2]-self.hand()[:2], axis=1)
        if near.min() > self.grasp_radius:
            return None
        box = free[np.argmin(near)]
        path = replay_targets(self.targets, raw_chunks)                                   # (n, T, 25)
        closes = (path[..., 3:]-START[3:])@CLOSE_DIR > CLOSED                             # (n, T)
        at = path[np.arange(len(path)), closes.argmax(1), :3]+GRASP_POINT                 # grasp point at closing
        offset = np.linalg.norm(at[:, :2]-box[:2], axis=1)+.5*np.abs(at[:, 2]-box[2]-self.grasp_z)
        return np.where(closes.any(1), offset, np.inf)

    def select(self, frame, blocks, pred, goal):
        if self.grasp:
            offset = self.grasp_offset(self.raw_chunks(blocks))
            if offset is not None and offset.min() <= self.grasp_max_offset:
                self.chosen_reach, self.select_mode = np.inf, 2
                return self._tied_best(offset, pred)
        return super().select(frame, blocks, pred, goal)
