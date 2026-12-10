"""Reach-aware goal-conditioned planner.

The baseline planner's most common failure is giving up: after a placement, a failed grasp or a drop,
the robot often stops going for boxes. Few of the policy's candidates head for a box, and the latent
subgoal score barely prefers those that do (it is dominated by hand pose).

ReachPlanningAgent fixes this at selection time. While the hand is empty, it runs the candidate whose
commanded hand path passes closest to a free box seen in the cameras, and the world-model score breaks
ties. ApproachPlanningAgent adds an optional scripted wrist move toward a box; it is a scripted
controller, kept separate so that ReachPlanningAgent contains none.

Inputs: the same as GoalPlanningAgent's (camera frames, subgoal images, first frame), the planner's own
command history, and task-wide constants that are identical in every scene (camera calibration, action
limits, nominal reset pose, goal zone, box colours). No simulator state and no episode seed are read.

  Boxes: saturated orange / blue / purple pixels in each fixed camera view, triangulated across views.
  Hand:  the planner replays its own executed actions through the simulator's public target update,
         targets = clip(targets + action * scale, low, high), from the nominal reset pose.

All durations are in control steps (10 Hz); one planner decision covers STRIDE = 5 of them.
"""
import numpy as np
import torch
from scipy import ndimage

from assignment.training.data.cache import RAW_ACTION_DIM, STRIDE
from assignment.training.planning.agent import GoalPlanningAgent

# ---------------------------------------------------------------- constants

# Public task constants (cube_pick/sharpa.py and the scene's fixed cameras); identical in every scene.
ACTION_SCALE = np.r_[[.015]*3, [.15]*22]
LOW = np.array([-.5, -.5, .03, -.1745, -.3491, -.5236, -.3491, 0, -.1745, -.3491, 0, 0, -.1745, -.3491, 0, 0,
                -.1745, -.3491, 0, 0, 0, -.1745, -.3491, 0, 0])
HIGH = np.array([.5, .5, .75, 1.9199, .3491, 1.3963, .3491, 1.7453, 1.5708, .3491, 1.7453, 1.3963, 1.5708, .3491,
                 1.7453, 1.3963, 1.5708, .3491, 1.7453, 1.3963, .2618, 1.5708, .3491, 1.7453, 1.3963])
# Reset targets: wrist x/y depend on the scene by a few millimetres, so the nominal mean is used.
START = np.r_[-.284, -.150, .205, [.2574, -.3491, 1.3963, .2126, 1.3959, -.1745, -.3491, .9732, 1.0601, -.1641, 0,
                                    .5529, 1.3429, -.1547, 0, .5873, .862, .2618, -.1745, .3491, .921, .6511]]
GRASP_POINT = np.array([.115, 0., -.035])          # wrist -> grasp point (rotation @ grasp_center)
GOAL_XY, GOAL_HALF = np.array([.16, 0.]), .085
IMAGE = 128
CAMERAS = (  # (position, rotation matrix with columns = camera x, y, z axes in world, vertical fov deg)
    (np.array([.48, -.65, .58]), np.array([.8043, -.3303, .494, .5942, .447, -.6686, 0, .8313, .5558]).reshape(3, 3), 58.),
    (np.array([-.5, -.55, .52]), np.array([.7398, .3629, -.5665, -.6728, .3991, -.6229, 0, .842, .5394]).reshape(3, 3), 58.),
)
# The matrices above are rounded to 4 decimals; restore exact orthonormality so that project() and
# pixel_ray() are exact inverses.
CAMERAS = tuple((p, (lambda u, _, vt: u@vt)(*np.linalg.svd(R)), f) for p, R, f in CAMERAS)
# Fitted by analysis/fit_close_dir.py on 64 baseline episodes on TRAINING-split scenes, with camera-only
# labels (no simulator state): lift onsets are found with detect_boxes() and the commanded hand position.
# CLOSE_DIR: unit mean finger-target offset over the 10 steps before each lift onset. CLOSED: the closure
# that best separates camera-held from camera-empty frames.
CLOSE_DIR = np.array([.38, .07, 0., .05, -.10, .18, .24, .19, .12, .17, 0., .48, -.14, .16, -.01, .39, .22, -.12,
                      .18, -.21, .14, .30])
CLOSE_DIR = CLOSE_DIR/np.linalg.norm(CLOSE_DIR)
CLOSED = 1.28
HOLD_RADIUS = .06      # a detected box this close to the hand counts as held
HEADING_RADIUS = .04   # a plan whose hand path passes this close to a free box is heading for it
ARRIVED_RADIUS = .02   # the approach move ends this close to its point above the box
COLOURS = {
    'orange': lambda h, s, v: (h > 10) & (h < 45) & (s > .55) & (v > .45),
    'blue': lambda h, s, v: (h > 195) & (h < 235) & (s > .55) & (v > .40),
    'purple': lambda h, s, v: (h > 270) & (h < 330) & (s > .45) & (v > .45),
}


# ---------------------------------------------------------------- perception

def _hsv(img):
    x = img.astype(np.float32)/255
    mx, mn = x.max(-1), x.min(-1)
    d = mx-mn+1e-6
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, ((g-b)/d) % 6, np.where(mx == g, (b-r)/d+2, (r-g)/d+4))*60
    return h, (mx-mn)/(mx+1e-6), mx


def _focal(fovy):
    return (IMAGE/2)/np.tan(np.radians(fovy)/2)


def project(point, cam):
    """World point -> (column, row) pixel in a 128x128 view (camera looks along its -z axis)."""
    pos, R, fovy = cam
    c = R.T@(np.asarray(point)-pos)
    f = _focal(fovy)
    return np.array([IMAGE/2+f*c[0]/-c[2], IMAGE/2-f*c[1]/-c[2]])


def pixel_ray(uv, cam):
    pos, R, fovy = cam
    f = _focal(fovy)
    d = R@np.array([(uv[0]-IMAGE/2)/f, -(uv[1]-IMAGE/2)/f, -1.])
    return pos, d/np.linalg.norm(d)


def _closest_points(o1, d1, o2, d2):
    """Midpoint and gap of the closest approach between two rays."""
    w = o1-o2
    a, b, c, d, e = d1@d1, d1@d2, d2@d2, d1@w, d2@w
    den = a*c-b*b
    if abs(den) < 1e-9:
        return None, np.inf
    s, t = (b*e-c*d)/den, (a*e-b*d)/den
    p, q = o1+s*d1, o2+t*d2
    return (p+q)/2, float(np.linalg.norm(p-q))


def detect_boxes(frame, min_pixels=6, max_gap=.04, table_z=.035):
    """Box centres (N, 3) in world metres from a tiled (128, 256, 3) front|side frame.

    Blobs of the same colour are matched across the two views by the closest approach of their pixel
    rays; a blob seen in only one view is placed on the plane of a box resting on the table."""
    boxes = []
    for colour, test in COLOURS.items():
        rays = []
        for v, cam in enumerate(CAMERAS):
            h, s, val = _hsv(frame[:, v*IMAGE:(v+1)*IMAGE])
            lab, n = ndimage.label(test(h, s, val))
            rays.append([pixel_ray(np.array([xs.mean(), ys.mean()]), cam)
                         for k in range(1, n+1) for ys, xs in [np.nonzero(lab == k)] if len(xs) >= min_pixels])
        pairs = sorted((gap, i, j, p) for i, r0 in enumerate(rays[0]) for j, r1 in enumerate(rays[1])
                       for p, gap in [_closest_points(*r0, *r1)] if p is not None and gap < max_gap)
        used0, used1 = set(), set()
        for gap, i, j, p in pairs:
            if i not in used0 and j not in used1:
                used0.add(i), used1.add(j), boxes.append(p)
        for v, used in ((0, used0), (1, used1)):
            for i, (o, d) in enumerate(rays[v]):
                if i not in used and d[2] < 0:
                    boxes.append(o+(table_z-o[2])/d[2]*d)
    return np.array(boxes).reshape(-1, 3)


def free_boxes(boxes, max_z=.06):
    """Boxes resting on the table outside the goal zone (candidates for the next grasp)."""
    if not len(boxes):
        return boxes
    out_of_zone = np.abs(boxes[:, :2]-GOAL_XY).max(1) > GOAL_HALF
    return boxes[out_of_zone & (boxes[:, 2] < max_z)]


def replay_targets(targets, actions):
    """Simulator target update for raw actions (..., T, 25) from targets (..., 25); returns (..., T, 25)."""
    out = np.empty(np.broadcast_shapes(np.shape(actions)[:-2], np.shape(targets)[:-1])+np.shape(actions)[-2:])
    cur = np.broadcast_to(targets, out.shape[:-2]+(RAW_ACTION_DIM,)).copy()
    for t in range(np.shape(actions)[-2]):
        cur = np.clip(cur+np.clip(actions[..., t, :], -1, 1)*ACTION_SCALE, LOW, HIGH)
        out[..., t, :] = cur
    return out


# ---------------------------------------------------------------- agents

class ReachPlanningAgent(GoalPlanningAgent):
    """GoalPlanningAgent that, while the hand is empty, executes the candidate heading for a box.

    Each decision it detects the boxes in the frame. When choosing among the policy's candidates with
    an empty hand and a free box (a box outside the goal zone) in view, it replays the first
    `reach_blocks` blocks of each candidate to get its commanded grasp-point path, and keeps the
    candidates whose path passes within `reach_slack` metres (in XY) of the closest. Among those it
    runs the one the world model scores best. Otherwise it chooses exactly like GoalPlanningAgent.

    reach: False turns the selection rule off (reproduces GoalPlanningAgent, for ablations).
    reach_blocks: candidate blocks replayed when measuring reach (8 blocks = 4 s).
    reach_slack: candidates within this many metres of the closest reach count as tied.
    """

    def __init__(self, policy_path, device='cuda', reach=True, reach_blocks=8, reach_slack=.01, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.reach, self.reach_blocks, self.reach_slack = reach, reach_blocks, reach_slack

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.targets = START.copy()      # commanded actuator targets, tracked from our own actions
        self.boxes = np.zeros((0, 3))    # box centres detected in the latest frame
        self.chosen_reach = np.inf       # reach of the last chosen candidate (inf: not measured)
        self.select_mode = 0             # last decision: 0 world model only, 1 reach rule (2: grasp_agent)

    def hand(self):
        """Commanded grasp point (world metres)."""
        return self.targets[:3]+GRASP_POINT

    def hand_empty(self):
        """Fingers not commanded closed, and no detected box within HOLD_RADIUS of the grasp point."""
        if (self.targets[3:]-START[3:])@CLOSE_DIR > CLOSED:
            return False
        return not (np.linalg.norm(self.boxes-self.hand(), axis=1) < HOLD_RADIUS).any()

    def reach_distance(self, raw_chunks):
        """For raw action chunks (n, T, 25): closest XY approach of each commanded grasp-point path to a
        free box, or None when no free box is in view."""
        free = free_boxes(self.boxes)
        if not len(free):
            return None
        path = replay_targets(self.targets, raw_chunks)[..., :2]+GRASP_POINT[:2]       # (n, T, 2)
        return np.linalg.norm(path[:, :, None]-free[None, None, :, :2], axis=-1).min(axis=(1, 2))

    def raw_chunks(self, blocks):
        """The first reach_blocks blocks of each candidate as raw actions (n, reach_blocks*STRIDE, 25)."""
        raw = np.clip(blocks[:, :self.reach_blocks].float().cpu().numpy()*self.a_std+self.a_mean, -1, 1)
        return raw.reshape(len(raw), -1, RAW_ACTION_DIM)

    def _tied_best(self, cost, pred):
        """Among candidates within reach_slack of the lowest cost, the one the world model scores best."""
        tied = np.flatnonzero(cost <= cost.min()+self.reach_slack)
        return int(tied[np.argmin(self.last_distance.cpu().numpy()[tied])]) if pred is not None else int(tied[0])

    def select(self, frame, blocks, pred, goal):
        best = super().select(frame, blocks, pred, goal)
        self.chosen_reach, self.select_mode = np.inf, 0
        if not self.reach or not self.hand_empty():
            return best
        dist = self.reach_distance(self.raw_chunks(blocks))
        if dist is None:
            return best
        choice = self._tied_best(dist, pred)
        self.chosen_reach, self.select_mode = float(dist[choice]), 1
        return choice

    @torch.no_grad()
    def step(self, frame):
        if self.goals is None:
            raise RuntimeError('Call agent.reset(goal_frames, init_frame) before step().')
        self.boxes = detect_boxes(frame)
        block = self.act(frame)
        self.targets = replay_targets(self.targets, block)[-1]
        return block

    def act(self, frame):
        """The next (STRIDE, 25) action block: GoalPlanningAgent's planning step, using select()."""
        return super().step(frame)


class ApproachPlanningAgent(ReachPlanningAgent):
    """ReachPlanningAgent plus a scripted approach move. This is a scripted controller: disclose it.

    If the hand has been empty for `approach_wait_steps` control steps, with free boxes in view and no
    chosen plan heading for one (within HEADING_RADIUS), the wrist is driven in a straight line to
    `approach_height` above the nearest free box, rising first. The fingers are not commanded. The move
    ends on arrival, after `approach_max_steps`, or once the hand is no longer empty. Another move
    cannot start for `approach_cooldown_steps`. Planning resumes after the move.
    """

    def __init__(self, policy_path, device='cuda', approach_wait_steps=30, approach_max_steps=80,
                 approach_cooldown_steps=40, approach_height=.13, **kwargs):
        super().__init__(policy_path, device, **kwargs)
        self.approach_wait_steps, self.approach_max_steps = approach_wait_steps, approach_max_steps
        self.approach_cooldown_steps, self.approach_height = approach_cooldown_steps, approach_height

    def reset(self, goal_frames=None, init_frame=None, seed=None):
        super().reset(goal_frames, init_frame, seed)
        self.no_reach_steps, self.cooldown = 0, 0
        self.approach_target, self.approach_left = None, 0
        self.approaching = False

    def act(self, frame):
        empty, free = self.hand_empty(), free_boxes(self.boxes)
        if self.approach_target is not None:
            hover = np.r_[self.approach_target[:2], self.approach_height]
            arrived = np.linalg.norm(self.hand()-hover) < ARRIVED_RADIUS
            if arrived or self.approach_left <= 0 or not empty:
                self.approach_target, self.cooldown = None, self.approach_cooldown_steps
        elif empty and len(free) and self.cooldown <= 0 and self.no_reach_steps >= self.approach_wait_steps:
            self.approach_target = free[np.argmin(np.linalg.norm(free[:, :2]-self.hand()[:2], axis=1))]
            self.approach_left, self.no_reach_steps, self.queue = self.approach_max_steps, 0, []
        self.approaching = self.approach_target is not None
        if self.approaching:
            self._observe_only(frame)
            block = self.approach_block()
            self.approach_left -= STRIDE
            self.executed.append(torch.from_numpy((block.reshape(-1)-self.a_mean)/self.a_std).to(self.device))
        else:
            block = super().act(frame)
            heading = self.chosen_reach < HEADING_RADIUS
            self.no_reach_steps = self.no_reach_steps+STRIDE if empty and len(free) and not heading else 0
        self.cooldown = max(self.cooldown-STRIDE, 0)
        return block

    def approach_block(self):
        """One block of straight-line wrist commands toward the hover point; fingers unchanged."""
        actions = np.zeros((STRIDE, RAW_ACTION_DIM), np.float32)
        tgt = self.targets.copy()
        hover = np.r_[self.approach_target[:2], self.approach_height]
        for k in range(STRIDE):
            hand = tgt[:3]+GRASP_POINT
            delta = hover-hand
            if hand[2] < self.approach_height-.02:      # rise first so the hand clears the stack
                delta[:2] = 0
            actions[k, :3] = np.clip(delta/ACTION_SCALE[:3], -1, 1)
            tgt = np.clip(tgt+actions[k]*ACTION_SCALE, LOW, HIGH)
        return actions

    def _observe_only(self, frame):
        """GoalPlanningAgent.step's encoding and subgoal bookkeeping, without planning."""
        z = self._encode(frame[None])[0]
        self.frames = (self.frames+[z])[-self.encoder.cfg.context:]
        self.history = (self.history+[(z-self.z_mean)/self.z_std])[-self.policy.cfg.context:]
        self.goal_index(z)
