"""Report Fig. `env` (Section 1): the task, seen from the front camera at the start of an episode and once the
scripted controller has stacked all four boxes (validation scene 100035).

Runs ``assignment.training.planning.goals.scene_goals`` (the scripted controller that made the subgoals) at
480 px instead of 128 px, crops the front view and stacks the two crops. Needs MuJoCo rendering
(e.g. ``MUJOCO_GL=egl``); the physics runs on CPU and only five frames are rendered.

Usage:
  MUJOCO_GL=egl python analysis/report/fig_env.py [--out runs/report]   # writes OUT/fig_env.png
"""
import numpy as np
from PIL import Image

from common import parser

SCENE, RES = 100035, 480
ROWS = slice(125, 420)          # crop away the empty background above and below the table


def main():
    args = parser(__doc__, traces=False).parse_args()
    from assignment.training.planning.goals import scene_goals
    _, frames, steps, init, _, _ = scene_goals((SCENE, 4, 1795, RES, 0))
    assert (steps > 0).all(), steps  # the scripted run placed all four boxes
    front = [im[ROWS, :RES] for im in (init, frames[-1])]
    gap = np.full((12, RES, 3), 255, np.uint8)
    args.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate([front[0], gap, front[1]])).save(args.out/'fig_env.png')
    print('boxes placed at control steps', steps.tolist(), '->', args.out/'fig_env.png')


if __name__ == '__main__':
    main()
