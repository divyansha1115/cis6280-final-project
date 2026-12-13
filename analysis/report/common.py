"""Paths and run names shared by the report figure and number scripts in this folder.

Every script reads the three val100 seed-0 traces from one folder (``--traces``, default ``runs/``) under the
names below, and writes its intermediate files, figures and numbers to ``--out`` (default ``runs/report/``).
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

RUNS = ('baseline', 'path', 'warmpath')   # the order fixes the run ids in decisions.npz
# analysis/run_traced.py --kind goal on the first 100 val scenes, seed 0, with --config
#   baseline: {}   path: {"path": true}   warmpath: {"path": true, "warm": true}
TRACE_NAMES = {'baseline': 'trace-baseline-val100-s0', 'path': 'trace-traj-min-val100-s0',
               'warmpath': 'trace-path-warm-val100-s0'}
TAU = 0.25


def parser(doc, traces=True):
    p = argparse.ArgumentParser(description=doc.split('\n')[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=doc)
    if traces:
        p.add_argument('--traces', type=Path, default=REPO/'runs',
                       help='folder with ' + ', '.join(TRACE_NAMES.values()) + ' (default: runs/)')
    p.add_argument('--out', type=Path, default=REPO/'runs'/'report',
                   help='folder for intermediate files, figures and numbers (default: runs/report/)')
    return p


def trace_dirs(root):
    return {r: Path(root)/TRACE_NAMES[r] for r in RUNS}


def dump(numbers, path):
    """Print the numbers a figure or section quotes and write them to path (JSON)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(numbers, indent=1, default=float))
    print(json.dumps(numbers, indent=1, default=float))
    print('wrote', path)
