# Report figures and numbers

These scripts make every figure in the report and print every number it quotes from our traces. The official
results (Tables `official` and `ablation`) come from `analysis/compare_official.py` on `results/official300/`;
see `results/official300/README.md`.

All scripts run on CPU from the repository root. Each one takes `--out DIR` (default `runs/report/`), writes its
figure there as `.pdf` and `.png`, and prints the numbers it quotes and writes them to a `.json` next to the figure.

## Inputs

- **Traces** (`--traces DIR`, default `runs/`): `analysis/run_traced.py` on the first 100 val scenes with seed 0,
  in three folders named as in `common.py`:

  | Folder | Planner | `--config` |
  |---|---|---|
  | `trace-baseline-val100-s0` | baseline | `{}` |
  | `trace-traj-min-val100-s0` | whole path only | `{"path": true}` |
  | `trace-path-warm-val100-s0` | ours | `{"path": true, "warm": true}` |

  Each trace also needs its `analysis/` folder: `python analysis/failure_analysis.py TRACE --goals GOALS` and
  `python analysis/deep_analysis.py TRACE --goals GOALS` on all three, and `python analysis/probe_latents.py TRACE`
  on the baseline (`GOALS` = `dataset/goals/scripted-val300-every80/goals.npz`).
- **CPU trace** for Fig. `pathhelps` (b): the whole-path planner on 16 scenes, saving every candidate's predicted
  path (`run_traced.py ... --scenes 16 --device cpu --save-paths --config '{"path": true}'`).
- **`curve.json`** for Fig. `compute`: committed in `results/curve/` (`analysis/plot_compute_curve.py` on the Experiment B runs).
- **Official reports** for Fig. `paired`: `results/official300/` (in the repo).

The traces take ~1-3 GB each and are not in the repo.

## Run order

| Step | Script | Makes | Report |
|---|---|---|---|
| 1 | `extract_decisions.py --traces T` | `decisions.npz` | (input for 3, 4, 6) |
| 2 | `extract_warm.py --traces T` | `warm.pkl` | (input for 6) |
| 3 | `fig_progress.py` | `fig6_progress_over_time` | Fig. `timeline`, Sec. 4.1 |
| 4 | `fig_subgoal_stats.py` | `fig_subgoal_stats` | Fig. `subgoal`, Sec. 1, 4.2, 4.3 |
| 5 | `fig_pathhelps.py --cpu-trace C` | `fig_pathhelps` | Fig. `pathhelps`, Sec. 4.2 |
| 6 | `fig_warmhelps.py --traces T` | `fig_warmhelps` | Fig. `warmhelps`, Sec. 4.3 |
| 7 | `fig_failures.py --traces T` | `fig_failures` | Fig. `failures`, Sec. 6.1 |
| 8 | `analysis_numbers.py --traces T` | `analysis_numbers.json` | Sec. 4.2, 4.3, 6.1 |
| 9 | `fig_compute.py --curve CURVE` | `fig_compute` | Fig. `compute`, Sec. 5 |
| 10 | `fig_paired.py` | `fig12_paired_transitions_ours` | Fig. `paired`, Sec. 3 |
| 11 | `MUJOCO_GL=egl fig_env.py` | `fig_env.png` | Fig. `env` |

Steps 1 and 2 must run first; the rest can run in any order. For example, with the traces in `runs/`:

```bash
for s in extract_decisions extract_warm; do python analysis/report/$s.py --traces runs; done
for s in fig_progress fig_subgoal_stats; do python analysis/report/$s.py; done
python analysis/report/fig_pathhelps.py --cpu-trace runs/trace-path-cpu-val16-s0
for s in fig_warmhelps fig_failures analysis_numbers; do python analysis/report/$s.py --traces runs; done
python analysis/report/fig_compute.py --curve results/curve/curve.json
python analysis/report/fig_paired.py
MUJOCO_GL=egl python analysis/report/fig_env.py
```

Steps 1 and 2 take ~1 minute each with 24 workers; the figures take a few seconds each.
