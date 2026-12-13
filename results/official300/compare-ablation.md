Seeds [0, 2, 3]. Columns as in the planning README benchmark table.

| Planner | seed | ≥1 | ≥2 | ≥3 | 4 | Grasp | Mean boxes |
|---|---|---|---|---|---|---|---|
| baseline | 0 | 87.0% | 40.7% | 10.3% | 2.3% | 99.7% | 1.40 |
| baseline | 2 | 87.7% | 39.3% | 8.3% | 2.3% | 99.7% | 1.38 |
| baseline | 3 | 82.0% | 44.0% | 11.0% | 2.3% | 99.0% | 1.39 |
| **baseline** | **mean** | **85.6%** | **41.3%** | **9.9%** | **2.3%** | **99.4%** | **1.39** |
| path_only | 0 | 85.0% | 56.0% | 24.3% | 7.3% | 99.3% | 1.73 |
| path_only | 2 | 85.7% | 54.0% | 23.0% | 9.3% | 99.3% | 1.72 |
| path_only | 3 | 88.3% | 54.0% | 23.3% | 7.3% | 100.0% | 1.73 |
| **path_only** | **mean** | **86.3%** | **54.7%** | **23.6%** | **8.0%** | **99.6%** | **1.73** |
| warm_only | 0 | 75.3% | 32.0% | 7.7% | 1.3% | 97.3% | 1.16 |
| warm_only | 2 | 79.3% | 34.3% | 7.0% | 0.7% | 96.3% | 1.21 |
| warm_only | 3 | 79.7% | 29.0% | 4.7% | 0.3% | 96.3% | 1.14 |
| **warm_only** | **mean** | **78.1%** | **31.8%** | **6.4%** | **0.8%** | **96.7%** | **1.17** |
| path_warm | 0 | 89.3% | 72.0% | 39.7% | 17.7% | 99.0% | 2.19 |
| path_warm | 2 | 83.3% | 72.0% | 43.3% | 18.0% | 98.7% | 2.17 |
| path_warm | 3 | 83.0% | 66.3% | 39.7% | 18.7% | 96.0% | 2.08 |
| **path_warm** | **mean** | **85.2%** | **70.1%** | **40.9%** | **18.1%** | **97.9%** | **2.14** |

Paired against baseline (same scenes and seeds; ± is the SE over scenes of the seed-averaged difference):

- path_only: +0.33 ± 0.04 boxes (95% CI +0.25 to +0.42); by seed +0.32 / +0.34 / +0.34; episodes better / same / worse 373 / 303 / 224; agent_s ratio 0.99
- warm_only: -0.22 ± 0.04 boxes (95% CI -0.29 to -0.15); by seed -0.24 / -0.16 / -0.26; episodes better / same / worse 207 / 343 / 350; agent_s ratio 1.38
- path_warm: +0.75 ± 0.06 boxes (95% CI +0.64 to +0.86); by seed +0.78 / +0.79 / +0.68; episodes better / same / worse 510 / 208 / 182; agent_s ratio 1.33
