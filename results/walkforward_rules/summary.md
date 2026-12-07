# Walk-forward of trading rules, 2005-2025

Each year's band threshold and fraction were tuned on the previous five years only. Sharpe gains are against the same target traded fully each month, with stationary bootstrap 95% intervals. 'Years won' is the share of calendar years in which the rule's net return beat monthly trading of the same target.

Buy and hold is reported for completeness but is not a property of the target: in a continuous walk-forward it is the first year's target left to drift for the whole period (for TwoStage, 100% in one industry from the start).

## 10 bps

| Target | Rule | Sharpe | Gain vs monthly [95% CI] | Turnover / yr | Years won |
| --- | --- | --- | --- | --- | --- |
| 1/N | daily | 0.54 | -0.01 [-0.01, -0.00] | 1.3 | 14% |
| 1/N | monthly | 0.54 | — | 0.3 | — |
| 1/N | band | 0.55 | +0.01 [-0.03, +0.04] | 0.0 | 52% |
| 1/N | fraction | 0.55 | +0.00 [-0.00, +0.01] | 0.2 | 62% |
| 1/N | hold | 0.54 | -0.01 [-0.06, +0.03] | 0.0 | 57% |
| MinVar | daily | 0.55 | -0.00 [-0.02, +0.01] | 2.6 | 48% |
| MinVar | monthly | 0.56 | — | 1.4 | — |
| MinVar | band | 0.55 | -0.00 [-0.02, +0.02] | 1.4 | 52% |
| MinVar | fraction | 0.54 | -0.02 [-0.05, +0.01] | 1.6 | 52% |
| MinVar | hold | 0.50 | -0.05 [-0.18, +0.08] | 0.0 | 52% |
| TwoStage | daily | 0.31 | -0.11 [-0.26, +0.02] | 20.6 | 33% |
| TwoStage | monthly | 0.42 | — | 9.1 | — |
| TwoStage | band | 0.33 | -0.10 [-0.25, +0.04] | 19.9 | 33% |
| TwoStage | fraction | 0.48 | +0.06 [-0.06, +0.18] | 5.5 | 38% |
| TwoStage | hold | 0.65 | +0.23 [-0.04, +0.52] | 0.0 | 57% |
| MLP-free | daily | 0.51 | -0.00 [-0.01, -0.00] | 1.4 | 19% |
| MLP-free | monthly | 0.51 | — | 0.4 | — |
| MLP-free | band | 0.51 | -0.00 [-0.02, +0.02] | 0.2 | 62% |
| MLP-free | fraction | 0.52 | +0.01 [-0.00, +0.02] | 0.3 | 57% |
| MLP-free | hold | 0.54 | +0.03 [-0.06, +0.10] | 0.0 | 67% |

## 25 bps

| Target | Rule | Sharpe | Gain vs monthly [95% CI] | Turnover / yr | Years won |
| --- | --- | --- | --- | --- | --- |
| 1/N | daily | 0.53 | -0.01 [-0.02, -0.01] | 1.3 | 5% |
| 1/N | monthly | 0.54 | — | 0.3 | — |
| 1/N | band | 0.55 | +0.01 [-0.03, +0.04] | 0.0 | 52% |
| 1/N | fraction | 0.55 | +0.00 [-0.00, +0.01] | 0.1 | 71% |
| 1/N | hold | 0.54 | -0.01 [-0.05, +0.04] | 0.0 | 57% |
| MinVar | daily | 0.53 | -0.02 [-0.03, -0.00] | 2.6 | 24% |
| MinVar | monthly | 0.54 | — | 1.4 | — |
| MinVar | band | 0.54 | -0.00 [-0.03, +0.01] | 1.2 | 48% |
| MinVar | fraction | 0.52 | -0.02 [-0.05, +0.01] | 1.5 | 48% |
| MinVar | hold | 0.50 | -0.04 [-0.16, +0.09] | 0.0 | 52% |
| TwoStage | daily | 0.17 | -0.19 [-0.34, -0.05] | 20.6 | 19% |
| TwoStage | monthly | 0.36 | — | 9.1 | — |
| TwoStage | band | 0.19 | -0.17 [-0.33, -0.02] | 19.9 | 19% |
| TwoStage | fraction | 0.47 | +0.11 [-0.02, +0.23] | 3.9 | 52% |
| TwoStage | hold | 0.65 | +0.29 [+0.02, +0.58] | 0.0 | 57% |
| MLP-free | daily | 0.50 | -0.01 [-0.02, -0.01] | 1.4 | 5% |
| MLP-free | monthly | 0.51 | — | 0.4 | — |
| MLP-free | band | 0.51 | +0.00 [-0.02, +0.02] | 0.1 | 67% |
| MLP-free | fraction | 0.52 | +0.01 [-0.00, +0.02] | 0.2 | 62% |
| MLP-free | hold | 0.54 | +0.03 [-0.05, +0.10] | 0.0 | 71% |

## 50 bps

| Target | Rule | Sharpe | Gain vs monthly [95% CI] | Turnover / yr | Years won |
| --- | --- | --- | --- | --- | --- |
| 1/N | daily | 0.51 | -0.03 [-0.03, -0.02] | 1.3 | 0% |
| 1/N | monthly | 0.54 | — | 0.3 | — |
| 1/N | band | 0.55 | +0.01 [-0.03, +0.05] | 0.0 | 52% |
| 1/N | fraction | 0.55 | +0.01 [+0.00, +0.02] | 0.1 | 71% |
| 1/N | hold | 0.54 | -0.00 [-0.05, +0.04] | 0.0 | 57% |
| MinVar | daily | 0.48 | -0.04 [-0.05, -0.02] | 2.6 | 0% |
| MinVar | monthly | 0.52 | — | 1.4 | — |
| MinVar | band | 0.52 | -0.00 [-0.02, +0.02] | 1.2 | 48% |
| MinVar | fraction | 0.51 | -0.01 [-0.04, +0.02] | 1.3 | 43% |
| MinVar | hold | 0.50 | -0.02 [-0.14, +0.11] | 0.0 | 62% |
| TwoStage | daily | -0.05 | -0.31 [-0.48, -0.16] | 20.6 | 19% |
| TwoStage | monthly | 0.26 | — | 9.1 | — |
| TwoStage | band | -0.02 | -0.27 [-0.45, -0.12] | 19.8 | 19% |
| TwoStage | fraction | 0.42 | +0.16 [+0.04, +0.29] | 3.9 | 62% |
| TwoStage | hold | 0.65 | +0.40 [+0.13, +0.68] | 0.0 | 62% |
| MLP-free | daily | 0.48 | -0.03 [-0.03, -0.02] | 1.4 | 0% |
| MLP-free | monthly | 0.50 | — | 0.4 | — |
| MLP-free | band | 0.51 | +0.01 [-0.01, +0.03] | 0.1 | 71% |
| MLP-free | fraction | 0.51 | +0.01 [+0.00, +0.02] | 0.2 | 67% |
| MLP-free | hold | 0.54 | +0.04 [-0.05, +0.11] | 0.0 | 71% |

## Tuned parameters across years

|                    |   ('band', 'median') |   ('band', 'min') |   ('band', 'max') |   ('fraction', 'median') |   ('fraction', 'min') |   ('fraction', 'max') |
|:-------------------|---------------------:|------------------:|------------------:|-------------------------:|----------------------:|----------------------:|
| ('1/N', 10.0)      |                 0.3  |              0.05 |               0.3 |                     0.02 |                  0.02 |                  0.1  |
| ('1/N', 25.0)      |                 0.3  |              0.05 |               0.3 |                     0.02 |                  0.02 |                  0.05 |
| ('1/N', 50.0)      |                 0.3  |              0.05 |               0.3 |                     0.02 |                  0.02 |                  0.02 |
| ('MLP-free', 10.0) |                 0.2  |              0.02 |               0.3 |                     0.02 |                  0.02 |                  0.1  |
| ('MLP-free', 25.0) |                 0.2  |              0.02 |               0.3 |                     0.02 |                  0.02 |                  0.1  |
| ('MLP-free', 50.0) |                 0.2  |              0.05 |               0.3 |                     0.02 |                  0.02 |                  0.05 |
| ('MinVar', 10.0)   |                 0.1  |              0.02 |               0.3 |                     0.02 |                  0.02 |                  0.75 |
| ('MinVar', 25.0)   |                 0.3  |              0.1  |               0.3 |                     0.02 |                  0.02 |                  0.75 |
| ('MinVar', 50.0)   |                 0.3  |              0.1  |               0.3 |                     0.02 |                  0.02 |                  0.3  |
| ('TwoStage', 10.0) |                 0.15 |              0.02 |               0.3 |                     0.02 |                  0.02 |                  0.75 |
| ('TwoStage', 25.0) |                 0.2  |              0.05 |               0.3 |                     0.02 |                  0.02 |                  0.02 |
| ('TwoStage', 50.0) |                 0.3  |              0.1  |               0.3 |                     0.02 |                  0.02 |                  0.02 |
