# Generalisation: ind10_weekly

Assets (10): NoDur, Durbl, Manuf, Enrgy, HiTec, Telcm, Shops, Hlth, Utils, Other  
Data: 1878 weekly returns, 1990-01-12 to 2026-01-02  
Selection period: 2012-10-05 to 2019-12-27 · Test period: 2020-01-03 to 2026-01-02  
Trading cost: 10 bps per dollar traded · Sharpe of raw returns (no risk-free column given)

## Which target to hold

- **Chosen on the selection period:** `MinVar | monthly` (selection Sharpe 1.12).
- **On the untouched test period:** Sharpe 0.50 versus 0.75 for the reference `1/N | monthly`; difference -0.25, 95% CI [-0.62, +0.06].
- The difference is within what luck alone produces, so the data do not justify switching away from the simpler reference.
- With hindsight the best test strategy was `1/N | annual` (Sharpe 0.80); it was not knowable in advance unless it is also the chosen one.
- **Least effort for 1/N:** `1/N | never` trades 0 times a year (turnover 0.00/yr) and is not distinguishably worse than the reference.

## All strategies on the test period

Sorted by test Sharpe. *CI* is the 95% stationary-bootstrap interval for the Sharpe difference against `1/N | monthly`; an interval containing 0 means the two are not distinguishable. *Break-even* is the cost above which the strategy stops beating never trading the same target (0 = never better, inf = better at every cost tried).

| strategy              |   selection sharpe |   sharpe | ci             |   gross sharpe | ann return   | ann vol   | max drawdown   |   ann turnover |   trades per year |   breakeven vs never bps |
|:----------------------|-------------------:|---------:|:---------------|---------------:|:-------------|:----------|:---------------|---------------:|------------------:|-------------------------:|
| 1/N | annual          |               1.04 |     0.8  | [-0.01, +0.11] |           0.8  | 14.7%        | 19.8%     | -33.8%         |           0.15 |                 1 |                      inf |
| MLP | annual          |               1.07 |     0.78 | [-0.04, +0.11] |           0.78 | 14.0%        | 19.3%     | -33.7%         |           0.21 |                 1 |                      inf |
| 1/N | quarterly       |               1.04 |     0.77 | [+0.00, +0.05] |           0.77 | 14.2%        | 19.8%     | -33.8%         |           0.26 |                 4 |                      inf |
| 1/N | band 0.3        |               1.05 |     0.76 | [-0.10, +0.11] |           0.76 | 13.8%        | 19.8%     | -33.8%         |           0.05 |                 0 |                      inf |
| 1/N | fraction 0.02   |               1.04 |     0.75 | [-0.06, +0.06] |           0.75 | 13.9%        | 20.0%     | -33.8%         |           0.09 |                52 |                      inf |
| 1/N | monthly         |               1.04 |     0.75 | [+0.00, +0.00] |           0.75 | 13.6%        | 19.8%     | -34.1%         |           0.4  |                12 |                      193 |
| 1/N | weekly          |               1.04 |     0.74 | [-0.02, +0.01] |           0.75 | 13.6%        | 19.9%     | -34.3%         |           0.85 |                52 |                       89 |
| MLP | band 0.2        |               1.07 |     0.74 | [-0.08, +0.08] |           0.75 | 13.0%        | 18.9%     | -32.7%         |           0.57 |                 2 |                      110 |
| MLP | weekly          |               1.05 |     0.74 | [-0.07, +0.06] |           0.75 | 12.9%        | 18.7%     | -32.7%         |           1.68 |                52 |                       43 |
| MLP | fraction 0.05   |               1.07 |     0.73 | [-0.07, +0.06] |           0.74 | 12.9%        | 19.1%     | -33.6%         |           0.29 |                52 |                      154 |
| MLP | monthly         |               1.06 |     0.73 | [-0.09, +0.06] |           0.74 | 12.6%        | 18.7%     | -32.8%         |           0.89 |                12 |                       50 |
| MLP | quarterly       |               1.07 |     0.73 | [-0.10, +0.08] |           0.73 | 12.6%        | 18.7%     | -33.7%         |           0.54 |                 4 |                       68 |
| MLP | never           |               1.06 |     0.71 | [-0.19, +0.09] |           0.71 | 13.5%        | 20.9%     | -33.7%         |           0    |                 0 |                        0 |
| 1/N | never           |               1.05 |     0.71 | [-0.21, +0.09] |           0.71 | 13.6%        | 21.2%     | -33.8%         |           0    |                 0 |                        0 |
| Blend | quarterly     |               1.1  |     0.67 | [-0.23, +0.08] |           0.68 | 11.1%        | 18.2%     | -32.4%         |           0.74 |                 4 |                       24 |
| Blend | never         |               1.09 |     0.67 | [-0.23, +0.06] |           0.67 | 11.6%        | 19.2%     | -32.4%         |           0    |                 0 |                        0 |
| Blend | monthly       |               1.1  |     0.65 | [-0.26, +0.05] |           0.66 | 10.5%        | 17.8%     | -31.8%         |           1.21 |                12 |                        0 |
| Blend | fraction 0.5  |               1.1  |     0.65 | [-0.26, +0.04] |           0.65 | 10.4%        | 17.8%     | -31.7%         |           1.41 |                52 |                        0 |
| Blend | band 0.02     |               1.1  |     0.64 | [-0.27, +0.04] |           0.65 | 10.2%        | 17.7%     | -31.4%         |           2.2  |                40 |                        0 |
| Blend | weekly        |               1.1  |     0.64 | [-0.27, +0.03] |           0.65 | 10.2%        | 17.7%     | -31.4%         |           2.33 |                52 |                        0 |
| Blend | annual        |               1.04 |     0.62 | [-0.28, +0.02] |           0.62 | 10.1%        | 18.4%     | -32.4%         |           0.38 |                 1 |                        0 |
| MinVar | never        |               1.01 |     0.58 | [-0.51, +0.18] |           0.58 | 9.3%         | 18.3%     | -31.1%         |           0    |                 0 |                        0 |
| MinVar | quarterly    |               1.1  |     0.53 | [-0.57, +0.10] |           0.54 | 8.0%         | 17.3%     | -31.1%         |           1.33 |                 4 |                        0 |
| MinVar | band 0.15    |               1.11 |     0.51 | [-0.61, +0.07] |           0.52 | 7.2%         | 16.2%     | -28.4%         |           2.46 |                11 |                        0 |
| MinVar | monthly      |               1.12 |     0.5  | [-0.62, +0.06] |           0.52 | 7.2%         | 16.6%     | -29.5%         |           2.22 |                12 |                        0 |
| MinVar | fraction 0.5 |               1.11 |     0.49 | [-0.62, +0.05] |           0.5  | 6.9%         | 16.5%     | -29.1%         |           2.55 |                52 |                        0 |
| MinVar | weekly       |               1.1  |     0.48 | [-0.65, +0.04] |           0.5  | 6.6%         | 16.3%     | -28.4%         |           4.12 |                52 |                        0 |
| MinVar | annual       |               0.99 |     0.39 | [-0.72, -0.03] |           0.39 | 5.4%         | 17.7%     | -31.1%         |           0.74 |                 1 |                        0 |

## Figures

![Wealth on the test period](wealth.png)
![Sharpe against trading cost](cost_curve.png)
![Turnover against Sharpe](turnover_vs_sharpe.png)

## Latest target weights (for the next trade)

|       | 1/N   | MinVar   | Blend   | MLP   |
|:------|:------|:---------|:--------|:------|
| NoDur | 10.0% | 34.1%    | 22.1%   | 12.6% |
| Durbl | 10.0% | 0.0%     | 5.0%    | 9.1%  |
| Manuf | 10.0% | 0.0%     | 5.0%    | 9.4%  |
| Enrgy | 10.0% | 2.5%     | 6.2%    | 10.9% |
| HiTec | 10.0% | 0.0%     | 5.0%    | 7.8%  |
| Telcm | 10.0% | 8.5%     | 9.2%    | 7.8%  |
| Shops | 10.0% | 14.2%    | 12.1%   | 8.7%  |
| Hlth  | 10.0% | 12.8%    | 11.4%   | 11.6% |
| Utils | 10.0% | 27.9%    | 19.0%   | 13.1% |
| Other | 10.0% | 0.0%     | 5.0%    | 8.9%  |

## How to read this

- The selection period is used to tune band thresholds and partial fractions and to pick the recommended strategy. The test period is scored once, afterwards.
- *Gross Sharpe* ignores costs; the gap to *Sharpe* is what trading cost you.
- Past performance is a weak guide: the confidence intervals are usually wide. A strategy that is not distinguishable from the reference is not evidence of skill.
- Research tool, not investment advice. Taxes, bid-ask spreads that vary with size, and minimum trade sizes are not modelled.

## Notes

- MLP: 3-seed ensemble trained on 1991-01-11 to 2012-09-28, early-stopped on 2012-10-05 to 2019-12-27, trained at 50 bps (the paper's cost regulariser).
- Because a model was trained, every strategy is selected on 2012-10-05 to 2019-12-27 only.
