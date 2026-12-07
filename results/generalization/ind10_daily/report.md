# Generalisation: ind10_daily

Assets (10): NoDur, Durbl, Manuf, Enrgy, HiTec, Telcm, Shops, Hlth, Utils, Other  
Data: 9319 daily returns, 1989-01-03 to 2025-12-31  
Selection period: 2012-06-27 to 2019-12-31 · Test period: 2020-01-02 to 2025-12-31  
Trading cost: 10 bps per dollar traded · Sharpe in excess of the risk-free column

## Which target to hold

- **Chosen on the selection period:** `Blend | monthly` (selection Sharpe 1.07).
- **On the untouched test period:** Sharpe 0.48 versus 0.60 for the reference `1/N | monthly`; difference -0.12, 95% CI [-0.29, +0.02].
- The difference is within what luck alone produces, so the data do not justify switching away from the simpler reference.
- With hindsight the best test strategy was `1/N | annual` (Sharpe 0.65); it was not knowable in advance unless it is also the chosen one.
- **Least effort for 1/N:** `1/N | never` trades 0 times a year (turnover 0.00/yr) and is not distinguishably worse than the reference.

## All strategies on the test period

Sorted by test Sharpe. *CI* is the 95% stationary-bootstrap interval for the Sharpe difference against `1/N | monthly`; an interval containing 0 means the two are not distinguishable. *Break-even* is the cost above which the strategy stops beating never trading the same target (0 = never better, inf = better at every cost tried).

| strategy               |   selection sharpe |   sharpe | ci             |   gross sharpe | ann return   | ann vol   | max drawdown   |   ann turnover |   trades per year |   breakeven vs never bps |
|:-----------------------|-------------------:|---------:|:---------------|---------------:|:-------------|:----------|:---------------|---------------:|------------------:|-------------------------:|
| 1/N | annual           |               1.02 |     0.65 | [-0.01, +0.11] |           0.65 | 15.0%        | 20.2%     | -36.2%         |           0.14 |                 1 |                      inf |
| 1/N | band 0.3         |               1.03 |     0.62 | [-0.08, +0.12] |           0.62 | 14.3%        | 20.2%     | -36.2%         |           0.05 |                 0 |                      inf |
| 1/N | quarterly        |               1.02 |     0.62 | [-0.00, +0.04] |           0.62 | 14.3%        | 20.3%     | -36.2%         |           0.25 |                 4 |                      inf |
| 1/N | fraction 0.02    |               1.02 |     0.61 | [-0.01, +0.03] |           0.61 | 14.1%        | 20.3%     | -36.3%         |           0.2  |               252 |                      inf |
| 1/N | monthly          |               1.02 |     0.6  | [+0.00, +0.00] |           0.6  | 13.9%        | 20.3%     | -36.5%         |           0.41 |                12 |                      155 |
| 1/N | daily            |               1.01 |     0.59 | [-0.02, +0.01] |           0.6  | 13.7%        | 20.4%     | -36.8%         |           1.84 |               252 |                       33 |
| 1/N | never            |               1.03 |     0.57 | [-0.19, +0.10] |           0.57 | 13.8%        | 21.9%     | -36.2%         |           0    |                 0 |                        0 |
| MLP | annual           |               1.04 |     0.52 | [-0.30, +0.14] |           0.52 | 11.1%        | 18.0%     | -34.6%         |           0.1  |                 1 |                      inf |
| MLP | band 0.15        |               1.05 |     0.5  | [-0.32, +0.12] |           0.5  | 10.7%        | 18.1%     | -34.6%         |           0.05 |                 0 |                      inf |
| Blend | band 0.05      |               1.07 |     0.5  | [-0.27, +0.04] |           0.5  | 10.7%        | 18.2%     | -33.8%         |           1.16 |                17 |                       19 |
| MLP | quarterly        |               1.04 |     0.49 | [-0.33, +0.12] |           0.49 | 10.6%        | 18.1%     | -34.6%         |           0.18 |                 4 |                      146 |
| Blend | never          |               1.04 |     0.49 | [-0.23, +0.00] |           0.49 | 11.1%        | 19.5%     | -35.3%         |           0    |                 0 |                        0 |
| MLP | fraction 0.1     |               1.04 |     0.49 | [-0.34, +0.11] |           0.49 | 10.6%        | 18.1%     | -34.9%         |           0.36 |               252 |                       68 |
| MLP | monthly          |               1.04 |     0.48 | [-0.34, +0.11] |           0.49 | 10.5%        | 18.1%     | -34.9%         |           0.32 |                12 |                       44 |
| Blend | quarterly      |               1.06 |     0.48 | [-0.28, +0.04] |           0.49 | 10.6%        | 18.4%     | -35.3%         |           0.58 |                 4 |                        0 |
| MLP | daily            |               1.04 |     0.48 | [-0.35, +0.10] |           0.49 | 10.4%        | 18.1%     | -34.9%         |           1.54 |               252 |                       14 |
| Blend | daily          |               1.05 |     0.48 | [-0.29, +0.02] |           0.49 | 10.4%        | 18.2%     | -33.8%         |           2.6  |               252 |                        2 |
| MLP | never            |               1.04 |     0.48 | [-0.29, +0.03] |           0.48 | 10.5%        | 18.5%     | -34.6%         |           0    |                 0 |                        0 |
| Blend | monthly        |               1.07 |     0.48 | [-0.29, +0.02] |           0.48 | 10.4%        | 18.3%     | -34.6%         |           0.88 |                12 |                        0 |
| Blend | fraction 0.02  |               1.06 |     0.46 | [-0.31, +0.00] |           0.46 | 10.1%        | 18.5%     | -34.9%         |           0.49 |               252 |                        0 |
| Blend | annual         |               1.06 |     0.45 | [-0.31, +0.00] |           0.45 | 9.9%         | 18.6%     | -35.3%         |           0.29 |                 1 |                        0 |
| MinVar | never         |               0.93 |     0.35 | [-0.61, +0.10] |           0.35 | 7.9%         | 18.4%     | -34.6%         |           0    |                 0 |                        0 |
| MinVar | band 0.1      |               1.05 |     0.33 | [-0.67, +0.04] |           0.34 | 7.1%         | 16.7%     | -30.8%         |           1.71 |                12 |                        0 |
| MinVar | daily         |               1.03 |     0.32 | [-0.69, +0.04] |           0.34 | 7.0%         | 16.7%     | -30.8%         |           3.34 |               252 |                        0 |
| MinVar | monthly       |               1.06 |     0.3  | [-0.69, +0.02] |           0.31 | 6.8%         | 17.1%     | -32.8%         |           1.53 |                12 |                        0 |
| MinVar | quarterly     |               1.04 |     0.3  | [-0.69, +0.03] |           0.31 | 6.8%         | 17.4%     | -34.6%         |           1.04 |                 4 |                        0 |
| MinVar | fraction 0.02 |               1.05 |     0.26 | [-0.73, -0.03] |           0.26 | 6.0%         | 17.4%     | -33.7%         |           0.9  |               252 |                        0 |
| MinVar | annual        |               1.06 |     0.18 | [-0.81, -0.09] |           0.19 | 4.6%         | 17.9%     | -34.6%         |           0.56 |                 1 |                        0 |

## Figures

![Wealth on the test period](wealth.png)
![Sharpe against trading cost](cost_curve.png)
![Turnover against Sharpe](turnover_vs_sharpe.png)

## Latest target weights (for the next trade)

|       | 1/N   | MinVar   | Blend   | MLP   |
|:------|:------|:---------|:--------|:------|
| NoDur | 10.0% | 40.2%    | 25.1%   | 27.5% |
| Durbl | 10.0% | 0.0%     | 5.0%    | 3.4%  |
| Manuf | 10.0% | 0.0%     | 5.0%    | 5.4%  |
| Enrgy | 10.0% | 1.7%     | 5.8%    | 7.4%  |
| HiTec | 10.0% | 1.2%     | 5.6%    | 4.5%  |
| Telcm | 10.0% | 8.6%     | 9.3%    | 3.3%  |
| Shops | 10.0% | 13.8%    | 11.9%   | 6.9%  |
| Hlth  | 10.0% | 8.2%     | 9.1%    | 14.2% |
| Utils | 10.0% | 26.4%    | 18.2%   | 24.2% |
| Other | 10.0% | 0.0%     | 5.0%    | 3.3%  |

## How to read this

- The selection period is used to tune band thresholds and partial fractions and to pick the recommended strategy. The test period is scored once, afterwards.
- *Gross Sharpe* ignores costs; the gap to *Sharpe* is what trading cost you.
- Past performance is a weak guide: the confidence intervals are usually wide. A strategy that is not distinguishable from the reference is not evidence of skill.
- Research tool, not investment advice. Taxes, bid-ask spreads that vary with size, and minimum trade sizes are not modelled.

## Notes

- MLP: 3-seed ensemble trained on 1990-01-02 to 2012-06-26, early-stopped on 2012-06-27 to 2019-12-31, trained at 50 bps (the paper's cost regulariser).
- Because a model was trained, every strategy is selected on 2012-06-27 to 2019-12-31 only.
