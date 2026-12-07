# Generalisation: ind49_daily

Assets (49): Agric, Food, Soda, Beer, Smoke, Toys, Fun, Books, Hshld, Clths, Hlth, MedEq ...  
Data: 9319 daily returns, 1989-01-03 to 2025-12-31  
Selection period: 2012-06-27 to 2019-12-31 · Test period: 2020-01-02 to 2025-12-31  
Trading cost: 10 bps per dollar traded · Sharpe in excess of the risk-free column

## Which target to hold

- **Chosen on the selection period:** `MLP | band 0.15` (selection Sharpe 1.17).
- **On the untouched test period:** Sharpe 0.56 versus 0.56 for the reference `1/N | monthly`; difference +0.00, 95% CI [-0.22, +0.24].
- The difference is within what luck alone produces, so the data do not justify switching away from the simpler reference.
- With hindsight the best test strategy was `1/N | annual` (Sharpe 0.58); it was not knowable in advance unless it is also the chosen one.
- **Least effort for 1/N:** `1/N | never` trades 0 times a year (turnover 0.00/yr) and is not distinguishably worse than the reference.

## All strategies on the test period

Sorted by test Sharpe. *CI* is the 95% stationary-bootstrap interval for the Sharpe difference against `1/N | monthly`; an interval containing 0 means the two are not distinguishable. *Break-even* is the cost above which the strategy stops beating never trading the same target (0 = never better, inf = better at every cost tried).

| strategy               |   selection sharpe |   sharpe | ci             |   gross sharpe | ann return   | ann vol   | max drawdown   |   ann turnover |   trades per year |   breakeven vs never bps |
|:-----------------------|-------------------:|---------:|:---------------|---------------:|:-------------|:----------|:---------------|---------------:|------------------:|-------------------------:|
| 1/N | annual           |               0.98 |     0.58 | [-0.01, +0.07] |           0.58 | 13.7%        | 21.1%     | -38.0%         |           0.12 |                 1 |                      inf |
| 1/N | fraction 0.02    |               0.96 |     0.57 | [+0.00, +0.03] |           0.57 | 13.5%        | 21.3%     | -38.1%         |           0.23 |               252 |                      154 |
| 1/N | quarterly        |               0.96 |     0.57 | [+0.00, +0.03] |           0.57 | 13.5%        | 21.4%     | -38.0%         |           0.28 |                 4 |                      118 |
| 1/N | daily            |               0.94 |     0.56 | [-0.01, +0.01] |           0.57 | 13.4%        | 21.5%     | -38.4%         |           2.13 |               252 |                       15 |
| MLP | band 0.15        |               1.17 |     0.56 | [-0.22, +0.24] |           0.56 | 11.8%        | 17.8%     | -33.9%         |           0.13 |                 1 |                      inf |
| 1/N | monthly          |               0.95 |     0.56 | [+0.00, +0.00] |           0.56 | 13.2%        | 21.4%     | -38.2%         |           0.46 |                12 |                       12 |
| 1/N | never            |               0.99 |     0.56 | [-0.09, +0.08] |           0.56 | 13.3%        | 21.7%     | -38.0%         |           0    |                 0 |                        0 |
| MLP | annual           |               1.12 |     0.55 | [-0.23, +0.23] |           0.56 | 11.8%        | 17.8%     | -33.9%         |           0.11 |                 1 |                      inf |
| 1/N | band 0.3         |               0.99 |     0.55 | [-0.07, +0.05] |           0.55 | 13.1%        | 21.5%     | -38.0%         |           0.05 |                 0 |                        0 |
| MLP | fraction 0.02    |               1.11 |     0.54 | [-0.24, +0.21] |           0.54 | 11.5%        | 17.9%     | -34.0%         |           0.2  |               252 |                      inf |
| MLP | quarterly        |               1.11 |     0.54 | [-0.24, +0.20] |           0.54 | 11.5%        | 18.0%     | -33.9%         |           0.24 |                 4 |                      152 |
| MLP | daily            |               1.09 |     0.53 | [-0.24, +0.20] |           0.54 | 11.4%        | 18.1%     | -34.2%         |           1.97 |               252 |                       25 |
| Blend | band 0.1       |               1.1  |     0.53 | [-0.24, +0.16] |           0.54 | 11.3%        | 17.9%     | -32.2%         |           2.06 |                14 |                       31 |
| MLP | monthly          |               1.11 |     0.53 | [-0.25, +0.19] |           0.53 | 11.3%        | 18.0%     | -34.1%         |           0.42 |                12 |                       54 |
| Blend | daily          |               1.08 |     0.52 | [-0.25, +0.15] |           0.55 | 11.2%        | 17.9%     | -32.2%         |           4.36 |               252 |                       17 |
| MLP | never            |               1.12 |     0.52 | [-0.24, +0.16] |           0.52 | 11.1%        | 18.0%     | -33.9%         |           0    |                 0 |                        0 |
| Blend | never          |               1.04 |     0.51 | [-0.19, +0.09] |           0.51 | 11.3%        | 19.3%     | -35.5%         |           0    |                 0 |                        0 |
| Blend | fraction 0.05  |               1.09 |     0.49 | [-0.24, +0.10] |           0.5  | 10.6%        | 18.1%     | -34.4%         |           1.26 |               252 |                        0 |
| Blend | quarterly      |               1.07 |     0.49 | [-0.25, +0.11] |           0.5  | 10.6%        | 18.2%     | -35.5%         |           1.04 |                 4 |                        0 |
| Blend | monthly        |               1.09 |     0.49 | [-0.26, +0.11] |           0.5  | 10.5%        | 18.0%     | -34.1%         |           1.63 |                12 |                        0 |
| Blend | annual         |               1.06 |     0.46 | [-0.26, +0.06] |           0.46 | 10.0%        | 18.5%     | -35.5%         |           0.45 |                 1 |                        0 |
| MinVar | daily         |               1.15 |     0.43 | [-0.66, +0.29] |           0.47 | 8.7%         | 15.9%     | -25.6%         |           6.48 |               252 |                       12 |
| MinVar | never         |               0.93 |     0.42 | [-0.52, +0.21] |           0.42 | 9.1%         | 17.8%     | -33.1%         |           0    |                 0 |                        0 |
| MinVar | band 0.3      |               1.17 |     0.4  | [-0.70, +0.27] |           0.42 | 8.3%         | 15.9%     | -25.7%         |           3.01 |                 8 |                        2 |
| MinVar | monthly       |               1.16 |     0.35 | [-0.70, +0.20] |           0.37 | 7.5%         | 16.2%     | -29.9%         |           2.89 |                12 |                        0 |
| MinVar | quarterly     |               1.12 |     0.35 | [-0.68, +0.18] |           0.36 | 7.5%         | 16.6%     | -33.1%         |           1.87 |                 4 |                        0 |
| MinVar | fraction 0.05 |               1.16 |     0.35 | [-0.67, +0.17] |           0.36 | 7.4%         | 16.3%     | -30.6%         |           2.25 |               252 |                        0 |
| MinVar | annual        |               1.07 |     0.27 | [-0.70, +0.06] |           0.27 | 6.1%         | 17.0%     | -33.1%         |           0.83 |                 1 |                        0 |

## Figures

![Wealth on the test period](wealth.png)
![Sharpe against trading cost](cost_curve.png)
![Turnover against Sharpe](turnover_vs_sharpe.png)

## Latest target weights (for the next trade)

|       | 1/N   | MinVar   | Blend   | MLP   |
|:------|:------|:---------|:--------|:------|
| Agric | 2.0%  | 0.0%     | 1.0%    | 2.8%  |
| Food  | 2.0%  | 13.4%    | 7.7%    | 7.0%  |
| Soda  | 2.0%  | 17.3%    | 9.7%    | 4.9%  |
| Beer  | 2.0%  | 0.8%     | 1.4%    | 7.0%  |
| Smoke | 2.0%  | 11.7%    | 6.9%    | 7.2%  |
| Toys  | 2.0%  | 0.0%     | 1.0%    | 0.9%  |
| Fun   | 2.0%  | 0.2%     | 1.1%    | 0.8%  |
| Books | 2.0%  | 0.0%     | 1.0%    | 0.7%  |
| Hshld | 2.0%  | 5.3%     | 3.7%    | 5.9%  |
| Clths | 2.0%  | 0.0%     | 1.0%    | 0.8%  |
| Hlth  | 2.0%  | 4.5%     | 3.3%    | 1.3%  |
| MedEq | 2.0%  | 0.0%     | 1.0%    | 4.0%  |
| Drugs | 2.0%  | 2.6%     | 2.3%    | 4.0%  |
| Chems | 2.0%  | 0.0%     | 1.0%    | 0.6%  |
| Rubbr | 2.0%  | 0.0%     | 1.0%    | 1.6%  |
| Txtls | 2.0%  | 0.0%     | 1.0%    | 0.6%  |
| BldMt | 2.0%  | 0.0%     | 1.0%    | 0.6%  |
| Cnstr | 2.0%  | 0.0%     | 1.0%    | 0.6%  |
| Steel | 2.0%  | 0.0%     | 1.0%    | 0.6%  |
| FabPr | 2.0%  | 0.0%     | 1.0%    | 0.6%  |
| Mach  | 2.0%  | 0.0%     | 1.0%    | 0.7%  |
| ElcEq | 2.0%  | 0.0%     | 1.0%    | 0.8%  |
| Autos | 2.0%  | 0.0%     | 1.0%    | 0.6%  |
| Aero  | 2.0%  | 0.0%     | 1.0%    | 1.3%  |
| Ships | 2.0%  | 0.0%     | 1.0%    | 2.5%  |
| Guns  | 2.0%  | 5.0%     | 3.5%    | 5.9%  |
| Gold  | 2.0%  | 1.0%     | 1.5%    | 4.5%  |
| Mines | 2.0%  | 0.0%     | 1.0%    | 0.8%  |
| Coal  | 2.0%  | 0.4%     | 1.2%    | 1.0%  |
| Oil   | 2.0%  | 1.5%     | 1.8%    | 2.6%  |
| Util  | 2.0%  | 13.2%    | 7.6%    | 7.6%  |
| Telcm | 2.0%  | 0.1%     | 1.1%    | 0.8%  |
| PerSv | 2.0%  | 0.0%     | 1.0%    | 0.9%  |
| BusSv | 2.0%  | 0.0%     | 1.0%    | 0.7%  |
| Hardw | 2.0%  | 0.0%     | 1.0%    | 1.0%  |
| Softw | 2.0%  | 10.6%    | 6.3%    | 1.3%  |
| Chips | 2.0%  | 0.0%     | 1.0%    | 0.8%  |
| LabEq | 2.0%  | 0.0%     | 1.0%    | 0.8%  |
| Paper | 2.0%  | 0.0%     | 1.0%    | 0.8%  |
| Boxes | 2.0%  | 0.0%     | 1.0%    | 0.9%  |
| Trans | 2.0%  | 0.0%     | 1.0%    | 0.7%  |
| Whlsl | 2.0%  | 8.6%     | 5.3%    | 1.3%  |
| Rtail | 2.0%  | 3.4%     | 2.7%    | 1.7%  |
| Meals | 2.0%  | 0.0%     | 1.0%    | 4.1%  |
| Banks | 2.0%  | 0.0%     | 1.0%    | 0.7%  |
| Insur | 2.0%  | 0.5%     | 1.3%    | 0.8%  |
| RlEst | 2.0%  | 0.0%     | 1.0%    | 0.7%  |
| Fin   | 2.0%  | 0.0%     | 1.0%    | 0.7%  |
| Other | 2.0%  | 0.0%     | 1.0%    | 0.6%  |

## How to read this

- The selection period is used to tune band thresholds and partial fractions and to pick the recommended strategy. The test period is scored once, afterwards.
- *Gross Sharpe* ignores costs; the gap to *Sharpe* is what trading cost you.
- Past performance is a weak guide: the confidence intervals are usually wide. A strategy that is not distinguishable from the reference is not evidence of skill.
- Research tool, not investment advice. Taxes, bid-ask spreads that vary with size, and minimum trade sizes are not modelled.

## Notes

- MLP: 3-seed ensemble trained on 1990-01-02 to 2012-06-26, early-stopped on 2012-06-27 to 2019-12-31, trained at 50 bps (the paper's cost regulariser).
- Because a model was trained, every strategy is selected on 2012-06-27 to 2019-12-31 only.
