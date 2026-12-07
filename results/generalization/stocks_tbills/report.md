# Generalisation: stocks_tbills

Assets (2): US_Stocks, TBills  
Data: 9066 daily returns, 1990-01-03 to 2025-12-31  
Selection period: 1991-01-02 to 2019-12-31 · Test period: 2020-01-02 to 2025-12-31  
Trading cost: 10 bps per dollar traded · Sharpe in excess of the risk-free column

## Your mix: how often to rebalance

- **How often to rebalance your mix:** `Yours | band 0.1`. It was the rule with the fewest trades that kept total drift (sum of |held − target|) under 10% on 95% of selection-period days (0.8 trades a year).
- On the test period it traded 1.2 times a year, cost 0.01% a year in trading, and drifted 4.4% on average, 9.2% on 95% of days and 10.0% at worst (within tolerance).
- Never rebalancing would have drifted up to 30% away on the test period (volatility 13.6% instead of 12.7% with monthly rebalancing).

Test period, your weights under each rule (cheapest first):

| strategy              |   trades per year |   ann turnover | cost drag   | avg drift   | drift95   | max drift   | ann return   | ann vol   |   sharpe |
|:----------------------|------------------:|---------------:|:------------|:------------|:----------|:------------|:-------------|:----------|---------:|
| Yours | never         |               0   |           0    | 0.00%       | 15.4%       | 27.8%     | 29.7%       | 11.0%        | 13.6%     |     0.63 |
| Yours | band 0.2      |               0.2 |           0.03 | 0.00%       | 9.5%        | 18.1%     | 20.0%       | 10.5%        | 13.1%     |     0.61 |
| Yours | annual        |               0.8 |           0.08 | 0.01%       | 5.1%        | 10.7%     | 18.2%       | 10.5%        | 12.4%     |     0.64 |
| Yours | band 0.1      |               1.2 |           0.12 | 0.01%       | 4.4%        | 9.2%      | 10.0%       | 10.8%        | 13.0%     |     0.64 |
| Yours | quarterly     |               3.8 |           0.15 | 0.02%       | 2.4%        | 6.6%      | 18.2%       | 10.5%        | 12.6%     |     0.63 |
| Yours | monthly       |              11.9 |           0.24 | 0.03%       | 1.3%        | 3.7%      | 13.9%       | 10.4%        | 12.7%     |     0.62 |
| Yours | daily         |             251.2 |           1.08 | 0.12%       | 0.0%        | 0.0%      | 0.0%        | 10.5%        | 12.9%     |     0.62 |
| Yours | fraction 0.02 |             251.8 |           0.12 | 0.01%       | 2.2%        | 4.7%      | 15.7%       | 10.5%        | 12.5%     |     0.63 |

## Which target to hold

Sharpe ranks strategies by return per unit of risk, not by how much risk you take. Compare targets here; choose how often to trade above.

- **Chosen on the selection period:** `Blend | band 0.3` (selection Sharpe 0.62).
- **On the untouched test period:** Sharpe 0.62 versus 0.62 for the reference `Yours | monthly`; difference -0.00, 95% CI [-0.14, +0.12].
- The difference is within what luck alone produces, so the data do not justify switching away from the simpler reference.
- With hindsight the best test strategy was `MinVar | monthly` (Sharpe 0.99); it was not knowable in advance unless it is also the chosen one.

## All strategies on the test period

Sorted by test Sharpe. *CI* is the 95% stationary-bootstrap interval for the Sharpe difference against `Yours | monthly`; an interval containing 0 means the two are not distinguishable. *Break-even* is the cost above which the strategy stops beating never trading the same target (0 = never better, inf = better at every cost tried).

| strategy               |   selection sharpe |   sharpe | ci             |   gross sharpe | ann return   | ann vol   | max drawdown   |   ann turnover |   trades per year |   breakeven vs never bps |
|:-----------------------|-------------------:|---------:|:---------------|---------------:|:-------------|:----------|:---------------|---------------:|------------------:|-------------------------:|
| MinVar | monthly       |               0.36 |     0.99 | [-0.08, +0.73] |           1.01 | 3.5%         | 0.6%      | -0.5%          |           0.08 |                12 |                      inf |
| MinVar | fraction 0.02 |               0.45 |     0.98 | [-0.06, +0.69] |           0.99 | 3.4%         | 0.6%      | -0.6%          |           0.05 |               252 |                      inf |
| MinVar | quarterly     |               0.46 |     0.84 | [-0.26, +0.61] |           0.85 | 3.4%         | 0.7%      | -0.6%          |           0.07 |                 4 |                      inf |
| MinVar | band 0.05     |               0.54 |     0.83 | [-0.11, +0.59] |           0.84 | 3.7%         | 0.9%      | -1.4%          |           0.06 |                 1 |                      inf |
| MinVar | daily         |               0.38 |     0.75 | [-0.26, +0.66] |           0.77 | 3.5%         | 0.9%      | -1.5%          |           0.19 |               251 |                       72 |
| Blend | fraction 0.02  |               0.53 |     0.65 | [-0.01, +0.06] |           0.66 | 6.4%         | 5.4%      | -9.1%          |           0.1  |               252 |                      inf |
| Blend | quarterly      |               0.53 |     0.65 | [-0.02, +0.07] |           0.66 | 6.4%         | 5.5%      | -9.0%          |           0.13 |                 4 |                      150 |
| Blend | annual         |               0.56 |     0.65 | [-0.03, +0.08] |           0.65 | 6.3%         | 5.2%      | -9.0%          |           0.06 |                 1 |                      inf |
| Blend | monthly        |               0.51 |     0.65 | [-0.00, +0.04] |           0.65 | 6.4%         | 5.5%      | -9.4%          |           0.22 |                12 |                       78 |
| 1/N | annual           |               0.55 |     0.64 | [-0.02, +0.06] |           0.64 | 9.3%         | 10.3%     | -17.4%         |           0.08 |                 1 |                      inf |
| Yours | annual         |               0.55 |     0.64 | [-0.01, +0.05] |           0.64 | 10.5%        | 12.4%     | -20.9%         |           0.08 |                 1 |                      inf |
| Yours | band 0.1       |               0.53 |     0.64 | [-0.01, +0.04] |           0.64 | 10.8%        | 13.0%     | -21.4%         |           0.12 |                 1 |                      115 |
| Blend | daily          |               0.51 |     0.63 | [-0.02, +0.05] |           0.65 | 6.5%         | 5.7%      | -10.1%         |           0.89 |               251 |                       20 |
| 1/N | quarterly        |               0.53 |     0.63 | [-0.02, +0.03] |           0.63 | 9.3%         | 10.5%     | -17.4%         |           0.16 |                 4 |                       60 |
| Yours | quarterly      |               0.53 |     0.63 | [-0.01, +0.02] |           0.63 | 10.5%        | 12.6%     | -20.9%         |           0.15 |                 4 |                       56 |
| 1/N | fraction 0.02    |               0.53 |     0.63 | [-0.01, +0.02] |           0.63 | 9.2%         | 10.4%     | -17.5%         |           0.12 |               252 |                       64 |
| Yours | fraction 0.02  |               0.53 |     0.63 | [-0.01, +0.02] |           0.63 | 10.5%        | 12.5%     | -20.9%         |           0.12 |               252 |                       55 |
| Yours | never          |               0.51 |     0.63 | [-0.06, +0.07] |           0.63 | 11.0%        | 13.6%     | -20.9%         |           0    |                 0 |                        0 |
| 1/N | never            |               0.5  |     0.62 | [-0.08, +0.08] |           0.62 | 9.8%         | 11.5%     | -17.4%         |           0    |                 0 |                        0 |
| Yours | monthly        |               0.52 |     0.62 | [+0.00, +0.00] |           0.62 | 10.4%        | 12.7%     | -21.3%         |           0.24 |                12 |                        0 |
| Yours | daily          |               0.52 |     0.62 | [-0.01, +0.02] |           0.63 | 10.5%        | 12.9%     | -21.6%         |           1.08 |               251 |                        4 |
| 1/N | monthly          |               0.52 |     0.62 | [-0.01, +0.00] |           0.62 | 9.2%         | 10.5%     | -17.9%         |           0.25 |                12 |                        0 |
| 1/N | daily            |               0.52 |     0.62 | [-0.02, +0.02] |           0.63 | 9.3%         | 10.7%     | -18.2%         |           1.13 |               251 |                        5 |
| Blend | never          |               0.49 |     0.62 | [-0.14, +0.12] |           0.62 | 6.7%         | 6.3%      | -9.0%          |           0    |                 0 |                        0 |
| Blend | band 0.3       |               0.62 |     0.62 | [-0.14, +0.12] |           0.62 | 6.7%         | 6.3%      | -9.0%          |           0    |                 0 |                        0 |
| 1/N | band 0.3         |               0.6  |     0.62 | [-0.09, +0.07] |           0.62 | 9.7%         | 11.4%     | -17.4%         |           0.05 |                 0 |                        0 |
| Yours | band 0.2       |               0.54 |     0.61 | [-0.06, +0.04] |           0.61 | 10.5%        | 13.1%     | -20.9%         |           0.03 |                 0 |                        0 |
| MinVar | annual        |               0.57 |     0.61 | [-0.30, +0.24] |           0.61 | 3.1%         | 0.4%      | -0.6%          |           0.02 |                 1 |                       15 |
| MinVar | never         |               0.48 |     0.61 | [-0.19, +0.16] |           0.61 | 3.2%         | 0.5%      | -0.7%          |           0    |                 0 |                        0 |

## Figures

![Wealth on the test period](wealth.png)
![Sharpe against trading cost](cost_curve.png)
![Turnover against Sharpe](turnover_vs_sharpe.png)

## Latest target weights (for the next trade)

|           | Yours   | 1/N   | MinVar   | Blend   |
|:----------|:--------|:------|:---------|:--------|
| US_Stocks | 60.0%   | 50.0% | 7.6%     | 28.8%   |
| TBills    | 40.0%   | 50.0% | 92.4%    | 71.2%   |

## How to read this

- The selection period is used to tune band thresholds and partial fractions and to pick the recommended strategy. The test period is scored once, afterwards.
- *Gross Sharpe* ignores costs; the gap to *Sharpe* is what trading cost you.
- Past performance is a weak guide: the confidence intervals are usually wide. A strategy that is not distinguishable from the reference is not evidence of skill.
- Research tool, not investment advice. Taxes, bid-ask spreads that vary with size, and minimum trade sizes are not modelled.
