# Research log

A dated record of what we tried, what we saw, and what we decided next.
Numbers are on the **validation period (2015-2019)** at **10 bps** unless
stated; the test period (2020-2025) is not looked at until the final run.
"Score" is the training objective: annualised mean - 5 x variance of daily
net returns.

## 2026-12-05 - Starting point and assessment

Soumya's notebook trains a 65-32-10 MLP end to end on net returns and a
second network that decides how far to trade toward its target. Problems
found when reviewing it against the course rubric and the proposal:

- Model selection and reporting both used 2015-2019: no untouched test set.
- The learned rebalancing fraction was 28.7% +/- 1.3 points: effectively a
  constant, so "adaptive" rebalancing was not shown.
- The MLP was never compared with 1/N on the same period, and it traded
  daily while the benchmark traded monthly.
- One seed, one 25-year batch, no regularisation; validation score peaked at
  epoch 22 of 100 and then fell.

**Decision:** restructure as a controlled experiment that separates *what to
hold* (allocation target) from *how to trade* (trading rule), fix splits in
advance (train 1990-2014, validation 2015-2019, test 2020-2025), and add the
proposal's missing baselines and variations.

## 2026-12-05 - Real data loaded, benchmark reproduced

The new loader reproduces the notebook's monthly 1/N result exactly
($13.3281 per $1 over 1990-2014, test `tests/test_real_data.py`).

Classical baselines on validation:

| Target | Rule | Score | Sharpe | Volatility | Turnover / yr |
| --- | --- | --- | --- | --- | --- |
| 1/N | daily | 0.0139 | 0.671 | 12.8% | 1.09 |
| 1/N | monthly | 0.0146 | 0.676 | 12.8% | 0.24 |
| 1/N | buy and hold | 0.0156 | 0.684 | 12.8% | 0 |
| MinVar | daily | 0.0330 | 0.751 | 10.8% | 2.72 |
| MinVar | monthly | **0.0364** | **0.784** | 10.8% | 1.33 |
| MinVar | buy and hold | 0.0292 | 0.722 | 11.0% | 0 |

Minimum variance is the bar to beat, not 1/N: with a variance penalty in the
objective, lowering volatility by 2 points is worth more than any plausible
return forecast. Trading less often helps 1/N slightly even at 10 bps.

## 2026-12-05 - First end-to-end MLP overfits immediately

With the 108 multi-horizon features, the MLP's best validation score comes at
**epoch 1** (0.0124), when its softmax output is still almost uniform
(effective number of holdings 9.8 of 10). Training score then rises from
-0.06 to +0.13 by epoch 60 while validation falls to -0.0005. The 65 notebook
features behave the same way (best epoch 10, 0.0111). In both cases the
"best" model is 1/N plus noise, and it does worse than 1/N itself.

Interpretation: daily industry returns have very little predictable signal
relative to noise, and a free-form softmax policy has enough capacity to
memorise 1990-2014. Early stopping alone cannot fix this, because the useful
part of the fit is smaller than the noise it picks up.

**Decision:** two changes, each to be tested rather than assumed.

1. **Learn tilts around a prior instead of weights from scratch.** The policy
   outputs `softmax(log w_prior + s * f(x))`, with the last layer initialised
   to zero so training starts exactly at the prior (1/N or minimum variance).
   This is shrinkage toward a sensible portfolio, the same idea behind
   Ledoit-Wolf, but applied to the decision.
2. **Search much stronger regularisation:** weight decay up to 0.1, learning
   rates down to 1e-4, smaller networks.

## 2026-12-05 - Random search: the prior matters, the network barely does

60 random configurations (prior, feature set, width/depth, learning rate,
weight decay, dropout, chunk length), one seed each, scored on validation
(`results/search.csv`).

| Prior the policy tilts around | Mean score | Best score | Best score if traded monthly |
| --- | --- | --- | --- |
| none (free-form softmax) | 0.0104 | 0.0144 | 0.0157 |
| 1/N | 0.0143 | 0.0146 | 0.0167 |
| minimum variance | 0.0330 | **0.0331** | 0.0366 |

Within each prior, all 17-25 configurations land within about 0.0003 of
each other. Architecture, learning rate and regularisation hardly matter;
the starting portfolio decides almost everything. The best free-form model
only matches 1/N, and the notebook's own configuration (config 0) scores
0.0076 with turnover of 10x per year, half of 1/N's score.

The best overall policy (32 hidden units, weight decay 0.1, multi-horizon
features, minimum-variance prior) moves on average only 0.015 of the
portfolio away from minimum variance. It has learned that the best tilt is
almost no tilt.

**Decisions:**

1. Run the proposal's variations around **two** base models. The tilt model
   decides the final comparison, but it barely moves, so it cannot show how
   cost, lookback or risk penalty change what a network learns. The best
   free-form model (config 41: 64-32, weight decay 0.1, dropout 0.3,
   notebook features) can show that.
2. Keep the minimum-variance tilt model as the "MLP" target in the final
   grid. If it ties minimum variance on test, that answers H1 and H4.
