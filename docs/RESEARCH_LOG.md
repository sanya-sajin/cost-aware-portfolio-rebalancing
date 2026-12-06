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
