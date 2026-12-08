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

## 2026-12-05 - Variations study (the proposal's "Variations" section)

185 runs per base model, 5 seeds per setting (`results/variations.csv`).
Means over seeds, validation, the policy traded daily as it was trained.

### Trading cost: costs act as a regulariser

Free-form MLP, trained and evaluated at the same cost:

| Cost (bps) | Score | Sharpe | Turnover / yr | Effective holdings | Best epoch |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.0240 | 0.72 | 18.8 | 6.3 | 10 |
| 5 | 0.0146 | 0.67 | 3.7 | 9.7 | 3 |
| 10 | 0.0145 | 0.67 | 2.1 | 9.8 | 6 |
| 25 | 0.0182 | 0.67 | 1.4 | 8.3 | 99 |
| 50 | 0.0205 | 0.67 | 1.1 | 6.6 | 150 |

The train-cost x evaluation-cost grid gives the surprising part. **The model
trained at 50 bps is the best free-form model at every evaluation cost,
including zero** (score 0.0259 at 0 bps, vs 0.0240 for the model trained at
0 bps). At 5-10 bps, the network's cheapest escape from the noise is to stay
near 1/N and stop early (best epoch 3-6). At 25-50 bps, the cost term
penalises day-to-day changes so heavily that the only profitable thing left
is a persistent, lower-volatility allocation, and the network keeps
improving for 100+ epochs without overfitting. Charging for turnover during
training works like a strong smoothness prior.

For the tilt model, training at 0 bps produces a near-degenerate policy:
validation Sharpe 1.03 with **85x annual turnover** and about 2.4 effective
holdings. It is exploiting short-horizon predictability in daily industry
returns (consistent with the lead-lag effects documented for portfolio
returns), and the edge disappears at 5 bps (score 0.0196) and turns into
heavy losses at 25 bps (-0.15). Short-horizon signal exists, but it cannot be
traded.

### Lookback: longer windows are slightly better and calmer

Free-form model at 10 bps: score 0.0125 (5 days), 0.0128 (20), 0.0130 (60),
0.0144 (126), 0.0141 (252); seed standard deviation about 0.002, so only
the short-vs-long difference is meaningful. Turnover falls from 2.6 to 1.4
per year as the window grows. The tilt model is flat (0.0330-0.0331) at
every lookback because it stays close to minimum variance.

### Risk penalty: a clean frontier, until the network chases variance

Free-form: raising the penalty from 0 to 10 lowers volatility from 13.1% to
12.3% at a small cost in return. At 20, the network tries to imitate a
minimum-variance portfolio from scratch: turnover jumps to 20.6 per year,
effective holdings drop to 5, and the Sharpe ratio falls to 0.50. Hand it
the minimum-variance portfolio as a prior, and the tilt model's volatility
stays at 10.8% for every penalty. This is the strongest evidence that
*structure* (the prior), not *learning*, delivers the risk reduction.

### Architecture

| Base | Linear | MLP | LSTM |
| --- | --- | --- | --- |
| Free-form | -0.0144 (turnover 27/yr) | **0.0145** (2.1/yr) | 0.0049 (9.0/yr) |
| Tilt around MinVar | 0.0322 | **0.0331** | 0.0331 |

Without a prior, the linear policy maps feature noise straight into weights
and trades 27x a year. The MLP with heavy weight decay and dropout is the
calmest. With a prior, all three are within 0.001.

**Decisions for the final grid:**

1. Add a second learned target, **MLP-free**: the free-form MLP with its
   training cost chosen on validation. At a 10 bps evaluation cost the best
   training cost is 50 bps (validation score 0.0248 vs 0.0145).
2. Keep **MLP-tilt** (the minimum-variance tilt model) as the main learned
   target.

## 2026-12-05 - Final test run (2020-2025): validation rankings did not survive

All choices were frozen on validation before this run: the MLP configs,
MLP-free's training cost (50 bps), band thresholds, constant fractions and
gate early stopping. Ten-seed ensembles; one gate per target and cost level.
Full grid in `results/final_grid.csv`, summary in `figures/table1_*.md`.

Test Sharpe ratios at 10 bps, with 95% bootstrap intervals for the difference
from 1/N traded monthly:

| Target | Monthly | Constant fraction | Learned gate |
| --- | --- | --- | --- |
| 1/N | **0.60** | 0.61 (-0.00, +0.02) | 0.61 (-0.00, +0.02) |
| MLP-free | 0.51 (-0.28, +0.10) | 0.52 (-0.28, +0.10) | 0.51 (-0.28, +0.10) |
| MinVar | 0.31 (-0.69, +0.02) | 0.26 (-0.72, -0.02) | 0.27 (-0.75, -0.00) |
| MLP-tilt | 0.31 (-0.70, +0.02) | 0.26 (-0.73, -0.02) | 0.24 (-0.79, -0.03) |
| TwoStage | 0.22 (-0.84, +0.04) | 0.52 (-0.42, +0.20) | 0.36 (-0.67, +0.15) |

What happened:

- **The validation winner was a test loser.** MinVar and MLP-tilt led on
  validation (Sharpe 0.78-0.82) and were the worst non-TwoStage targets on
  test. Their average test weights were 38% consumer non-durables, 24%
  health, 12% utilities, and about 2% high tech and 0% durables. In 2020-2025,
  durables (+29%/yr) and high tech (+23%/yr) led while non-durables returned
  +5%/yr. MinVar did what it promises (volatility 17.1% vs 20.3% for 1/N, a
  smaller COVID drawdown of -33% vs -36%, and a smaller 2022 loss of -13% vs
  -17%), but the low-volatility tilt cost far more in return than it saved
  in risk.
- **1/N won, as DeMiguel et al. (2009) would predict.** No target beats 1/N
  monthly with an interval that excludes zero. Several do significantly
  worse.
- **MLP-free was the best learned target** (0.51). Cost-regularised training
  kept it close to 1/N (it is the only learned model that holds every
  industry), so it lost less when the low-volatility bet failed.
- **How to trade matters most when the target is noisy.** For TwoStage, whose
  ridge forecasts flip the mean-variance optimiser between corner portfolios,
  trading 2% of the gap per day instead of fully each month raised the test
  Sharpe from 0.22 to 0.52 and cut turnover from 11.5 to 4.8 per year. For
  stable targets (1/N, MLP-free), every rule is within 0.02.
- **The gate became genuinely state-dependent.** Unlike the notebook's
  constant, the MLP-tilt gate's fraction has a +0.73 correlation with 20-day
  market volatility. It trades almost nothing in calm markets (median 0.1%)
  and fully during the COVID crash, the 2022 sell-off and the April 2025
  shock. The 1/N and MLP-free gates correlate +0.87 and +0.91 with
  volatility. It still does not beat a tuned constant fraction on test:
  learning *when* to trade worked, but it did not make money here.

**Decision:** report these results as they are. The paper's contribution is
the decomposition and the lesson that, with costs and honest testing,
structure and regularisation matter more than model capacity, and that
validation-period winners can be regime bets.

## 2026-12-06 - Walk-forward evaluation over 21 test years

The fixed split rests on one validation window. To check whether the
2020-2025 result was systematic or one regime, we re-ran the selection
process every year: for each test year Y from 2005 to 2025, every candidate
is retrained on 1990..Y-6, scored on Y-5..Y-1, and tested on Y (3 seeds,
monthly trading, 10 bps). "Selected" picks the candidate with the best
score over the previous five years, using only information available at
the time (`scripts/run_walkforward.py`, `results/walkforward_*.csv`).

| Strategy, 2005-2025 | Sharpe | Volatility | Max drawdown |
| --- | --- | --- | --- |
| 1/N | 0.545 | 18.6% | -52.8% |
| MinVar | 0.556 | 14.8% | -37.2% |
| 50/50 MinVar + 1/N | 0.562 | 16.3% | -44.8% |
| MLP-free, trained at 10 bps | 0.548 | 17.6% | -47.6% |
| MLP-free, trained at 50 bps | 0.514 | 17.4% | -48.9% |
| MLP-tilt around MinVar | 0.556 | 14.8% | -37.2% |
| MLP-tilt around 1/N, trained at 50 bps | 0.511 | 17.9% | -50.0% |
| **Selected on the last 5 years** | 0.526 | 15.8% | -45.5% |

No Sharpe difference from 1/N is significant (all bootstrap intervals
include zero).

What this changes:

- **MinVar's 2020-2025 loss was one regime, not a broken method.** Over 21
  years it ties 1/N on Sharpe with 4 points less volatility and a much
  smaller worst drawdown. Year by year it beats 1/N in 9 of 21 years, and
  its worst stretch is 2023-2025 (tech-led).
- **Choosing on recent performance does not help.** The year-by-year
  selection picked MLP-tilt/MinVar in 17 of 21 years and ended below every
  fixed choice except the two 50 bps models. Five years of history is not
  enough to tell skill from regime.
- **Correction to an earlier finding.** Training at 50 bps was the best
  free-form choice on 2015-2019, but over 21 years it is slightly worse
  than training at the true 10 bps (0.514 vs 0.548). The regularising
  effect is real (smoother, lower-turnover targets), but whether it pays off
  depends on the period. We report the earlier result as period-specific.

## 2026-12-06 - Why training at a high cost changed the policy

Hypothesis: the 50 bps training cost acts as a smoothness regulariser. Test:
train the free-form MLP at the true 10 bps and either (a) add a penalty on
squared day-to-day target changes, or (b) smooth its trained targets with an
exponential moving average. 5 seeds, 10 bps evaluation
(`scripts/run_mechanism.py`, `results/mechanism.csv`).

| Variant | Val score | Val Sharpe | Daily target change | Effective holdings | Best epoch |
| --- | --- | --- | --- | --- | --- |
| Trained at 10 bps | 0.0145 | 0.668 | 0.0062 | 9.8 | 6 |
| Trained at 50 bps | 0.0248 | 0.707 | 0.0000 | 6.6 | 150 |
| 10 bps + smoothness penalty (any weight 1-30) | 0.0245 | 0.704 | 0.0000 | 6.7-6.8 | 150 |
| 10 bps + EMA smoothing, 60-day half-life | 0.0157 | 0.679 | 0.0004 | 9.9 | 6 |

- **Confirmed: it is smoothness, not cost.** A smoothness penalty at the
  true cost reproduces the 50 bps model almost exactly, for every penalty
  weight from 1 to 30.
- **But smoothing is not something you can add afterwards.** Smoothing the
  10 bps model's targets after training barely helps. The penalty changes
  *what the network learns*.
- **What it learns is a static portfolio.** With the penalty, the daily
  target change drops to zero: the network ignores its features and
  outputs one fixed, less diversified allocation (6.7 effective holdings).
  It keeps training for all 150 epochs because a constant cannot overfit
  daily noise. So the "regularised" network is really *learning a static
  portfolio by gradient descent*, and that portfolio leaned defensive.
- This explains both the validation gain (a good static defensive mix for
  2015-2019) and its disappearance on test and in the walk-forward. On test
  the 10 bps model, which stays near 1/N, has Sharpe 0.61 vs 0.51.

## 2026-12-06 - Seed and year robustness of the test results

- **Seeds do not drive the results.** Evaluated one seed at a time, MLP-free's
  test Sharpe ranges 0.504-0.520 (s.d. 0.005) and MLP-tilt's 0.305-0.311
  (s.d. 0.002). The gaps between strategies are 20-60 times larger than the
  seed noise, so the uncertainty that matters is market uncertainty (the
  bootstrap intervals), not training randomness (`results/test_by_seed.csv`).
- **Year by year** (`results/test_by_year.csv`, Figure 10), MinVar's
  underperformance is concentrated in 2021 and 2023-2025, and it beat 1/N
  in 2022, the bear market. Over the 21-year walk-forward MinVar beats 1/N in
  9 years, with its largest losses in 2023 and 2024.

## 2026-12-07 - From a class experiment to a tool: bring your own data

**Why.** Everything so far answers our question for one dataset. The
question itself ("what to hold, how often to trade back to it, and is the
best-looking choice better than a simple one?") is one every portfolio
faces. Three kinds of user would ask it:

1. An investor with a fixed mix (60/40, a three-fund portfolio) asking how
   often to rebalance.
2. A student or quant asking whether an allocation method beats 1/N after
   costs or just got lucky.
3. Anyone asking what to trade today and whether it is worth the cost.

**What we built.** `rebalance evaluate --returns file.csv` runs our
protocol on any CSV of prices or returns (daily, weekly or monthly). It
builds causal targets, applies every trading rule, and tunes and selects
on the earlier years only. It then scores the later years once, with
bootstrap intervals against a reference and a cost grid. `recommend`
accepts the same files plus holdings in weights or dollars.

**A design decision we had to rethink.** The first version ranked every
strategy by Sharpe. On a 60/40 stocks/T-bills mix this said nothing: every
rule scored 0.61–0.64. That is expected, because with a risk-free asset
every static mix has the same Sharpe. What rebalancing a fixed mix buys is
staying at the risk you chose. For fixed weights, the report therefore
recommends the rule with the fewest trades whose drift (sum of |held −
target|) stays under a tolerance on 95% of selection days. We first used
the *maximum* drift, but a single crash day then ruled out every rule
except daily trading. A band set at the tolerance is the natural
candidate, so it is always included.

**Generalisation results** (`scripts/run_generalization.py`, test
2020–2025, 10 bps; when the MLP is trained, every strategy is selected on
2012–2019):

| Universe | Chosen on selection | Test Sharpe vs 1/N monthly | Difference [95% CI] | Best in hindsight |
| --- | --- | --- | --- | --- |
| 10 industries, daily | Blend, monthly | 0.48 vs 0.60 | −0.12 [−0.29, +0.02] | 1/N annual, 0.65 |
| 49 industries, daily | MLP, band 0.15 | 0.56 vs 0.56 | +0.00 [−0.22, +0.24] | 1/N annual, 0.58 |
| 10 industries, weekly | MinVar, monthly | 0.50 vs 0.75 | −0.25 [−0.62, +0.06] | 1/N annual, 0.80 |
| Stocks/T-bills 60/40 | Blend, band 0.3 | 0.62 vs 0.62 (yours) | −0.00 [−0.14, +0.12] | MinVar monthly, 0.99 |

- **Consistency check passed.** Through the generic tool, 1/N monthly on
  10 industries has test Sharpe 0.602, the same as in the main pipeline.
- **The main finding holds on every universe.** Selection picked a
  different strategy each time (a blend, the MLP, MinVar). None beat 1/N
  traded monthly on new data. The learned MLP had the highest selection
  Sharpe on 49 industries (1.17) and only tied on test.
- **Less trading was best in hindsight on all three equity universes.**
  1/N rebalanced annually beat monthly by 0.02–0.05, but the two were equal
  on the selection period. So this is most likely a 2020–2025 effect (the
  winning industries kept winning, and rebalancing sells winners), not a
  rule we could have known in advance.
- **More assets make frequent trading costlier.** For 1/N, daily
  rebalancing stops beating never trading above 33 bps with 10 industries,
  but above 15 bps with 49.
- **60/40:** a 10% drift band traded 1.2 times a year and kept 95% of days
  within tolerance. Never rebalancing drifted up to 30 points. Minimum
  variance (mostly T-bills, de-risking when volatility rises) had the best
  test Sharpe, 0.99. This matches the volatility-management literature, but
  it had the *worst* selection Sharpe (0.36) and its interval includes 0.


## 2026-12-08 - Fixes after two outside reviews

Two reviews (Claude and ChatGPT) found the work sound but flagged a few
problems. What we fixed and ran:

- **The target walk-forward was not really continuous.**
  `scripts/run_walkforward.py` backtested each year on its own and joined
  the returns, so every year started at the new target for free, and
  switching models between years cost nothing. It now joins each
  strategy's yearly targets and runs one backtest over 2005-2025, so
  holdings and costs carry across years. A new test checks that switching
  targets at a year boundary is charged. The numbers barely moved (at most
  0.002 Sharpe): 1/N 0.545, MinVar 0.555, blend 0.562, selected on last 5
  years 0.524 (was 0.526). MinVar still beats 1/N in 9 of 21 years.
- **"We ran the test period once" was not accurate.** `run_spec` computes
  test numbers next to validation numbers for every search and variation
  run. Selection only ever used validation, but the paper now says this
  plainly and marks which studies we added after seeing the test results
  (the walk-forwards, the mechanism test, the 0.5%/1% fractions, the other
  portfolios and the ablation below).
- **Intervals for the comparisons the hypotheses are about**
  (`scripts/run_contrasts.py`, test 2020-2025, 10 bps): gate minus tuned
  constant fraction is -0.02 [-0.19, +0.12] for MLP-tilt and -0.16 [-0.44,
  +0.14] for TwoStage; MLP-tilt minus its MinVar prior is +0.002 [-0.003,
  +0.007]. None of these differences is significant.
- **Do the networks use their inputs?** (`scripts/run_constant_ablation.py`,
  added after seeing the test results.) We trained a "network" with no
  inputs, just ten learned logits starting at 1/N, with the free-form MLP's
  exact settings at 10 and 50 bps, 10 seeds each. At both costs it ends up
  at the same mix as MLP-free @50 (about 24% nondurables, 22% utilities,
  15% health; total weight difference 0.02) with the same test Sharpe
  (0.51 vs 0.51, difference -0.001 [-0.006, +0.004]). So the 50 bps
  network learned a fixed portfolio, not a signal. MLP-free @10 only stayed
  near 1/N because early stopping ended training after a few epochs.
- **Figure 3** now shows training vs validation score per epoch for the
  notebook replica, MLP-free @50 and MLP-tilt, from saved histories.
- Small fixes: the README search size (60 configs, not 40), a wrong test
  reference in `features.py`, and a legend on the walk-forward figure.
