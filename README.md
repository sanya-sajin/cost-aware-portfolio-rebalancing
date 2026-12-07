# Cost-Aware Portfolio Rebalancing

**What to hold or how to trade?** This project separates the value of a *learned allocation* (which weights to target) from the value of a *learned rebalancing rule* (how far to trade toward the target each day) when every trade costs money.

[![tests](https://github.com/sanya-sajin/cost-aware-portfolio-rebalancing/actions/workflows/tests.yml/badge.svg)](https://github.com/sanya-sajin/cost-aware-portfolio-rebalancing/actions/workflows/tests.yml)

## Why this matters, and who it helps

Anyone who holds more than one asset faces two decisions: what mix to hold, and how often to trade back to it as prices drift. Machine-learning work on portfolios almost always studies only the first, and usually ignores trading costs. Yet a model that looks good before costs can lose money once its trades are paid for, and a well-chosen trading rule can rescue a noisy model.

This project answers both questions honestly: neural networks are trained **end to end on net-of-cost performance** (the gradient flows through a differentiable simulation of drift, trading and costs), and every learned component is compared against strong, tuned classical baselines on data that no model or hyperparameter choice ever saw.

The same evaluation protocol is packaged as a command-line tool, so the answer is not limited to our dataset:

- **An investor with a fixed mix** (60/40, a three-fund portfolio) can ask *how often should I rebalance, and what does it cost me?*
- **A student or quant with an allocation method** can ask *does it really beat 1/N after costs, or did it get lucky on one period?*
- **Anyone holding a portfolio today** can ask *what should I trade now, and is it worth the cost?*

## Try it in one minute

```bash
git clone https://github.com/sanya-sajin/cost-aware-portfolio-rebalancing.git
cd cost-aware-portfolio-rebalancing
pip install -e ".[dev]"     # Python 3.10+
make demo                   # offline, about 30 s
```

`make demo` uses the example file of US stocks and T-bills in [`examples/`](examples/). It first prints today's trades for a 60/40 portfolio that has drifted to 72/28, then writes `report/report.md`: which rebalancing rule kept the mix in range with the fewest trades, and whether any other allocation beat it after costs on 2020–2025. `make test` runs the unit tests (no internet needed).

<!-- RESULTS:START -->
## Key results

Test period 2020–2025, net of 10 bps costs. Every model, threshold and stopping point was chosen on 2015–2019 before this run.

| Allocation target | Test Sharpe (traded monthly) | Best trading rule on test | Volatility | Max drawdown |
| --- | --- | --- | --- | --- |
| **1/N** | **0.60** | constant fraction / gate, 0.61 | 20.3% | −36.5% |
| MLP-free (cost-regularised) | 0.51 | band / fraction, 0.52 | 18.3% | −34.7% |
| MinVar (Ledoit-Wolf) | 0.31 | buy and hold, 0.36 | 17.1% | −32.8% |
| MLP-tilt (around MinVar) | 0.31 | buy and hold, 0.36 | 17.1% | −32.7% |
| TwoStage (ridge → mean-variance) | 0.22 | **constant fraction, 0.52** | 28.0% | −54.9% |

1. **Nothing beats 1/N on test.** No strategy's Sharpe advantage over 1/N has a 95% bootstrap interval above zero, and several are significantly worse.
2. **Validation winners can be regime bets.** Minimum variance and the MinVar-tilt MLP were best on 2015–2019 (Sharpe 0.78–0.82) but held about 2% tech and 0% durables during the 2020–2025 rally led by those two industries.
3. **Charging costs during training regularises, on validation.** The free-form MLP trained at 50 bps matches or beats every other training cost at every evaluation cost, including zero ([Figure 8](figures/fig8_heatmaps.png)). The effect did not carry over to the 21-year walk-forward, where the model trained at 50 bps did slightly worse than the one trained at 10 bps (Sharpe 0.51 vs 0.55).
4. **How to trade matters most for noisy targets.** Trading 2% of the gap per day lifts TwoStage from 0.22 to 0.52 and cuts turnover from 11.5 to 4.8 per year. For stable targets every rule is within 0.02. The walk-forward (finding 11) confirms the direction but shows the 2020–2025 gain was unusually large.
5. **The learned gate is state-dependent** (correlation +0.73 with market volatility): it barely trades in calm markets and trades fully in crises. It still does not beat a tuned constant fraction.
6. **Over 21 years (walk-forward, 2005–2025) the picture is a tie.** Retrained yearly, MinVar matches 1/N on Sharpe (0.56 vs 0.55) with 4 points less volatility and a much smaller worst drawdown (−37% vs −53%). Picking each year's model from the previous five years (0.53) does worse than simply holding 1/N, MinVar or a 50/50 blend ([Figure 10](figures/fig10_walkforward.png)).
7. **Why cost-aware training helped on validation:** a smoothness penalty at the true cost reproduces it exactly, and the network ends up outputting a static allocation. That allocation suited 2015–2019 but not later years.
8. **Architecture hardly matters once there is structure.** Linear, MLP and LSTM tilt models differ by under 0.001 in validation score. Without a prior, the linear policy trades 27× a year.
9. **The lesson generalises beyond our dataset.** We reran the protocol with the new `rebalance evaluate` tool on 49 industries, on weekly data, and on the original 10 industries. The tool reproduces the paper's 1/N Sharpe of 0.60. On every universe, the strategy that looked best on 2012–2019 did not beat 1/N traded monthly on 2020–2025: the differences were −0.12, 0.00 and −0.25, and every interval includes zero ([details](results/generalization/)).
10. **For a fixed mix, how often you rebalance is a question about risk, not return.** For 60/40 stocks/T-bills, every trading rule had a test Sharpe between 0.61 and 0.64. A 10% drift band traded 1.2 times a year (monthly trades 12) and kept the mix in range. Never rebalancing drifted 30 points away and raised volatility from 12.7% to 13.6%.

11. **Over 21 years, partial trading still helps the noisy target, and more so as costs rise.** We re-tuned every trading rule each year on the previous five years and tested it on the next, 2005–2025 ([Figure 11](figures/fig11_walkforward_rules.png), [table](results/walkforward_rules/summary.md)). For TwoStage, trading 2% of the gap a day beat trading fully each month by +0.06 Sharpe at 10 bps (95% CI −0.06 to +0.18), +0.11 at 25 bps and +0.16 at 50 bps (CI +0.04 to +0.29), while cutting turnover from 9.1 to 4–5.5 a year. Trading fully every day or with a no-trade band was worse than monthly (−0.11 and −0.10 at 10 bps). For the stable targets (1/N, MinVar, MLP-free) every rule other than buy and hold stayed within 0.04 of monthly at every cost. So the main study's +0.30 at 10 bps was the right sign but an unusually favourable window. Allowing even slower rules (0.5% and 1% of the gap a day) changed little: validation then usually picked 0.5%, which halved TwoStage's turnover again (to 2.9 a year at 10 bps), but the Sharpe gains were about the same (+0.05 at 10 bps, +0.10 at 25 bps, +0.20 at 50 bps with CI +0.04 to +0.37; [table](results/walkforward_rules_finegrid/summary.md)). Anything from 0.5% to 2% a day works about equally well.

<p align="center"><img src="figures/fig11_walkforward_rules.png" width="90%"></p>
<p align="center"><img src="figures/fig5_test_wealth.png" width="85%"></p>
<p align="center"><img src="figures/replay_mlp_gate.gif" width="85%"><br><em><code>rebalance replay --target mlp --rule gate</code></em></p>

All figures are in [`figures/`](figures/). The full reasoning, step by step, is in the [research log](docs/RESEARCH_LOG.md).
<!-- RESULTS:END -->

---

## Contents

- [Why this matters, and who it helps](#why-this-matters-and-who-it-helps)
- [Try it in one minute](#try-it-in-one-minute)
- [Research question](#research-question)
- [Quick start](#quick-start)
- [Using the tool](#using-the-tool)
- [Use it on your own portfolio](#use-it-on-your-own-portfolio)
- [Method](#method)
- [Experiments](#experiments)
- [Repository layout](#repository-layout)
- [Reproducibility](#reproducibility)
- [Limitations](#limitations)
- [Authors, course context and AI use](#authors-course-context-and-ai-use)
- [References](#references)

## Research question

A portfolio manager makes two decisions: **what to hold** (the target allocation) and **how fast to move toward it** (the trading rule). With transaction costs, the second decision matters as much as the first, yet ML work on portfolios usually focuses only on the first.

We run a controlled **5 × 6 grid**: 5 allocation targets × 6 trading rules, each at 5 cost levels.

| Allocation target (what to hold) | Trading rule (how to trade) |
| --- | --- |
| **1/N**: equal weight | **Daily**: trade fully every day |
| **MinVar**: long-only minimum variance, Ledoit-Wolf shrinkage | **Monthly**: trade fully on the first day of each month |
| **TwoStage**: ridge return forecasts → mean-variance (predict, then optimise) | **Band**: trade only when drift exceeds a threshold (tuned on validation) |
| **MLP-free**: neural policy trained end to end on net returns (training cost chosen on validation) | **Fraction**: always trade a fixed fraction of the gap (tuned on validation) |
| **MLP-tilt**: neural policy that learns tilts around minimum variance | **Gate**: a neural network picks the fraction from market state |
| | **Hold**: never trade (buy and hold) |

Hypotheses tested in the paper:

1. **H1** Learned allocations do not beat 1/N on risk-adjusted return after costs (DeMiguel et al., 2009).
2. **H2** Most of any gain comes from the trading rule, and partial trading helps every target.
3. **H3** A gate that sees market state becomes state-dependent and beats a tuned constant fraction.
4. **H4** End-to-end training beats predict-then-optimise.
5. **H5** The ranking of strategies changes with the cost level.

We also run the **variations** from the original proposal: trading cost, lookback length, risk penalty, adaptive rebalancing on/off, and architecture (linear, MLP, LSTM).

## Quick start

```bash
git clone https://github.com/sanya-sajin/cost-aware-portfolio-rebalancing.git
cd cost-aware-portfolio-rebalancing
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -e ".[dev]"

make demo        # offline demo of the tool on the example 60/40 file, about 30 s
make test        # unit tests, about 15 s, no internet needed
make smoke       # whole pipeline on synthetic data, about 1 min
make reproduce   # every experiment, table and figure in the paper
```

`make reproduce` downloads the data from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) on first use and caches it in `data/raw/`. Without internet access, put these three files in `data/raw/` yourself: `10_Industry_Portfolios_Daily_CSV.zip`, `49_Industry_Portfolios_Daily_CSV.zip` and `F-F_Research_Data_Factors_daily_CSV.zip`.

## Using the tool

Trained weights are committed in `models/`, so both commands work without retraining.

**Get today's recommendation** for your current holdings (a CSV with rows `industry,weight`; default is equal weight):

```bash
rebalance recommend --holdings examples/my_portfolio.csv --cost-bps 10 --portfolio-value 50000
rebalance recommend --model tilt          # the MinVar-tilt model instead of the default MLP-free
```

This prints the model's target weights, the fraction the learned gate chooses to trade, the resulting trades in dollars, and their estimated cost.

**Replay any strategy** over history, with statistics against the 1/N benchmark and an optional animation:

```bash
rebalance replay --target mlp --rule gate --start 2020-01-01 --gif figures/replay_mlp_gate.gif
rebalance replay --target minvar --rule fraction:0.2 --cost-bps 25
rebalance replay --target ew --rule band:0.10
```

## Use it on your own portfolio

The research question applies to any portfolio, so the evaluation protocol is also a tool. Give it a CSV of prices or returns for any assets (ETFs, funds, stocks, asset classes), at daily, weekly or monthly frequency:

```bash
rebalance evaluate --returns my_prices.csv --weights VTI=0.6,BND=0.4 --cost-bps 5
rebalance evaluate --returns my_prices.csv --learn      # also retrain the paper's MLP on your data
```

| Who | Question | What the report gives |
| --- | --- | --- |
| An investor with a fixed mix (60/40, a three-fund portfolio) | How often should I rebalance? | For each rule (never, monthly, quarterly, annual, drift band, partial), the trades per year, the cost, and how far the portfolio drifts. It recommends the rule with the fewest trades that keeps drift within `--max-drift`. |
| A student or quant with an allocation method | Does it beat 1/N after costs, or did it get lucky? | Every target (your weights, 1/N, minimum variance, a blend, optionally the MLP) under every rule. Choices are made on the earlier years and scored once on the later years, with a bootstrap 95% interval against a reference and the break-even cost of each rule. |
| Anyone holding a portfolio today | What should I trade now, and is it worth it? | `rebalance recommend --returns ... --holdings ...` prints today's target, the drift, and the trades, or "no trade needed" when the portfolio is inside the band. |

The output folder contains `report.md` (a plain-language answer and full tables), CSVs and three figures: test wealth, Sharpe against cost, and turnover against Sharpe. See [`examples/README.md`](examples/README.md) for the file format and how to export prices from Yahoo Finance or a broker. Example reports for four universes are in [`results/generalization/`](results/generalization/). For instance, [stocks/T-bills 60/40](results/generalization/stocks_tbills/report.md):

```bash
rebalance evaluate --returns examples/stocks_tbills_daily.csv --rf-column TBills --rf-is-asset \
    --weights US_Stocks=0.6,TBills=0.4 --test-start 2020-01-01
```

```
- How often to rebalance your mix: Yours | band 0.1. It was the rule with the fewest trades that kept
  total drift under 10% on 95% of selection-period days (0.8 trades a year).
- On the test period it traded 1.2 times a year, cost 0.01% a year in trading, and drifted 4.4% on average ...
- Never rebalancing would have drifted up to 30% away on the test period (volatility 13.6% instead of 12.7%).
```

## Method

**Data.** Daily value-weighted returns of the 10 Fama-French industry portfolios and the daily Fama-French factors (for the risk-free rate and market features). Splits are fixed in advance: **train** 1990–2014, **validation** 2015–2019 (all tuning and model selection), **test** 2020–2025 (evaluated once).

**Timing and costs.** On day *t* we hold drifted weights *h*ₜ, the target *w*\*ₜ uses only data through *t*−1, and the rule chooses a fraction *f*ₜ ∈ [0, 1]:

```
wₜ = hₜ + fₜ (w*ₜ − hₜ)            turnoverₜ = Σ |wₜ − hₜ|
netₜ = (1 − c · turnoverₜ)(1 + wₜ·rₜ) − 1
hₜ₊₁ = wₜ ⊙ (1 + rₜ) / (1 + wₜ·rₜ)
```

where *c* is the cost per dollar traded (0–50 bps). One backtester (`src/rebalance/backtest.py`) evaluates every strategy, and the PyTorch training objective uses the same equations. A unit test checks that the two agree to 1e-12.

**Objective.** Networks maximise annualised `mean(net) − γ · var(net)` (γ = risk penalty, default 5), the same quantity reported as *score*.

**Features** (all lagged one day, standardised with training statistics only): mean return and volatility over 5, 20, 60, 126 and 252 days for each industry, average cross-industry correlation, market volatility and momentum, and Fama-French factor returns. The original notebook's 20-day features with 45 pairwise correlations are kept as a second feature set.

**Networks** (`src/rebalance/models.py`). Every policy ends in a softmax, so weights are long-only and sum to 1.

| Model | Architecture |
| --- | --- |
| Linear | features → softmax |
| MLP | features → hidden layers (ReLU, dropout) → softmax; size chosen by random search (MLP-free: 64-32, MLP-tilt: 32) |
| LSTM | 32-unit LSTM over the last 60 days of raw returns, joined with the features → softmax |
| Gate | [holdings, target, gap size, market volatility, average correlation] → 16 → 16 (tanh) → sigmoid |

**Tilt parameterisation.** The first free-form MLP overfit at once: its best validation epoch was epoch 1, when it was still 1/N. A tilt policy outputs `softmax(log w_prior + f(x))` with a zero-initialised last layer, so it starts exactly at a prior portfolio (1/N or minimum variance) and learns deviations from it. The random search then chose the configuration, prior included.

The MLP is trained on mini-batches of one-year chunks with AdamW, gradient clipping and early stopping on validation score. The gate is trained by backpropagating through the day-by-day simulation in 6-month blocks (truncated backpropagation through time). Final MLP targets average a 10-seed ensemble.

**Evaluation.** Annualised return, volatility, Sharpe ratio on excess returns, maximum drawdown, turnover and score, all net of costs. Differences in Sharpe against 1/N monthly get 95% confidence intervals from a stationary block bootstrap (Politis & Romano, 1994; mean block length 21 days) that resamples the same days for both strategies.

## Experiments

| Stage | What it does | Output |
| --- | --- | --- |
| `search` | 40-configuration random search of MLP size, learning rate, weight decay, dropout, chunk length and feature set, scored on validation | `results/search.csv`, `results/best_config.json` |
| `variations` | Cost (0–50 bps, plus a train-cost × evaluation-cost grid), lookback (5–252 days), risk penalty (0–20), architecture, and a cost × risk-penalty grid; 5 seeds each | `results/variations.csv` |
| `walkforward` (`scripts/run_walkforward.py`) | Retrain every candidate yearly 2005–2025, select on the previous five years, test on the next | `results/walkforward_*.csv` |
| `walkforward rules` (`scripts/run_walkforward_rules.py`) | For every year 2005–2025, tune the band threshold and constant fraction for 1/N, MinVar, TwoStage and the MLP (retrained yearly, 3 seeds) on the previous five years, test on the next, and stitch the years into one continuous backtest at 10, 25 and 50 bps | `results/walkforward_rules/`, Figure 11; with `--fraction-grid 0.005 0.01 0.02 0.05 0.1 0.2 0.3 0.5 0.75 --out-name walkforward_rules_finegrid`, `results/walkforward_rules_finegrid/` |
| `mechanism` (`scripts/run_mechanism.py`) | Smoothness penalty and post-hoc smoothing vs. training at a high cost | `results/mechanism.csv` |
| `robustness` (`scripts/run_robustness.py`) | Test results per seed and per calendar year | `results/test_by_*.csv` |
| `generalization` (`scripts/run_generalization.py`) | The `evaluate` protocol on 10 and 49 industries (daily), 10 industries (weekly) and stocks/T-bills 60/40, all tested on 2020–2025 | `results/generalization/` |
| `final` | The 5 × 6 grid at 5 cost levels with gates trained per target and cost; bootstrap intervals; saves trained models | `results/final_grid.csv`, `models/` |

```bash
python scripts/run_experiments.py --stage search      # or variations, final, all
python scripts/make_figures.py                        # figures/ and tables
```

Runs are cached by a hash of their full configuration in `results/runs/`, so an interrupted run resumes where it stopped.

## Repository layout

```
src/rebalance/
  data.py          download, cache and parse Kenneth French files; synthetic data for tests
  features.py      lagged features, train-only standardisation, LSTM sequences
  backtest.py      the single backtester and all trading rules
  targets.py       1/N, Ledoit-Wolf minimum variance, two-stage predict-then-optimise
  models.py        linear, MLP and LSTM policies; rebalancing gate
  train.py         differentiable objective, policy and gate training loops
  metrics.py       performance statistics and stationary-bootstrap Sharpe tests
  pipeline.py      glue: splits, preparation, evaluation of every rule
  experiments.py   cached, parallel experiment runner
  evaluate.py      the evaluation protocol on any user-supplied universe, and its report
  viz.py           plot style, animated replay, report figures
  cli.py           `rebalance recommend`, `replay` and `evaluate`
scripts/           experiments, walk-forward, mechanism, robustness, generalisation, figures, examples
examples/          example price files and holdings (see examples/README.md)
tests/             unit tests: parser, no look-ahead, backtester vs notebook, objective vs backtester, metrics
models/            trained MLP ensemble and gates
results/           experiment outputs (CSV/JSON)
figures/           figures and tables used in the paper
notebooks/         00_original_soumya.ipynb, the project's starting point
```

## Reproducibility

- Every random seed is fixed, and each run's full configuration is stored with its results.
- Nothing is selected on the test period. Band thresholds, constant fractions, the gate's early stopping, the MLP configuration and the trading rule shown per target in the figures are all chosen on validation.
- `make smoke` runs the complete pipeline on synthetic data, and CI runs it on every push together with the unit tests.
- The tests check the properties that results depend on: features cannot see the future, the backtester reproduces the original notebook's monthly benchmark exactly, the training objective equals the backtester, and minimum-variance weights are valid.

## Limitations

- Proportional costs only. There is no market impact, and industry portfolios are not directly tradable (ETFs would track them with some error).
- The main study uses one asset universe and one test period, though 2020–2025 does contain a crash, a fast recovery and a rate-shock bear market. The two walk-forward studies test the targets and the trading rules on 21 separate years, and the generalisation runs add three more universes, but those share the 2020–2025 test years.
- In the trading-rule walk-forward, validation chose the smallest fraction in the grid most years, both with the main study's grid (2%) and with 0.5% and 1% added. Test results were about the same for 0.5% to 2%, so the conclusion does not depend on the grid, but the best speed is not pinned down.
- The learned gate is not in the walk-forward: retraining it for every year and cost is the slowest part of the pipeline, and it never beat a tuned constant fraction in the main study.
- `evaluate` does not model taxes, minimum trade sizes, or costs that grow with trade size. These often matter more to individual investors than a proportional cost does.
- The gate is trained on the allocation model's in-sample targets, which are smoother than its out-of-sample ones.

## Authors, course context and AI use

**Sanya Sajin** and **Soumya Mehta**. This started as our final project for DS340 (machine learning), Fall 2026. Soumya wrote the original notebook (`notebooks/00_original_soumya.ipynb`): the data loading, monthly benchmark, first allocation MLP and first rebalancing network. Sanya designed and built the research framework in this repository: the controlled grid, baselines, variations study, statistical testing and tool.

**AI assistance.** The original notebook was written with ChatGPT as an assistant. Code in this repository was written with Claude (Anthropic) as a coding assistant under our direction. Each source file says so in its header. The research design, experimental choices and interpretation of results are ours.

## References

- DeMiguel, V., Garlappi, L. & Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? *Review of Financial Studies*, 22(5).
- Gârleanu, N. & Pedersen, L. H. (2013). Dynamic trading with predictable returns and transaction costs. *Journal of Finance*, 68(6).
- Davis, M. H. A. & Norman, A. R. (1990). Portfolio selection with transaction costs. *Mathematics of Operations Research*, 15(4).
- Ledoit, O. & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2).
- Zhang, Z., Zohren, S. & Roberts, S. (2020). Deep learning for portfolio optimization. *Journal of Financial Data Science*, 2(4). [arXiv:2005.13665](https://arxiv.org/abs/2005.13665)
- Moody, J. & Saffell, M. (2001). Learning to trade via direct reinforcement. *IEEE Transactions on Neural Networks*, 12(4).
- Elmachtoub, A. N. & Grigas, P. (2022). Smart "predict, then optimize". *Management Science*, 68(1).
- Gu, S., Kelly, B. & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5).
- Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*, 89(428).
- Fama, E. F. & French, K. R. (1993). Common risk factors in the returns on stocks and bonds. *Journal of Financial Economics*, 33(1).

*Research code for a class project. Nothing here is investment advice.*
