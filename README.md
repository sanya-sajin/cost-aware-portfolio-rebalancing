# Cost-Aware Portfolio Rebalancing

[![tests](https://github.com/sanya-sajin/cost-aware-portfolio-rebalancing/actions/workflows/tests.yml/badge.svg)](https://github.com/sanya-sajin/cost-aware-portfolio-rebalancing/actions/workflows/tests.yml)

When you hold a portfolio, you have to decide two things: **what mix to hold**, and **how often to trade back to that mix** as prices move. Most machine-learning work on portfolios only looks at the first question and ignores trading costs. We look at both. We train neural networks on returns after costs and compare them with simple baselines on 2020–2025 data that we never used for training or tuning.

**Paper:** [Learning When and How Much to Rebalance Across Ten Industry Portfolios](paper/DS340_paper_final.pdf) (PDF, 12 pages), by Sanya Sajin and Soumya Mehta.

## Method

- **Data:** daily returns of the 10 Fama-French industry portfolios. We train on 1990–2014, tune everything on 2015–2019, and test on 2020–2025.
- **Trading and costs:** each day the portfolio has drifted away from its target. A trading rule decides what fraction *f* of that gap to close, and every dollar traded costs 0–50 bps. The target only uses data up to the day before. The same simulation is used to score every strategy and to train the networks, and a unit test checks that the two match.
- **What we compare:** 5 allocation targets × 6 trading rules, at 5 cost levels.
  - Targets: equal weight (1/N), minimum variance, ridge forecasts fed into mean-variance (TwoStage), a free-form MLP, and an MLP that adjusts the minimum-variance weights.
  - Trading rules: trade daily, trade monthly, trade only when drift passes a threshold, close a fixed fraction of the gap each day, a small network (the "gate") that picks the fraction from market conditions, and never trade.
- **Training:** the networks maximise average return after costs minus a penalty on variance. Gradients go through the simulated trades and costs. Inputs are past returns, volatilities and correlations over 5 to 252 days. We picked the MLP settings with a 60-config random search on the 2015–2019 data and average 10 seeds.
- **Testing:** we compare each strategy's Sharpe ratio with 1/N traded monthly and use a bootstrap to get 95% confidence intervals.
- **Extra checks:** a 21-year walk-forward (retrain every year from 2005 to 2025), 49 industries instead of 10, weekly data, and a 60/40 stocks/T-bills portfolio.

## Main finding

**None of the learned strategies beat 1/N traded monthly after costs on 2020–2025.** No strategy's Sharpe advantage over 1/N has a 95% interval above zero. We got the same answer with 49 industries and with weekly data. Over the 21-year walk-forward (2005–2025, run as one continuous backtest), minimum variance and 1/N ended up close (Sharpe 0.56 vs 0.55), and the difference wasn't statistically significant.

| Target (traded monthly, 10 bps) | Test Sharpe |
| --- | --- |
| **1/N** | **0.60** |
| MLP-free | 0.51 |
| MinVar | 0.31 |
| MLP-tilt | 0.31 |
| TwoStage | 0.22 |

Other results:

- **Trading slowly helps noisy targets.** Closing just 2% of the gap per day raised TwoStage's Sharpe from 0.22 to 0.52 and cut its trading by more than half. The walk-forward shows the same direction with a smaller gain, and the gain grows as costs go up.
- **The networks learned a fixed mix, not a way to read the market.** A model with no inputs at all, just ten learned weights trained the same way, landed on the same portfolio as MLP-free and the same test Sharpe (0.51). We added this check after seeing the test results.
- **The gate learned to react to the market.** It barely trades when markets are calm and trades fully in a crisis, but it still didn't beat a simple fixed fraction.
- **The best model on 2015–2019 was the wrong bet for 2020–2025.** Minimum variance did best on 2015–2019 but held almost no tech or durables, the two industries that led 2020–2025.
- **For a fixed 60/40 mix, how often you rebalance changes risk, not return.** Rebalancing only when the mix drifted 10% meant trading about once a year, and it did as well as rebalancing every month.

**Limitations.** We only model costs proportional to the trade size (no market impact or taxes), and you can't trade industry portfolios directly. The main study has one test period, which is why we added the walk-forward and the other datasets.

More results, all the figures and our step-by-step notes are in [`figures/`](figures/), [`results/`](results/) and the [research log](docs/RESEARCH_LOG.md).

<p align="center"><img src="figures/replay_mlp_gate.gif" width="85%"><br><em>The MLP-free model with the learned gate, replayed over 2020–2025. Left: what it holds in each industry. Right: value of $1 after costs against 1/N traded monthly.</em></p>

## How to run it

```bash
git clone https://github.com/sanya-sajin/cost-aware-portfolio-rebalancing.git
cd cost-aware-portfolio-rebalancing
pip install -e ".[dev]"   # Python 3.10+

make demo        # offline demo, about 30 s: today's trades and a rebalancing report for a 60/40 portfolio
make test        # unit tests, about 15 s, no internet needed
make smoke       # the whole pipeline on synthetic data, about 1 min
make reproduce   # every experiment, table and figure in the paper (1–2 h on 4 cores)
```

`make reproduce` downloads the data from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) and caches it in `data/raw/`. Trained models are committed in `models/`, so the `rebalance` command works without retraining:

```bash
rebalance recommend --holdings examples/my_portfolio.csv --cost-bps 10    # what to trade today
rebalance replay --target mlp --rule gate --start 2020-01-01               # replay a strategy over history
rebalance evaluate --returns my_prices.csv --weights VTI=0.6,BND=0.4       # run the protocol on your own assets
```

See [`examples/README.md`](examples/README.md) for the input format.

## Repository layout

```
src/rebalance/   data, features, backtester, baseline targets, neural models, training, metrics, CLI
scripts/         experiment runners (grid, walk-forward, robustness, generalisation) and figure scripts
tests/           unit tests: no look-ahead, backtester matches the original notebook and the training objective
notebooks/       00_original_soumya.ipynb, the project's starting point
models/          trained MLP ensemble and gates
results/         experiment outputs (CSV/JSON)
figures/         figures and tables used in the paper
examples/        example price and holdings files
docs/            research log
paper/           final paper (PDF)
```

## Contributions and AI use

**Contributions.** Soumya Mehta built the original notebook prototype (`notebooks/00_original_soumya.ipynb`): data loading, the monthly benchmark, first allocation MLP, and first rebalancing network. Sanya Sajin implemented and ran the experiments in the repository and did the analysis. We made the design decisions together, including the data splits, baselines, variations and how to judge the results, and wrote the paper together.

**Use of AI tools.** The original prototype notebook was written with help from ChatGPT. The code in this repository was written with the help of Claude as a coding assistant, and each source file says so in its header; we reviewed its output and checked it with unit tests. Every decision was ours, and our research log ([docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md)) dates each one, including freezing every setting on validation before the test run.

*Research code for a class project. Nothing here is investment advice.*
