# One-command reproduction. See README.md for details.
PY ?= python

.PHONY: install test smoke demo reproduce figures replay example clean

install:            ## install the package and dev tools
	$(PY) -m pip install -e ".[dev]"

test:               ## unit tests (no internet needed)
	$(PY) -m pytest -q

demo:               ## one-minute offline demo: today's trades and a rebalancing report for a 60/40 portfolio
	@echo "== 1. What should I trade today? (60/40 stocks/T-bills, holdings drifted to 72/28) =="
	rebalance recommend --returns examples/stocks_tbills_daily.csv --rf-column TBills --rf-is-asset \
	    --weights US_Stocks=0.6,TBills=0.4 --holdings examples/my_holdings_stocks_tbills.csv
	@echo
	@echo "== 2. How often should I rebalance, and does anything beat my mix after costs? =="
	rebalance evaluate --returns examples/stocks_tbills_daily.csv --rf-column TBills --rf-is-asset \
	    --weights US_Stocks=0.6,TBills=0.4 --test-start 2020-01-01 --out report
	@echo
	@echo "Full report with figures: report/report.md"

smoke:              ## run the full pipeline on synthetic data in ~1 minute
	$(PY) scripts/run_experiments.py --source synthetic --quick
	$(PY) scripts/run_walkforward_rules.py --source synthetic --no-mlp --workers 1 --n-boot 200
	$(PY) scripts/make_figures.py --source synthetic

reproduce:          ## every experiment, table and figure in the paper (~1-2 h on 4 cores)
	$(PY) scripts/run_experiments.py --stage all
	$(PY) scripts/run_walkforward.py
	$(PY) scripts/run_walkforward_rules.py
	$(PY) scripts/run_walkforward_rules.py --fraction-grid 0.005 0.01 0.02 0.05 0.1 0.2 0.3 0.5 0.75 --out-name walkforward_rules_finegrid
	$(PY) scripts/run_mechanism.py
	$(PY) scripts/run_robustness.py
	$(PY) scripts/run_generalization.py
	$(PY) scripts/run_constant_ablation.py
	$(PY) scripts/run_contrasts.py
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_tables.py

figures:            ## rebuild figures and tables from saved results
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_tables.py


replay:             ## animated replay of the learned strategy over the test period
	rebalance replay --target mlp --rule gate --start 2020-01-01 --gif figures/replay_mlp_gate.gif

example:            ## evaluate the 60/40 stocks/T-bills example and write report/
	rebalance evaluate --returns examples/stocks_tbills_daily.csv --rf-column TBills --rf-is-asset \
	    --weights US_Stocks=0.6,TBills=0.4 --test-start 2020-01-01 --out report

clean:
	rm -rf results_synthetic .pytest_cache
