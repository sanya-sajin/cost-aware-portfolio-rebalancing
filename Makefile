# One-command reproduction. See README.md for details.
PY ?= python

.PHONY: install test smoke reproduce figures replay clean

install:            ## install the package and dev tools
	$(PY) -m pip install -e ".[dev]"

test:               ## unit tests (no internet needed)
	$(PY) -m pytest -q

smoke:              ## run the full pipeline on synthetic data in ~1 minute
	$(PY) scripts/run_experiments.py --source synthetic --quick
	$(PY) scripts/make_figures.py --source synthetic

reproduce:          ## every experiment, table and figure in the paper (~1-2 h on 4 cores)
	$(PY) scripts/run_experiments.py --stage all
	$(PY) scripts/run_walkforward.py
	$(PY) scripts/run_mechanism.py
	$(PY) scripts/run_robustness.py
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_tables.py

figures:            ## rebuild figures and tables from saved results
	$(PY) scripts/make_figures.py
	$(PY) scripts/make_tables.py


replay:             ## animated replay of the learned strategy over the test period
	rebalance replay --target mlp --rule gate --start 2020-01-01 --gif figures/replay_mlp_gate.gif

clean:
	rm -rf results_synthetic .pytest_cache
