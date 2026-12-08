"""Bootstrap intervals for the comparisons our hypotheses are about, from the
saved 2020-2025 test returns at 10 bps (results/test_daily_net_10bps.csv).

  H3: the learned gate vs the tuned constant fraction, for each target
  tilt network vs the minimum-variance portfolio it starts from (monthly)

No model is retrained; this only reads saved results. We added these after
seeing the test results.

    python scripts/run_contrasts.py      # a few seconds

Writes results/contrasts.csv. Written with AI assistance (Claude).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rebalance.metrics import sharpe_diff_ci  # noqa: E402
from rebalance.pipeline import load_data  # noqa: E402

RES = ROOT / "results"


def main():
    net = pd.read_csv(RES / "test_daily_net_10bps.csv", index_col=0, parse_dates=True)
    rf = load_data("french").rf
    pairs = [(f"{t}|gate", f"{t}|fraction", "H3: gate vs tuned constant fraction")
             for t in ("1/N", "MinVar", "TwoStage", "MLP-free", "MLP-tilt")]
    pairs.append(("MLP-tilt|monthly", "MinVar|monthly", "tilt network vs its min-variance prior"))
    rows = []
    for a, b, what in pairs:
        ci = sharpe_diff_ci(net[a], net[b], rf, n_boot=2000)
        rows.append({"comparison": what, "a": a, "b": b, **ci})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "contrasts.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
