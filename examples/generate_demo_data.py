"""Genera precios sintéticos para probar el análisis sin conexión."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("examples/demo_data"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-03", periods=600, name="Date")
    market = rng.normal(.0003, .008, len(dates))
    closes = {}
    for ticker, initial, beta in (("AAA", 100, 1.1), ("BBB", 80, .7)):
        close = initial * np.exp(np.cumsum(beta * market + rng.normal(0, .005, len(dates))))
        closes[ticker] = close
        frame = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * .99,
                              "Close": close, "Volume": rng.integers(100000, 500000, len(dates))},
                             index=dates)
        frame.to_csv(args.output / f"{ticker}.csv")
    factors = pd.DataFrame({"MKT": pd.Series(closes["AAA"], index=dates).pct_change(),
                            "SMB": rng.normal(0, .004, len(dates)),
                            "HML": rng.normal(0, .004, len(dates)),
                            "RF": np.full(len(dates), .00005)}, index=dates)
    factors.index.name = "Date"
    factors["MKT"] -= factors["RF"]
    factors.dropna().to_csv(args.output / "factors.csv")
    print(f"Datos sintéticos guardados en {args.output}")


if __name__ == "__main__":
    main()
