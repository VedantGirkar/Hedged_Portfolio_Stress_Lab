# Hedged Portfolio Stress Lab

A stress-tested, hedged S&P 500 portfolio.

A $1M long-only portfolio of S&P 500 stocks, rebalanced monthly, with risk triggers and a put-option hedge book,
backtested daily from 2018, stress-tested with factor shocks and checked with an anchored walk-forward. Plain
Python files, one Streamlit dashboard. The full design and every decision are in [PLAN.md](PLAN.md); every
parameter is in [config.toml](config.toml).

## Run it

```bash
git clone https://github.com/VedantGirkar/Hedged_Portfolio_Stress_Lab.git
cd Hedged_Portfolio_Stress_Lab
echo "TIINGO_API_KEY=your_key" > .env   # free key: https://www.tiingo.com/account/api/token
uv sync
uv run data.py          # download prices, membership, rates, VIX (needs TIINGO_API_KEY in .env for delisted names)
uv run universe.py      # the yearly 100-name universes and the core 10, frozen in selections/
uv run options.py       # DoltHub option chains and the volatility-smile fit
uv run backtest.py      # every variant's metrics, caps check, trigger log
uv run hedging.py       # hedge log, budget check, comparison hedge designs
uv run stress.py        # every stress preset, hedged vs unhedged (--paths N adds Monte Carlo)
uv run validate.py      # walk-forward: 48 settings × the full history (~30 min), then the report
uv run streamlit run app.py
uv run pytest
```

Downloaded data (`data/prices/`, `data/chains/`, the parquet files) is not in the repo; `data.py` and `options.py`
rebuild it. The hand-made inputs (`data/*.csv`), the frozen `selections/` and the walk-forward runs
(`data/walkforward/`) are committed.

`uv run validate.py --report` reprints the walk-forward report from the saved runs; `--check` confirms a run cut
short at a window end matches the full run (the basis for scoring every window from one run per setting).

## What it does

| Step | File | In short |
|---|---|---|
| Data | `data.py` | Point-in-time S&P 500 membership, Yahoo + Tiingo prices (delisted names included), FRED rates, VIX, DoltHub option chains |
| Universe | `universe.py` | Each year: 100 liquid index members, sector-balanced; year 0 picks a core 10 by correlation clustering |
| Portfolio | `portfolio.py` | Grows from 10 to 20 names on a momentum / volatility score with standby swaps; risk-parity weights, 15% stock and 30% sector caps, 20% monthly turnover limit |
| Engine | `backtest.py` | One daily loop: decide at the close, fill the next close, slippage, a 5% cash reserve at the T-bill rate |
| Triggers | `backtest.py` | Emergency rebalances on sharp falls, 20% to cash on a 10% drawdown, tighter caps when VIX or volatility spikes |
| Options | `options.py` | Black-Scholes with a GARCH + VIX volatility and a fitted smile, calibrated on real chains |
| Hedging | `hedging.py` | Always-on 10% OTM SPY puts, put spreads on triggers and on large risky holdings, ≤3%/yr premium budget |
| Stress | `stress.py` | Historical replays and hypothetical factor shocks injected into the live portfolio, run through the same engine |
| Validation | `validate.py` | Anchored walk-forward over a 48-setting grid, out-of-sample curve 2021 onward |
| Dashboard | `app.py` | Universe, Portfolio, Performance, Risk, Frontiers, Hedging, Stress, Market data tabs |

## Validation

Settings are never tuned on the years they are judged on. Each year from 2021, the strategy is re-chosen from a
grid of 48 (optimiser, covariance lookback, drawdown trigger, base put size and strike) by the best Calmar ratio
from 2018 to the end of the year before, then frozen for the next year. The chained test years form the
out-of-sample curve on the Performance tab, next to the best-in-hindsight setting, the config defaults and SPY.
The tab also shows which settings were chosen each year (stability) and whole-period sensitivity heatmaps.

Option prices in every run use only smiles fitted up to the start of each month, so no year sees later option
data.

**Results (run 2026-11-27, data to 2026-11-24).** Out of sample, 31 Dec 2020 → 24 Nov 2026:

| | CAGR | Volatility | Sharpe | Max drawdown | Calmar |
|---|---|---|---|---|---|
| **Walk-forward (out of sample)** | **15.4%** | **13.1%** | **0.89** | **−15.2%** | **1.01** |
| Best in hindsight (risk parity, 126d cov, DD −10%, puts 100% @ 95%) | 17.1% | 12.7% | 1.03 | −14.5% | 1.18 |
| Config defaults (risk parity, 252d cov, DD −10%, puts 100% @ 90%) | 16.4% | 13.2% | 0.95 | −15.6% | 1.05 |
| SPY buy & hold | 13.2% | 16.9% | 0.61 | −24.5% | 0.54 |

- **It holds up out of sample.** The walk-forward beats SPY by about 2.2 points a year with a lower volatility
  and well under two-thirds of SPY's drawdown. Its worst test year was 2022 at +1.1%, when SPY fell about 18%.
- **Hindsight is worth about 1.7 points a year.** That is the gap between the out-of-sample curve and the best
  setting picked knowing the whole period: the honest cost of having to choose settings in advance.
- **The settings are stable.** The covariance lookback (126 days), the drawdown trigger (−10%) and the put size
  (100%) were picked in every year. The optimiser left risk parity once (inverse vol for 2023). The put strike
  switched between 90% and 95% three times.
- **Most settings barely matter.** Averaged over the rest, the drawdown trigger, put size, put strike and lookback
  each move whole-period Calmar by 0.01 at most. Only the optimiser does: risk parity 0.65, inverse vol 0.60,
  HRP 0.56. Flat sensitivity means the result does not hinge on a lucky parameter choice.

## Known limits

- **COVID is always in-sample.** Every training window includes March 2020; the stress engine is what covers
  fast crashes.
- **2018–19 option prices** use the 2020 smile fit: DoltHub chains start in 2020, so there is nothing earlier.
- **Model-priced options.** European Black-Scholes on a fitted smile, not traded prices; SPY 85–92.5% puts are
  within ~9% of real mids, single stocks within 4–6 vol points.
- **Walk-forward switching** chains return streams at year ends; the trades needed to move between settings are
  not charged.
- **No earnings trigger** (no verified earnings-date source).
- **Stress paths** keep the universe and index membership as on the injection day.

Survivorship, lookahead and overfitting checks are listed in PLAN.md §14.
