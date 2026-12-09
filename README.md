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
                        # later: `uv run data.py --refresh` brings prices and rates up to today
uv run universe.py      # the yearly 100-name universes and the core 10, frozen in selections/
uv run options.py       # DoltHub option chains and the volatility-smile fit
uv run backtest.py      # every variant's metrics, caps check, trigger log
uv run hedging.py       # hedge log, budget check, comparison hedge designs
uv run stress.py        # every stress preset, hedged vs unhedged (--paths N adds Monte Carlo)
uv run validate.py      # walk-forward: 48 settings × the full history (~30 min), then the report
uv run streamlit run app.py
```

**New interfaces (Desk and Workspace):** a React front end over an HTTP API on the same engine; pick one in Settings. The Classic
Streamlit app stays as it is; each app's Settings has buttons to switch.

```bash
cd web && npm install && npm run build && cd ..
uv run uvicorn api:app --port 8000    # API + the built front end: http://localhost:8000
```

While working on `web/`, run `npm run dev` in `web/` too (http://localhost:5173, live reload; it calls the API on 8000).
Desk and Workspace show all 11 sections (the same panels, laid out differently); each one's numbers were checked against Classic. Workspace adds a Period filter for every chart over dates, full-screen cards, an inspector and saved views. Both apps compute from `views.py`, so restart a running Classic (`streamlit run`) after pulling: Streamlit doesn't reload changed modules on its own.

**Another start date:** prefix any script with `START=YYYY-MM-DD` (e.g. `START=2020-01-02 uv run backtest.py`
builds that start's universes and runs it); the dashboard's *Start date* box lists every start built so far. Saved
stress and walk-forward results show only for the start they were run on. Starts before 2018 need
`START=<date> uv run data.py` first (prices are cached for index members since 2018).

```bash
uv run pytest
```

**Saved results (cache):** engine results (the base runs and each hedged strategy) are saved in `data/cache/`, so a
restart or a second `uv run` loads them in under a second instead of rerunning (~1.5 min). They are keyed by the
engine code, `config.toml`, the data files and the settings, so any change reruns only what it affects (a hedge
setting or sandbox legs: just the hedged strategies). Add `--no-cache` to a script (or set `NO_CACHE=1`) to skip
it; the dashboard's Settings tab has *Clear saved results*. Size cap: `[cache] max_gb`.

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
| Strategies | `backtest.py` | Hedged strategies: **Hedged: fixed puts** (risk parity + triggers + always-on 1-month SPY puts; was "Full strategy"), **+ delta hedge**, **+ gamma scalp**, **Hedged: regime puts** (base follows SPY's 200-day trend and VIX), **Hedged: long-dated puts** (6-month put held ~3 months), **Hedged: diagonal puts** (the same plus a monthly 85% put sold against it), and **Hedged: sandbox** (your Options Sandbox legs, when saved) |
| Options Sandbox | `sandbox.py` | Pick a goal and a template, edit legs (buy/sell, put/call, strike, expiry, size as % of the portfolio), see cost, worst/best case, breakevens, a what-if table and the Greeks in plain words; one click runs the legs as "Hedged: sandbox" on every tab |
| Stress | `stress.py` | Historical replays and hypothetical factor shocks injected into the live portfolio, run through the same engine |
| Validation | `validate.py` | Anchored walk-forward over a 48-setting grid, out-of-sample curve 2021 onward |
| Dashboard | `app.py` | Settings, Universe, Portfolio, Performance, Risk, Frontiers, Hedging, Options Sandbox, Stress, Market data tabs |

## Validation

Settings are never tuned on the years they are judged on. Each year from 2021, the strategy is re-chosen from a
grid of 48 (optimiser, covariance lookback, drawdown trigger, base put size and strike) by the best Calmar ratio
from 2018 to the end of the year before, then frozen for the next year. The chained test years form the
out-of-sample curve on the Performance tab, next to the best-in-hindsight setting, the config defaults and SPY.
The tab also shows which settings were chosen each year (stability) and whole-period sensitivity heatmaps.

Option prices in every run use only smiles fitted up to the start of each month, so no year sees later option
data.

**Results (run 2026-11-28, after the split-adjusted price filter fix, with switching costs, data to 2026-11-24).**
Out of sample, 31 Dec 2020 → 24 Nov 2026:

| | CAGR | Volatility | Sharpe | Max drawdown | Calmar |
|---|---|---|---|---|---|
| **Walk-forward (out of sample)** | **16.5%** | **12.8%** | **0.99** | **−16.0%** | **1.03** |
| Best in hindsight (risk parity, 126d cov, DD −10%, puts 100% @ 95%) | 17.5% | 12.7% | 1.06 | −14.2% | 1.23 |
| Config defaults (risk parity, 126d cov, DD −10%, puts 100% @ 90%) | 15.7% | 13.1% | 0.92 | −16.0% | 0.98 |
| SPY buy & hold | 13.2% | 16.9% | 0.61 | −24.5% | 0.54 |

- **It holds up out of sample.** Over 2021–26 the walk-forward beats SPY by about 3.3 points a year with a lower
  volatility and about two-thirds of SPY's drawdown. Its worst test year was 2022 at +0.4%, when SPY fell about 18%.
- **Hindsight is worth about 1 point a year.** That is the gap between the out-of-sample curve and the best
  setting picked knowing the whole period: the honest cost of having to choose settings in advance.
- **The settings are stable.** Risk parity, the covariance lookback (126 days), the drawdown trigger (−10%) and the
  put size (100%) were picked in every year. The put strike switched once, from 90% to 95% for 2023.
  Part of that stability is COVID: in every training window, March 2020 is the max drawdown for 46 of the 48
  settings, so the Calmar pick mostly ranks how each setting handled that one crash.
- **Most settings barely matter.** Averaged over the rest, the drawdown trigger, put size, put strike and lookback
  each move whole-period Calmar by 0.01 at most. Only the optimiser does: risk parity 0.67, inverse vol 0.63,
  HRP 0.56. Flat sensitivity means the result does not hinge on a lucky parameter choice.

## Known limits

- **COVID is always in-sample.** Every training window includes March 2020; the stress engine is what covers
  fast crashes.
- **2018–19 option prices** use the 2020 smile fit: DoltHub chains start in 2020, so there is nothing earlier.
- **Model-priced options.** European Black-Scholes on a fitted smile, not traded prices; SPY 85–92.5% puts are
  within ~9% of real mids, single stocks within 4–6 vol points.
- **Walk-forward switching** is charged as a full round trip of the stocks at 5 bps (0.10% of value, an upper
  bound) on each of the 3 year-end changes; re-striking the base puts on a switch (~0.02%) is not.
- **No earnings trigger** (no verified earnings-date source).
- **Stress paths** keep the universe and index membership as on the injection day.

Survivorship, lookahead and overfitting checks are listed in PLAN.md §14.
