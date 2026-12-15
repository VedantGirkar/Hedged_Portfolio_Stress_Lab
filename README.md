<div align="center">

# Hedged Portfolio Stress Lab

**A $1M S&P 500 portfolio with risk-parity weights, risk triggers and a put-option hedge book. It is backtested daily from 2018, stress-tested against historical crashes and factor shocks, and validated out of sample.**

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Classic_UI-FF4B4B?logo=streamlit&logoColor=white)
![uv](https://img.shields.io/badge/uv-managed-DE5FE9)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white)

<img src="docs/images/performance.png" alt="Workspace dashboard: growth of $1M across every strategy" width="100%">

</div>

---

## Highlights

| | |
|---|---|
| **+16.5% a year out of sample** | Walk-forward 2021–2026: Sharpe 0.99 and a −16.0% max drawdown, against SPY's 13.2% CAGR, 0.61 Sharpe and −24.5% drawdown |
| **Crashes cut roughly in half** | The hedged portfolio's worst fall in the 2008 replay is −21.0%, against −46.4% for SPY. In the COVID crash it is −20.8%, against −33.7% |
| **No look-ahead** | Point-in-time S&P 500 membership, delisted stocks included, and option smiles fitted only on data up to each month |
| **One engine, three dashboards** | Workspace, Desk (React + FastAPI) and Classic (Streamlit) all show the same numbers from the same runs |

## Results

### Out of sample (walk-forward, 31 Dec 2020 to 24 Nov 2026)

Each year, the settings are re-chosen from a grid of 48 using only past data, then frozen for the next year. The test years chained together form the curve below.

| | CAGR | Volatility | Sharpe | Max drawdown | Calmar |
|---|---|---|---|---|---|
| **Walk-forward (out of sample)** | **16.5%** | **12.8%** | **0.99** | **−16.0%** | **1.03** |
| Best in hindsight | 17.5% | 12.7% | 1.06 | −14.2% | 1.23 |
| Config defaults | 15.7% | 13.1% | 0.92 | −16.0% | 0.98 |
| SPY buy & hold | 13.2% | 16.9% | 0.61 | −24.5% | 0.54 |

### Whole backtest (2 Jan 2018 to 9 Dec 2026, $1M start)

| Strategy | CAGR | Volatility | Sharpe | Max drawdown | Final value |
|---|---|---|---|---|---|
| Risk parity (no triggers, no hedges) | +17.0% | 17.1% | 0.84 | −27.6% | $4.07M |
| Risk parity + triggers | +15.6% | 15.7% | 0.83 | −24.5% | $3.65M |
| **Hedged: fixed puts** (headline strategy) | **+13.9%** | **14.5%** | **0.78** | **−20.6%** | **$3.20M** |
| Hedged: long-dated puts | +15.0% | 14.4% | 0.85 | −20.8% | $3.49M |
| SPY buy & hold | | | | −33.7% | $3.08M |

> **What the hedge buys.** The puts are insurance, not a source of return. They cost about 1.7% a year net. In exchange, the worst drawdown is about a quarter smaller (−27.6% → −20.6%), volatility is lower, and the stress results below improve. The unhedged risk-parity book ends with the most money. The hedged books keep the smallest falls.

### Stress tests (max drawdown, scenario injected on 24 Nov 2026)

| Scenario | Hedged: fixed puts | Risk parity + triggers | SPY |
|---|---|---|---|
| 2000 dot-com bust | **−10.1%** | −10.0% | −26.6% |
| 2008 financial crisis | **−21.0%** | −24.7% | −46.4% |
| 2020 COVID crash (as it happened) | **−20.8%** | −24.5% | −33.7% |
| 2022 rate hikes (as it happened) | **−16.0%** | −16.0% | −24.5% |
| 2025 tariff shock (history) | **−10.4%** | −11.2% | −18.8% |
| AI / tech bust (factor shock) | **−23.2%** | −24.9% | −28.2% |
| Oil spike / stagflation (factor shock) | **−9.4%** | −9.6% | −20.0% |

*History* replays a past crisis's factor moves on today's holdings. *As it happened* runs the real path. *Shock* is a hypothetical move in SPY, sectors, rates and the dollar.

## The dashboard

<table>
<tr>
<td width="50%"><b>Hedging</b>: every hedge design, what it cost and what it paid back<br><img src="docs/images/hedging.png" alt="Hedging"></td>
<td width="50%"><b>Stress</b>: historical replays and factor shocks, hedged vs unhedged<br><img src="docs/images/stress.png" alt="Stress tests"></td>
</tr>
<tr>
<td><b>Universe</b>: from 505 index members to a 100-stock universe and a core 10<br><img src="docs/images/universe.png" alt="Universe"></td>
<td><b>Frontiers</b>: efficient frontier with caps, at every rebalance<br><img src="docs/images/frontiers.png" alt="Efficient frontier"></td>
</tr>
<tr>
<td colspan="2"><b>Risk</b>: rolling volatility, Sharpe and beta for any strategy<br><img src="docs/images/risk.png" alt="Risk"></td>
</tr>
</table>

The dashboard has 11 sections: Settings, Universe, Portfolio, Backtesting, Performance, Risk, Frontiers, Hedging, Options Sandbox, Stress and Market data. Workspace adds a period filter for every dated chart, full-screen cards and saved views.

## How it works

```mermaid
flowchart LR
    A[data.py<br/>membership, prices,<br/>rates, VIX] --> B[universe.py<br/>100 names / year<br/>+ core 10]
    A --> O[options.py<br/>DoltHub chains,<br/>smile fit]
    B --> P[portfolio.py<br/>risk parity,<br/>caps, turnover]
    P --> E[backtest.py<br/>daily engine<br/>+ triggers]
    O --> H[hedging.py<br/>put book,<br/>3%/yr budget]
    H --> E
    E --> S[stress.py<br/>replays + shocks]
    E --> V[validate.py<br/>walk-forward]
    E --> API[api.py / views.py]
    S --> API
    V --> API
    API --> W[Workspace / Desk<br/>React]
    API --> C[Classic<br/>Streamlit]
```

| Step | File | In short |
|---|---|---|
| Data | `data.py` | Point-in-time S&P 500 membership, Yahoo and Tiingo prices (delisted names included), FRED rates, VIX |
| Universe | `universe.py` | Each year: 100 liquid, sector-balanced index members. In year 0 a core 10 is picked by correlation clustering |
| Portfolio | `portfolio.py` | Grows from 10 to 20 names on a momentum/volatility score, with standby swaps. Risk-parity weights, 15% stock and 30% sector caps, 20% monthly turnover limit |
| Engine | `backtest.py` | One daily loop. Decides at the close and fills at the next close, with slippage and a 5% cash reserve at the T-bill rate |
| Triggers | `backtest.py` | Emergency rebalances on sharp falls, 20% to cash on a 10% drawdown, tighter caps when VIX or volatility spikes |
| Options | `options.py` | Black-Scholes with a GARCH + VIX volatility and a fitted smile, calibrated on real chains |
| Hedging | `hedging.py` | Always-on 10% OTM SPY puts, plus put spreads on triggers and on large risky holdings. Premium budget ≤3% a year. Variants: delta hedge, gamma scalp, regime, long-dated, diagonal, call overwrite |
| Options Sandbox | `sandbox.py` | Build your own option legs, see payoff, Greeks and breakevens, then run them as "Hedged: sandbox" |
| Stress | `stress.py` | Historical replays and factor shocks injected into the live portfolio and run through the same engine |
| Validation | `validate.py` | Anchored walk-forward over a 48-setting grid |
| API / UI | `api.py`, `views.py`, `web/`, `app.py` | FastAPI and the React front end (Workspace, Desk), plus the Streamlit Classic app |

[PLAN.md](PLAN.md) records the full design and every decision. [config.toml](config.toml) holds every parameter.

---

## Getting started

### Prerequisites

| Tool | Version | Install |
|---|---|---|
| Python | 3.12 or newer | uv installs it for you |
| [uv](https://docs.astral.sh/uv/) | any recent | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| [Node.js](https://nodejs.org/) | 22 or newer (includes npm) | `brew install node` or the installer from nodejs.org |
| Tiingo API key | free | [tiingo.com/account/api/token](https://www.tiingo.com/account/api/token). Only needed for delisted stocks that Yahoo lacks |

A fresh clone has no market data. Downloaded prices, option chains and stress results are not in the repo, so steps 3–5 below build them once. The yearly stock selections (`selections/`) and the walk-forward runs (`data/walkforward/`) are committed, so you can skip those long steps.

### 1. Clone and install

```bash
git clone https://github.com/VedantGirkar/Hedged_Portfolio_Stress_Lab.git
cd Hedged_Portfolio_Stress_Lab
uv sync
```

### 2. Add your Tiingo key

```bash
echo "TIINGO_API_KEY=your_key_here" > .env
```

### 3. Download market data

```bash
uv run data.py
```

This downloads index membership, prices, Treasury rates and VIX into `data/`. Later, `uv run data.py --refresh` brings everything up to today.

### 4. Download option chains and fit the volatility smile

```bash
uv run options.py
```

This writes `data/option_fit.parquet`. Every hedged strategy needs it.

### 5. Run the stress scenarios (for the Stress section)

```bash
uv run stress.py
```

### 6. Build the web dashboard

```bash
cd web
npm install
npm run build
cd ..
```

This creates `web/dist/`, which the API serves. **Skip it and `http://localhost:8000` shows nothing.**

### 7. Start the dashboard

```bash
uv run uvicorn api:app --port 8000
```

Open **[http://localhost:8000/?ui=workspace](http://localhost:8000/?ui=workspace)** for the Workspace interface. The default interface is Desk. You can switch at any time in **Settings → Interface**, and the choice is remembered in your browser.

> **First load is slow, later loads are instant.** The first time you open a section, the engine runs every strategy, so you will see "Loading…" for up to about 1.5 minutes. Results are saved in `data/cache/`, and later loads take under a second.

### Using Workspace

- **Sidebar** for the 11 sections. **⌘K / Ctrl+K** searches sections and charts.
- **Period** (top right) re-scopes every dated chart: the whole backtest or any sub-period.
- **⤢** on a card opens it full screen. **i** explains what the chart shows.
- **Save current view** (sidebar) stores the section's charts and period in this browser, under *Saved views*.
- **Settings** changes the portfolio, triggers and hedges, then re-runs. Only what changed is recomputed.
- **Light mode / dark mode** toggle at the bottom of the sidebar.

### Optional: Classic (Streamlit) interface

```bash
uv run streamlit run app.py      # http://localhost:8501
```

Run it next to the API, and the Interface buttons in each app's Settings switch between them. If you use other ports, set `WEB_URL` (for Classic) and `VITE_CLASSIC_URL` (when building `web/`).

### Optional: the full research pipeline

These print reports to the terminal. The dashboard does not need them.

```bash
uv run universe.py      # rebuild the yearly 100-name universes and the core 10 (frozen in selections/)
uv run backtest.py      # every variant's metrics, caps check, trigger log
uv run hedging.py       # hedge log, budget check, comparison hedge designs
uv run stress.py --paths     # adds Monte Carlo paths to the stress tests
uv run validate.py      # walk-forward: 48 settings × full history (~30 min), then the report
uv run validate.py --report    # reprint the report from the saved runs
```

**Another start date:** prefix any script with `START=YYYY-MM-DD`, for example `START=2020-01-02 uv run backtest.py`. The dashboard's *Start date* lists every start built so far. Starts before 2018 need `START=<date> uv run data.py` first.

### Developing the front end

```bash
uv run uvicorn api:app --port 8000 --reload   # terminal 1
cd web && npm run dev                          # terminal 2 → http://localhost:5173 (live reload)
```

### Tests

```bash
uv run pytest
```

### Troubleshooting

| Problem | Fix |
|---|---|
| `localhost:8000` is blank or shows `{"detail":"Not Found"}` | Build the front end (step 6), then restart uvicorn |
| Stuck on "Loading…" for minutes | Check the uvicorn terminal for an error. A missing file usually means step 3 or 4 was skipped |
| Stress section empty | Run `uv run stress.py` (step 5) |
| `Address already in use` | Another process has the port. Use `--port 8001` and open that port instead |
| Hedged strategies error on `option_fit.parquet` | Run `uv run options.py` (step 4) |
| Classic shows old numbers after `git pull` | Restart `streamlit run`. Streamlit doesn't reload changed modules |
| Results seem stale or the disk fills up | Settings → *Clear saved results*, or add `--no-cache` / set `NO_CACHE=1`. Cache size cap: `[cache] max_gb` in `config.toml` |

---

## Validation

Settings are never tuned on the years they are judged on. Each year from 2021, the strategy is re-chosen from a grid of 48 settings (optimiser, covariance lookback, drawdown trigger, base put size and strike). The pick is the best Calmar ratio from 2018 to the end of the year before, and it is then frozen for the next year. Option prices in every run use only smiles fitted up to the start of each month.

- **It holds up out of sample.** Over 2021–26 the walk-forward beats SPY by about 3.3 points a year, with lower volatility and about two-thirds of SPY's drawdown. Its worst test year was 2022 at +0.4%, when SPY fell about 18%.
- **Hindsight is worth about 1 point a year.** That is the gap between the out-of-sample curve and the best setting picked knowing the whole period. It is the honest cost of choosing settings in advance.
- **The settings are stable.** Risk parity, a 126-day covariance lookback, the −10% drawdown trigger and 100% put size were picked every year. The put strike switched once, from 90% to 95%, for 2023. Part of that stability is COVID: in every training window, March 2020 is the max drawdown for 46 of the 48 settings.
- **Most settings barely matter.** The drawdown trigger, put size, put strike and lookback each move whole-period Calmar by 0.01 at most. Only the optimiser matters: risk parity 0.67, inverse vol 0.63, HRP 0.56. The result doesn't hinge on a lucky parameter.

## Known limits

- **COVID is always in-sample.** Every training window includes March 2020. The stress engine is what covers fast crashes.
- **2018–19 option prices** use the 2020 smile fit, because DoltHub chains start in 2020.
- **Model-priced options.** European Black-Scholes on a fitted smile, not traded prices. SPY 85–92.5% puts are within about 9% of real mids. Single stocks are within 4–6 vol points.
- **Walk-forward switching** is charged as a full round trip at 5 bps on each year-end change. Re-striking the base puts on a switch (about 0.02%) is not charged.
- **No earnings trigger**, because there is no verified earnings-date source.
- **Stress paths** keep the universe and index membership as they were on the injection day.

Survivorship, look-ahead and overfitting checks are listed in PLAN.md §14.

---

<div align="center">
<sub>The walk-forward table runs to 24 Nov 2026. The backtest table and screenshots run to 9 Dec 2026. Model-priced options. This is research, not investment advice.</sub>
</div>
