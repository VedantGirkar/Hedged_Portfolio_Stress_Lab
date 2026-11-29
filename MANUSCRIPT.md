# Hedged Portfolio Stress Lab — Manuscript

*A complete account of the project: what is built, how each step works, and why it is done that way.*

Written 2026-11-28 from the code in this repository (`config.toml`, `data.py`, `universe.py`, `portfolio.py`,
`backtest.py`, `options.py`, `hedging.py`, `risk.py`, `stress.py`, `validate.py`, `app.py`) and its saved results.
PLAN.md holds the design decisions in the order they were made; this manuscript describes the finished system in the
order the data flows through it.

---

## How to read this document

Each chapter opens with a **plain-English summary** (marked *In short*) for readers who want the idea without the
mathematics. The **technical detail** follows: formulas, every parameter value, the order of operations, and the
function that implements each step (written `module.function`, for example `portfolio.blend`). Short notes marked
**Why it changed** record decisions that replaced an earlier design.

**Where the numbers come from.** Every results figure is labelled with its source:

| Label | Source | Notes |
|---|---|---|
| **[WF]** | `uv run validate.py --report`, from the 48 saved runs in `data/walkforward/` (saved 2026-11-28 02:59) | Current code and settings. The headline numbers |
| **[FULL]** | `backtest.metrics` on the config-default run inside `data/walkforward/navs.parquet` | Current code and settings, whole period 2018-01-02 → 2026-11-24 |
| **[STRESS]** | `data/stress/summary.parquet` (saved 2026-11-28 02:03) | Saved *before* the split-adjusted price-filter fix rebuilt the universe files (02:39). The Full strategy's value on the injection day in that run was \$2.95M; with the current code it is \$3.17M, so the portfolio being stressed differed materially. Rerun `uv run stress.py` (~2.5 min) to refresh |
| **[FIT]** | `options.load_fit()` on `data/option_fit.parquet` | The fitted option-model parameters the pricer actually uses |
| **[PLAN]** | Results recorded in PLAN.md during development | Older runs: 252-day covariance window and before the price-filter fix. Useful for comparisons between designs, not as current headline numbers |

---

## Contents

1. [The project in one page](#1-the-project-in-one-page)
2. [Capital structure](#2-capital-structure)
3. [Data: sources, cleaning and caching](#3-data-sources-cleaning-and-caching)
4. [The yearly 100-stock universe and the core 10](#4-the-yearly-100-stock-universe-and-the-core-10)
5. [Building the portfolio: names, weights, caps, turnover](#5-building-the-portfolio-names-weights-caps-turnover)
6. [The backtest engine](#6-the-backtest-engine)
7. [Risk triggers](#7-risk-triggers)
8. [The option pricer](#8-the-option-pricer)
9. [The hedge book](#9-the-hedge-book)
10. [Risk analytics and efficient frontiers](#10-risk-analytics-and-efficient-frontiers)
11. [The stress engine](#11-the-stress-engine)
12. [Walk-forward validation](#12-walk-forward-validation)
13. [Results](#13-results)
14. [The dashboard, tab by tab](#14-the-dashboard-tab-by-tab)
15. [Tests and built-in checks](#15-tests-and-built-in-checks)
16. [Bias audit and known limits](#16-bias-audit-and-known-limits)
17. [Design history](#17-design-history)
18. [Appendix A: every parameter](#appendix-a-every-parameter)
19. [Appendix B: how to reproduce](#appendix-b-how-to-reproduce)
20. [Appendix C: glossary](#appendix-c-glossary)

---

## 1. The project in one page

*In short:* the project manages a simulated **\$1,000,000 long-only portfolio of S&P 500 stocks** from 2 January 2018
to the latest data (24 November 2026). Each year it picks 100 candidate stocks, holds 10 to 20 of them, and
re-weights them every month so each contributes the same amount of risk. Rules cut risk after sharp falls, and a
book of put options protects against crashes. The whole strategy is replayed day by day (a *backtest*), then put
through historical and invented crises (a *stress test*), and its settings are checked on years they were not
chosen on (a *walk-forward*). A Streamlit dashboard shows every step.

### 1.1 The pipeline

```mermaid
flowchart LR
    A[data.py<br/>membership, prices,<br/>sectors, rates, VIX] --> B[universe.py<br/>100 names a year,<br/>core 10 in year 0]
    B --> C[portfolio.py<br/>name path, optimisers,<br/>caps, turnover]
    C --> D[backtest.py<br/>daily engine,<br/>triggers, metrics]
    A --> E[options.py<br/>Black-Scholes,<br/>GARCH + VIX + smile]
    E --> F[hedging.py<br/>put layers,<br/>budget, rolls]
    F --> D
    D --> G[risk.py<br/>VaR, frontiers]
    D --> H[stress.py<br/>factor shocks,<br/>same engine]
    D --> I[validate.py<br/>walk-forward]
    G & H & I --> J[app.py<br/>dashboard]
```

### 1.2 The strategy that is being tested ("Full strategy")

| Layer | What it does | Chapter |
|---|---|---|
| Universe | Each year, the 100 most liquid index members, about 9 per GICS sector | 4 |
| Names | Start with 10 stocks chosen by correlation clustering; grow to 20; swap weak names for strong standbys | 5 |
| Weights | Risk parity (equal risk contribution) on a 126-day Ledoit-Wolf covariance; 15% per stock, 30% per sector, 20% monthly turnover | 5 |
| Cash | 5% reserve earning the 3-month T-bill rate, reset monthly | 2 |
| Triggers | Emergency rebalance after a 5% three-day fall; 20% of stocks to cash after a 10% drawdown; tighter caps when VIX > 30 | 7 |
| Hedges | Always-on 10% out-of-the-money SPY puts; SPY put spreads when a trigger fires; put spreads on large, risky single holdings; ≤ 3% of value a year in premium | 9 |

The project also runs simpler **variants** on the same engine for comparison: SPY buy & hold, the core 10 bought and
held, the core 10 rebalanced monthly, the five optimisers without triggers, risk parity with triggers but no hedges,
and five alternative hedge designs.

### 1.3 Phases

The project was built in ten phases. Each phase used the output of the one before it and added one dashboard tab.

| # | Phase | File | What it added |
|---|---|---|---|
| 0 | Setup | `config.toml`, `app.py`, `tests/` | Every parameter in one file; empty dashboard |
| 1 | Data | `data.py` | Point-in-time membership, prices incl. delisted names, sectors, rates, VIX |
| 2 | Universe | `universe.py` | Yearly 100-name universes and the core 10, frozen to disk |
| 3 | Backtest core | `backtest.py` | Daily engine, costs, metrics, SPY check |
| 4 | Portfolio and risk | `portfolio.py`, `risk.py` | Name path, five optimisers, caps, turnover, VaR, frontiers |
| 5 | Triggers | `backtest.py` | Emergency rebalances, de-risking, tight caps |
| 6 | Option pricer | `options.py` | Black-Scholes with a calibrated volatility model |
| 7 | Hedging | `hedging.py` | The put book and its budget; comparison designs |
| 8 | Stress engine | `stress.py` | Historical and hypothetical scenarios injected into the live portfolio |
| 9 | Validation | `validate.py` | Anchored walk-forward over 48 settings |

### 1.4 Code style

The rules were set at the start (PLAN.md §12) and kept throughout: plain `.py` files in one flat folder, no
notebooks, plain functions on pandas/numpy objects, no frameworks or abstraction layers, every script runnable on its
own with `uv run <file>.py`, and a file split only once it passes ~500 lines (which is why `validate.py` is separate
from `backtest.py`). Libraries: pandas, numpy, scipy, scikit-learn (Ledoit-Wolf), PyPortfolioOpt (min variance and
frontiers), arch (GARCH), yfinance, requests, plotly, streamlit, pytest.

---

## 2. Capital structure

*In short:* of the \$1M, \$950,000 goes into stocks and \$50,000 sits in cash as a **hedge reserve** that pays for
options and earns the T-bill rate. Every month the reserve is reset to 5% of the portfolio's value. Option premium
is capped at 3% of value per year.

| Item | Value | Config key |
|---|---|---|
| Starting capital | \$1,000,000 | `capital.total` |
| Stock sleeve target | 95% of total value | `1 - capital.reserve` |
| Hedge reserve target | 5% of total value, earning FRED `DGS3MO` | `capital.reserve` |
| Reserve reset | At every monthly rebalance: excess swept into stocks, shortfall topped up by selling stocks | built into `portfolio.blend` |
| Premium budget | Rolling 365-day option spend (premium + bid-ask + commissions) ≤ 3% of total value, checked on each purchase day | `hedging.budget` |
| Single-stock slice | Single-stock and sector-ETF spreads ≤ 1% of total value per rolling 365 days, inside the 3% | `hedging.stock_budget` |
| Reserve floor | Cash below 1.5% of total value between rebalances → no new hedges until the next reset | `hedging.reserve_floor` |

**All weights in the project are fractions of total value** (stocks + cash + the option book's market value), so a
15% cap means 15% of everything. Option payoffs land in cash and are swept into stocks at the next reset; they do
**not** refill the premium budget, because the budget counts what was spent, not net P&L.

**Why the reserve is 5%.** It holds more than a year of premium at the 3% cap, so the hedge book never has to sell
stocks in the middle of a month to pay for puts.

> **Why it changed.** The first design had no explicit reserve and a 10% premium budget. On 2026-11-25 the budget was
> cut to 3% and the 5% reserve added, to limit hedge drag: always-on puts at 10% of value a year would have cost more
> than the equity premium they protect.

---

## 3. Data: sources, cleaning and caching

*In short:* the project needs to know, for every day since 2018, which companies were in the S&P 500, what their
prices were (including companies that were later bought or went bust), which sector each belonged to at the time,
the T-bill rate and the VIX. Everything is downloaded once and saved as parquet files, so the backtest never touches
the internet.

### 3.1 Sources

| Need | Source | Function | Cache |
|---|---|---|---|
| Point-in-time S&P 500 membership | GitHub `fja05680/sp500`, file *S&P 500 Historical Components & Changes (Updated).csv* | `data.membership` | `data/membership.parquet` |
| Point-in-time GICS sectors | Git history of GitHub `datasets/s-and-p-500-companies` (`data/constituents.csv`) | `data.sector_snapshots` | `data/sector_snapshots.parquet` |
| Stock prices (live names) | Yahoo Finance via `yfinance` | `data.yahoo_download` | `data/prices/<ticker>.parquet` |
| Stock prices (delisted, acquired) | Tiingo EOD API (free key in `.env` as `TIINGO_API_KEY`) | `data.tiingo_download` | same |
| SPY, sector ETFs, VIX family, semis, dollar | Yahoo | `data.yahoo_download` | same |
| 3-month T-bill rate | FRED `DGS3MO` (CSV endpoint, no key) | `data.risk_free` | `data/DGS3MO.parquet` |
| 10-year Treasury yield (stress factor) | FRED `DGS10` | `data.fred` | `data/DGS10.parquet` |
| Historical option chains | DoltHub `post-no-preference/options` (SQL API, no key) | `options.fetch_chains` | `data/chains/<date>_<ticker>.parquet` |

Yahoo extras (`data.yahoo_extra`): `SPY`, `^VIX`, `^VXN`, `^VXD`, `^VIX3M`, the 11 SPDR sector ETFs (`XLB XLE XLF XLI
XLK XLP XLU XLV XLY XLC XLRE`), proxies `IYZ IYR VNQ`, semiconductors `SOXX` and the dollar index `DX-Y.NYB`. Stocks
are downloaded from 2013-01-01 (`dates.stock_history_start`, five years of lookback before 2018); ETFs and indices
from 1998-01-01 (`dates.etf_history_start`) so the stress engine can replay the 2000 and 2008 crises.

**Why these sources.** They are free. Yahoo returns nothing for removed tickers (XLNX, CELG, TWTR, ATVI, SIVB…),
which would make the backtest **survivorship-biased**: only companies that survived would be tradable. Tiingo keeps
delisted histories, so it fills that gap. This was checked on 2026-11-24 (PLAN.md §15): 147 of the 189 names that
left the index since 2018 were found directly on Tiingo, most of the rest were renames.

### 3.2 Membership

The fja05680 file has one row per change date with a comma-separated list of every member on that date.
`data.parse_membership` explodes it into a long table `(date, ticker)`. `universe.members_on(d)` returns the list
from the last change row on or before `d`. Coverage: 1996-01-02 → 2026-08-18, 487–507 names a day. Tickers are **as
of each date** (for example `FB` in 2018, not `META`).

### 3.3 Prices

Each cached price file has five columns (`data.COLS`):

| Column | Meaning |
|---|---|
| `close` | Close **adjusted for splits only** |
| `adj_close` | Close adjusted for splits and dividends (total-return price) |
| `volume` | Shares traded, split-adjusted |
| `dividends` | Cash dividend on the ex-date (per split-adjusted share) |
| `splits` | Split ratio on the split day, 0 on other days |

The stock engine trades on `adj_close`, so dividends are reinvested automatically. Option pricing needs the price as
it actually traded (strikes are not adjusted for later splits), so `options.spot` and `universe.traded_close` undo
later splits:

$$S^{\text{traded}}_d = \text{close}_d \times \prod_{t > d,\ \text{split}_t > 0} \text{split}_t$$

Without this, NVIDIA's ~\$200 price in 2018 would read as ~\$5 after its later splits, and it would fail the \$10
minimum price screen.

**Yahoo** (`data.yahoo_download`) downloads in batches of 40 tickers with a 3-second pause (Yahoo throttles bulk
calls), keeping whichever copy of a file has more rows, because throttled batches sometimes return a one-row stub.
Names still missing are retried one at a time.

**Tiingo** (`data.tiingo_download`) is one request per ticker, paced at 75 seconds (free tier: 50 requests an hour).
Tiingo's `close` and `volume` are raw, so `data.tiingo_to_frame` split-adjusts them to match Yahoo:

$$\text{close}_t = \frac{\text{close}^{\text{raw}}_t}{\prod_{u>t} \text{splitFactor}_u}, \qquad \text{volume}_t = \text{volume}^{\text{raw}}_t \times \prod_{u>t} \text{splitFactor}_u$$

Misses are remembered in `data/tiingo_missing.txt` so re-runs don't waste requests; a 429 (rate limit) stops the run
cleanly with finished tickers kept.

### 3.4 Ticker map and share classes (hand-made inputs)

- **`data/ticker_map.csv`** (41 rows): index-file ticker → price-source ticker for renames, e.g. `FB → META`,
  `ANTM → ELV`, `ABC → COR`, `BLL → BALL`, `PKI → RVTY`, `COG → CTRA`, `WLTW → WTW`. Needed because the old ticker
  is sometimes recycled (`FB` is now an unrelated ETF). `data.price_ticker` applies it and turns dots into dashes
  (`BRK.B → BRK-B`). *Known limit:* the map has no date ranges, so a ticker recycled by a different company is only
  caught by the coverage check.
- **`data/share_classes.csv`** (5 rows): two tickers for one company — `GOOG/GOOGL`, `FOX/FOXA`, `NWS/NWSA`,
  `DISCK/DISCA`, `UA/UAA`. Only one class may enter the universe (§4.3).
- **`data/sectors_manual.csv`** (5 rows): sectors for names missing from every sector snapshot — `JEF` (was LUK),
  `CPRI` (was KORS), `WYND` (was WYN), `WCG` and `SOLS` (index spells that fall in snapshot gaps).

### 3.5 Point-in-time sectors

GICS sectors change. On **2018-09-24** Telecommunication Services became Communication Services and took GOOGL, FB,
DIS, NFLX, CMCSA and others from IT and Consumer Discretionary. On **2023-03-20** Visa, Mastercard, PayPal, FIS and
others moved from IT to Financials, ADP to Industrials, and TGT/DG/DLTR from Discretionary to Staples. Using today's
sectors for 2018 would be lookahead and would break the 30% sector cap.

`data.sector_snapshots` walks the git history of `datasets/s-and-p-500-companies`, keeps the last commit of each
month, and parses each version of `constituents.csv` (`data.parse_sector_snapshot` drops old versions that put
sub-industries in the sector column). `data.sector_timeline` turns the snapshots into `(ticker, sector, effective
date)` rows:

- a ticker's first known sector is back-filled to 1900;
- a change between two snapshots is dated at the GICS reclassification date if one falls in the gap, otherwise at
  the later snapshot.

`data.sectors_on(d)` gives the sector in force on `d`. The backtest looks sectors up as of the **first day of each
month** (`backtest.sector_lookup`), so a mid-month reclassification never leaks backwards.

*Known limits:* the source is scraped from Wikipedia and has a few wrong labels (e.g. SNA and SWK as Discretionary in
2018). There is a snapshot gap from 2018-04 to 2020-05, and any other sector change inside it is also dated
2018-09-24 (a documented shortcut).

### 3.6 Rates and VIX

`data.parse_fred` reads FRED's CSV (missing days are `.`) into a percent series. In the engine,
`backtest.rf_daily` turns it into a daily cash return: the rate **known the previous day**, accrued actual/360 like a
T-bill:

$$r^{\text{cash}}_t = \frac{\text{DGS3MO}_{t-1}}{100} \times \frac{\text{calendar days}(t-1, t)}{360}$$

VIX closes are forward-filled onto SPY trading days (`backtest.vix_on`). The trading calendar everywhere is the set
of days SPY traded, so no calendar library is needed.

### 3.7 Coverage report

`uv run data.py` ends with `data.report`, which writes `data/coverage.csv`: one row per index member since the start
date, comparing its membership span with its cached price span. Status `ok` = prices cover the whole span; `partial`
= prices start after the first membership day (often a recycled ticker) or end more than 10 days before the last;
`missing` = no file. Current coverage: **678 ok, 14 partial, 2 missing** out of 694 members since 2018:

- **missing:** CBS (member until 2019-11, now part of Paramount) and FRC (First Republic, failed 2023);
- **partial:** ANSS, APC, CA, CSRA, EQR, FOX, FOXA, INFO, MON, NFX, PSKY, STI, VIAC, WRK. For APC, CA,
  CSRA, MON, NFX, INFO, STI and ANSS the cached file starts after the name left the index (a later listing reusing
  the ticker); FOX/FOXA start in March 2019 (the new Fox Corp, not the old 21st Century Fox); VIAC's file ends in
  December 2019 (the old Viacom); EQR, WRK and PSKY have one-row stubs. Missing
data is logged, never silently dropped: a name without prices on a selection date is excluded with a reason
(§4.2), and a held name that stops trading is sold at its last price (§6.6).

---

## 4. The yearly 100-stock universe and the core 10

*In short:* each year, on the anniversary of the start date, the project picks **100 candidate stocks**: index
members that are big, liquid and have enough history, with roughly the same number from each sector. In the first
year it then picks the **core 10** holdings: it groups the 100 into 10 clusters of stocks that move together and takes
the best-scoring stock from each cluster, so the core holdings don't all fall at once. The choices are saved to disk
and never recomputed unless the inputs change.

### 4.1 Selection dates

`universe.selection_dates(start)`: the start date (2018-01-02) and each yearly anniversary, rolled forward to the
next SPY trading day, up to the last membership date. For the default start: 2018-01-02, 2019-01-02, …, 2026-01-02 —
nine universes. Every selection uses **only prices strictly before** the selection day.

### 4.2 The screen (`universe.screen`)

For every index member on the selection date (`universe.members_on`), in this order — the first failing test is
recorded as the exclusion reason in `selections/<start>/excluded_<year>.csv`:

| # | Test | Value | Exempt if currently held? |
|---|---|---|---|
| 1 | Has cached prices before the date | — | no |
| 2 | Has a point-in-time sector | — | no |
| 3 | Last price not stale | ≤ 7 calendar days old (`universe.max_stale_days`) | no |
| 4 | Enough history | first price ≥ 3 years before (`min_history_years`) | yes |
| 5 | Price as traded ≥ \$10 (`min_price`) | split-undone close (§3.3) | yes |
| 6 | No gaps in the 253-day price window | — | no |
| 7 | Not a second share class of a company already in | `share_classes.csv`, or two tickers on one price file | held name wins |
| 8 | Liquid | top 300 by 60-day average dollar volume (`liquidity_top`, `dollar_vol_days`) | yes |

Dollar volume is $\overline{\text{close} \times \text{volume}}$ over the last 60 trading days (both split-adjusted, so
their product is the real dollar amount).

**Share-class twins** (`universe.share_class_twins`): names are sorted held-first, then by dollar volume; the first
ticker of each company is kept, later ones are excluded as "same company as …". Two tickers that map to one price
file (the index file lists both KORS and CPRI in 2016–18) are caught the same way. Correlation can't be used to
detect twins: PRU and MET reached 0.96 in 2020 and are different companies.

**Why the exemptions.** A stock the portfolio already holds must stay in next year's universe as long as it is still
an index member, even if it has become less liquid or fallen below \$10; otherwise the yearly refresh would force
sales that the monthly rules didn't ask for.

> **Why it changed (2026-11-28).** The \$10 test used the split-adjusted close, which made pre-split prices of
> later-split names (NVIDIA, Amazon, Google…) look tiny. `universe.traded_close` now undoes later splits. The fix
> rebuilt the selection files, which is why the README's results are labelled "after the split-adjusted price filter
> fix".

### 4.3 The score

The same score drives the core pick, standby swaps and adds. On the price window $P_0 \dots P_{252}$ (253
`adj_close` prices, the last one being the day before selection):

$$\text{momentum}_{12\text{-}1} = \frac{P_{252-21}}{P_0} - 1, \qquad \sigma = \operatorname{std}\big(\ln P_t - \ln P_{t-1}\big)\sqrt{252}, \qquad \text{score}^{\text{raw}} = \frac{\text{momentum}_{12\text{-}1}}{\sigma}$$

The **12-1 momentum** is the return from a year ago to a month ago; skipping the last month (`universe.skip = 21`)
avoids the short-term reversal effect. Dividing by volatility makes it a risk-adjusted momentum, a Sharpe-like
ratio. The score used in decisions is the **percentile rank** of the raw score within the universe (0 to 1), so a
swap margin of 0.20 means "20 percentile points better".

### 4.4 Picking the 100 (`universe.pick_universe`)

1. Sort eligible names held-first, then by dollar volume.
2. Each sector gets an equal quota: $\lfloor 100 / \text{number of sectors} \rfloor$ — 9 with 11 sectors. Each
   sector's most liquid names fill its quota; held names are always in, even beyond the quota.
3. Unused slots (from sectors with fewer than 9 eligible names) go round-robin: first the next-most-liquid name of
   each sector, sectors with the most eligible names first, then the next round, until there are 100. In 2018, for
   example, Telecommunication Services had only 3 eligible names and Real Estate 8, so eight sectors got a tenth name;
   from 2020 on almost every sector has exactly 9, with IT usually taking the tenth slot.

**Why liquidity and sector quotas, not the score.** The universe is a *candidate pool*. Choosing it by liquidity keeps
options and trading costs realistic; equal sector slots make it far more balanced than the index (about a third of
whose value was technology in 2024–26), so the optimiser has real diversifiers to choose from. The score only decides which of
the 100 are held.

### 4.5 The core 10 (`universe.cluster`, `universe.pick_core`) — year 0 only

1. Daily log returns of the 100 names over the 252 days before selection (calendar 2017 for the 2018 start).
2. Correlation distance (a proper metric on correlations):

$$d_{ij} = \sqrt{\tfrac{1}{2}\left(1 - \rho_{ij}\right)}$$

3. Ward hierarchical clustering (`scipy.cluster.hierarchy.linkage(..., "ward")`), cut into 10 clusters
   (`fcluster(z, 10, "maxclust")`).
4. Clusters are taken in order of their best score. From each, the highest-scoring name whose sector has fewer than
   2 core names (`core_max_per_sector`) joins the core. If clusters run out before 10, the best remaining scores fill
   the gap under the same sector cap.

**Why clustering.** Picking the ten best scores would usually pick ten stocks from whatever sector was hot (e.g.
five semiconductors). One per cluster guarantees the ten come from groups that historically moved differently.

The 2018 core (from `selections/2018-01-02/universe_2018.csv`):

| Ticker | Sector | Cluster | Score (percentile) |
|---|---|---|---|
| BA | Industrials | 10 | 1.00 |
| SBAC | Real Estate | 2 | 0.99 |
| ABBV | Health Care | 5 | 0.97 |
| V | Information Technology | 3 | 0.96 |
| NEE | Utilities | 1 | 0.95 |
| AXP | Financials | 9 | 0.84 |
| WMT | Consumer Staples | 6 | 0.82 |
| PEP | Consumer Staples | 4 | 0.60 |
| NKE | Consumer Discretionary | 7 | 0.44 |
| CVX | Energy | 8 | 0.32 |

Note the mix: one name per cluster, two staples (the sector maximum), and two names with modest scores (NKE, CVX)
because they were the best in clusters that had no better candidate.

### 4.6 Later years and frozen files

From year 1 the universe is rebuilt the same way, with the **holdings on the selection date** passed as `keep` (they
skip the soft screens and are always in). No new core is picked; the `role` column marks held names as `core` and
the rest as `standby`. Because each year's universe depends on the holdings, which depend on the previous year's
monthly decisions, the years must be built in order: `universe.universes` calls `backtest.name_path(build=True)`.

Each year writes three files to `selections/<start>/`:

| File | Content |
|---|---|
| `universe_<year>.csv` | ticker, price_ticker, sector, role, score, score_raw, momentum, vol, dollar_vol, cluster, kept, asof |
| `excluded_<year>.csv` | every index member left out, with its reason |
| `keep_<year>.txt` | the holdings the year was built for |

`universe.year_universe` loads a year if its files exist **and** the saved keep list equals today's holdings;
otherwise it rebuilds. The dashboard uses `universe.frozen`, which is read-only and raises an error if a file is
missing or stale, so the dashboard can never silently compute a different universe. Holdings on each selection date
(the keep lists) for the default start:

| Year | Holdings carried into that year's universe |
|---|---|
| 2019 | AAPL AMZN BA COP COST CSX EXC MPC MRK MSFT NEE NFLX NKE OXY PEG PFE SPG UNH UNP V |
| 2020 | AAPL AMT APD CCI CMCSA COST ECL EQIX NEE PEP PG PLD SBUX SHW SO SRE T TGT WMT XEL |
| 2021 | AAPL AMD AMZN CHTR COST DHR EQIX FB FDX LOW MSFT NEE NEM NFLX NKE NOW NVDA TGT TWTR WMT |
| 2022 | AVB BAC BRK.B COP EOG GOOG GS JPM LLY MPC MS MSFT NVDA PLD PSA SCHW SPG TGT WFC XOM |
| 2023 | AEP ATVI BMY COP CVX DVN ED EOG EXC LLY MPC MRK OXY PEP PXD SLB SO SRE UNH XOM |
| 2024 | ADBE AMD AMZN AVGO BA BRK.B CMCSA CRM FDX GOOGL JPM LIN LLY META MPC MSFT NFLX NVDA SLB WMT |
| 2025 | AVGO BAC BRK.B C CAT COST GE GS JPM LMT META NFLX NVDA PM RTX SHW T TMUS WELL WMT |
| 2026 | AEP AMD AVGO C CAT ETR GE GOOGL GS JNJ JPM MU NEM NFLX PLTR PM RTX T WELL WFC |

The rotation is visible: tech and growth in 2021, banks and energy in 2022–23, back to large tech in 2024.

**Restart on another date.** `START=YYYY-MM-DD uv run backtest.py` (an environment override read in `data.py`)
builds a whole new set under `selections/<that date>/`; a 2020-01-02 start is already built. The dashboard's *Start
date* box lists every built start.

---

## 5. Building the portfolio: names, weights, caps, turnover

*In short:* two separate questions are answered every month. **Which stocks to hold** depends only on the score
and on index membership: sell names that left the index, swap up to three weak holdings for clearly stronger
standbys, and add up to two names a month until there are 20. **How much of each to hold** is the optimiser's job:
the main one, risk parity, sizes positions so each stock adds the same amount of risk. Every set of weights is then
forced inside the caps (15% per stock, 30% per sector), and the move from old to new weights is limited to 20% of
the portfolio a month so trading costs stay low.

### 5.1 The name path (`backtest.name_path`, `portfolio.step`)

The name path is computed once and **shared by every optimiser**, so the optimisers differ only in weights. This
also means each yearly universe has exactly one keep list.

**Calendar.** Decision days are the **2nd Friday of each month**, or the trading day before it if that Friday is a
holiday (`backtest.rebalance_dates`, pandas `WOM-2FRI`). Trades fill at the close of the **next trading day**
(`backtest.next_day`), usually the Monday. Monthly options expire on the 3rd Friday, so the rebalance lands about a
week before expiry, which is when the hedge book rolls (§9.4).

**Day 0.** The core 10 are bought on the first trading day of the backtest (2018-01-02), with the decision dated the
trading day before.

**Each later decision day *d*, in order:**

1. **Exits.** A holding is sold if it is no longer an index member on *d* (reason "left the index") or has no real
   price on or after the fill day (reason "stopped trading": acquired, delisted).
2. **Swaps** (`portfolio.step`). Rank the remaining holdings by score, worst first, and the standbys (universe names
   that are index members and still trading, not held) best first. Pair the 3 worst holdings with the 3 best
   standbys (`max_swaps = 3`). A pair swaps only if

   $$\text{score}_{\text{standby}} \ge \text{score}_{\text{holding}} + 0.20 \qquad (\texttt{swap\_margin})$$

3. **Adds.** While the portfolio has fewer than 20 names (`target_holdings`), add the best remaining standbys, at
   most 2 a month (`adds_per_month`). The core 10 grows to 20 in five months.

Scores are computed on `adj_close` up to and including *d* (`portfolio.scores`); names without a full 253-day
window get no score and can't come in. Every change is logged with its reason (the Portfolio tab's "Name changes").

**Why the margin.** Without it the portfolio would churn names whose scores cross back and forth. A 20-point gap in
percentile terms means the newcomer is clearly better, not just noise.

> **Why it changed.** In Phase 3 the year-0 core 10 was held throughout. Phase 4 added the yearly refresh, standby
> swaps and growth to 20. The user decided (2026-11-25) that swaps **count** against the 20% turnover limit, so a
> swap that doesn't fit is phased in over later months, and a variant can briefly hold more than 20 names.

### 5.2 The covariance matrix (`portfolio.returns_window`, `portfolio.covariance`)

1. Daily simple returns of the names held, over the **126 trading days** ending on the decision day
   (`portfolio.cov_window`).
2. Each name's returns are **winsorised** at its 1% and 99% quantiles (`winsor = 0.01`), so one crash day doesn't
   dominate the estimate.
3. **Ledoit-Wolf shrinkage** (`sklearn.covariance.LedoitWolf`) pulls the sample covariance toward a scaled identity
   target. With 20 names and 126 days the sample matrix is noisy; shrinkage gives a stable, invertible estimate.
4. Annualised × 252.

$$\hat\Sigma = 252 \times \big[(1-\delta)\,S + \delta\,\mu I\big], \qquad \delta \text{ chosen by Ledoit-Wolf}$$

> **Why it changed (2026-11-28).** The window was 252 days. The walk-forward (§12) picked 126 days in every test
> year 2021–26, so the default moved to 126. Results in PLAN.md for Phases 3–8 were run with 252 days.

### 5.3 The five optimisers (`portfolio.OPTIMISERS`)

Each takes the covariance (and sectors) and returns weights summing to 1; the caps step (§5.4) then scales them to
the 95% stock sleeve.

| Optimiser | Rule | Function |
|---|---|---|
| Equal weight | $w_i = 1/n$ | `equal_weight` |
| Inverse vol | $w_i \propto 1/\sigma_i$ | `inverse_vol` |
| **Risk parity (main)** | Equal risk contribution, solved in Spinu's convex form | `risk_parity` |
| Min variance | $\min w^\top\Sigma w$, long only, caps inside the optimiser | `min_variance` |
| HRP | Hierarchical risk parity (López de Prado 2016) | `hrp` |

**Risk parity.** A stock's risk contribution is its share of portfolio variance:

$$RC_i = \frac{w_i\,(\Sigma w)_i}{w^\top \Sigma w}, \qquad \sum_i RC_i = 1$$

Risk parity wants $RC_i = 1/n$ for every name. Spinu (2013) showed this is the solution of a convex problem:

$$y^* = \arg\min_{y > 0}\ \tfrac12\, y^\top \Sigma y - \tfrac1n \sum_i \ln y_i, \qquad w = \frac{y^*}{\sum_i y^*_i}$$

At the optimum the gradient is zero, $(\Sigma y)_i = 1/(n y_i)$, so $y_i (\Sigma y)_i = 1/n$ for every *i*: equal
contributions. It is solved with L-BFGS-B, the analytic gradient $\Sigma y - 1/(n y)$, bounds $y_i \ge 10^{-10}$ and
tight tolerances (`ftol 1e-15`, `gtol 1e-12`). PyPortfolioOpt has no risk parity, so this is a short own function.

**Why risk parity is the main optimiser.** The return tilt comes from *which* names are held (the score); the
weights should come from risk alone, because expected returns are too noisy to optimise on. Min variance tends to
pile into a few low-volatility names up to the caps; risk parity spreads risk evenly. The walk-forward confirms the
choice: risk parity was picked in every test year and has the best whole-period Calmar of the three tested
optimisers (§12.4).

**Min variance** uses PyPortfolioOpt's `EfficientFrontier(None, Σ)` with weight bounds $[0, 0.15/0.95]$ and sector
constraints $\le 0.30/0.95$ (the caps rescaled from total value to the stock sleeve), then `min_volatility()`.

**HRP** (own code, because PyPortfolioOpt's `HRPOpt` breaks on scipy ≥ 1.18):

1. Correlation distance $d_{ij} = \sqrt{\tfrac12(1-\rho_{ij})}$, single-linkage tree, leaf order = quasi-diagonal
   ordering of the names.
2. Recursive bisection: split the ordered list in two halves; for each half compute the variance of its
   inverse-variance portfolio, $V_h = v_h^\top \Sigma_h v_h$ with $v_h \propto 1/\operatorname{diag}(\Sigma_h)$.
3. Give the first half $\alpha = 1 - V_0/(V_0+V_1)$ of the weight and the second $1-\alpha$; repeat inside each half.

### 5.4 Caps (`portfolio.apply_caps`)

Every optimiser's output goes through one projection, so all variants obey the same rules:

| Cap | Value | Key |
|---|---|---|
| Max per stock | 15% of total value | `portfolio.max_weight` |
| Min per stock | 1% (below → no weight) | `portfolio.min_weight` |
| Max per sector | 30% of total value | `portfolio.max_sector` |
| Max holdings | 50 (never reached; target is 20) | — |

Steps, with invest = 0.95 (the stock sleeve):

1. Scale positive weights to sum to invest.
2. Drop names below 1% and rescale (once, before the caps move weights — a documented shortcut).
3. Repeat up to 500 times: scale every over-cap sector down to 30% pro rata; clip every stock at 15%; hand the freed
   weight to names that still have room under both caps, in proportion to their weight. Stop when nothing is left
   over or nobody has room.
4. A last clip (`trim_to_caps`). Whatever no name can absorb stays in **cash** (e.g. 5 names can hold at most 75%).

Sectors are point-in-time on each date (§3.5).

### 5.5 Turnover limit (`portfolio.blend`)

The move from current weights $c$ to target $t$ is limited to **20% one-way** per monthly rebalance
(`portfolio.turnover`). One-way turnover is half the sum of absolute weight changes:

$$\text{TO} = \tfrac12 \sum_i |t_i - c_i|$$

Some names are **free** (exempt): index exits, names that stopped trading, adds while growing to 20, and dust below
1%. They trade in full. Every other change, swaps included, is scaled by **one common factor**:

$$\alpha = \min\left(1,\ \frac{\max\big(0.20 - \tfrac12\sum_{\text{free}}|t_i - c_i|,\ 0\big)}{\tfrac12 \sum_{\text{not free}}|t_i - c_i|}\right), \qquad w_i = \begin{cases} t_i & i \text{ free} \\ c_i + \alpha (t_i - c_i) & \text{otherwise}\end{cases}$$

Then the stock sleeve is reset to exactly 95% by rescaling the non-free names that stay in the target: **the reserve
reset beats the turnover limit.** The order on a rebalance day is therefore:

1. index exits, stopped-trading exits, adds and cap trims trade in full;
2. the reserve is reset to 5%;
3. every other change is scaled to fit what is left of the 20%.

`backtest.fill_or_trim` wraps this: blend (or the raw target on day 0), clip to the caps, and mark any name that is
over a cap now — or would be if its small trade were skipped — as **forced**, so it skips the 0.5% minimum-trade
filter.

### 5.6 Daily cap trim

Between rebalances prices move, and a winner can drift above 15% (or its sector above 30%). On any day a stock or
sector is above its cap by more than the tolerance (`portfolio.CAP_TOL` = 0.05 percentage points, the size of
fill-day costs), it is sold back to the cap (`trim_to_caps`, no redistribution) and the excess goes to cash until the
next rebalance. This was not in the original plan: without it, min variance sat above 15% on 1,279 days.
`backtest.cap_check` verifies the caps on every day of every variant; `uv run backtest.py` prints the check.

---

## 6. The backtest engine

*In short:* the engine replays every trading day in order. At each day's close it applies interest to cash, marks
the options, decides whether anything should trade, trades at that close with a small cost, and records the
portfolio's value. Decisions are always made on the **previous** day's close and filled on today's close, so the
strategy never uses information it couldn't have had.

### 6.1 One engine, many variants (`backtest.run`)

A variant is just a schedule `{fill date: target weights}` plus two optional hooks:

- `adjust(d, target, current weights, total value) → (weights or None, forced names)` runs every day: the turnover
  limit, reserve reset, cap trims and triggers live here (`cap_keeper`, `trigger_keeper`).
- `hedge = (mark, trade)`: the option book (§9). `mark` runs before the stock trades, `trade` after them.

Inputs: `px` = `adj_close` of every name ever held, forward-filled (a name that stops trading keeps its last price
until it is sold); `rf` = daily cash return (§3.6); `vix`.

### 6.2 The daily loop

For each trading day *d*:

1. **Interest.** $\text{cash} \leftarrow \text{cash} \times (1 + r^{\text{cash}}_d)$.
2. **Mark the option book** (`hedge[0]`): options expiring today settle at intrinsic value into cash; splits adjust
   strikes and contracts; the rest are marked to model at today's close.
3. **Decide** (`adjust`): with total value $V = \text{cash} + \sum_i n_i P_{i,d} + \text{book}$ and current weights
   $c_i = n_i P_{i,d} / V$, the hook returns the new weights $w$ (or none) and the forced names.
4. **Trade** if there are new weights: for each name, $\Delta_i = w_i - c_i$.
   - Skip $|\Delta_i| < 0.5\%$ (`costs.min_trade`), except full exits ($w_i = 0$, $n_i \ne 0$) and forced names.
   - Notional $N_i = \Delta_i V$; shares $N_i / P_{i,d}$ (**fractional shares**, keeping weights exact at \$1M scale).
   - Slippage: $|N_i| \times 5\,\text{bps}$, or **10 bps when VIX on the fill day is above 30**
     (`costs.slippage_bps`, `slippage_bps_stress`, `stress_vix`). Commission \$0.
   - $\text{cash} \leftarrow \text{cash} - \sum_i N_i - \sum_i \text{cost}_i$.
   - Each trade is logged with date, side, shares, price, notional, cost, average cost and (on sells) the return on
     the position's average cost. Average cost is a running weighted average of buys; a full sale resets it.
5. **Trade the option book** (`hedge[1]`): rolls, monetisations, new purchases (§9).
6. **Record** $\text{NAV}_d = \text{cash} + \sum_i n_i P_{i,d} + \text{book}_d$.

Prices are `adj_close`, so dividends are reinvested in the stock price itself (there is no separate dividend cash
flow). A **saved state** option (`state=`) returns the final shares, average costs and cash, and can start a run from
them: the stress engine uses this to start a scenario from the real portfolio on any day (§11.6).

### 6.3 Decide at t, fill at t+1

Every signal is read on the decision day's close and acted on at the next close:

- monthly decisions on the 2nd Friday fill on the next trading day;
- trigger signals (§7) use values up to the previous day's close (`trigger_keeper` keeps a list of daily values and
  reads all but the last);
- hedge signals (at-risk score, betas, monetisation) use the previous day's close (`prev` in `hedging.keeper`);
- the cash rate accrued on *d* is the rate published for *d−1*;
- sectors are looked up as of the first of the month.

### 6.4 The variants

| Variant | Names | Weights | Extras |
|---|---|---|---|
| SPY buy & hold | SPY | 100%, bought once | benchmark |
| Core 10 buy & hold | year-0 core 10 | 9.5% each, bought once, then drift; cash drifts | — |
| Core 10 monthly rebalance | year-0 core 10 | 9.5% each, reset every fill day | — |
| Equal weight, Inverse vol, Risk parity, Min variance, HRP | shared name path (§5.1) | the optimiser + caps + turnover | daily cap trim |
| Risk parity + triggers | shared name path | risk parity | triggers (§7) |
| **Full strategy** | shared name path | risk parity | triggers + hedge book (§9) |

*Note on "10% each":* the dashboard's Universe tab describes the core as "ten stocks, 10% each" — that is the
selection-check view. In the backtest the Phase 3 baselines hold 9.5% each (95% stocks + 5% reserve), and every
optimiser variant, including the Full strategy, starts with **risk-parity weights** on the core 10, capped.

*Shortcut:* Core 10 buy & hold never sells a name that stops trading (it sits at its last price, earning nothing).

### 6.5 Metrics (`backtest.metrics`)

With daily returns $r_t$ of NAV, cash returns $r^f_t$, excess returns $e_t = r_t - r^f_t$, *Y* = calendar years
(days / 365.25):

| Metric | Formula |
|---|---|
| CAGR | $(\text{NAV}_{\text{end}}/\text{NAV}_0)^{1/Y} - 1$ |
| Volatility | $\operatorname{std}(r)\sqrt{252}$ |
| Sharpe | $\overline{e}\,/\operatorname{std}(r) \times \sqrt{252}$ (mean excess return over the std of *raw* returns) |
| Sortino | $\overline{e}\,/\sqrt{\overline{\min(e,0)^2}} \times \sqrt{252}$ (downside deviation over all days) |
| Max drawdown | $\min_t (\text{NAV}_t / \max_{s\le t}\text{NAV}_s - 1)$ |
| Longest drawdown | most consecutive trading days below a previous peak |
| Calmar | CAGR / \|max drawdown\| |
| Beta | $\operatorname{cov}(r, r^{\text{SPY}}) / \operatorname{var}(r^{\text{SPY}})$, daily |
| Turnover / yr | one-way: $\tfrac12\sum \lvert N\rvert \,/\, \overline{\text{NAV}} \,/\, Y$, initial purchase excluded |
| Costs paid | slippage (+ option bid-ask and commissions for the Full strategy) |
| Positive months | share of calendar months with a positive return |
| Hedge cost / yr, Hedge P&L / yr | premium paid, and net hedge P&L, per year as a share of average NAV (§9.9) |

### 6.6 Delistings, acquisitions and missing data

A held name that stops trading keeps its last price (forward-filled) until the next fill day, when it is sold at that
last price ("stopped trading"). So an acquired company is cashed out at its final price, and a failed bank that was
held would be close to a total loss, which is realistic. Names that are not yet listed have NaN prices and simply
cannot be traded.

### 6.7 The SPY check

`uv run backtest.py` rebuilds SPY's total return independently, from close and cash dividends
(`backtest.spy_from_dividends`: $\prod (\text{close}_t + \text{div}_t)/\text{close}_{t-1}$), and compares its CAGR
with the engine's SPY buy & hold, which uses Yahoo's `adj_close`. The check passes if the gap is under 0.1% a year;
it was −0.005% a year when first run [PLAN]. `tests/test_data.py::test_spy_total_return_matches_published` checks the
same against a published figure.

---

## 7. Risk triggers

*In short:* between monthly rebalances the portfolio watches itself for trouble. A **5% fall in three days**
triggers an emergency rebalance using only the last three months of risk data. A **10% fall from its peak** does the
same and also moves a fifth of the stocks into cash until markets calm down. **Fear** (VIX above 30, or the
portfolio's own volatility doubling) tightens the caps to 10% per stock and 25% per sector. In the Full strategy, a
trigger also buys extra put protection (§9.5).

### 7.1 Signals (`backtest.trigger_keeper`)

All signals are computed on the variant's **own** total value (stocks + cash + options), up to the decision day's
close, and acted on at the next close.

| Level | Signal | Threshold | Key |
|---|---|---|---|
| Portfolio | 3-day return $V_t/V_{t-3} - 1$ | ≤ −5% | `triggers.port_3d` |
| Portfolio | Drawdown $V_t / \max_{s \le t} V_s - 1$ | ≤ −10% (and armed) | `triggers.drawdown` |
| Portfolio | VIX close | > 30 | `triggers.vix` |
| Portfolio | Realised vol ratio $\sigma_{20d}/\sigma_{252d}$ of daily returns | > 2.0 (needs 252 returns) | `triggers.rv_ratio` |
| Stock (off) | 3-day return | ≤ −8% | `triggers.stock_3d` |
| Stock (off) | Close below 50-day average **and** 20d vol > 252d vol | — | `triggers.dma` |

### 7.2 Actions

**Emergency rebalance** (3-day or drawdown fire, if 5 trading days have passed since the last portfolio fire —
`triggers.cooldown`, one clock for the whole portfolio level):

- names = that day's monthly target names if it is a fill day, else the current holdings still trading;
- covariance on the last **63 days** (`emergency_window`: "recent vol") ending on the decision day;
- the optimiser (risk parity), caps (tight ones if on), then `blend` with a **40%** one-way limit
  (`emergency_turnover`).

**Drawdown de-risk.** The drawdown fire also sets a state: **20% of the stock sleeve held in cash**
(`triggers.derisk`), so the sleeve target becomes $0.95 \times (1 - 0.20) = 76\%$. It is a state, not cumulative: a
second fire doesn't move another 20%. The trigger re-arms only once the drawdown is back above −10%.

**Re-entry.** At a monthly rebalance, if de-risked, no portfolio fire in the last 5 days, caps not tightened and VIX
on the decision day below 25 (`reentry_vix`): buy back half (10% of the sleeve). The second half comes at the next
qualifying rebalance. Two halves so the portfolio doesn't jump back in at a false bottom.

**Tight caps.** While VIX > 30 or the vol ratio > 2: caps of **10% per stock, 25% per sector**
(`tight_max_weight`, `tight_max_sector`). They apply to every target and to the daily trim, so the day they switch
on, anything above them is sold back to them. The log notes "calm again" when both signals switch off.

**Precedence.** The portfolio level overrides the stock level: stock trims are skipped within a portfolio cooldown.

### 7.3 The stock level (built, switched off)

When on, a stock fires on the **first day of a spell** of either signal (`backtest.stock_signals`), with its own
5-day cooldown, and is trimmed: half of its weight above 1% is sold (`stock_trim = 0.5`), the cash held until the next
rebalance.

> **Why it is off (user decision 2026-11-26, `triggers.stock_level = false`).** It fired 60–120 times a year. With
> it on, risk parity + triggers had max drawdown −23.4% but CAGR 13.0%; with it off, max drawdown −23.6% and CAGR
> 15.8% [PLAN, 252-day covariance]. Nearly the same drawdown protection for about 1 point of CAGR instead of about
> 3.8. Protective puts on single names (§9.6) replaced it.

### 7.4 Not built

An **earnings trigger** (put protection through earnings for high-beta names) was planned, but no verified free
source of historical earnings dates was found (DoltHub has some from 2020; yfinance was rate-limited; SEC EDGAR needs
a contact User-Agent). It stays out.

### 7.5 Checks

`uv run backtest.py` prints a trigger log, counts per year, the first fire in each known episode (Q1 2018, Q4 2018,
2022, April 2025), and a "done when" check: every portfolio trigger must fire between 20 February and 31 March 2020,
and the VIX trigger must be decided on **2020-02-27**, the first VIX close above 30 that year. It also checks that
the tight caps held on every day they applied. Unit tests cover the decide/fill lag, the cooldown, the de-risk
surviving a rebalance and re-entering in two halves, and the stock trim (`tests/test_backtest.py`).

---

## 8. The option pricer

*In short:* free historical option prices don't exist for every day and strike the backtest needs, so options are
**priced with a model**. The model is Black-Scholes, with a volatility built from three pieces: a GARCH forecast of
the stock's own volatility, scaled up or down with the VIX "fear gauge", then bent into a **smile** so out-of-the-money
puts cost more, as they do in real markets. The model's few parameters are **calibrated on real option prices** from
DoltHub (2020 onward), and its error against those prices is reported on the dashboard.

### 8.1 Black-Scholes (`options.bs`, `options.greeks`, `options.implied_vol`)

European options with a continuous dividend yield *q*:

$$d_1 = \frac{\ln(S/K) + (r - q + \tfrac12\sigma^2)T}{\sigma\sqrt T}, \qquad d_2 = d_1 - \sigma\sqrt T$$

$$P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1), \qquad C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2)$$

Greeks (analytic): put delta $-e^{-qT}N(-d_1)$; gamma $e^{-qT}\varphi(d_1)/(S\sigma\sqrt T)$; vega
$S e^{-qT}\varphi(d_1)\sqrt T$ (per 1.00 of vol; the dashboard shows per vol point, ÷100); theta per year (÷365 for
per day). Implied vol is found by **bisection** between 1% and 500%, vectorised, 60 halvings (precision far below a
hundredth of a vol point); prices outside the bracket (e.g. below intrinsic) return NaN.

**Why European.** Listed equity and SPY options are American, and American puts are worth slightly more (early
exercise). The model is therefore slightly optimistic about hedge costs; this is labelled on the dashboard. The
calibration (§8.4) uses only out-of-the-money puts, where the early-exercise premium is small.

### 8.2 Market inputs on a date

| Input | Rule | Function |
|---|---|---|
| Spot *S* | Close **as traded** on *d* (later splits undone, §3.3) | `options.spot` |
| Strike *K* | moneyness × *S*; strikes stay in traded units after purchase | — |
| Time *T* | calendar days to expiry / 365 | — |
| Rate *r* | FRED `DGS3MO` on or before *d*, /100 | `options.rate` |
| Dividend yield *q* | trailing 365-day dividends ÷ close (both split-adjusted, so the ratio is right) | `options.div_yield` |
| VIX | VIX close on or before *d*, /100 | `options.vix` |

### 8.3 The volatility model

$$\text{base}_i(d) = \text{GARCH}_i(d) \times \operatorname{clip}\!\left(\frac{\text{VIX}_d}{\text{GARCH}_{\text{SPY}}(d)},\ 0.8,\ 2.0\right)$$

$$\text{ATM}_i = \text{premium}_b \times \text{base}_i^{\ \text{power}_b}$$

$$\text{IV}_i(K) = \max\Big(\text{ATM}_i - \text{skew}_b\, x + \text{curv}_b\, x^2,\ \ 0.2\,\text{ATM}_i\Big), \qquad x = \ln\frac{K}{S} \times \left(\frac{35}{\text{days}}\right)^{0.3}$$

where *b* is the **bucket**: `index` for SPY and every ETF/index in `data.yahoo_extra` (so sector ETF puts price with
the index fit), `stock` for everything else (`options.bucket`).

**GARCH(1,1)** (`options.garch_params`, `options.garch`, library `arch`). On daily `adj_close` returns in percent:

$$\sigma^2_{t+1} = \omega + \alpha\,\varepsilon_t^2 + \beta\,\sigma_t^2$$

- Parameters are **refit monthly** on the 1,000 returns before the month starts (`options.garch_window`).
- Each day's forecast runs that month's fixed parameters through the returns up to *d* (`arch_model(...).fix(...)`):
  about 1 ms instead of 11 ms for a full fit, so every put can be marked every day.
- The forecast is the average variance over the next 25 trading days (`options.horizon`, ≈ 35 calendar days),
  annualised: $\sqrt{252\,\overline{\sigma^2}}\,/100$. *Shortcut:* one horizon for every expiry.
- Convergence warnings on stress months are silenced; the parameters were checked to be sane (PLAN.md §9).

**Why the VIX scaling.** GARCH reacts to what has happened; implied volatility also prices what traders fear. The
ratio of VIX to SPY's GARCH vol measures that fear premium for the whole market, and multiplies every stock's own
forecast by it. For SPY itself, base = VIX whenever the clip doesn't bind. The clip stops absurd values: the 2.0 cap
never bound; the 0.8 floor bound in April 2020 (VIX had calmed, GARCH was still high), which made SPY puts too dear
then [PLAN].

**Why a power law for ATM.** For SPY, real ATM implied vol sits a little below VIX (VIX includes the whole smile), so
premium < 1. For stocks, high-volatility names' options trade below their GARCH vol and low-volatility names' above
it; a single multiplier was about 5 vol points off, the power law (power < 1) about 4 [PLAN].

**Why an additive smile with curvature.** Real SPY skew is about the same *in vol points* whether ATM vol is 10% or
30%. A relative skew, ATM × (1 − s·x), was far too steep in calm markets and too flat in panics, and missed SPY 85–92.5%
puts (the base layer's strikes) by about 40% of price; additive skew plus curvature cut that to about 8–9% [PLAN].
The floor at 20% of ATM stops far out-of-the-money calls from going to zero vol.

**Why the tenor scaling.** Skew flattens as expiry lengthens. Without scaling, 49-day SPY puts came out 24% too dear;
with the textbook $\sqrt{35/\text{days}}$ they were 15% too cheap; the exponent 0.3 (`options.tenor_alpha`) brought
the error to about 9% [PLAN]. It was picked on SPY 40–75-day puts.

### 8.4 Calibration on real chains

**Data** (`options.download`, `options.fetch_chains`). DoltHub's `option_chain` table has bid, ask, IV and Greeks for
US equity options from about January 2020, on some days only (Mon/Wed/Fri-ish), 3–4 expiries × 11–27 strikes per
name. The public SQL API needs equality on date and symbol (range queries time out) and returns at most 1,000 rows,
so queries are one day at a time, batched across names, with a pause between calls. Sampled:

- **SPY every month**, on the 2nd-Friday decision day or up to 4 trading days before it (DoltHub skips days);
- **held names** (`keep_<year>.txt`) every January, April, July and October, on the SPY expiry nearest 35 days.

Puts only. Each (day, name) is cached; an empty file marks "no data" so it isn't asked again.

**Observations** (`options.observations`). For each (day, name): the expiry nearest 35 days; puts with moneyness
0.75–1.02 (`fit_moneyness`) and mid ≥ \$0.05. **Implied vols are backed out of the bid-ask mid with this project's own
Black-Scholes, *r* and *q***, not taken from DoltHub's `vol` column, which is sometimes wrong (2021-11-12 SPY shows
74% at the money for a price worth ~14%), and because the model's own IV is exactly what the pricer must reproduce.

**Fit** (`options.fit`, `options.summarise`):

1. Per smile: real ATM vol by linear interpolation in $\ln(K/S)$ at 0; then least squares, no intercept,
   $\text{IV} - \text{ATM} = -\text{skew}\cdot x + \text{curv}\cdot x^2$.
2. Per bucket: $\ln \text{ATM}^{\text{real}} = \ln \text{premium} + \text{power}\cdot\ln \text{base}$ by least squares
   over smiles (if a bucket has fewer than 10 smiles: power 1 and the median ratio); skew and curvature = medians.

`uv run options.py` saves the per-smile fits to `data/option_fit.parquet`; `options.load_fit(asof)` summarises them.
Current fit on all smiles [FIT] — 535 smiles, 2020-01-10 → 2026-11-13, 73 names:

| Bucket | Smiles | Premium | Power | Skew | Curv |
|---|---|---|---|---|---|
| Index (SPY) | 82 | 0.861 | 1.021 | 0.897 | 0.346 |
| Stock | 453 | 0.653 | 0.700 | 0.192 | 1.563 |

So SPY ATM vol ≈ 0.86 × VIX, and a 10% out-of-the-money 35-day SPY put ($x = \ln 0.9 = -0.105$) gets about
$0.897 \times 0.105 + 0.346 \times 0.011 \approx 9.8$ vol points above ATM. The values in `config.toml [options]` are
only fallbacks for when no fit file exists.

### 8.5 No lookahead in option prices: the monthly fit

`options.price` uses `options.month_fit(d)` = `load_fit(asof = 1st of d's month)`: only smiles dated before the
month started. This made the option prices causal for the walk-forward (§12) and is now the default everywhere
(backtest, hedging, stress). Two consequences to know:

- **Before the first chain (January 2018 → January 2020)** there is nothing dated before the month, so `load_fit`
  falls back to **all** smiles (2020–2026). That is a known lookahead, limited to the option model's four parameters
  per bucket; there is no earlier data to fit on.
- **Early 2020** has very few index smiles, so the index bucket uses power 1 and the median ratio. For example the
  fit used in February and April 2020 [FIT]: index premium 0.796, power 1.0, skew 1.16, curvature −1.6 / −1.3 (from 1
  and 3 smiles); stock premium 0.507, power 0.653 (18 smiles). The March 2020 SPY puts — the biggest hedge payoff in
  the backtest — were priced on these early parameters.

> **Why it changed (Phase 9).** Phase 7 priced every date with one 2020–26 fit. The walk-forward needed each year to
> see only option data available at the time, so `month_fit` was introduced; Phase 7/8 headline numbers moved
> slightly with it (Full strategy CAGR 14.0% → 13.92%, max drawdown −20.9% → −20.99% [PLAN]).

### 8.6 Accuracy [PLAN, in-sample on the full fit]

| Where | Error |
|---|---|
| SPY, all puts | ~0.5 vol points |
| SPY near the money | \|price error\| ~5% |
| SPY 85–92.5% moneyness (the base layer) | ~8%, model about 5% too dear |
| SPY below 85% | ~20% (cheap puts) |
| SPY 49-day puts at 85–92.5% | ~9% |
| SPY by year | 5–10%, except 2022: about 20% too dear |
| Stocks | ~4 vol points; \|price error\| ~15% near the money, ~33% at 85–92.5%; too cheap in 2025–26 (−17% to −25%) |

`uv run options.py` prints the put-call parity check (max $|C - P - (Se^{-qT} - Ke^{-rT})|$ on a strike grid),
sample prices and Greeks, the calibration, and error tables by year, bucket and moneyness band, plus an
out-of-tenor check on SPY 40–75-day expiries.

---

## 9. The hedge book

*In short:* the portfolio buys **put options**, which pay off when prices fall. There are three layers. A **base
layer** of SPY puts 10% below the market is always on, renewed every month, sized to the portfolio's market exposure:
cheap crash insurance. A **top-up** SPY put spread is added when a trigger fires: more protection exactly when risk
is high. **Single-stock put spreads** protect only large holdings that look risky. All premium together is capped at
3% of the portfolio a year, and when money is short the top-ups are cut first and the base layer last.

### 9.1 Design choices

- **Puts only.** No calls are sold (a collar, which sells calls to pay for puts, is tested as a comparison and
  rejected, §9.10).
- **Index first.** The portfolio's risk is mostly market risk; SPY puts are cheap per dollar protected and liquid.
  Single-stock puts cost about 20% a year of notional each at 30% vol [PLAN]; five always-on ones would use more than
  the whole budget, hence the exception rule.
- **Sized on beta-adjusted exposure,** so the hedge matches how much the portfolio actually moves with SPY.

| Layer | Underlying | Strikes (× spot) | Size | Expiry | When bought |
|---|---|---|---|---|---|
| Base | SPY | 0.90 (10% OTM) | 100% of beta-adjusted exposure | next monthly | every monthly rebalance |
| Top-up | SPY | 0.95 long / 0.90 short (spread) | 50% of beta-adjusted exposure | expiry after next | onset of a portfolio trigger, if none open |
| Stock | the holding | 0.95 / 0.85 (spread) | the full position | next monthly | monthly rebalance, weight ≥ 7% and at-risk score ≥ 0.25 |

### 9.2 Exposure and sizing

$$\text{exposure} = \sum_{i \in \text{held}} V_i\, \beta_i, \qquad \beta_i = \frac{\operatorname{cov}(r_i, r_{\text{SPY}})}{\operatorname{var}(r_{\text{SPY}})} \text{ over 252 days to the decision day}$$

(β = 1 if missing; `hedging.betas`). Shares of underlying (`hedging.base_shares`, notional sizing, the default):

$$\text{shares}_{\text{base}} = \frac{1.0 \times \text{exposure}}{S_{\text{SPY}}}, \qquad \text{shares}_{\text{top-up}} = \frac{0.5 \times \text{exposure}}{S_{\text{SPY}}}, \qquad \text{shares}_{\text{stock}} = \frac{V_i}{S_i}$$

Contracts = $\lfloor \text{shares}/100 \rfloor$, **whole contracts, rounded down**, then cut to what the budget room
pays for (`hedging.contracts`). A position that rounds to zero contracts is skipped.

### 9.3 Expiries (`hedging.expiries`, `hedging.expiry_after`)

Monthly expiry = **3rd Friday**, or the trading day before it (Thursday) if that Friday is a holiday. "Next monthly"
= the first monthly expiry with **more than 7 days** left (`roll_dte`); "expiry after next" = the second. Rebalances
fill the trading day after the 2nd Friday, about 4 days before an expiry, so the base put bought then expires on the
following month's 3rd Friday, roughly 30–40 days later (~35 on average).

### 9.4 The daily routine (`hedging.keeper`)

The book is a list of positions: a long put, a put spread (long + short put) or a short call, on one underlying, with
strikes in traded units, an expiry, a contract count and the latest model marks.

**`mark(d)`, before the stock trades:**

1. Apply splits on *d* to strikes (÷ ratio) and shares (× ratio).
2. Mark every position at the model price on *d*'s close (`hedging.mark` → `options.price`).
3. Positions expiring on *d* settle at intrinsic value, $\max(K - S, 0)$ per put leg, cash to the account.

**`trade(d, cash, stock values, rebalance)`, after the stock trades.** Signals use the previous day's close.

1. **Closes:**
   - stock spreads on names that were just sold ("Close (stock sold)");
   - on a rebalance fill, everything expiring before the next monthly expiry: "Roll" for base and stock, "Close (roll
     date)" for top-ups (top-ups are **not rolled**, they are held to the roll date and not replaced);
   - **monetise**: a long put whose strike is more than 10% above the previous close (`monetise = 0.10`, deep in the
     money) is sold and a new one of the same layer bought at that layer's moneyness and the same expiry. This locks
     in the gain and resets the protection at the new market level.
   - A position whose value is no more than the cost of closing it is **left to expire** instead.
2. **Reserve floor:** if cash / total < 1.5%, no new hedges until the next monthly reset.
3. **Buys, base first:** base (on a rebalance, or a rebuy after monetising) with the whole budget room; then stock
   spreads; then (comparison variant only) sector ETF spreads; then the top-up. Top-ups and stock spreads on a
   non-rebalance day must leave room for the **next base roll** (the last base purchase's cost), so the base layer is
   the last one cut.
4. Record every position's value and Greeks (dollar delta, gamma, vega per vol point, theta per day) and the day's
   budget use.

### 9.5 Top-ups

A top-up spread is bought on the **fill day of a portfolio trigger onset**: a 3-day fall, a drawdown, VIX > 30 or
the vol ratio (`TOPUP_TRIGGERS`; "calm again" doesn't count), if no top-up is already open. Expiry after next, so a
mid-month purchase rejoins the 2nd-Friday roll cycle. It is the "raise the hedge ratio" action from the original
trigger table.

**Why a spread.** The 95/90 spread pays up to 5% of notional for a 5–10% fall, for about three-quarters of the cost
of an outright 95% put [PLAN: SPY 95/90 spread ≈ 4.8% a year of notional vs 6.5% for a 5% OTM put, both rolled
monthly, rough Black-Scholes with skew]. Selling the 90% put gives up only the tail below 90%, which the base layer
already covers.

### 9.6 Single-stock spreads and the at-risk score (`hedging.at_risk`)

At each monthly rebalance, for every holding with weight ≥ 7% of total value (`stock_min_weight`):

$$\text{score}_i = \tfrac14\Big[z^{U}(\beta_i) + z^{U}\!\Big(\tfrac{\sigma_{20d,i}}{\sigma_{252d,i}}\Big) + z^{U}\!\Big(1 - \tfrac{P_i}{\overline{P}_{50d,i}}\Big) + z^{H}(RC_i)\Big]$$

- $z^U$ = z-score across the year's **universe** (names with a full year of prices): beta (252 days), rising
  realised vol, and distance below the 50-day average;
- $z^H$ = z-score across **holdings only** of each name's risk contribution (§5.3, 126-day covariance), because names
  not held have no contribution.

A 95/85 spread on the full position is bought if score ≥ **0.25** (`stock_min_score`), no spread on that name is
open, and the single-stock slice has room (≤ 1% of total value per rolling year). It is closed if the stock is sold.
An earnings-in-window term was planned (+1), but there is no earnings-date source.

> **Why the threshold changed (user decision 2026-11-26).** At 1.0 it fired once in nine years: an average of four
> z-scores has a spread of only about 0.4 among the 7%+ holdings (which under risk parity are low-vol, low-beta
> names), so 1.0 passed 2 of 230 name-months. At 0.25: 20 spreads on 17 names, net −\$21k over nine years, 12 of 20
> expired worthless [PLAN]. A percentile rule ("top 20% of holdings") was rejected because it always picks about four
> names whatever the risk.

### 9.7 Costs

| Cost | Value | Key |
|---|---|---|
| Half bid-ask spread | 3% of each leg's model price per share, minimum \$0.05 per share per leg; 6% when VIX > 30 | `half_spread`, `half_spread_stress`, `min_spread` |
| Commission | \$0.65 per contract per leg | `commission` |

Paid on buys and sells; none at expiry. A purchase costs
$\text{shares} \times (\text{mid} + \sum_{\text{legs}} \text{half-spread}) + \text{contracts} \times \text{legs} \times 0.65$,
where mid is the long leg minus the short leg for a spread.

### 9.8 The premium budget

$$\text{room}_d = 0.03 \times V_d - \sum_{\text{purchases in the last 365 days}} \text{paid}$$

checked on each purchase day, where *paid* includes premium, bid-ask and commissions (a collar's call credit counts
negative). The single-stock and sector-ETF layers also stay within 1% of $V_d$. Contracts are cut to fit. When room
is short, top-ups go first, then stock spreads, and the base layer last. `hedging.budget_check` reports the highest
rolling spend after any purchase; it must not exceed 3%.

### 9.9 Accounting

The book's market value counts in total value every day, so the reserve reset, the caps and the triggers' drawdown
all see it. `hedging.summary` reports premium paid (net of call credits), payoffs received, bid-ask and commissions,
and the **net hedge P&L** = all hedge cash flows + the book's value at the end; "per year" figures divide by average
NAV and years.

### 9.10 Results and comparison designs [PLAN, 252-day covariance, before the price-filter fix]

**Full strategy vs risk parity + triggers (2018–2026, score 0.25):** max drawdown −23.6% → −20.9%, volatility 15.7%
→ 14.4%, beta 0.69 → 0.60, Calmar 0.67 → 0.67, CAGR 15.8% → 14.0%, Sharpe 0.83 → 0.79. Puts cost \$383k and paid
back \$127k (mostly March 2020); \$41k of the cost was bid-ask and commissions: about −1.6% a year of average value.
The 3% budget cut ten base purchases (November 2018; mid-2020 to 2023, the twelve months after the March 2020 rebuys
and 2022's high vol; April 2025), so "the base uses about half the budget" holds only in calm years.

**Comparison designs** (`hedging.VARIANTS`, each changes a few `[hedging]` keys; same portfolio, triggers and 3%
budget):

| Variant | Change | CAGR | Vol | Sharpe | Max DD | Calmar | Hedge cost/yr | Hedge P&L/yr |
|---|---|---|---|---|---|---|---|---|
| Full strategy | — | 14.0% | 14.4% | 0.79 | −20.9% | 0.67 | 2.6% | −1.6% |
| Old design | no base; trigger-only 5% OTM SPY puts on 100%; 5% puts on the top 20% of holdings by score | 14.5% | 15.3% | 0.78 | −23.2% | 0.62 | 2.2% | −0.9% |
| Collar | + short 105% SPY calls on the base shares | 12.0% | 13.6% | 0.70 | −20.5% | 0.59 | 5.6% | −3.2% |
| Sector ETF puts | + 95/85 sector-ETF spreads on sectors ≥ 25% | 14.0% | 14.4% | 0.79 | −20.9% | 0.67 | 2.7% | −1.7% |
| Delta sizing | base sized so the puts' dollar delta = exposure | 18.5% | 24.7% | 0.69 | −36.4% | 0.51 | 3.2% | +0.1% |
| Delta-gamma sizing | puts' delta + ½ gamma gain on a 10% fall = the stocks' loss | 17.3% | 16.1% | 0.90 | −20.8% | 0.83 | 3.2% | −0.5% |

Greek-based sizing formulas (`hedging.base_shares`), with put delta Δ, gamma Γ, spot *S*, shock *k* = 10%:

$$\text{delta: } \frac{\text{exposure}}{|\Delta|\,S}, \qquad \text{delta-gamma: } \frac{\text{exposure}\times k}{|\Delta|\,S\,k + \tfrac12\,\Gamma\,(Sk)^2}$$

**How to read the comparison.**

- **Delta and delta-gamma sizing win only through March 2020.** A 10% OTM put has a tiny delta, so matching delta
  buys up to 82× (delta-gamma 24×) the portfolio's value in SPY puts, limited only by the budget. That paid +\$539k /
  +\$389k in 2020 and lost more than the Full strategy in every other year; delta sizing's NAV went from \$1.14M to
  \$2.11M in a month, then had a −36% drawdown from that peak. It is a lottery ticket on one crash, priced by a model
  that is least accurate far out of the money. **Notional sizing stays the default.**
- **Collar:** the short calls cap the 2019–26 rally; it costs the most and cuts drawdown the least per dollar.
- **Sector ETF puts** barely trade: under risk parity sectors rarely reach 25%.
- **Old design:** cheaper, but a bigger drawdown, because the puts only arrive after a fall has started.

Single-stock spreads don't help in market-wide falls: with the stock layer idle (threshold 1.0) max drawdown was
−20.4% vs −20.9% with it [PLAN]. They are kept to reduce single-name basis risk (a large holding can fall for its
own reasons while SPY puts pay nothing), as the user asked. No stress scenario exercises them: every scenario is driven
by factors, and the stock noise is ordinary residual volatility.

---

## 10. Risk analytics and efficient frontiers

*In short:* `risk.py` measures how risky each variant was day by day (volatility, value at risk and how often it was
beaten, where the risk came from), and draws two **efficient frontiers**. The first (EF1) shows the best risk/return
trade-offs available from the stocks held on a given date. The second (EF2) compares the strategy with 2,000 random
portfolios drawn from the same candidates under the same rules: is the strategy better than luck?

### 10.1 Rolling volatility (`risk.rolling_vol`)

20-day and 252-day standard deviation of daily returns × √252, and an **EWMA** (RiskMetrics) volatility with
λ = 0.94 (`risk.ewma`):

$$\sigma^2_t = \lambda\,\sigma^2_{t-1} + (1 - \lambda)\, r_t^2, \qquad \sigma^{\text{ann}}_t = \sqrt{252\,\sigma^2_t}$$

### 10.2 Value at risk and expected shortfall (`risk.var_cvar`, `risk.breach_table`)

One-day VaR and CVaR at 95% and 99%, from the 252 returns **ending the day before** (`risk.var_window`), so a breach
on day *t* is a genuine out-of-sample miss:

| Measure | Formula (as a positive loss) |
|---|---|
| Historical VaR | $-q_{1-\alpha}(r_{t-252..t-1})$ |
| Historical CVaR | $-\operatorname{mean}\{r \le q_{1-\alpha}\}$ |
| Normal VaR | $-(\mu + z_{1-\alpha}\sigma)$ |
| Normal CVaR | $-\big(\mu - \sigma\,\varphi(z_{1-\alpha})/(1-\alpha)\big)$ |

A **breach** is a day whose loss exceeds historical VaR. The breach table compares the count with the expected
$(1 - \alpha) \times \text{days}$: many more breaches than expected means the VaR underestimates risk (fat tails,
volatility clustering).

### 10.3 Risk contributions

$RC_i = w_i(\Sigma w)_i / w^\top\Sigma w$ (`portfolio.risk_contributions`) on the covariance used at a rebalance.
Under risk parity they are equal by construction; under the other optimisers they show which names dominate risk.

### 10.4 EF1: the frontier of the holdings on a date (`risk.ef1`, `risk.frontier`)

On a chosen date: the holdings then in force and their 126-day returns up to the decision day; covariance as in §5.2;
expected returns $\mu = 252 \times$ mean daily return (historical, used only for the picture, never for trading).

- **Capped frontier:** long-only, stock bound \$0.15/0.95$, sector bound \$0.30/0.95$ (PyPortfolioOpt
  `efficient_return` at 30 target returns from the min-variance return to the best single stock, solver CLARABEL,
  because OSQP returned "optimal_inaccurate" on about 1 in 400 points).
- **Uncapped frontier** (faint), the **min-variance** and **max-Sharpe** portfolios (at the T-bill rate), the capital
  market line, each stock as a dot, and the **actual weights** (stock sleeve rescaled to 1) as a star.

The dashboard computes it at every rebalance and can animate it over time.

### 10.5 EF2: the strategy against random portfolios (`risk.ef2`)

On every fill day of the name path:

1. Each of **2,000** random portfolios (`risk.random_portfolios`, seed 42) draws the **same number of names** as the
   strategy holds, at random from that year's universe (names trading on the day).
2. Weights ~ Dirichlet(1, …, 1) (uniform on the simplex), then the **same caps**, scaled to the 95% sleeve
   (`risk.cap_random`, a vectorised version of `apply_caps`; *shortcut:* no 1% minimum drop).
3. All portfolios, the strategies' own target weights, and an equal-weight universe portfolio go through **one
   frictionless simulator** (`risk.simulate`): buy and hold between fills, cash at the T-bill rate, no costs.

The headline is the share of random portfolios each strategy beats on Sharpe, CAGR and max drawdown. **Why
frictionless for everyone:** the comparison is about the *weighting rule*, so costs, triggers and hedges are left out
of both sides; comparing a costed strategy with costless random portfolios would be unfair. `uv run risk.py` prints
the breach table and the EF2 percentiles.

---

## 11. The stress engine

*In short:* the stress engine asks "what would happen to **today's** portfolio, with its real holdings, triggers and
puts, if a crisis started now?" A crisis is described as moves in a few market **factors** (the S&P 500, sector ETFs,
semiconductors, the 10-year yield, the dollar), either replayed from history (2000, 2008, COVID…) or invented (an AI
bust, a +300bp rate shock…). Every stock follows the factors through its own sensitivities, plus random noise. Then
the portfolio is run through **the same backtest engine** day by day, so swaps, rebalances, triggers and the hedge
book all react to the shocked market exactly as they would for real.

### 11.1 Factors (`stress.factor_returns`)

| Factor | Series | Daily unit | Proxy before it existed |
|---|---|---|---|
| Market | SPY | log return | — |
| 11 sectors | XLK XLF XLV XLE XLY XLP XLI XLB XLU XLRE XLC | log return | XLC before 2018: IYZ, then XLK; XLRE before 2015: IYR, then SPY |
| Semiconductors | SOXX | log return | before July 2001: XLK |
| Rates | FRED DGS10 | daily change in yield (decimal: 0.0001 = 1bp) | 0 |
| Dollar | DX-Y.NYB | log return | 0 |

There is **no oil factor**: the energy ETF carries it.

### 11.2 Stock betas (`stress.resid_coefs`, `stress.residuals`, `stress.betas`)

Each non-market factor is first **residualised** against SPY (SOXX against SPY and XLK), by OLS on the 504 days
ending on the injection date *T* (`stress.beta_window`), so the market isn't counted twice:

$$e^{\text{sec}} = r^{\text{sec}} - b\,r^{\text{SPY}}, \qquad e^{\text{SOXX}} = r^{\text{SOXX}} - b_1 r^{\text{SPY}} - b_2 r^{\text{XLK}}$$

Then one OLS per universe name on the same 504 days:

$$r_i = a + \beta^{\text{mkt}}_i r^{\text{SPY}} + \beta^{\text{sec}}_i e^{\text{sec}(i)} + \beta^{\text{semis}}_i e^{\text{SOXX}}\,[\text{IT names only}] + \beta^{\text{rates}}_i e^{\text{rates}} + \beta^{\text{usd}}_i e^{\text{usd}} + \varepsilon_i$$

The residual standard deviation becomes each name's noise. Names with fewer than 252 returns get $\beta^{\text{mkt}} =
1$, nothing else, and the median noise. Rate and dollar betas are rough (two years of daily data).

**Why ending at *T*.** Betas must use only data available on the injection day (no lookahead).

### 11.3 Scenarios

**Historical** (`stress.HISTORY`, first stress day → trough): the real factor days and the VIX (as a multiple of the
VIX before the episode) are replayed from *T*.

| Episode | Window |
|---|---|
| 2000 dot-com bust | 2000-09-01 → 2001-04-04 |
| 2008 financial crisis | 2008-09-02 → 2009-03-09 |
| 2011 US downgrade | 2011-07-22 → 2011-10-03 |
| 2015 China devaluation | 2015-07-21 → 2016-02-11 |
| 2018 Q4 sell-off | 2018-09-21 → 2018-12-24 |
| 2020 COVID crash | 2020-02-20 → 2020-03-23 |
| 2022 rate hikes | 2022-01-04 → 2022-10-12 |
| 2023 regional banks | 2023-03-07 → 2023-03-17 |
| 2025 tariff shock | 2025-02-20 → 2025-04-08 |

Episodes inside the backtest (2018 on) are also shown **"as it happened"**: the baseline runs sliced on their own
dates, with real stock returns (`stress.as_happened`).

**Hypothetical** (`stress.SHOCKS`): total moves for some factors; everything else follows.

| Scenario | Given moves | Days | Shape | Vol × | Corr boost | VIX × |
|---|---|---|---|---|---|---|
| AI / tech bust | SOXX −55%, XLK −40%, XLC −30% | 126 | front-loaded | 1.5 | 0.3 | 2.0 |
| Rate shock +300bp | 10-year +300bp, SPY −15% | 126 | linear | 1.3 | 0.2 | 1.6 |
| Oil spike / stagflation | XLE +30%, XLY −25%, SPY −20% | 126 | stair-step | 1.3 | 0.2 | 1.7 |
| China–Taiwan conflict | SOXX −55%, SPY −30% | 63 | front-loaded | 2.0 | 0.5 | 2.5 |
| Pandemic 2.0 | SPY −34% | 42 | V (21 down, 21 up) | 2.5 | 0.6 | 3.0 |
| Regional banking crisis | XLF −30%, XLRE −15% | 42 | linear | 1.5 | 0.3 | 1.8 |
| USD spike | dollar +12%, SPY −10% | 63 | linear | 1.2 | 0.1 | 1.4 |
| Flash crash | SPY −10% | 6 | V | 3.0 | 0.8 | 2.5 |

### 11.4 Building a hypothetical path (`stress.factor_path`)

1. **Stress covariance.** The 504-day factor covariance, with vols × the vol multiplier and correlations pulled
   toward 1 by the boost *c* (`stress.boosted`): $\rho' = (1 - c)\rho + c$.
2. **Totals for the other factors** by the **conditional Gaussian mean** (`stress.conditional`), in daily units (log
   returns; yield change for rates):

   $$E[x_o \mid x_s] = \Sigma_{os}\,\Sigma_{ss}^{-1}\,x_s$$

   The given factors come back unchanged. Example: a −40% tech move implies a fall in SPY and in correlated sectors.
3. **Shape** (`stress.shape_weights`): the share of the total on each day — linear (equal), front-loaded
   ($\propto e^{-4t/n}$), L (all in the first quarter), stair-step (bursts in each third), or V (falls over the first
   half, climbs back over the second; the trough is the full move).
4. **Noise** = a **Brownian bridge** (`stress.bridge`): multivariate normal days on the stress covariance, demeaned,
   so they sum to zero. The path wiggles but always ends at the scenario's move.

   > **Why a bridge.** Plain noise was ±17% on SPY over six months and drowned the shocks: "USD spike" asked SPY −10%
   > and got +1%.

5. **VIX**: $\text{VIX}_t = \text{VIX}_T \times \big(1 + (\text{iv} - 1) \times f_t\big)$, where $f_t$ is the share
   of the path's worst SPY fall reached so far.
6. **Recovery** (`stress.recovery` = 126 days): after the stress, each factor climbs back linearly to its pre-stress
   level (plus bridged noise for shocks), and VIX returns linearly to its level on *T*. Historical replays get the
   same linear recovery without noise.
7. **Monte Carlo** (`--paths N`): the unshocked factors' totals are also drawn from the conditional covariance
   $\Sigma_{oo} - \Sigma_{os}\Sigma_{ss}^{-1}\Sigma_{so}$ (× days), and each path uses seed 42 + 1, 2, …

### 11.5 From factors to stock prices (`stress.stock_returns`, `stress.market`)

Each name's daily log return = its betas times the (residualised) factor path + normal noise with standard deviation
= residual vol × the vol multiplier. Prices after *T* = price on *T* × exp(cumulative return). Scenario days are the
real trading days after *T* while there are any, then business days.

The scenario reaches everything the strategy uses:

- **Option prices:** `options.use(frames, vix, rate)` swaps in scenario price frames (cut at *T*, then the shocked
  days, in units as traded on *T* so open strikes stay right), the scenario VIX and rate, and clears the GARCH
  caches. *Shortcut:* one module-wide scenario, so two dashboard sessions can't stress at the same time.
- **Cash:** the 3-month rate after *T* = its level on *T* + the cumulative 10-year yield move, floored at 0 (a
  parallel shift), via `backtest.rf_daily(days, shift)`. This also stopped a leak: before, a run injected mid-history
  earned the real later T-bill rate.
- **Names:** monthly decisions keep running during the stress (`stress.name_path`, the same rules as §5.1) on shocked
  scores, with risk parity on shocked covariance. *Shortcut:* the universe and index membership stay as on *T*; names
  that really delisted after *T* keep trading.

### 11.6 Injection from the real portfolio (`stress.saved`, `backtest.full_run(state=...)`)

`full_run(state={})` runs the Full strategy (and the unhedged "Risk parity + triggers") up to *T* and saves the end
state: shares, average costs, cash, the trigger keeper's state (peak, de-risk, cooldowns) and the hedge book's open
positions and budget history. Each path starts from a deep copy, so a path only runs its stress days (~23 ms a day
hedged) instead of the whole history (~50 s). The default *T* is the last day of data (`stress.date = ""`), i.e.
today's portfolio; the dashboard lets you pick any day.

**Check** (`uv run stress.py --check`): a state saved mid-backtest (2022-06-10) and replayed on real prices for 60
days must match the baseline exactly; the gap is 0 for both variants.

### 11.7 What is reported (`stress.summary`, `stress.trade_log`, `stress.holdings`)

| Measure | Definition |
|---|---|
| Stress return | value at the end of the stress days ÷ value on *T* − 1 |
| Max drawdown | over the whole path including recovery |
| Recovery (days) | trading days from *T* until value is back to its *T* level after the trough ("not yet" if never) |
| Hedge P&L | hedge cash flows during the stress days + book value at the end − book value on *T*, ÷ value on *T* |
| Portfolio triggers | portfolio-level trigger events filled during the stress |

Every path also keeps its stock trades with a reason (swap, add, stopped trading, the trigger that filled that day,
monthly rebalance or cap trim) at prices as traded, and every day's holdings (shares, price, value, weight, return
since *T*, plus cash and puts). `uv run stress.py` saves all of it to `data/stress/` for the Stress tab.

---

## 12. Walk-forward validation

*In short:* a backtest can look good simply because its settings were tuned on the same history it is judged on.
The walk-forward prevents that. For each year from 2021, it chooses the best of 48 setting combinations **using only
the years before**, freezes that choice, and records how it did in the next year. Chaining those "unseen" years gives
an honest, **out-of-sample** performance curve.

### 12.1 The grid (`config.toml [validation.grid]`)

| Setting | Values |
|---|---|
| Optimiser | Risk parity, HRP, Inverse vol |
| Covariance window | 126, 252 days |
| Drawdown trigger | −10%, −15% |
| Base put size (share of beta-adjusted exposure) | 50%, 100% |
| Base put strike | 90%, 95% of spot |

3 × 2 × 2 × 2 × 2 = **48 combinations**, each a full run of the Full strategy (`validate.run_combo` →
`backtest.full_run`). Keys are routed by name: the optimiser to `full_run(opt=...)`, the covariance window to
`backtest.monthly_targets(window=...)`, `[triggers]` keys set on the shared dictionary for the run and restored,
`[hedging]` keys passed as overrides. About 15–40 s a run, ~25–30 minutes in all.

### 12.2 Anchored windows

Train from 2018-01-02 to the end of year *Y*, test year *Y* + 1, for *Y* = 2020 … 2025 (`validation.first_test =
2021`). The pick is the combo with the **best training Calmar** (`validation.metric`), no tie-break.

**One run per combo, every window scored from it.** The engine is causal (decide *t*, fill *t* + 1; option fits up to
the 1st of each month), so a combo's value up to the end of *Y* is identical to a run that stopped there. Each training
score is `metrics()` on that slice. `uv run validate.py --check` proves it: the default combo run only to 2020-12-31
matches the full run to within 1e-9 before the last 45 days.

### 12.3 The out-of-sample curve (`validate.walk_forward`)

Each test year's daily returns of the combo picked at the end of the year before, chained, starting at 1 on the last
training day of 2020. A change of combo at a year end is charged a **full round trip of the stock sleeve at 5 bps**
($2 \times 0.0005 \times 0.95 = 0.095\%$ of value, an upper bound, since combos hold the same names) on the first test
day. *Shortcut:* re-striking the base puts on a switch (~0.02%) is not charged.

References, rebased on the same day: the **best-in-hindsight** combo (best whole-period Calmar), the **config
defaults** combo, and SPY. Sensitivity = whole-period metric averaged over the other settings (in-sample by design).

### 12.4 Results [WF]

**Picks per test year:**

| Test year | Optimiser | Cov | DD trigger | Put size | Put strike | Training Calmar | Switch cost | Test-year return |
|---|---|---|---|---|---|---|---|---|
| 2021 | Risk parity | 126 | −10% | 100% | 90% | 0.51 | 0.00% | +18.1% |
| 2022 | Risk parity | 126 | −10% | 100% | 90% | 0.60 | 0.00% | +0.4% |
| 2023 | Risk parity | 126 | −10% | 100% | 95% | 0.51 | 0.10% | +8.2% |
| 2024 | Risk parity | 126 | −10% | 100% | 95% | 0.49 | 0.00% | +28.2% |
| 2025 | Risk parity | 126 | −10% | 100% | 95% | 0.61 | 0.00% | +24.7% |
| 2026 | Risk parity | 126 | −10% | 100% | 95% | 0.68 | 0.00% | +19.8% (to 24 Nov) |

**Out of sample, 2020-12-31 → 2026-11-24:**

| | CAGR | Volatility | Sharpe | Max drawdown | Calmar |
|---|---|---|---|---|---|
| **Walk-forward (out of sample)** | **16.48%** | **12.75%** | **0.99** | **−15.97%** | **1.03** |
| Best in hindsight (RP, 126d, DD −10%, puts 100% @ 95%) | 17.48% | 12.69% | 1.06 | −14.18% | 1.23 |
| Config defaults (RP, 126d, DD −10%, puts 100% @ 90%) | 15.72% | 13.05% | 0.92 | −15.97% | 0.98 |
| SPY buy & hold | 13.18% | 16.87% | 0.61 | −24.50% | 0.54 |

**Sensitivity, whole-period Calmar averaged over the other settings:**

| Setting | Values → Calmar |
|---|---|
| Optimiser | Risk parity 0.67, Inverse vol 0.63, HRP 0.56 |
| Covariance window | 126d 0.62, 252d 0.61 |
| Drawdown trigger | −10% 0.62, −15% 0.62 |
| Base put size | 50% 0.62, 100% 0.61 |
| Base put strike | 90% 0.61, 95% 0.62 |

**Reading the results.**

- **It holds up out of sample:** about 3.3 points a year over SPY with lower volatility and about two-thirds of SPY's
  drawdown. The worst test year, 2022, was +0.4% while SPY fell about 18%.
- **Hindsight is worth about 1 point a year:** the gap between the out-of-sample curve and the best combo chosen
  knowing the whole period is the honest cost of choosing in advance.
- **The picks are stable:** risk parity, 126 days, −10% and 100% every year; the strike switched once (90% → 95% for
  2023). Part of that stability is the shared history: every training window starts in 2018 and contains both 2018
  and March 2020, and in every window the training max drawdown falls in 2020 for 43 of the 48 settings and in 2018
  for the other 5 (recomputed from `navs.parquet`; README says 46). So the Calmar pick mostly ranks how each setting
  handled those two early falls.
- **Only the optimiser matters.** Every other setting moves whole-period Calmar by 0.01 at most. A flat sensitivity
  means the result does not hinge on a lucky parameter.

> **Why it changed.** The first full run (2026-11-27, 252-day default) gave OOS CAGR 15.35% and picked inverse vol
> once (2023) and switched strikes three times [PLAN]. After the price-filter fix and with switching costs, the saved
> report above shows risk parity every year and a single strike switch. Because the walk-forward picked 126 days in
> every year, the config default moved from 252 to 126 days.

---

## 13. Results

### 13.1 Whole period, current settings [FULL]

The config-default combo (risk parity, 126-day covariance, drawdown −10%, base puts 100% at 90%) is the Full strategy
as configured. Its run in `data/walkforward/navs.parquet`, 2018-01-02 → 2026-11-24:

| | Full strategy | SPY buy & hold |
|---|---|---|
| CAGR | 13.86% | 13.38% |
| Volatility | 14.45% | 19.09% |
| Sharpe | 0.78 | 0.61 |
| Sortino | 1.11 | 0.85 |
| Max drawdown | −20.21% | −33.72% |
| Longest drawdown | 359 trading days | 488 trading days |
| Calmar | 0.69 | 0.40 |
| Beta to SPY | 0.61 | 1.00 |
| Positive months | 65.4% | 65.4% |
| Final value of \$1M | \$3.17M | — |

About the same return as SPY over the whole period, with three-quarters of its volatility and well under two-thirds
of its drawdown. Across all 48 combos the whole-period CAGR ranges 11.7%–14.8%, max drawdown −20.2% to −24.1% and
Calmar 0.50–0.72.

The out-of-sample years 2021–26 look better than the whole period because the whole period contains the strategy's
two worst falls, both before 2021: −20.1% from the 2018-01-26 peak to the 2018-12-24 low (the February 2018 volatility
spike, then the Q4 sell-off), and the max drawdown of −20.2% from the 2020-02-18 peak to 2020-03-23 (COVID). The worst drawdown inside 2021–26 was −16.0% (2022).

### 13.2 What each layer adds [PLAN, 252-day covariance, before the price-filter fix]

| Step | Max drawdown | CAGR | Sharpe | Note |
|---|---|---|---|---|
| Risk parity, no triggers | −28.0% | 16.8% | 0.83 | |
| + triggers (stock level on) | −23.4% | 13.0% | 0.72 | stock trims fired 60–120 times a year |
| + triggers (stock level off, the default) | −23.6% | 15.8% | 0.83 | |
| + hedge book = Full strategy | −20.9% | 14.0% | 0.79 | hedge P&L −1.6%/yr |
| Full strategy, causal option fit | −20.99% | 13.92% | 0.79 | hedge cost 2.55%/yr, P&L −1.59%/yr |

Each layer trades some return for a smaller drawdown. The triggers do most of the work; the hedges take another ~3
points off the worst drawdown for about 1.6% a year.

### 13.3 Stress results [STRESS] — injected 2026-11-24, seed 42

**Provenance:** these results come from the run saved before the 2026-11-28 universe rebuild, in which the Full
strategy was worth \$2.95M on the injection day (the current code gives \$3.17M). The holdings, and therefore the
numbers below, may differ materially after `uv run stress.py` is rerun. They are reported as the latest saved results
and for how the engine behaves.

In that run the Full strategy's portfolio on the injection day held 24 stocks (a few at ~0.1% being phased out by the turnover
limit), 4.6% cash and 0.5% in puts. By sector: energy 23.8% (CVX, XOM, COP, EOG, VLO, SLB), staples 14.9% (KO 9.6%,
TGT), technology 13.7% (AAPL, INTC, MU, AMD), health care 13.1% (JNJ, LLY, MRK), industrials 9.0%, communication
services 8.5% (GOOGL), real estate 7.2% (WELL), financials 4.6%. Hedged ("Full strategy") vs unhedged ("Risk parity
+ triggers"):

| Scenario | Kind | SPY | Stress return hedged / unhedged | Max DD hedged / unhedged | Recovery (days) hedged / unhedged | Hedge P&L |
|---|---|---|---|---|---|---|
| 2000 dot-com bust | history | −26.6% | +2.0% / +1.9% | −10.1% / −10.0% | not yet / not yet | 0.0% |
| 2008 financial crisis | history | −46.4% | −17.9% / −21.1% | −21.2% / −24.7% | 230 / 244 | +3.7% |
| 2011 US downgrade | history | −17.8% | −9.9% / −12.7% | −12.3% / −16.2% | 135 / 160 | +2.6% |
| 2015 China devaluation | history | −13.0% | 0.0% / +1.8% | −9.2% / −10.6% | 67 / 67 | −1.2% |
| 2018 Q4 sell-off | history | −19.3% | −9.5% / −9.0% | −11.1% / −10.8% | 156 / 142 | −0.2% |
| 2018 Q4 sell-off | as it happened | −19.3% | −16.5% / −16.1% | −18.1% / −17.7% | 124 / 135 | −0.5% |
| 2020 COVID crash | history | −33.7% | −27.5% / −30.7% | −27.5% / −30.7% | not yet / not yet | +3.7% |
| 2020 COVID crash | as it happened | −33.7% | −25.0% / −24.4% | −25.0% / −24.4% | 128 / 115 | +2.2% |
| 2022 rate hikes | history | −24.5% | +11.0% / +11.5% | −9.6% / −10.0% | 116 / 116 | −0.5% |
| 2022 rate hikes | as it happened | −24.5% | −7.3% / −7.7% | −15.6% / −15.9% | 222 / 214 | +0.3% |
| 2023 regional banks | history | −3.2% | −4.4% / −4.6% | −4.6% / −4.7% | 45 / 38 | +0.2% |
| 2023 regional banks | as it happened | −3.2% | −4.4% / −4.3% | −4.4% / −4.3% | 20 / 20 | 0.0% |
| 2025 tariff shock | history | −18.8% | −8.9% / −10.5% | −10.5% / −11.2% | 111 / 118 | +1.7% |
| 2025 tariff shock | as it happened | −18.8% | −11.7% / −13.7% | −12.1% / −13.7% | 118 / 108 | +2.1% |
| AI / tech bust | shock | −28.2% | −12.4% / −14.1% | −22.9% / −25.0% | 210 / not yet | +1.8% |
| Rate shock +300bp | shock | −15.0% | −0.1% / +0.3% | −9.7% / −9.8% | 137 / 126 | −0.8% |
| Oil spike / stagflation | shock | −20.0% | +1.2% / +1.1% | −9.5% / −9.6% | 103 / 118 | 0.0% |
| China–Taiwan conflict | shock | −30.0% | −19.0% / −22.9% | −19.8% / −23.7% | 175 / not yet | +4.3% |
| Pandemic 2.0 | shock | 0.0% (V) | −1.9% / −8.6% | −27.1% / −31.4% | 56 / 76 | +5.7% |
| Regional banking crisis | shock | −24.4% | −15.3% / −17.9% | −15.5% / −18.1% | not yet / not yet | +2.6% |
| USD spike | shock | −10.0% | −5.8% / −5.6% | −8.6% / −8.1% | not yet / 176 | −0.3% |
| Flash crash | shock | 0.0% (V) | −0.8% / −1.8% | −10.4% / −14.1% | 8 / 88 | +0.8% |

"history" rows replay the factor moves on **today's** portfolio; "as it happened" rows are the backtest's own
portfolio on those dates.

**Reading the stress results.**

- **The hedged variant has the smaller max drawdown in 16 of 22 runs.** The hedge pays most in fast, deep, market-wide
  falls: 2008 (+3.7%), COVID replay (+3.7%), China–Taiwan (+4.3%), Pandemic 2.0 (+5.7%), and it cut the flash-crash
  recovery from 88 days to 8.
- **In slow or sector-only falls it costs a little:** 2015, 2018 Q4, rate shock, USD spike (−0.2% to −1.2%). A 10%
  out-of-the-money put pays nothing if SPY grinds down less than 10% between rolls.
- **2000 dot-com replay: hedge P&L 0.0%.** Today's portfolio barely falls (+2.0% while SPY −26.6%: the replay is a tech
  crash, and the portfolio holds 14% technology against roughly a third for the index, and 24% energy), and over the seven months of rolls the base puts and one top-up spread
  paid back about what they cost.
- **COVID as it happened: the hedged variant fell slightly *more* (−25.0% vs −24.4%)** and recovered more slowly
  (128 vs 115 days), even though its puts paid +2.2% of value. This is path dependence, not the puts failing: the two
  variants have run apart since 2018, because the hedge book's value and costs change total value, and both the
  reserve reset and the triggers read total value. Their holdings' weights differed going into February 2020, and
  their triggers fired a different number of times in the crash (6 vs 7 portfolio events), so their stock sleeves fell
  differently by more than the hedge paid.
- **Today's portfolio is defensive:** in a 2022 replay it gains 11% while SPY falls 24.5%.

Again: these stress results predate the 2026-11-28 universe rebuild; rerun `uv run stress.py` before quoting them.

---

## 14. The dashboard, tab by tab

*In short:* `uv run streamlit run app.py` opens one page with eight tabs that show every step of the pipeline. The
dashboard only **reads** what the scripts built (frozen universes, cached prices, saved stress and walk-forward
results); heavy results are computed once and cached with `st.cache_data`. If something is missing it says which
command to run.

**Header.** A *Start date* box lists every start with built universes (`selections/<date>/`), and a *Dark mode*
toggle. Saved stress and walk-forward results carry a `start.txt` and show only for the start they were run on.
*Shortcut:* the start date is module-wide, so two browser tabs share one start. Restart the server after editing
`options.py` or `config.toml` (Streamlit doesn't reload them).

### 14.1 Universe

Pick a **selection year** (one per yearly universe).

- **The 100 stocks, grouped by sector:** a treemap, box size = dollar volume, gold boxes = core holdings (year 0) or
  the holdings on the selection day (later years).
- **The core portfolio:** table of the core names with score, 12-1 momentum, volatility, beta over the year before
  selection, and return over the selection year, alone and against the S&P 500.
- **Where the core sits among the 100:** momentum vs volatility scatter with equal-score lines (higher and further left
  is better).
- **How the picks did against the S&P 500:** growth of \$100, equal weight, bought once and held, before costs — a check
  on the selection, not the strategy's backtest.
- **One stock against the index:** a chosen stock vs SPY, both rebased to 100 on the selection date.
- **Sector mix against the index:** share of names per sector in the S&P 500, the universe and the core.
- **Which stocks move together:** the Ward dendrogram on correlation distance, the 10 clusters, and the correlation
  heatmap in the same order.
- **All 100 stocks:** the full table; an expander lists index members left out, with reasons.

### 14.2 Portfolio

Pick an optimiser. **Weights over time** (stacked area of every name), **Sector exposure** over time (the 2018 and
2023 reclassification jumps are visible), **Name changes** (every exit, swap and add with its reason), and **All
trades** (shares, price, notional, cost, return on average cost).

### 14.3 Performance

- **Growth of \$1M** for every variant (log-scale toggle), with trigger markers on the triggers variant.
- **Drawdown from the previous peak** (underwater chart).
- **Metrics** table (§6.5), including hedge cost and hedge P&L per year.
- **Monthly returns** heatmap for a chosen variant.
- Expanders: the **trigger log** and the **trades** of a chosen variant.
- **Walk-forward: out of sample:** the four curves of §12.4, the out-of-sample metrics, **settings chosen each year**,
  and a **sensitivity** heatmap for any two settings.

### 14.4 Risk

Pick a variant. **Rolling volatility, Sharpe and beta** (20d/252d/EWMA). **Value at risk, and the days it was beaten**
(95% or 99%, historical and normal VaR and CVaR, breaches marked). **Return distribution** (histogram of daily
returns with today's VaR as a line, plus skew and excess kurtosis). **Where the risk comes from** (each name's share
of the stock weight next to its share of risk, at a chosen rebalance). **With and without rebalancing:** between two
chosen dates, the variant as it ran vs buying that first day's holdings and never trading again.

### 14.5 Frontiers

**EF1:** the holdings' frontier on a chosen date (capped and uncapped frontiers, stocks, min variance, max Sharpe,
capital market line, actual weights), optionally animated over every rebalance. **EF2:** 2,000 random portfolios'
return vs volatility coloured by Sharpe, with the strategies, SPY and the equal-weight universe overlaid, and the
headline "risk parity beats X% of random portfolios on Sharpe / max drawdown".

### 14.6 Hedging

- Summary of the three layers and their rules.
- **Premium budget used:** rolling 12-month spend as a share of value against the 3% cap.
- **Cost vs payoff:** cumulative premium paid (with costs), received plus open puts, and net hedge P&L over time, and
  a table per layer (trades, paid, received, of which costs).
- **Greeks of the hedge book:** dollar delta, gamma, vega and theta every day.
- **Open puts on one day:** a date slider; each position's strikes, expiry, contracts, value and Greeks.
- **Payoff at expiry:** for the positions open on the chosen day, payoff at their own expiry minus their model value
  that day, against a −30% to +10% move in every underlying, per layer and in total.
- **Other hedge designs:** a toggle runs the five comparison variants (about 3 minutes the first time, then cached).
- **Hedge log** expander: every buy, roll, monetisation, close and expiry.
- **Option pricer: model vs real put prices** (part 1 of this tab): the fitted parameters, **Volatility smile on one
  day** (model vs DoltHub for a chosen day and name), **Model error over time**, and **Does the VIX cap bind?**

### 14.7 Stress

Built for presenting to investors: visuals before tables.

- **Presets** table from `data/stress/` (both variants, every preset), a **preset picker** with its chart (hedged,
  unhedged, SPY, the saved Monte Carlo fan if any), metrics, and the move each factor got (bold = given).
- **The portfolio during the scenario**, per variant:
  - a **play-button replay**: the value line with a moving dot, the sector donut and every holding's weight, bars
    outlined green/red on buy/sell days, the day's trades in the title;
  - **sector weights over the scenario** (stacked area);
  - **every trade** as a bubble (date × sector, size = amount, green buy / red sell, hover for shares, price, reason);
  - **one day in detail:** stock donut coloured by sector, sector donut, a **Sankey** of the sector mix from the
    injection day to that day, the holdings table with return since day 0, that day's trades, all trades, and the
    triggers and hedge trades during the stress.
- **Scenario builder:** pick factors from pills, each gets a slider (±50% for prices, ±300bp for the yield), plus the
  injection day, duration, shape, vol multiplier, correlation boost, VIX spike, recovery, seed and 0–100 Monte Carlo
  paths. A new injection day costs about a minute (the run up to it), then about 5 seconds a path; the preview
  defaults to 20 paths.

Colours: the seven validated palette slots go to the seven sectors with the most weight in that scenario (fixed for the
scenario); the rest fold into "Other sectors"; cash and puts are grey. The Sankey's cross-sector flows are indicative:
what a sector loses is spread over the growing sectors in proportion.

### 14.8 Market data

Price chart for any cached ticker (total return or split-adjusted price), **VIX**, the **3-month T-bill rate**, the **price coverage** table (names with gaps),
and the full **config.toml** in an expander.

---

## 15. Tests and built-in checks

`uv run pytest` runs small offline tests with tiny fixture data (no network):

| File | What it checks |
|---|---|
| `test_data.py` | config loads; membership and FRED parsing; renames and `BRK.B → BRK-B`; Tiingo split-adjustment; SPY total return vs a published figure; sector snapshots drop sub-industries; sector changes snap to the reclassification date |
| `test_universe.py` | sector quotas and redistribution; held names kept; one core per cluster with the sector cap; clustering groups correlated names; 12-1 momentum offsets; `traded_close` undoes later splits; share-class twins keep the liquid or held one |
| `test_portfolio.py` | risk parity gives equal contributions; caps hold and excess goes to names with room; infeasible caps leave cash; min variance respects caps; exempt names trade in full; swaps count against turnover; swap margin and adds; cap trims below the min-trade size still trade; HRP on two uncorrelated names = inverse variance; random-portfolio caps and simulator; VaR uses only past returns |
| `test_backtest.py` | 2nd-Friday calendar and holidays; flat prices lose exactly the slippage; buy & hold tracks price and cash earns interest; small changes skipped, full exits kept; a stock that stops trading is sold at its last price; average cost across buys and a trim; drawdown and metrics; monthly returns; 3-day trigger decided at close, filled next day; cooldown; de-risk survives a rebalance and re-enters in two halves; stock trim and its cooldown |
| `test_options.py` | put-call parity; a known Black-Scholes value; analytic vs finite-difference Greeks; smile puts richer and floored; `spot` undoes later splits; the fit recovers a known smile; implied vol round trip and bounds |
| `test_hedging.py` | 3rd-Friday expiry and holiday Thursday; contracts round down and fit the budget; expiry pays intrinsic; the book counts in NAV and an empty book changes nothing; notional, delta and delta-gamma sizing; short call expiry and the credit not cut |
| `test_stress.py` | shapes move the whole shock and V comes back; conditional Gaussian keeps the shocks; rate shocks are yield changes; cash follows a shifted rate; bridge noise sums to zero; shock paths hit the shock and Monte Carlo varies the rest; betas recover a known factor model; scenario frames use prices as traded on T; a run carries on from a saved state; the stress name path; trade reasons and no dust; holdings add trades to saved positions |
| `test_validate.py` | picks see only training years and the OOS curve chains test returns; a change of combo pays the switch cost once |

**Built-in "done when" checks** printed by the scripts:

| Script | Check |
|---|---|
| `backtest.py` | SPY rebuilt from close + dividends within 0.1%/yr of the engine; caps held every day for every variant; every trigger fires 20 Feb – 31 Mar 2020; VIX trigger decided 2020-02-27; tight caps held |
| `options.py` | put-call parity error; model-vs-DoltHub error tables |
| `hedging.py` | max rolling 12-month premium after a purchase ≤ 3% |
| `stress.py --check` | a saved mid-backtest state replayed on real prices = the baseline (gap 0) |
| `validate.py --check` | a run cut at a window end = the full run (causality) |

---

## 16. Bias audit and known limits

### 16.1 How each classic backtest bias is handled

| Bias | Treatment |
|---|---|
| **Survivorship** | Point-in-time membership; delisted and acquired names priced from Tiingo; missing data logged, never dropped silently; held names that stop trading sold at their last price |
| **Lookahead: selection** | Universes use prices strictly before the selection day; scores, covariances and betas end on the decision day; fills on the next close |
| **Lookahead: sectors** | Point-in-time GICS, looked up as of the 1st of the month |
| **Lookahead: options** | Monthly causal fit (`month_fit`); GARCH parameters fit on returns before the month |
| **Lookahead: stress** | Betas and covariance on 504 days ending at *T*; cash rate after *T* from the scenario, not real later rates |
| **Lookahead: price filter** | \$10 test on the price as traded then, not split-adjusted later |
| **Overfitting** | Small grid (48), anchored walk-forward, stability and sensitivity reported, switching costs charged |
| **Covariance noise** | Ledoit-Wolf shrinkage on winsorised returns |
| **Costs** | Slippage on every stock trade (doubled in stress); option bid-ask (doubled in stress) and commissions; cash earns T-bills |
| **Reproducibility** | Fixed seed (42); frozen universe files; parquet snapshots of every download |

### 16.2 Known limits

- **COVID is always in-sample.** Every training window includes March 2020; the stress engine is what covers fast
  crashes.
- **Option prices before 2020 use the 2020–26 fit** (nothing earlier exists), and early 2020 fits rest on very few
  index smiles (§8.5).
- **Model-priced options.** European Black-Scholes on a fitted smile, not traded prices: SPY 85–92.5% puts within ~8–9%
  of real mids, stocks within 4–6 vol points. American puts cost slightly more.
- **Sector data** is scraped from Wikipedia snapshots with a few wrong labels and a 2018–2020 snapshot gap.
- **Ticker map without date ranges**; ~14 names have partial prices (recycled or missing tickers).
- **Membership file ends 2026-08-18**; later index changes are not seen.
- **No earnings trigger** (no verified earnings-date source).
- **Stress paths** keep the universe and index membership as on the injection day.
- **Walk-forward switching** is charged as a full stock round trip (an upper bound); re-striking puts is not.
- **Dividends** are reinvested through `adj_close`, with no tax or withholding.
- **Fractional shares** for stocks (whole contracts for options).
- **Module-wide state** in the dashboard (start date, option scenario): one user at a time.

---

## 17. Design history

The decisions that replaced earlier ones, in order (details in PLAN.md):

| Date | Was | Now | Why |
|---|---|---|---|
| 2026-11-25 | Premium budget 10%/yr, no explicit reserve | 3%/yr budget, 5% cash reserve reset monthly | Limit hedge drag; reserve holds > 1 year of premium |
| 2026-11-25 | Current GICS + a hand-made override table | Monthly sector snapshots from git history, snapped to reclassification dates | Covers every name automatically |
| 2026-11-25 | Swaps outside the turnover limit | Swaps count against the 20% limit and phase in | Keep turnover honest |
| 2026-11-25 | Caps only at rebalances | Daily cap trim | Min variance sat above 15% on 1,279 days |
| 2026-11-25 | PyPortfolioOpt `HRPOpt` | Own HRP | `HRPOpt` breaks on scipy ≥ 1.18 |
| 2026-11-26 | Stock-level trims on | Off | ~3.8 pts of CAGR for little drawdown gain; puts replace them |
| 2026-11-26 | Trigger-only index puts + top-percentile single-stock puts | Always-on 10% OTM SPY base + trigger spreads + exception-only stock spreads | Puts that arrive after the fall starts protect less; percentile rules always fire |
| 2026-11-26 | Relative linear skew | Additive skew + curvature + tenor scaling | SPY 85–92.5% price error 40% → ~8–9% |
| 2026-11-26 | Single ATM premium for stocks | Power law premium × base^power | ~5 → ~4 vol points error |
| 2026-11-26 | DoltHub `vol` column | Own IVs from bid-ask mids | The column is sometimes wrong |
| 2026-11-26 | Stock spread threshold 1.0 | 0.25 | 1.0 passed 2 of 230 name-months |
| 2026-11-27 | One 2020–26 option fit for every date | Monthly causal fit | Needed for the walk-forward; removes lookahead |
| 2026-11-27 | Stress names frozen at *T* | Swaps and adds keep running on shocked scores | Stress should run the real rules |
| 2026-11-27 | Plain stress noise | Brownian-bridge noise | Noise drowned the shocks |
| 2026-11-27 | SPY + sector factors | + semis, 10-year yield, dollar; rates reach cash and options | Investor scenarios (AI bust, rate shock, USD spike) |
| 2026-11-28 | 252-day covariance | 126-day | Walk-forward picked 126 in every year |
| 2026-11-28 | \$10 filter on split-adjusted close | On the price as traded | Pre-split prices of later-split names looked tiny |
| 2026-11-28 | No switching cost in the walk-forward | 0.095% per change of combo | Honest out-of-sample curve |

**Considered and rejected:** delta and delta-gamma put sizing (a lottery on one crash, §9.10); a collar (caps the
upside, costs the most); sector-ETF puts (rarely trade under risk parity); sector volatility indices and "VIX scaling
via beta" in the option model (SPY was already accurate); 100-path stress previews (too slow at ~4 s a path).

---

## Appendix A: every parameter

All values from `config.toml`. Dashboard sliders override some; the walk-forward searches the five in §12.1.

**General and dates**

| Key | Value |
|---|---|
| `seed` | 42 |
| `dates.start` | 2018-01-02 (override with `START=`) |
| `dates.stock_history_start` | 2013-01-01 |
| `dates.etf_history_start` | 1998-01-01 |

**Data**

| Key | Value |
|---|---|
| `data.yahoo_extra` | SPY, ^VIX, ^VXN, ^VXD, ^VIX3M, XLB XLE XLF XLI XLK XLP XLU XLV XLY XLC XLRE, IYZ IYR VNQ, SOXX, DX-Y.NYB |
| `data.risk_free_series` / `rates_series` | DGS3MO / DGS10 |
| `data.yahoo_batch`, `yahoo_pause_s`, `tiingo_pause_s` | 40, 3 s, 75 s |

**Universe**

| Key | Value |
|---|---|
| `size` | 100 |
| `liquidity_top`, `dollar_vol_days` | 300, 60 |
| `min_history_years`, `min_price`, `max_stale_days` | 3, \$10, 7 |
| `window`, `skip` | 252, 21 |
| `core_size`, `core_max_per_sector` | 10, 2 |

**Capital and costs**

| Key | Value |
|---|---|
| `capital.total`, `capital.reserve` | \$1,000,000, 5% |
| `costs.slippage_bps`, `slippage_bps_stress`, `stress_vix` | 5, 10, 30 |
| `costs.min_trade` | 0.5% |

**Portfolio**

| Key | Value |
|---|---|
| `optimiser` | risk_parity |
| `target_holdings`, `adds_per_month` | 20, 2 |
| `swap_margin`, `max_swaps` | 0.20, 3 |
| `max_weight`, `min_weight`, `max_sector` | 15%, 1%, 30% |
| `turnover` | 20% one-way |
| `cov_window`, `winsor` | 126, 1% |

**Risk**

| Key | Value |
|---|---|
| `var_window`, `ewma`, `random_portfolios` | 252, 0.94, 2,000 |

**Triggers**

| Key | Value |
|---|---|
| `port_3d`, `drawdown`, `vix`, `rv_ratio` | −5%, −10%, 30, 2.0 |
| `stock_level` | false |
| `stock_3d`, `dma`, `stock_trim` | −8%, 50, 0.5 |
| `cooldown` | 5 trading days |
| `derisk`, `reentry_vix` | 20%, 25 |
| `emergency_turnover`, `emergency_window` | 40%, 63 days |
| `tight_max_weight`, `tight_max_sector` | 10%, 25% |

**Options** (fallbacks; the pricer uses the saved fit, §8.4)

| Key | Value |
|---|---|
| `premium_index`, `power_index`, `skew_index`, `curv_index` | 0.86, 1.0, 0.9, 0.3 |
| `premium_stock`, `power_stock`, `skew_stock`, `curv_stock` | 0.65, 0.7, 0.19, 1.6 |
| `tenor_alpha`, `vix_clip` | 0.3, [0.8, 2.0] |
| `garch_window`, `horizon` | 1,000, 25 |
| `chains_start`, `stock_every`, `fit_moneyness`, `dolt_pause_s` | 2020-01-01, 3, [0.75, 1.02], 0.5 s |

**Hedging**

| Key | Value |
|---|---|
| `base_moneyness`, `base_ratio` | 0.90, 1.0 |
| `topup_strikes`, `topup_ratio` | [0.95, 0.90], 0.5 |
| `stock_strikes`, `stock_min_weight`, `stock_min_score`, `stock_budget` | [0.95, 0.85], 7%, 0.25, 1% |
| `budget` | 3% |
| `roll_dte`, `monetise`, `reserve_floor`, `beta_window` | 7, 10%, 1.5%, 252 |
| `commission`, `half_spread`, `half_spread_stress`, `min_spread` | \$0.65, 3%, 6%, \$0.05 |
| `sizing`, `shock`, `collar_call`, `sector_near`, `stock_top` | notional, 10%, 0 (off), 0 (off), 0 (off) |

**Stress**

| Key | Value |
|---|---|
| `beta_window`, `recovery` | 504, 126 |
| `date` | "" (last day of data) |
| `paths`, `preview` | 500, 20 |

**Validation**

| Key | Value |
|---|---|
| `first_test`, `metric` | 2021, Calmar |
| grid | see §12.1 |

---

## Appendix B: how to reproduce

```bash
echo "TIINGO_API_KEY=your_key" > .env
```

```bash
uv sync
```

```bash
uv run data.py
```

```bash
uv run universe.py
```

```bash
uv run options.py
```

```bash
uv run backtest.py
```

```bash
uv run hedging.py
```

```bash
uv run risk.py
```

```bash
uv run stress.py
```

```bash
uv run validate.py
```

```bash
uv run streamlit run app.py
```

```bash
uv run pytest
```

| Command | Takes | Writes |
|---|---|---|
| `data.py` | hours the first time (Tiingo is paced at 75 s a ticker) | `data/membership.parquet`, `sector_snapshots.parquet`, `DGS3MO/DGS10.parquet`, `prices/`, `coverage.csv` |
| `universe.py` | minutes | `selections/<start>/` (also built by `backtest.py`) |
| `options.py` | long the first time (each DoltHub query takes 10–40 s) | `data/chains/`, `data/option_fit.parquet` |
| `backtest.py` | ~1 min | prints variants, caps, triggers |
| `hedging.py` | ~3 min | prints hedge log, budget, comparison designs |
| `stress.py` | ~2.5 min; `--paths N` adds ~4–5 s a path | `data/stress/` |
| `validate.py` | ~25–30 min | `data/walkforward/` |

Flags: `data.py --report`, `universe.py --rebuild`, `backtest.py --rebuild`, `options.py --report`,
`stress.py --paths N`, `stress.py --check`, `validate.py --report`, `--quick`, `--check`. Any script can run on another
start with a `START=YYYY-MM-DD` prefix.

---

## Appendix C: glossary

| Term | Meaning |
|---|---|
| ATM / OTM / ITM | At / out of / in the money: strike equal to / below / above spot for a put |
| Beta | How much a stock (or the portfolio) moves per 1% move in SPY |
| Calmar | CAGR divided by the size of the max drawdown |
| CVaR | Average loss on the days worse than VaR (expected shortfall) |
| DTE | Days to expiry |
| Drawdown | Fall from the previous peak value |
| GARCH(1,1) | A model where today's variance depends on yesterday's shock and yesterday's variance |
| Ledoit-Wolf | A shrinkage estimator that makes a noisy covariance matrix stable |
| Moneyness | Strike ÷ spot (0.90 = 10% out of the money for a put) |
| Put spread | Long a higher-strike put, short a lower-strike put: cheaper, pays only between the strikes |
| Risk parity | Weights such that every holding contributes the same share of portfolio variance |
| Sharpe | Excess return over cash ÷ volatility, annualised |
| Smile / skew | Implied volatility rising for lower strikes: crash protection costs more |
| Sortino | Like Sharpe, with only downside deviation in the denominator |
| VaR | The loss that should be exceeded only (1 − α) of days |
| VIX | The market's 30-day implied volatility of the S&P 500 |
| Walk-forward | Choose settings on past years only, test on the next year, repeat |

