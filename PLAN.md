# Portfolio Risk Management & Stress Testing — Plan

Learning project: build, rebalance, hedge, backtest and stress-test an S&P 500 equity portfolio, with an interactive dashboard.

- **Language / tooling:** Python, `uv`
- **Dashboard:** Streamlit + Plotly
- **Reference:** *Option Pricing with Python* (Packt) — Ch. 3 data, Ch. 4 Black-Scholes & stress grid, Ch. 7 GARCH/IV, Ch. 8 Greeks, Ch. 11 validation, Ch. 12 frontier & hedging strategies. Code: `PacktPublishing/Options-Pricing-with-Python`.

---

## 1. Capital

| Item | Value |
|---|---|
| Starting capital | $1,000,000 total: $950,000 equity sleeve + $50,000 hedge reserve |
| Hedge reserve | Target 5% of total portfolio value, earns 3M T-bill (FRED `DGS3MO`) |
| Hedge premium cap | ≤ 3% of total portfolio value, rolling 12-month premium spend |
| Reserve reset | At each monthly rebalance the reserve is set back to 5%: excess swept into equities, shortfall topped up by selling equities |
| Reserve floor | Between rebalances, below 1.5% of total value → no new hedges until the next reset, dashboard alert |

The 5% reserve holds more than a year of premium at the 3% cap; monthly top-ups out of equities keep it at 5%. Hedge payoffs go to the reserve, are swept to equities at the next reset, and do **not** refill the premium budget. Metrics reported on total value and on the equity sleeve.

## 2. Universe

- **Start date:** 2018-01-02. Restart: `START=YYYY-MM-DD uv run backtest.py` builds another start; the dashboard's *Start date* box switches between built ones (saved stress / walk-forward results show only for the start they were run on, `start.txt`). Price history from 2013 for lookbacks.
- **Point-in-time S&P 500 membership** (free GitHub constituent history — verify coverage first).
- **100-name universe, rebuilt yearly** on the start-date anniversary:
  1. Index member on that date, ≥ 3 years history, top liquidity (60-day avg dollar volume), large cap (options-liquid).
  2. Sector quotas (~9 per GICS sector, point-in-time sectors).
  3. Current holdings that are still index members are always kept.
- **Core 10 (year 0 only):** 2017 daily returns → correlation distance √(0.5(1−ρ)) → Ward linkage → 10 clusters → best score per cluster (12-1 momentum ÷ vol), max 2 per sector. 10% weight each.
- **Frozen files:** `selections/<start_date>/universe_<year>.csv` (ticker, sector, role, score, metadata). Load if present, compute only if missing.
- **Removed from index** → exit at next monthly rebalance. **Acquired / delisted** → cash out at last price. Missing data is logged, never silently dropped.

### Point-in-time sectors
~~Current GICS + `data/sector_overrides.csv`~~ (replaced in Phase 2). Monthly snapshots from the git history of `datasets/s-and-p-500-companies` (`data.sector_snapshots()`, cached to `data/sector_snapshots.parquet`). A sector change between two snapshots is dated at the **2018-09-24** or **2023-03-20** GICS reclassification when one falls in that gap (checked: GOOGL/FB/DIS/NFLX/T/EBAY in 2018; V/MA/PYPL/FIS/ADP/TGT/DG/DLTR in 2023). Names missing from every snapshot (old tickers, gap months) are in `data/sectors_manual.csv`. Known limit: the source is scraped from Wikipedia and has a few wrong labels (e.g. SNA/SWK as Discretionary in 2018).

## 3. Portfolio rules

| Rule | Value |
|---|---|
| Max holdings | 50 |
| Per-stock weight | max 15%, min 1% (below → exit) |
| Per-sector weight | max 30% |
| Turnover limit | 20% one-way per monthly rebalance, swaps included; index exits, adds and cap trims exempt |
| Standby swap | Only if standby score beats holding's by a margin (e.g. 20%) |

**Objective:** minimise risk with a return tilt. Positive-month hit rate is a KPI, not a constraint.

**Optimisers (compared):** equal weight → inverse vol → risk parity → min variance (Ledoit-Wolf) → HRP. Use `PyPortfolioOpt` for min variance and frontiers; risk parity (Spinu's convex form) and HRP are short functions in `portfolio.py` (pypfopt has no risk parity, and its `HRPOpt` breaks on scipy ≥ 1.18).

### As built (Phase 4)
- **One name path for every optimiser.** Holdings change by score and index membership only: exits (left the index, stopped trading), then up to 3 swaps, then up to 2 adds until 20. Optimisers only set weights. Each yearly universe keeps the holdings on its selection date (`keep_<year>.txt`), so `uv run backtest.py` builds the years in order and the dashboard only reads them.
- **Caps are on total value** (stocks + reserve). Every optimiser's output goes through one projection (`apply_caps`): drop names under 1%, clip stocks and sectors, hand the excess to names with room, leftover to cash. Sectors are point-in-time on each date. Shortcut: the 1% drop happens once, before the caps move weights.
- **Order on a rebalance day:** index exits, stopped-trading exits, adds and cap trims trade in full → reserve reset to 5% → every other change (swaps included) is scaled by one factor to fit 20% one-way. A swap that does not fit is phased in over the next months, so a variant can briefly hold more than 20 names. Trades that keep a stock or sector under its cap skip the 0.5% min-trade filter.
- **Daily cap trim** (not in the original plan): any day a stock or sector drifts above its cap it is sold back to the cap, excess to cash until the next rebalance. Caps hold within 0.05 percentage points (fill-day costs). Without it min variance sat above 15% on 1,279 days.
- **EF2** runs the random portfolios and the strategies' target weights through one frictionless simulator, so the percentile compares like with like.

## 4. Rebalancing calendar

- Monthly options expire 3rd Friday → **rebalance on the 2nd Friday**: decide at close t, trade at close t+1.
- Each rebalance: re-score 100 names, rotate standbys, optimise within caps/turnover, reset reserve to 5%, roll hedges at ~7 DTE into the next monthly (~35 DTE).

## 5. Triggers (starting values — all configurable / sliders)

| Level | Trigger | Action |
|---|---|---|
| Portfolio | 3-day return ≤ −5% | Emergency rebalance on recent vol + add index puts |
| Portfolio | Drawdown ≥ 10% from peak | Same + move part of equity to cash |
| Portfolio | VIX > 30, or 20d realised vol > 2× 1y average | Tighten caps, raise hedge ratio |
| Stock | 3-day return ≤ −8%, or close < 50DMA with rising vol | Protective put or trim toward 1% |
| Stock | Earnings inside hedge window + high beta | Put through earnings |

- 5-trading-day cooldown per level; portfolio level overrides stock level.
- Mid-month hedges buy the **expiry after next** so they rejoin the 2nd-Friday roll cycle.
- Every hedge purchase must fit the remaining premium budget.

### As built (Phase 5)
- **One variant, "Risk parity + triggers"**: same name path and monthly targets as risk parity; triggers change weights and cash only. Logic in `backtest.trigger_keeper` (the engine's `adjust` hook now also gets total value).
- **Decide at close t, act at t+1**: every signal is read on the previous trading day's close.
- **Portfolio level (one 5-day cooldown clock):** 3-day ≤ −5% → emergency rebalance of the names held, risk parity on 63 days of returns, 40% turnover. Drawdown ≥ 10% from the variant's own peak → same + 20% of the stock sleeve held in cash (a state, not cumulative; re-armed once the drawdown is back above −10%). VIX > 30 or 20d vol > 2× 252d vol (the variant's own) → caps 10% stock / 25% sector while on.
- **Re-entry:** at a monthly rebalance with no portfolio fire in the last 5 days, caps not tightened and VIX < 25; two halves over two rebalances.
- **Stock level (a 5-day clock per name, off within the portfolio cooldown):** fires on the first day of a spell of 3-day ≤ −8% or close < 50DMA with 20d vol > 252d vol → sell half the weight above 1%, cash until the next rebalance.
- **Stock level switched off by default (`triggers.stock_level = false`, user decision 2026-11-26).** One-off run with it off: CAGR 15.8%, vol 15.7%, Sharpe 0.83, max DD −23.6%, Calmar 0.67, costs $31k — nearly the same drawdown cut for ~1 pt of CAGR instead of ~3.8. Phase 7 protective puts take its place.
- **Not built:** earnings trigger (no earnings-date source). Index puts, the hedge ratio and protective puts: §6 As built (Phase 7).
- **Result 2018–2026:** max DD −28.0% → −23.4%, vol 17.2% → 14.7%, but CAGR 16.8% → 13.0%, Sharpe 0.83 → 0.72; costs $29k → $46k. The stock trigger fires 60–120 times a year. Check passes: all six triggers fire 20 Feb – 31 Mar 2020; VIX trigger decided 2020-02-27, the first VIX close above 30.

## 6. Hedging

**Main strategy (decided 2026-11-26): buy puts only — no short calls except in the collar comparison variant.**

1. **Base layer, always on:** SPY puts 10% OTM, monthly expiry ~35 DTE, bought on the 2nd-Friday rebalance, rolled at 7 DTE. Sized to 100% of beta-adjusted equity exposure (portfolio beta × equity value). Target ≈ half the budget (~1.5%/yr).
2. **Trigger top-up:** on a portfolio trigger (§5), add a SPY **95/90 put spread** on 50% of beta-adjusted exposure, expiry after next. This is the "raise hedge ratio" action.
3. **Single-stock puts, exception only:** a holding gets a put spread (95/85, ~35 DTE) only when its weight ≥ 7% **and** its at-risk score passes an absolute threshold (not a percentile among holdings, which would always pick ~4 names). Own budget slice ≤ 1% of total value per rolling 12m.
4. **Basis-risk controls:** SPY hedge sized by portfolio beta; position caps keep a single-name blow-up to ~2–3% of the portfolio; sector ETF puts (XLK, XLF, …) when a sector is near the 30% cap — tested as a variant; earnings-window puts once an earnings-date source exists.

- **Comparison variants:** the old design (trigger-only 5% OTM SPY puts + top-percentile single-stock puts), collar (sell OTM calls to fund puts), sector-ETF puts on/off, delta-only vs delta-gamma sizing.
- **At-risk score:** beta, rising realised vol, share of portfolio VaR, below 50DMA, earnings in window (no source yet).
- **Budget:** rolling 12-month premium ≤ 3% of total value, all layers together. Over budget → skip new top-ups first, base layer last.
- Rough BS cost **with skew** (flat spot, rolled at 7 DTE): SPY 5% OTM 35d ≈ 6.5%/yr of notional; SPY 95/90 spread ≈ 4.8%; SPY 10% OTM 35d ≈ 1.6%; single stock 5% OTM @30% vol ≈ 20%. Five always-on single-stock puts ≈ 5% of total value a year — over the cap on their own, hence the exception rule.

### As built (Phase 7)
- `hedging.py`: `keeper()` is the hedge book, plugged into `backtest.run(hedge=(mark, trade))`: `mark` runs before the stock trades (settles expiries at intrinsic, applies splits to strikes and contracts, marks to the close), `trade` after them (sells, then buys). The book's value counts in total value, so the reserve reset, caps and the triggers' drawdown all see it. `uv run hedging.py` prints the hedge log, the budget check and hedged vs unhedged.
- **Variant "Full strategy"** = risk parity + triggers + hedges. Its triggers read its own value, so they fire on slightly different days than "Risk parity + triggers".
- **Roll:** on each monthly rebalance fill (~4 days before the 3rd Friday) everything expiring before the next monthly expiry (first with > 7 days left) is sold, the base is bought again. A put worth less than the cost of selling it is left to expire. Expiry = 3rd Friday, Thursday if a holiday.
- **Top-ups:** bought on the onset of any portfolio trigger (3-day, drawdown, VIX, 20d vol) if no top-up is open; held to the roll date, **not rolled** (Claude's choice).
- **Monetise:** long strike > 1.10 × spot on the decision day's close → sell next close, rebuy the same layer at the layer's moneyness, same expiry.
- **Costs:** half-spread 3% of each leg's model price (min $0.05/share), 6% when VIX > 30, $0.65 per contract per leg; on buys and sells, none at expiry.
- **Budget:** rolling 365-day premium + costs ≤ 3% of total value, checked on the purchase day; top-ups and stock spreads leave room for the next base roll (the last base cost), so the base is cut last. Contracts round down to what fits.
- **At-risk score:** beta, 20d/252d vol and distance below the 50DMA z-scored vs the universe; risk-contribution share z-scored across holdings only (names not held have none). At 1.0 it fired once in 9 years: an average of 4 z-scores has a spread of only ~0.4 among the 7%+ holdings (low-vol, low-beta names), so 1.0 passed 2 of 230 name-months. **Lowered to 0.25 (user decision 2026-11-26):** 20 spreads on 17 names, net −$21k over 9 years (12 of 20 expired worthless).
- **Reserve floor** reads all cash, incl. drawdown de-risk cash (shortcut). Never bound.
- **Result 2018–2026 (score 0.25):** vs risk parity + triggers: max DD −23.6% → −20.9%, vol 15.7% → 14.4%, beta 0.69 → 0.60, Calmar 0.67 → 0.67, CAGR 15.8% → 14.0%, Sharpe 0.83 → 0.79. Puts cost $383k, paid back $127k (mostly Mar 2020), $41k of it bid-ask/commissions: −1.6%/yr of average value. With 1.0 the stock layer was idle and max DD was −20.4% (Sharpe 0.80): single-stock spreads don't help in market-wide falls. The 3% budget cut 10 base purchases (Nov 2018; mid-2020–2023, the 12 months after the Mar 2020 rebuys and 2022's high vol; Apr 2025), so "base ≈ half the budget" (§6) only holds in calm years.
- **Comparison variants** (`hedging.VARIANTS`, `backtest.hedge_variants`, `uv run hedging.py`, a toggle on the Hedging tab; ~30 s each). Each changes a few `[hedging]` keys; same portfolio, triggers and 3% budget (all hold it). 2018–2026:

  | Variant | CAGR | Vol | Sharpe | Max DD | Calmar | Hedge cost / yr | Hedge P&L / yr |
  |---|---|---|---|---|---|---|---|
  | Full strategy | 14.0% | 14.4% | 0.79 | −20.9% | 0.67 | 2.6% | −1.6% |
  | Old design (trigger-only 5% OTM SPY puts on 100%, 5% puts on top-20% holdings) | 14.5% | 15.3% | 0.78 | −23.2% | 0.62 | 2.2% | −0.9% |
  | Collar (+ short 105% SPY calls on the base shares) | 12.0% | 13.6% | 0.70 | −20.5% | 0.59 | 5.6% | −3.2% |
  | Sector ETF puts (95/85 on sectors ≥ 25%) | 14.0% | 14.4% | 0.79 | −20.9% | 0.67 | 2.7% | −1.7% |
  | Delta sizing | 18.5% | 24.7% | 0.69 | −36.4% | 0.51 | 3.2% | +0.1% |
  | Delta-gamma sizing (10% fall) | 17.3% | 16.1% | 0.90 | −20.8% | 0.83 | 3.2% | −0.5% |

  - **Read with care:** delta and delta-gamma sizing win only through March 2020. A 10% OTM put has a tiny delta, so matching delta buys up to 82× (delta-gamma 24×) the portfolio's value in SPY puts, limited only by the budget: +$539k / +$389k of payoffs in 2020, more lost than the Full strategy in every other year, and delta sizing's NAV went $1.14M → $2.11M in a month (then a −36% drawdown from that peak). A lottery ticket on one crash, priced by a model that is least accurate far out of the money (§7). Notional sizing stays the default.
  - Collar: the calls cap the 2019–2026 rally; it costs the most and cuts drawdown the least per dollar. Sector ETF puts barely trade (sectors rarely reach 25% under risk parity). Old design: cheaper, but a bigger drawdown (puts only arrive after a fall has started).
  - Sector ETFs price with the index fit (`options.bucket`: everything in `data.yahoo_extra`); no ETF chains to check it against.
- **Dashboard:** Hedging tab has the payoff-at-expiry diagram and the comparison; Performance and Hedging metrics have "Hedge cost / yr" and "Hedge P&L / yr" rows.
- **For Phase 8:** `backtest.full_run(extra, cfg)` reruns the full strategy from the inputs `variants()` keeps in `extra` (px, hist, rf, vix, targets, exempt, last_real, unis, uhist); stress scenarios can swap in shocked prices there.
- **Not built:** earnings-window puts (no earnings-date source).

### Added 2026-11-29: SPY overlays, sensitive triggers, Settings tab (branch `dynamic-hedging-and-config-page`)
- **SPY overlay** (`[hedging] overlay`, in `hedging.keeper`): SPY shares held in the hedge book, valued on adj_close, traded at the close when more than its band (`delta_band` / `gamma_band`, 5%) of stock value from target; 5 bps slippage (10 when VIX > 30); buys capped at cash on hand.
  - `delta` = **delta hedging**: whole-book market exposure (beta-adjusted stocks + SPY puts' dollar delta + the shares) held at `delta_target` (0.7) × beta-adjusted stocks.
  - `gamma` = **gamma scalping**: the shares undo each SPY put's delta drift since it was bought (anchor `d0`): buy SPY as puts gain delta in a fall, sell as they lose it.
  - Overlay P&L counts in "Hedge P&L / yr" (`hedging.summary` "overlay P&L"). Default `none`: the Full strategy is unchanged.
  - **Strategies of their own** (`backtest.FULL_STRATEGIES`): "Full strategy", "Full + delta hedging", "Full + gamma scalping" all run in `variants()` (~75 s with everything) and appear in every tab; stress runs restore their overlay shares from the saved state (`stress.py --check`: gap 0 for all three).
- **New trigger** `[triggers] spy_dma` (0 = off): SPY's close below its N-day average, logged on onset; buys a SPY put spread like the other portfolio triggers (`hedging.TOPUP_TRIGGERS`).
- **Comparison variants** (`hedging.VARIANTS`; a VARIANTS entry's `triggers` dict overrides `[triggers]`), 2018–2026, same 3% budget:

  | Variant | CAGR | Vol | Sharpe | Max DD | Calmar | Beta | Hedge P&L / yr |
  |---|---|---|---|---|---|---|---|
  | Full strategy | 13.9% | 14.5% | 0.78 | −20.2% | 0.69 | 0.61 | −1.7% |
  | Full + delta hedging (target 0.7) | 12.2% | 13.1% | 0.73 | −19.2% | 0.64 | 0.52 | −3.7% |
  | Full + gamma scalping | 13.2% | 15.2% | 0.70 | −24.3% | 0.54 | 0.65 | −2.1% |
  | Sensitive triggers (3-day −3%, DD −7%, VIX 25, vol 1.5×, cooldown 3, SPY < 200DMA) | 14.0% | 13.6% | 0.83 | −17.7% | 0.79 | 0.56 | −1.7% |

  - Delta hedging: short SPY ~17% of value on average through a bull market, overlay −$240k; a little less risk for 1.7 pts of CAGR.
  - Gamma scalping makes the drawdown **worse**: re-hedging long puts buys SPY as the market falls, which hands back the puts' crash protection beyond the first move (that is what delta-neutralising a long option does); its swings banked −$27k net.
  - Sensitive triggers: 223 portfolio fires (vs ~80), 27 top-ups; best Sharpe and drawdown, but picked on the same 2018–2026 data (in-sample) — the walk-forward is the honest test.
- **Settings tab** (app.py, first tab; the form is drawn before anything is computed): sections Portfolio (optimiser, max stock / sector weight, min weight, turnover, risk lookback), Triggers, Hedge (shared by the three hedged strategies), Full + delta hedging (target, band), Full + gamma scalping (band); presets "Defaults" / "Sensitive triggers", Reset; "Your settings vs Defaults" table for the three hedged strategies. The overrides go into `VERSION`, so every cached result is recomputed for them: `backtest.variants(trig=, hedge=, port=)` keeps them in `extra` (`trig`, `hedge_cfg`, `port`) and `full_run` applies them, so every tab and the stress builder use them; ~75 s per new combination, then cached. Saved stress presets and the walk-forward stay on config.toml. config.toml is never written.
  - Target holdings, swaps and adds can't be changed there: they decide the name path, and each year's frozen universe is built on it (`universe.frozen` checks the keep list).
  - `[portfolio]` overrides go through `backtest.portfolio_settings` (portfolio.P is module-wide): set and restored around a run, under a lock. Without the lock a superseded Streamlit run, still computing in its own thread, restored 15% caps half-way through a 10% run and that result was cached.
- **Every tab shows the Full strategy** (2026-11-29): Performance highlights it (story, gold line, trigger markers, monthly heatmap, trigger log); Portfolio, Risk and Frontiers EF1 list every strategy with it as the default; "Where the risk comes from" uses the stocks actually held after each rebalance (puts and cash left out), so it works for every strategy; EF2 plots the hedged strategies' engine runs (with costs) against the frictionless randoms; Hedging has a picker for the three hedged strategies; the stress builder has a "Strategies to run" checklist (`stress.saved/scenario/monte_carlo` take strategy names; `stress.strategy(name)`).
- Title: "Portfolio Stress Testing".

### Regime puts and renames (2026-11-29)
- Renamed: Full strategy → **Hedged: fixed puts**; Full + delta hedging → **Hedged: fixed puts + delta hedge**; Full + gamma scalping → **Hedged: fixed puts + gamma scalp**. Saved stress results with the old names are mapped on load (`stress.RENAMED`).
- New **Hedged: regime puts** (`regime = true`, `hedging.REGIMES`): at each monthly roll, read on the decision day's close, SPY vs its 200-day average (±3% = sideways) and VIX (25): down = plain base put; sideways / up + VIX > 25 = base put + 105% call (collar); up + calm = 90/80 put spread on 50% of exposure. Top-ups and stock spreads unchanged. No confirmation days (the monthly read is the only whipsaw filter).
- First run (2018 start, config defaults): regime puts CAGR 13.89% / Sharpe 0.77 / max DD −21.9% / hedge cost 2.66%/yr vs fixed puts 13.86% / 0.78 / −20.2% / 2.48%/yr. Up-calm 70% of days, sideways 17%, down 10%, up-fear 3%. Not better yet; why is not checked (guesses: collar calls bought back in rallies, lighter cover going into 2020/2022). Not in the walk-forward grid.
- Sandbox tab (`sandbox.py`): leg table, model prices, payoff at expiry + today, breakevens, Greeks. Calls use the put-fitted smile (flagged in the tab). Step 2 (backtest a custom strategy as the hedge) not built.

### Custom legs, cheaper insurance, sandbox strategy (2026-11-29)
- `base_legs` / `sandbox_legs` (hedging.py): the base put replaced by legs [sign, kind, moneyness, months, ratio], each its own SPY position, bought at a rebalance when not open, sold at the rebalance when days left <= min(roll_left 91, half its life). Short legs are never monetised.
- New strategies: **long-dated puts** (6-month 90% put, held ~3 months), **diagonal puts** (+ a 1-month 85% put sold on 100%), **Hedged: sandbox** (the Options Sandbox's saved legs; only runs when saved; part of the dashboard cache key).
- First run (2018 start, defaults): long-dated puts CAGR 15.51%, Sharpe 0.91, max DD −19.9%, hedge P&L −0.47%/yr vs fixed puts 13.86% / 0.78 / −20.2% / −1.66%/yr. Diagonal: 13.78% / 0.73 / −27.5% (the short 85% put on 100% loses in crashes).
- **Term structure fixed (2026-11-29):** options.term() scales ATM vol by the real VIX / VIX3M / VIX6M curve on the day (total variance linear in time, flat outside 30–182 days; GARCH mean reversion in stress scenarios and before 2008). Check vs the real curve, monthly 2018–26: VIX6M/VIX averaged 1.33 at VIX < 15 and 0.93 above 30; no term structure was off by 0.24 on average, GARCH alone by 0.17. The fit now sees the same base (observations × term); tenor_alpha re-picked 0.3 → 0.5 (out-of-sample 40–75 DTE SPY puts: <85% +7.5% vs +24.5% before, 85–92.5% +5.0% vs +0.5%, in-fit unchanged). Old fit backed up in the session scratchpad only.
- After the fix: long-dated puts CAGR 15.07%, Sharpe 0.87, max DD −19.8%, hedge P&L −0.84%/yr (was 15.51 / 0.91 / −19.9 / −0.47 before the fix) vs fixed puts 13.81 / 0.77 / −20.2 / −1.61. Still not checked: 6-month skew (tenor_alpha is extrapolated beyond 75 days; DoltHub lists no SPY expiries past ~2 months), wider real bid-ask on long options, walk-forward.
- Options Sandbox rebuilt: goal → template pills, one card per leg (segmented Buy/Sell and Put/Call, strike and size sliders with $ captions, expiry select), stocks toggle, shaded payoff with strike markers, plain-words Greeks, what-if table, glossary; "Use these legs" sets session key `sandbox`.

### Disk cache for engine results (2026-12-01)
- `cache.py`: `data/cache/<name>-<key>.pkl`, key = SHA-256 of engine code + config.toml contents, the engine's data files (option fit, membership, sectors, ticker map, rates, the start's selection files), size+time of every price file, numpy/pandas versions, and the run's settings. LRU prune above `[cache] max_gb` (2). `--no-cache` / `NO_CACHE=1` turn it off.
- `backtest._variants` split: `_base` (prices, name path, baselines, optimisers, Risk parity + triggers) cached by start + portfolio + trigger settings; each hedged strategy via `cached_full_run` also by the hedging settings and its own cfg (so is `hedge_variants`). Stress and walk-forward still call `full_run` directly (uncached: saved states / own saved results).
- `options.real_series`: VIX and the 3M rate read once per process instead of on every option priced.
- Measured: cold `variants()` 252 s → 102 s (in-memory fix), then 0.7 s from the cache in a new process, identical navs, metrics and hedge logs; a hedge-setting change reruns only the 6 hedged strategies (89 s). Dashboard first load with a warm cache: 29 s (the rest is its in-memory frontier / random-portfolio caches, not on disk yet).

## 7. Option pricing (model-priced, no historical chains)

- Black-Scholes, **European**, continuous dividend yield q (trailing 12m dividends / price), r = FRED `DGS3MO`, strikes in moneyness.
- **Vol:** GARCH(1,1) forecast (`arch`) × IV/RV premium (~1.1–1.2) × VIX scaling via beta + put skew with curvature (additive, see As built). Optional sector vol indices (e.g. `^VXN`) — check availability.
- **Calibration:** fit skew slope and IV/RV premium per stock (or beta/sector bucket) from **real historical IVs** in DoltHub `post-no-preference/options`. Checked 2026-11-26: chains start ~Jan 2020 (not Feb 2019), only some days (Mon/Wed/Fri-ish), 3–4 expiries × 11–27 strikes per name; SQL API needs equality on date + symbol (ranges time out) and caps at 1,000 rows. For 2018–2019, use the fit from all later data (bucket averages).
- **Validation:** for 2020+, compare model prices against DoltHub bid/ask on the dates and strikes it covers; report the error on the dashboard.
- **Costs:** bid-ask 3–10% of premium, widened in stress.
- **Tests:** put-call parity, analytic vs finite-difference Greeks, sanity vs today's American quotes.
- **Known optimism (shown on dashboard):** European < American puts; no real spreads; current-day skew. Hedge P&L labelled "model-priced". Real historical chains are a later upgrade.

### As built (Phase 6)
- `options.py`: `bs`, `greeks`, `implied_vol`, `price(ticker, d, moneyness, days, fit=None)`; market inputs on a date (traded spot with later splits undone, trailing dividend yield, DGS3MO, VIX). Hedging tab part 1 (fit table, smile picker, error over time, VIX-band check). `tests/test_options.py`.
- **Model:** base = GARCH_i × clip(VIX / GARCH_SPY, 0.8, 2.0); ATM = premium × base^power; IV(K) = ATM − skew·x + curv·x², x = ln(K/S) × (35/days)^0.3. Fitted per bucket (index = SPY, stock).
- **GARCH:** parameters refit monthly on the 1000 returns before the month starts; daily forecasts run those parameters through returns up to d (1 ms vs 11 ms per full fit), so Phase 7 can mark puts every day. One 25-trading-day horizon for all expiries.
- **Data:** DoltHub puts cached per (day, name) in `data/chains/`: SPY monthly on the 2nd Friday (or up to 4 trading days before), held names (`keep_<year>.txt`) every Jan/Apr/Jul/Oct on the SPY expiry nearest 35 DTE, one batched query each (each query takes 10–40 s). 82 days, 73 names. **Implied vols are backed out of the bid-ask mid** with our own BS, r and q; DoltHub's `vol` column is sometimes garbage (2021-11-12 SPY: 74% at the money). Fit on out-of-the-money puts only (0.75–1.02 × spot): in-the-money American puts carry an early-exercise premium.
- **Fit** (`uv run options.py` saves per-smile fits to `data/option_fit.parquet`; `options.load_fit(asof)` reads them, `asof` keeps only smiles up to that date for walk-forward): index premium **0.86**, power **1.02**, skew **0.90**, curv **0.3**; stock premium **0.65**, power **0.70**, skew **0.19**, curv **1.6**. Premium < 1 for SPY because VIX sits above ATM implied vol; stock power < 1 because high-vol names' options trade below their GARCH vol.
- **What was tried:** relative skew ATM × (1 − s·x) missed SPY 85–92.5% puts by ~40% of price even with curvature (SPY skew is about constant in vol points); additive fixed it (→ 8%). Without tenor scaling 49-day SPY puts came out 24% too dear, with √T 15% too cheap; (35/days)^0.3 → 9%. One premium for all stocks was ~5 vol pts off; the power law → ~4.
- **Accuracy (in-sample):** SPY ~0.5 vol pts; |price error| ~5% near the money, **~8% at 85–92.5%** (the 10% OTM base layer, model +5% dear), ~20% below 85% (cheap puts); 49-day SPY at 85–92.5% ~9%. By year SPY 5–10%, except 2022: +20% too dear. Stocks ~4 vol pts, |price error| ~15% near the money, ~33% at 85–92.5%; too cheap in 2025–26 (−17 to −25%).
- **VIX band:** the 2.0 cap never binds; the 0.8 floor did in Apr 2020 (VIX calm, GARCH still high), making SPY too dear.
- **Lookahead:** Phase 7 uses one 2020–2026 fit for every date (`load_fit()`); 2018–19 have no chains to check against. Phase 9 walk-forward uses `load_fit(asof=window end)`. tenor_alpha was picked on the same data.
- **Not built (decided):** sector vol indices and "VIX scaling via beta" (SPY already accurate); option bid-ask costs and commissions belong to Phase 7 trading.

## 8. Backtest engine

- Custom daily event loop (path-dependent: options, triggers, cooldowns, rolls). No lookahead: decide at t, fill at t+1.
- Costs: commissions, slippage (bps), option spreads, interest on cash. Adjusted close for stock returns.
- **Variants on one engine:** SPY buy & hold · static core 10 · monthly rebalance · + triggers · + hedges (full).
- **Metrics:** CAGR, vol, Sharpe, Sortino, max DD & duration, Calmar, VaR/CVaR 95/99, beta, turnover, hedge cost drag, hedge P&L, positive-month hit rate.
- **Validation: walk-forward only.** Anchored/expanding windows: train 2018–2020 → test 2021, … train 2018–2025 → test 2026. Small parameter grid (triggers, hedge ratio, moneyness, optimiser, lookback), pick by Calmar/Sharpe, freeze, run next year. Stitched OOS curve 2021–2026 vs full-period (in-sample) run; parameter-stability chart; sensitivity heatmaps. Limitation: COVID always in-sample — stress engine covers fast crashes.

### As built (Phase 9)
- `validate.py` (not backtest.py: that is past ~500 lines, §12). `uv run validate.py` runs the `[validation.grid]` in config.toml (optimiser Risk parity / HRP / Inverse vol × cov window 126 / 252 × drawdown trigger −10% / −15% × base put ratio 50% / 100% × base strike 90% / 95% = 48) through `backtest.full_run`, saves `data/walkforward/` and prints the report; `--report` reprints it, `--quick` runs 2 combos, `--check` runs the causality check.
- **One run per combo, every window scored from it.** The engine is causal (decide t, fill t+1), so a combo's value up to Y-end equals a run stopped at Y-end; the training score is `metrics()` on that slice. `--check` confirms it (run cut at 2020-12-31 vs full run).
- **Option fit is now causal everywhere** (also the default backtest and stress): `options.price` uses `month_fit(d)` = `load_fit(asof=1st of d's month)` instead of the one 2020–26 fit. This fixes the §7 lookahead; 2018–19 still use the 2020 fit (nothing earlier). Phase 7/8 headline numbers moved slightly with it. Rerun 2026-11-27: Full strategy CAGR 13.92%, Sharpe 0.79, max DD −20.99%, hedge cost 2.55%/yr, hedge P&L −1.59%/yr (before: 14.0% / 0.79 / −20.9%, P&L −1.5%); stress: hedged beats unhedged on max drawdown in 17 of 22 runs (before 16).
- **Pick:** best training Calmar (`[validation] metric`), no tie-break. **OOS curve:** each test year's daily returns of the combo picked at the year before's end, chained. A change of settings at a year end is charged a full round trip of the stock sleeve at 5 bps (0.095% of value, an upper bound) on the first test day (2026-11-28); re-striking the base puts is not (~0.02%).
- **References** (rebased on the last training day of 2020): best-in-hindsight combo (best whole-period Calmar), the config-defaults combo, SPY. Sensitivity heatmaps = whole-period metric averaged over the other settings (in-sample by design).
- Grid keys are routed by name: `optimiser` → `full_run(opt=...)`, `cov_window` → `backtest.monthly_targets(window=...)`, `[triggers]` keys → set on the shared TRIG dict for the run and restored, `[hedging]` keys → the cfg overrides.
- Dashboard: Performance tab, "Walk-forward: out of sample" (curves, OOS metrics, settings chosen each year, sensitivity heatmap with picker). README.md written.
- **Result (2026-11-27, 48 combos, 15–31 s each):** OOS 2021-01 → 2026-11-24 CAGR 15.35%, vol 13.1%, Sharpe 0.89, max DD −15.2%, Calmar 1.01; SPY 13.18% / 0.61 / −24.5%; best in hindsight (RP, 126d, −10%, 100% @ 95%) 17.05% / 1.03 / −14.5%; config defaults 16.37% / 0.95 / −15.6%. Picks: risk parity 126d −10% 100% every year except 2023 (inverse vol); strike 90% ↔ 95% three times. Whole-period Calmar is flat in every setting but the optimiser (RP 0.65, IV 0.60, HRP 0.56). The walk-forward picks 126d cov every year, so config now uses 126d too (2026-11-28; was 252d). **With switching costs and 126d defaults (2026-11-28):** OOS CAGR 15.29% (Sharpe, DD, Calmar unchanged); config defaults 15.84% / 0.92 / −15.2% / Calmar 1.04 (252d had a better OOS CAGR, 16.37%, but whole-period Calmar is 0.01 lower). Phase 3–8 result numbers above were run with 252d.

## 9. Stress engine

Stock return = β_mkt·Market + β_sector·Sector + idiosyncratic noise, applied to **all 100 names** (standbys included). Betas estimated on a window ending **before** stress start.

- **In-sample crashes** (2018 Q4, 2020, 2022, 2023 banks, 2025 tariffs): replay actual stock returns.
- **Pre-sample crashes** (2000, 2008, 2011, 2015): replay SPY + SPDR sector ETFs (from 1998) + VIX. Proxies for XLC (2018+) and XLRE (2015+): XLK/IYZ, IYR/VNQ.
- **Hypothetical / custom:** factor shocks (e.g. Tech −40%, Semis −55%) propagated via conditional Gaussian on factor covariance; duration 1–6 months; path shape (linear, front-loaded, V, L, stair-step); vol multiplier, correlation boost, IV spike; Monte Carlo N paths with seed.
- **Preloaded:** AI/tech bust, rate shock +300bp, oil spike/stagflation, China–Taiwan, pandemic 2.0, regional banking crisis, USD spike, flash crash.
- **Injection:** start at any backtest date with the actual holdings/hedges, run through the **same backtest engine**, optional recovery path.

### As built (Phase 8)
- `stress.py`. `uv run stress.py` runs every preset on the portfolio on the last data day, hedged ("Full strategy") and unhedged ("Risk parity + triggers"), prints max drawdown, recovery and hedge P&L, and saves `data/stress/` for the Stress tab (~2.5 min). `--paths N` adds a Monte Carlo fan per preset, at ~4 s a path (both variants); 500 paths × 17 presets is hours, so run it yourself. `--check` runs the done-when check.
- **Saved state:** `backtest.full_run(state={})` returns the end state: stock positions, cash, the trigger keeper's `s` and the hedge keeper's `s`. Passing a copy back continues the run after `state["day"]`. A path runs only its stress days (~23 ms a day hedged), not 2018 onward (~50 s). **Check:** a state saved mid-backtest (2022-06-10) and replayed on real prices for 60 days matches the baseline exactly (gap 0) for both variants. `tests/test_stress.py` does the same offline for `run` + `trigger_keeper`.
- **Option prices see the shock:** `options.use(frames, vix)` swaps in scenario price frames (cut at T, then the shocked days, in units as traded on T so open strikes stay right) and VIX, and clears the GARCH caches. shortcut: one module-wide scenario, so two Streamlit sessions can't stress at the same time. GARCH refits on shocked months sometimes warn about convergence (~10 per run). Checked on Flash crash, China–Taiwan and 2008: the hedge book's SPY spot equals the shocked path to 1e-16, no NaN vols, SPY vols 27–77%; the highest (194%) is the short leg of a 72%-moneyness GOOGL spread one day before expiry, the same model edge the baseline hits (165%, Apr 2020).
- **Factors (2026-11-27):** SPY, 11 SPDR sector ETFs, semiconductors (SOXX), the 10-year Treasury yield (FRED DGS10, daily change) and the US dollar index (Yahoo DX-Y.NYB). Proxies: XLC before 2018 = IYZ, then XLK; XLRE before 2015 = IYR, then SPY; SOXX before 2001-07 = XLK. Every non-market factor enters stocks as its residual vs SPY (SOXX also vs XLK), so the market isn't counted twice: r = β_mkt·SPY + β_sec·sector + β_semis·semis (Information Technology names only) + β_rates·rates + β_usd·dollar + N(0, residual vol × vol multiplier), one OLS per name on 504 days ending T. Names with < 252 days get β_mkt 1 and median noise. Rate and dollar betas are rough (2 years of daily data). Rate shocks are in yield units (0.03 = +300bp), not returns. No oil factor: the energy ETF carries it.
- **Hypothetical:** factor totals = conditional mean E[x_o | x_s] on the 504d covariance, with vols × vol and correlations pulled toward 1 by `corr`. The shape spreads the total over the days. Daily noise is a **Brownian bridge** (sums to zero), so a path always ends at the scenario's move. Plain noise was ±17% on SPY over 6 months and drowned the shocks: USD spike asked SPY −10% and got +1%. Monte Carlo also draws the unshocked factors' totals from the conditional covariance. VIX = VIX_T × (1 + (iv − 1) × share of the worst SPY fall reached so far).
- **History:** the real factor days (incl. semis, yield and dollar) and VIX (as a multiple of VIX before the episode) replayed from T. In-sample episodes are also shown "as it happened" (the baseline runs sliced, real stock returns).
- **Rates reach cash and options:** the 3M rate after T = its level on T + the scenario's cumulative 10-year yield move (floored at 0): `backtest.rf_daily(days, shift)` for cash, `options.use(..., rate_pct)` for option pricing. A parallel shift, so the short rate moves bp for bp with the 10-year. This also stopped a leak: before, a run injected mid-history earned the real later T-bill rate.
- **Recovery:** after the stress, `recovery` = 126 trading days in which every factor climbs back linearly to its pre-stress level (bridged noise). Recovery (days) = trading days from T until value is back to its T level.
- **During a stress (2026-11-27):** the monthly name decisions keep running (`stress.name_path`, same rules as `backtest.name_path`: exits, up to 3 swaps on 12-1 momentum/vol scores, adds to 20) on shocked prices, then risk parity on shocked covariance. Adds and exits skip the turnover limit, as in the backtest. shortcut: the universe and index membership stay as on T (no new selection year, no index changes). Names that really delisted after T keep trading. Scenario days = real trading days, then business days past the data.
- **Trades and holdings:** every path keeps its stock trades with a reason (swap/add/stopped trading, else the portfolio trigger that filled that day, the monthly rebalance, or a daily cap trim) and the daily holdings (shares, price, value, weight, plus cash and puts). Prices and shares are shown as traded (adj_close × close/adj_close on T); the engine itself trades adj_close.
- **Result (injected 2026-11-24, seed 42):** see `uv run stress.py` (the numbers moved when swaps and the new factors went in, 2026-11-27). Before that change: the Full strategy had a smaller max drawdown than unhedged in 16 of 22 runs; hedge P&L +2.8% (COVID replay), +2.9% (2008), +3.9% (China–Taiwan), −0.5% to −1.0% in slow or sector-only falls; today's portfolio (~25% energy, staples, health care) gained +8.7% in a 2022 replay while SPY fell 24.5%.
- **Dashboard (2026-11-27):** Stress tab: presets table (saved results), preset picker with chart (hedged, unhedged, SPY, saved fan if any), metrics and the move each factor got (bold = set). Then the portfolio, per variant: a **play-button replay** (value line with a moving dot, sector donut, every holding's weight; bars outlined green/red on buy/sell days, the day's trades in the title), **sector weights over time** (stacked area), **every trade as a bubble** (date × sector, size = amount, green buy / red sell, hover for shares, price, reason), and **one day in detail** (stock donut coloured by sector, sector donut, a Sankey of the sector mix from the injection day to that day, the holdings table with return vs day 0, that day's trades, all trades, triggers + hedge trades). Colours: the dataviz reference palette's 7 validated slots go to the 7 sectors with the most weight in that scenario (fixed for the scenario), the rest fold into "Other sectors"; cash and puts grey. The Sankey's cross-sector flows are indicative: what a sector loses is spread over the growing sectors in proportion. Builder: pick factors from pills, each gets a slider (±50% prices, ±300bp yield), plus injection day, duration, shape, vol, correlation, VIX spike, recovery, seed, 0–100 paths; the last result stays while sliders below it move. A new injection day costs ~1 min (the run up to it), then ~5 s a path; the preview defaults to 20 paths, not 100 (§16).

## 10. Efficient frontiers

- **EF1 — holdings:** at the slider date, lookback ending at that date (shrinkage). Plot each stock, capped frontier (+ faint uncapped), min-variance, max-Sharpe, capital market line, actual weights star. Animates over time (toggle on the Frontiers tab; the frontier is computed at every rebalance and cached).
- **EF2 — vs random portfolios:** 2,000–5,000 random portfolios from the same point-in-time universe, same name count, same caps, same monthly rebalance, fixed seed. Ex-post return vs vol scatter coloured by Sharpe; overlay strategy variants, SPY, equal-weight universe. Compare mainly against the **unhedged** variant. Headline: "beats X% of random portfolios on Sharpe / max DD". Vectorised (weights × returns).

## 11. Dashboard tabs

| Tab | Contents |
|---|---|
| Setup | Start date / restart, universe table, sector mix, dendrogram, correlation heatmap |
| Portfolio | Stacked weights, sector exposure (note the 2018 reclass jump), trades log, standby rotations, cash/reserve |
| Risk | Rolling vol/Sharpe/beta, VaR/CVaR with breaches, risk contribution, return distribution, slider with vs without rebalancing |
| Performance | Equity curves, underwater drawdown, monthly returns heatmap, metrics table, trigger markers, walk-forward OOS curve |
| Hedging | Open puts, Greeks over time, cost vs payoff, payoff diagrams, spot × vol hedge-book heatmap, premium budget used, other hedge designs (built Phase 7) |
| Frontiers | EF1, EF2 |
| Stress | Scenario picker + builder, fan chart, hedged vs unhedged, events during stress |
| Settings | Trigger and hedge settings (incl. SPY overlay); every tab above recomputes for them (added 2026-11-29) |

Results precomputed and cached (`st.cache_data`); sliders index stored results.

## 12. Stack & layout (keep it simple)

**Rules**
- Plain `.py` files only. **No Jupyter notebooks.**
- One flat folder of modules, no nested packages.
- Plain functions working on pandas DataFrames / numpy arrays. Classes only if a function clearly can't do the job.
- No frameworks, plugin systems, async or abstraction layers. If a library already does it, call the library.
- Each script runs on its own with `uv run <file>.py`.

```bash
uv init && uv add pandas numpy scipy yfinance pyarrow pyportfolioopt plotly streamlit arch pytest
```

```
config.toml        # every parameter (§16)
data.py            # download + parquet cache: prices, membership, FRED, VIX, DoltHub options
universe.py        # yearly 100 + core 10, writes selections/*.csv
portfolio.py       # optimisers, caps, standby rotation
options.py         # Black-Scholes, Greeks, vol model
hedging.py         # at-risk score, put sizing, rolls, premium budget
backtest.py        # daily loop, costs, metrics, walk-forward
risk.py            # VaR/CVaR, risk contributions, efficient frontiers
stress.py          # historical replay, factor shocks, Monte Carlo
app.py             # Streamlit dashboard, one file, one st.tab per section
tests/test_*.py    # small pytest files + tiny offline fixture data
data/              # cached downloads (git-ignored)
selections/        # frozen universe files
```

If a file grows past ~500 lines, split it then, not before.

## 13. Phases

One project, built in layers. Every phase **uses the output of the phase before it**, adds to the same backtest and the same `app.py`, and ends with something you can run and see. The dashboard grows one tab at a time.

| # | Phase | Builds on | Files | You see (terminal) | You see (dashboard) | Done when |
|---|---|---|---|---|---|---|
| 0 | **Setup** | — | `config.toml`, empty modules, `app.py`, `tests/` | `uv run pytest` passes 1 smoke test | Blank dashboard with title and the loaded config values | Both commands run |
| 1 | **Data** | 0 | `data.py` | `uv run data.py` → coverage report: tickers, date ranges, missing names, renames applied | **Data** tab: price chart for any ticker, VIX, T-bill rate | Cache filled; SPY 2018→ total return matches published figure |
| 2 | **Universe** | 1 (prices, membership, sectors) | `universe.py` | `uv run universe.py` → the 100 names by sector and the core 10 | **Setup** tab: universe table, sector mix, dendrogram, correlation heatmap | Re-running loads the same frozen CSV |
| 3 | **Backtest core** | 2 (core 10) | `backtest.py` | `uv run backtest.py` → metrics table: SPY vs core 10 buy & hold vs core 10 monthly equal-weight rebalance | **Performance** tab: equity curves, drawdown, monthly-returns heatmap, metrics | SPY buy & hold matches SPY within ~0.1%/yr |
| 4 | **Risk & portfolio construction** | 3 (engine) | `risk.py`, `portfolio.py` | Variants table now adds risk parity / min-var / HRP, standby swaps, yearly universe refresh | **Portfolio** tab (weights over time, trades log), **Risk** tab (rolling vol, VaR/CVaR with breaches, risk contribution, with-vs-without-rebalancing slider), **Frontiers** tab (EF1, EF2) | Caps respected every day; random-portfolio percentile shown |
| 5 | **Triggers** | 4 | `backtest.py` | Trigger event log (date, trigger, action) | Trigger markers on equity curve; "+ triggers" variant | Each trigger fires on known dates (e.g. Mar 2020) |
| 6 | **Option pricer** | 1 (prices, rates, VIX, DoltHub) | `options.py` | `uv run options.py` → sample prices & Greeks, put-call parity check, model-vs-DoltHub error table | **Hedging** tab (part 1): fitted vs real volatility smile, model error over time | Parity holds; errors reported |
| 7 | **Hedging** | 5 + 6 | `hedging.py` | Hedge log: puts bought/rolled/monetised, premium budget used | **Hedging** tab (part 2): open puts, cost vs payoff, Greeks, spot × vol heatmap; "full strategy" variant on Performance | Budget never exceeded; hedged vs unhedged compared |
| 8 | **Stress engine** | 7 (full strategy runs through it) | `stress.py` | `uv run stress.py` → preset scenarios summary (max DD, recovery, hedge P&L) | **Stress** tab: scenario picker + builder, fan chart, hedged vs unhedged, events during stress | Each preset runs through the same backtest |
| 9 | **Validation** | 8 | `backtest.py` | Walk-forward report: chosen settings per window, out-of-sample metrics | Out-of-sample curve on Performance, parameter-stability chart, sensitivity heatmaps | Final README write-up |

Phase 6 only needs Phase 1, so it can be built alongside 4–5 if wanted; it joins the main line in Phase 7.

### Done: stock call overwrite (branch `stock-call-overwrite`, 2026-12-01 to 12-02; tested and not promoted, see the verdict below)
New strategy "Hedged: long-dated puts + call overwrite", added beside the others; promote only if it wins walk-forward.
- Base unchanged (long-dated SPY puts). On each 2nd-Friday rebalance, for every holding at ≥ 7% weight: sell ~1-month
  ~0.25-delta calls on 50% of its shares (whole contracts), buy a cap call ~10% above the short strike (call spread =
  the gamma hedge). Credit goes to the hedge reserve and counts against the 3% budget as a net cost.
- Pin rule: buy the spread back if spot is within 2% of the short strike with ≤ 10 days left. Rally through the strike:
  close at the next roll, no roll up-and-out. A trim below the covered shares buys the extra calls back the same day.
- Report: net credit / yr, payout on the calls, short gamma in the last 10 days, CAGR / Sharpe / max DD / hedge P&L vs
  long-dated puts. Pass bar (re-based 2026-12-02 on the new pricer): hedge P&L better than −1.09 %/yr and CAGR
  ≥ 14.14 % with max DD no worse than −21.3 %. Because of trigger-timing noise (below), also require it to win the
  walk-forward, not just the 2018 single run.
- Steps: (1) download calls (`uv run options.py --calls`, data/chains/calls/, every month, SPY + held names, all
  listed expiries) — done in code, user runs it; (2) fit a call smile (today calls reuse the put smile); (3) short-call
  legs in hedging.py; (4) strategy + dashboard; (5) walk-forward.
- Step 1 done 2026-12-02: 1,722 call files, 82 months (Aug 2024 has no SPY day), 12 empty files are DoltHub gaps
  or ATVI after delisting; one 10-name batch hit the 1,000-row cap and was refetched (batches are now 5 names).
- Step 2 done 2026-12-02: call wing in the smile (above spot: skew_up / curv_up, medians of per-smile fits on calls
  0.98–1.30; put side and ATM model unchanged). Fit: index skew_up 0.92 curv_up 6.7 (82 smiles), stock 0.43 / 3.6
  (1,625). Median call price error, before -> after: SPY 103–107% −40% -> −2%, 107–115% −98% -> +31% (+0.7 vol pt);
  stocks 103–107% +13% -> +9%, 107–115% +11% -> +13%, >115% −51% -> 0%. Stock calls stay ~4 vol pts off in
  absolute terms: that is the ATM level (fitted on quarterly puts only), not the wing. Changes every strategy that
  sells calls (collar variant, regime puts' collar, sandbox call legs); put-only strategies are unchanged.
- Stock ATM fix 2026-12-02 (before step 3): stock ATM = premium × GARCH^power × VIX^vix_power (1.175 / 0.70 / 0.32),
  fitted on stock put AND call smiles (calls monthly, puts quarterly); the clipped VIX/GARCH_SPY ratio is now index
  only. Below stock_min_smiles (300) a walk-forward month uses the config defaults (= full-sample fit). Chosen on
  out-of-sample signed ATM error by VIX regime (expanding monthly fit), vol pts, model − real:
  old +1.0 / +0.1 / −6.4 at VIX <15 / 15–25 / >25 -> new −0.6 / −1.0 / −0.7; median |error| 4.2 -> 3.7; worst
  month −25 -> −14. Rejected: per-name correction (name explains 16% of the error, date 48%), beta × VIX + idio
  (similar error, more code). Stock calls, median price error (all smiles, in-sample): 103–107% +9% -> +4%,
  107–115% +13% -> +2%. Known: stocks too cheap in 2026 (−9 vol pts on puts, −4 on calls; old model −7 / −1);
  stock put error tables look worse than before because the old model was fitted on exactly those 27 quarterly
  put dates. Reprices every strategy's single-stock put spreads; SPY unchanged.
- 2026 check 2026-12-02: the −6 vol pt 2026 bias was (a) earnings: options spanning reporting season (Jan/Apr/Jul/Oct
  decisions) priced ~4 pts dearer, and the model had no earnings term; puts were only sampled in those months, which
  is why "puts" looked cheap; (b) single names trading above GARCH in 2026 (real/GARCH ATM 1.11 vs 1.02 in 2025;
  MU, AMD, AVGO, NEM, PLTR). Fix: stock ATM = e^drift × √(diff² + p·jump_k·J²·365/days); p = share of the
  reporting season (15th of Jan/Apr/Jul/Oct to 15th of next month) inside the option's life (calendar proxy, no
  earnings dates); J = RMS of the name's largest daily move in each of its last 8 seasons (own history, causal);
  drift = median log error of the fit over its last 3 months of smiles. Fit (2026-12-02): premium 1.26, power 0.70,
  vix_power 0.40, jump_k 0.70, drift +0.105. Out of sample through load_fit(asof) month by month: median |error|
  3.7 -> 3.2 vol pts; bias −0.03 overall, puts −0.1, calls 0.0, earnings months −0.3, other +0.2, VIX buckets
  within ±0.3, every year within ±0.9 (2026 −6.2 -> +0.1); worst month −6. Report and Hedging tab now show
  out-of-sample errors (options.errors_asof: each date priced with its month_fit), because one fit for every date
  applies today's drift (+0.105) to 2020 too. Out-of-sample stock calls, median price error (|error|): 100–103%
  −2% (14%), 103–107% −3% (23%), 107–115% −10% (40%); stock puts within ±2.4% in every moneyness band. SPY calls
  out of sample are still −27% at 103–107%: the call wing needs 10 call smiles before it replaces the put side, so
  2020's first months price SPY calls with the put smile. Rejected: a single market-wide jump
  (2026 still −5.3), per-name level correction (name explains only 16%). Hedging tab now shows the saved fit.
- SPY call wing fix 2026-12-02: the wing is now linear in VIX (skew_up, curv_up = a + b·VIX, VIX clipped to
  wing_vix_clip 10–60%, least squares over call smiles from 10; fewer: config defaults = full 2020–26 fit). Why:
  SPY's real wing at 105% / 110% correlates −0.70 / −0.82 with VIX (OTM calls cheapen vs ATM in fear), and before
  10 call smiles the put side was used (SPY calls −89%). Out of sample, median price error (|error|):
  SPY 103–107% −26.5% -> −3.5% (28%), 107–115% −58% -> −15% (45%), vol error < 0.5 pt in every band;
  stocks 103–107% −3% -> +1% (23%), 107–115% −10% -> +9% (39%), >115% −23% -> +40% (pennies; not traded).
  Alternatives tested on SPY: trailing 3/6/12-month medians (−15 to −18%).
- Backtests rerun 2026-12-02, old pricer (main) vs new (this branch), same data, 2018 start:
  | Strategy | CAGR | Max DD | Hedge P&L/yr |
  | Hedged: fixed puts | 13.81 -> 13.83 | −20.20 -> −20.81 | −1.61 -> −1.60 |
  | + delta hedge | 12.16 -> 12.14 | −19.31 -> −19.13 | −3.38 -> −3.38 |
  | + gamma scalp | 13.24 -> 13.16 | −24.37 -> −24.26 | −1.87 -> −1.85 |
  | regime puts | 13.91 -> 13.91 | −22.67 -> −22.95 | −1.87 -> −1.69 |
  | long-dated puts | 15.07 -> 14.14 | −19.81 -> −21.33 | −0.84 -> −1.09 |
  | diagonal puts | 13.54 -> 14.31 | −27.48 -> −28.12 | −1.63 -> −0.92 |
  | Collar (comparison) | 12.2 -> 12.1 | −19.6 -> −19.7 | −3.4 -> −3.0 |
  Unhedged strategies unchanged. Long-dated puts: the whole −0.9 pt CAGR comes from the call wing pricing its
  in-the-money 6-month puts (after a >10% fall) 2–4% lower; with the wing off it is 15.04%. Against 590 real ITM SPY
  put quotes both are 2–5% too cheap (American early exercise), the wing slightly less so (−3.9% vs −5.5% at
  102–105%), same at VIX > 30 (−1.2% vs −1.3%): the new price is the better one. Mechanism: the lower marks fired
  the 3-day −5% trigger on 2020-03-09 instead of 03-12, then de-risk / re-entry days differ (Mar 2020, Aug–Oct
  2022) and the NAV gap compounds to −6.7% by 2026. So single-run CAGRs carry ~±1 pt of trigger-timing noise;
  rank strategies on the walk-forward.
- Walk-forward and stress rerun by the user on the new pricer 2026-12-02 (the grid is the fixed-puts strategy; long-
  dated puts are not in it). Out of sample 2021–Nov 2026: CAGR 15.35% -> 16.46%, Sharpe 0.89 -> 0.99, max DD
  −15.2% -> −16.0%, Calmar 1.03; hindsight best 17.05% -> 17.11%; config defaults 15.65%; SPY 13.18%. Picks: risk
  parity, 126d, DD −10%, puts 100% every year; base strike 90% for 2021–22, 95% from 2023 (one 0.10% switch
  cost). Sensitivity is flat except the optimiser (risk parity 0.66 Calmar vs HRP 0.56). Stress presets: hedged
  beats unhedged on max drawdown in 82% of 22 runs (was 17 of 22, 77%).
- Step 3 done 2026-12-02: hedging.py layer "overwrite" ([hedging] overwrite_*; off by default) and strategy
  "Hedged: long-dated puts + call overwrite" (overwrite_ratio 0.5). Short call = next-monthly call nearest 0.25
  delta (median strike 105%), cap call 10% above; buy-back at the roll, on pin risk (≤10 days, within 2% of the
  short strike) and when a trim leaves fewer shares than covered; skipped when bid-ask eats the credit. Bid-ask
  12% of premium per side (overwrite_half_spread), not the book's 3%: the overwritten names' real 102–110% calls
  have a median half-spread of 15.4% (PEP 29%, JNJ 21%, WMT 12%; all names 7.7%), so 12% is generous.
  Result (2018 start, single run; long-dated puts = 14.14% / 0.796 / −21.33% / −1.09%):
  | Variant | CAGR | Sharpe | Max DD | Hedge P&L/yr | Overwrite credit / buyback / net per yr |
  | 0.25 delta, pin rule (as built) | 14.06% | 0.801 | −20.97% | −1.89% | 0.98 / 1.47 / −0.50% |
  | 0.25 delta, no pin buyback | 13.46% | 0.769 | −20.87% | −2.10% | 0.98 / 1.62 / −0.66% |
  | 0.15 delta | 15.04% | 0.855 | −20.95% | −0.94% | 0.75 / 0.79 / −0.05% |
  | 0.15 delta, no pin | 14.84% | 0.841 | −20.93% | −1.04% | 0.75 / 0.76 / −0.02% |
  | 0.15 delta, no pin, 25% of shares | 14.45% | 0.815 | −21.05% | −1.15% | 0.32 / 0.32 / 0.00% |
  Verdict: the overwrite layer itself never makes money (best −0.02%/yr): premium in ≈ rally payouts + bid-ask.
  Risk parity's 7%+ names are low-vol defensives (WMT, T, PEP, PM, BRK.B, AEP, JNJ) with thin premiums and wide
  spreads; 2024–26 rallies (WMT) cost −$32k / −$18k / −$27k. The 0.15-delta run's higher CAGR comes with ~0 layer
  P&L, so it is trigger-timing noise, not the calls. Not promoted. Budget note: max budget used reads 3.10%
  because credits that funded puts drop out of the rolling 12-month window while the puts stay in it; no single
  purchase exceeded the room it had.
- Can stock choice, spreads or rallies be fixed? Checked on REAL quotes 2026-12-02 (no model): every held name each
  month 2020–26, sell the ~105% call at the bid and buy the ~115% at the ask (expiry nearest 35 days), hold to
  expiry. 1,549 stock trades: −71 bps of the stock price per trade at real fills, −35 bps even at mid (SE 7): the
  calls were underpriced vs what they paid out, so cheaper execution cannot rescue it. Negative in every quartile
  of GARCH vol, IV − RV, IV / RV, 3-month return, bid-ask, every VIX band and every year (2023 at mid: +12, the
  only positive); 8 of 61 names positive (energy, GOOG). 110/120 spreads: −62 / −27 bps. SPY 105/115: +3 bps
  (SE 9, n 79), 110/120: +0.3 (SE 2): zero within noise. Verdict: there is no call premium to harvest in these
  names in 2020–26 (a strong bull market for single stocks); the premium worth selling is on SPY puts, the
  side we buy. Call overwrite moved to hedging.VARIANTS ("Call overwrite"), off the dashboard strategy list.
- Data limits: DoltHub from Jan 2020 only (2018–19 modelled), ~11 strikes per expiry, many names list monthly expiries
  only; no earnings dates; real stock calls are American (early assignment before ex-dividend), the pricer is European.

## 14. Pitfalls checklist

- Survivorship → point-in-time membership; log missing delisted prices.
- Lookahead → selection, sectors, covariance/frontier windows, stress betas, fills all use data ≤ t.
- Overfitting → small grids, walk-forward, parameter-stability check.
- Covariance noise → Ledoit-Wolf + winsorised returns.
- Option-model optimism → labelled, documented.
- Dividends → q in option pricing.
- Reserve drag → T-bill interest credited.
- Reproducibility → seeds, frozen universe files, parquet snapshots; download once and cache.

## 15. Data source findings (checked 2026-11-24)

| Need | Source | Status |
|---|---|---|
| Point-in-time S&P 500 membership | `fja05680/sp500` — `S&P 500 Historical Components & Changes (Updated).csv` | ✅ 1996-01-02 → 2026-08-18, 487–507 names/day, repo updated Sept 2026. Uses tickers **as of each date** (e.g. `FB` in 2018). 694 unique names since 2018, 189 have left the index. |
| Prices, live names + ETFs + vol indices | Yahoo (yfinance / chart API) | ✅ `^VIX`, `^VXN`, `^VXD`, `^VIX3M`, XLC (from 2018-06), XLRE (from 2015-10), IYZ. ❌ `^RVX` and single-stock vol indices (`^VXAPL` etc.). |
| Prices, delisted / acquired names | Yahoo | ❌ Removed tickers return no data (XLNX, CELG, RHT, TWTR, ATVI, SIVB…). ~15% of 2018+ members missing in a partial scan. |
| Prices, delisted / acquired names | **Tiingo EOD** (free account + API key, user creates) | ✅ Has ending dates for delisted names (XLNX → 2022-02-14, CELG → 2019-11-22…). 147 of 189 index leavers found directly; most of the rest are **ticker renames** (FB→META, ANTM→ELV, ABC→COR, BLL→BALL, PKI→RVTY, COG→CTRA…). True gaps: failed banks (SIVB, FRC) and merger splits (DWDP, UTX). Check free-tier symbol/request limits. |
| Risk-free rate | FRED `DGS3MO` CSV endpoint | ✅ no key needed |
| Historical option chains | **DoltHub `post-no-preference/options`** (free, no key; SQL API or `dolt clone`, ~9 GB) | ✅ bid, ask, IV, Greeks for US equity options. ❌ Nothing for 2018. Starts ~Feb 2019, weekly at first, later Mon/Wed/Fri only. **Sparse:** for AAPL, ~10 strikes × 3 expiries per day. Good for calibration and validation, too thin to trade every strike from. The public API times out on big queries, so clone it locally. |
| Historical option chains (paid) | OptionMetrics (often free to students via a university's WRDS), Cboe DataShop, ORATS, ThetaData, Polygon | Later upgrade; prices not checked |
| Earnings dates (history) | DoltHub `post-no-preference/earnings` → `earnings_calendar` | ✅ partly: AAPL from 2020-01; 2018–2019 still missing |
| Earnings dates (history, other) | yfinance `get_earnings_dates` / SEC EDGAR 8-K Item 2.02 filing dates / Alpha Vantage `EARNINGS` | ⚠️ Not verified (yfinance rate-limited during check). EDGAR is free but requires a User-Agent with contact info. Fallback: drop the earnings trigger. |
| GICS reclassifications | S&P/MSCI notices | ⚠️ Dates confirmed: **2018-09-24** (Communication Services; GOOGL, META/FB, TWTR from IT; NFLX, DIS, CMCSA… from Discretionary; EBAY IT→Discretionary) and **2023-03-20** (14 S&P names: 8 IT→Financials incl. V, MA, PYPL, FI, FIS; 3 IT→Industrials incl. ADP; TGT, DG, DLTR Discretionary→Staples). Full name lists to be built from the official S&P/MSCI PDFs. |

### Consequences for Phase 1
1. **Price source:** Tiingo as the primary source for stocks (covers delisted names); Yahoo for indices, VIX family, ETFs. Cache everything to parquet once.
2. **Ticker map:** `data/ticker_map.csv` (index-file ticker → price-source ticker / Tiingo permaTicker, valid date range). Needed for renames **and recycled tickers** — `FB` is now an ETF and `SBNY` an OTC listing, so ticker alone is unsafe.
3. **Unpriceable names** (failed banks etc.): excluded from selection on the date they lack data, logged; a held name that stops trading is closed at its last price (SIVB/FRC ≈ total loss — model as such if held).
4. **Rate limits:** Yahoo throttles bulk `yfinance` calls; download in small batches with delays, never in the dashboard at run time.
5. **Earnings trigger** stays optional until an earnings-date source is verified.

## 16. Default parameters (`config.toml`)

Every value below lives in one `config.toml` (read with stdlib `tomllib`). Dashboard sliders override it; walk-forward searches a subset of it.

### Execution & costs
| Key | Default | Note |
|---|---|---|
| Decision / fill | Decide on close *t*, fill at close *t+1* | No lookahead |
| Shares | Fractional | Keeps weights exact at $1M scale |
| Option contracts | Whole contracts (×100), rounded **down** | If a stock rounds to 0 contracts (high price, small weight) → skip, rely on index puts |
| Stock commission | $0 | |
| Stock slippage | 5 bps; 10 bps when VIX > 30 | |
| Option commission | $0.65 / contract | |
| Option half-spread | 3% of premium (min $0.05); 6% when VIX > 30 | |
| Min trade | Skip weight changes < 0.5% | Avoids dust trades |
| Calendar | Trading days = SPY trading days in the price data | No extra dependency |
| Holiday rules | Rebalance day is a holiday → previous trading day. Expiry Friday is a holiday → Thursday | |

### Universe & scores
| Key | Default |
|---|---|
| Eligibility | Index member on date, ≥ 3y price history, price > $10, top 300 by 60-day avg dollar volume |
| Sector quotas | ~9 per sector; unused slots redistributed to the largest sectors |
| Stock score (core 10, standbys, rotation) | 12-1 momentum ÷ 252-day volatility, ranked as a percentile within the universe |
| Clustering window | 252 days before the selection date |

### Portfolio construction
| Key | Default | Note |
|---|---|---|
| Main optimiser | **Risk parity** (equal risk contribution), Ledoit-Wolf covariance | Return tilt comes from *which* names are held (score), weights from risk |
| Comparison optimisers | Equal weight, inverse vol, min variance, HRP | |
| Target holdings | **20** (range 10–50) | Grows from 10 by adding ≤ 2 top-scoring standbys per month |
| Standby swap | Standby percentile ≥ holding's + 20 points; max 3 swaps / month | |
| Turnover cap | 20% one-way monthly; 40% on emergency rebalances | Swaps count; index exits, adds, cap trims exempt |

### Hedging
| Key | Default |
|---|---|
| At-risk score | Average of z-scores vs the 100-name universe: 252d beta, 20d/252d vol ratio, share of portfolio VaR, % below 50DMA (+1 if earnings in window) |
| Base index put (SPY) | 10% OTM, ~35 DTE monthly, always on, 100% of beta-adjusted equity exposure |
| Trigger top-up (SPY) | 95/90 put spread, expiry after next, 50% of beta-adjusted equity exposure |
| Single-stock hedge | Weight ≥ 7% and at-risk score ≥ 0.25 (was 1.0, see §6 As built); 95/85 put spread ~35 DTE on the full position; ≤ 1% of total value per rolling 12m |
| Roll | At 7 DTE into next monthly |
| Monetise | Long put > 10% ITM → sell, rebuy a new put at the layer's moneyness (locks in gains) |
| Budget | Rolling 12-month premium ≤ 3% of total value, all layers; over budget → drop top-ups, then single-stock, base layer last |

### Triggers & de-risking
| Key | Default |
|---|---|
| Thresholds | As in §5 |
| De-risk size | Move 20% of equity to cash on the drawdown trigger |
| Re-entry | At a monthly rebalance when no trigger is active and VIX < 25; in two halves over two months |
| Cooldown | 5 trading days per trigger level |

### Volatility & option inputs
| Key | Default |
|---|---|
| ATM IV | `premium × base^power`, base = `GARCH_i × clip(VIX / GARCH_SPY, 0.8, 2.0)`; fitted per bucket (index 0.86 / 1.0, stock 0.65 / 0.7) |
| GARCH fit | GARCH(1,1) on last ~1000 days, refit monthly; daily forecasts with that month's parameters |
| Skew | `IV(K) = ATM − skew·x + curv·x²`, x = ln(K/S) × (35/days)^0.3, in vol units: index 0.9 / 0.3, stock 0.19 / 1.6 (2020–26 DoltHub fit, OTM puts); refitted by `uv run options.py` |
| Dividend yield q | Trailing 12-month dividends ÷ price |
| Risk-free | FRED `DGS3MO`, daily |

### Lookbacks
| Use | Window |
|---|---|
| Realised vol (risk, triggers) | 20d and 252d; EWMA λ = 0.94 for daily risk |
| Covariance | 126d (was 252d until 2026-11-28, see Phase 9), Ledoit-Wolf, returns winsorised at 1%/99% |
| Momentum | 12-1 (252d skipping last 21d) |
| Beta | 252d vs SPY |
| Stress factor betas | 504d ending before stress start |
| VaR / CVaR | 252d historical + parametric, 95% and 99% |

### Simulation sizes
| Key | Default |
|---|---|
| Monte Carlo stress paths | 500 (dashboard preview 20: ~4 s a path) |
| Random portfolios (EF2) | 2,000 |
| Seed | 42 |
| Walk-forward grid | ≤ 48 combinations |
| Benchmark | SPY total return |
