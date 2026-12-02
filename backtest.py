"""Phase 3 — daily backtest engine and metrics (PLAN.md §4, §8). Phase 5 — triggers (PLAN.md §5). Phase 7 — the
"Hedged: fixed puts" variant: triggers + the hedge book from hedging.py.

    uv run backtest.py   # metrics table for every variant, caps check, trigger event log and its Mar 2020 check

One engine, many variants: a variant is just a schedule {fill date: target weights}. Weights are on total
value; whatever they leave over is cash (the hedge reserve), which earns the 3M T-bill rate.
Decide at close t, fill at close t+1.
"""
import sys
import threading
from contextlib import contextmanager

import numpy as np
import pandas as pd

import cache
import data
import hedging
import portfolio
import universe

CAP, COSTS, TRIG = data.CFG["capital"], data.CFG["costs"], data.CFG["triggers"]
# The hedged strategies: the fixed-puts strategy, the same with a SPY overlay, and regime puts ([hedging] overrides on top of the
# run's own). Each runs through full_run and shows up in every dashboard tab.
FULL_STRATEGIES = {"Hedged: fixed puts": {}, "Hedged: fixed puts + delta hedge": {"overlay": "delta"},
                   "Hedged: fixed puts + gamma scalp": {"overlay": "gamma"}, "Hedged: regime puts": {"regime": True},
                   # cheaper insurance: a 6-month put held ~3 months; the same with a monthly 85% put sold against it
                   "Hedged: long-dated puts": {"base_legs": [[1, "put", 0.90, 6, 1.0]]},
                   "Hedged: diagonal puts": {"base_legs": [[1, "put", 0.90, 6, 1.0], [-1, "put", 0.85, 1, 1.0]]},
                   # long-dated puts, partly paid for by selling capped calls on the 7%+ holdings; it lost money
                   # in every test (PLAN.md) but stays on the dashboard for comparison, at the user's request
                   "Hedged: long-dated puts + call overwrite": {"base_legs": [[1, "put", 0.90, 6, 1.0]],
                                                                "overwrite_ratio": 0.5}}
SANDBOX = "Hedged: sandbox"  # the Options Sandbox's saved legs (hedge override sandbox_legs); runs only when set
ALL_STRATEGIES = FULL_STRATEGIES | {SANDBOX: {"use_sandbox": True}}


_SETTINGS_LOCK = threading.RLock()


@contextmanager
def portfolio_settings(over):
    """[portfolio] overrides (dashboard Settings: optimiser, caps, min weight, turnover, cov window) for the code
    inside. portfolio.P is module-wide, so it is set and restored around a run, and runs take turns: Streamlit keeps
    a superseded run computing in its own thread, which would otherwise restore its settings mid-way through the
    new run (seen: a 10% cap run came out at 15%). Re-entrant: variants() calls full_run() inside it.
    shortcut: code that reads P without this (dashboard text) may see another run's values for a moment."""
    with _SETTINGS_LOCK:
        old = dict(portfolio.P)
        portfolio.P.update(over or {})
        try:
            yield
        finally:
            portfolio.P.clear()
            portfolio.P.update(old)


# ---------- inputs ----------

def prices(tickers, start, end):
    """adj_close per index ticker on SPY trading days in [start, end]. NaN where a name has no row (not filled)."""
    days = data.load_prices("SPY").index
    days = days[(days >= start) & (days <= end)]
    frames = universe.load_frames(list(tickers))
    return pd.DataFrame({t: f["adj_close"] for t, f in frames.items()}).reindex(days)


def rf_daily(days, shift=None):
    """Cash return earned from the previous trading day to each day: DGS3MO (percent, known the day before),
    act/360 like T-bills. First day 0. shift (stress.py): percentage points added per day, floored at 0."""
    rf = data.risk_free()
    rf = rf.reindex(rf.index.union(days)).ffill().reindex(days)
    if shift is not None:
        rf = (rf + shift.reindex(days, fill_value=0.0)).clip(lower=0.0)
    rf = rf / 100
    gap = days.to_series().diff().dt.days
    return (rf.shift() * gap / 360).fillna(0.0)


def vix_on(days):
    v = data.load_prices("^VIX")["close"]
    return v.reindex(v.index.union(days)).ffill().reindex(days)


def rebalance_dates(days):
    """Decision days: 2nd Friday of each month, or the trading day before it when that Friday is a holiday."""
    fridays = pd.date_range(days[0], days[-1], freq="WOM-2FRI")
    return pd.DatetimeIndex([days[days <= f][-1] for f in fridays])


def next_day(days, d):
    i = days.get_loc(d) + 1
    return days[i] if i < len(days) else None


# ---------- engine ----------

def run(px, targets, rf, vix, capital=None, adjust=None, hedge=None, state=None):
    """Daily loop. px: prices (ffilled, no NaN in held names), targets: {fill date: Series of weights}.
    adjust(d, target or None, current weights, total value) -> (weights or None, names that must trade) runs every day when
    given: turnover limits, reserve reset and cap trims live there; names it returns skip the min_trade filter.
    hedge = (mark(d) -> (cash, book value), trade(d, cash, stock values, rebalance) -> (cash, book value)): an options
    book (hedging.keeper) marked before the stock trades and traded after them; its value counts in total and nav.
    state (stress.py): a dict that gets the end positions (shares, avg_cost, cash); if it already holds them the run
    starts from them instead of from cash.
    -> (nav Series, cash Series, trades DataFrame). Fractional shares; slippage on traded notional."""
    capital = capital or CAP["total"]
    shares, cash = pd.Series(0.0, index=px.columns), float(capital)
    avg_cost = pd.Series(np.nan, index=px.columns)  # average buy price per share of the current position
    if state and "shares" in state:
        shares = state["shares"].reindex(px.columns, fill_value=0.0)
        avg_cost, cash = state["avg_cost"].reindex(px.columns), state["cash"]
    nav, cash_hist, trades, book = [], [], [], 0.0
    for d, p in px.iterrows():
        cash *= 1 + rf[d]
        target, force, rebalance = targets.get(d), (), d in targets
        if hedge is not None:
            flow, book = hedge[0](d)
            cash += flow
        if adjust is not None:
            total = cash + (shares * p).sum() + book
            target, force = adjust(d, target, (shares * p / total)[shares != 0], total)
        if target is not None:
            total = cash + (shares * p).sum() + book
            w = target.reindex(px.columns, fill_value=0.0)
            change = w - shares * p / total
            keep = (change.abs() >= COSTS["min_trade"]) | ((w == 0) & (shares != 0)) | change.index.isin(list(force))
            change = change.where(keep, 0.0).fillna(0.0)  # NaN = no price yet (listed later): no trade
            notional = change * total
            bps = COSTS["slippage_bps_stress"] if vix[d] > COSTS["stress_vix"] else COSTS["slippage_bps"]
            cost = notional.abs() * bps / 1e4
            bought = (notional / p).where(notional != 0, 0.0)
            for t in notional.index[notional != 0]:
                sell = bought[t] < 0
                trades.append({"date": d, "ticker": t, "side": "Sell" if sell else "Buy", "shares": abs(bought[t]),
                               "price": p[t], "notional": abs(notional[t]), "cost": cost[t],
                               "cost_per_share": cost[t] / abs(bought[t]), "avg_cost": avg_cost[t],
                               "return": p[t] / avg_cost[t] - 1 if sell else np.nan})
            buys = bought > 0
            avg_cost[buys] = ((shares * avg_cost.fillna(0) + bought * p) / (shares + bought))[buys]
            shares += bought
            avg_cost[shares.abs() < 1e-9] = np.nan  # position closed: next buy starts a new basis
            cash -= notional.sum() + cost.sum()
        if hedge is not None:
            flow, book = hedge[1](d, cash, shares * p, rebalance)
            cash += flow
        nav.append(cash + (shares * p).sum() + book)
        cash_hist.append(cash)
    if state is not None:
        state.update(shares=shares.copy(), avg_cost=avg_cost.copy(), cash=cash)
    cols = ["date", "ticker", "side", "shares", "price", "notional", "cost", "cost_per_share", "avg_cost", "return"]
    return pd.Series(nav, index=px.index), pd.Series(cash_hist, index=px.index), pd.DataFrame(trades, columns=cols)


# ---------- metrics ----------

def drawdown(nav):
    return nav / nav.cummax() - 1


def drawdown_episodes(nav, n=5):
    """The n deepest falls below a previous peak: peak, trough, recovered (first day back at the peak, NaT if not
    yet), depth, trading days from peak to trough and from trough to recovery (NaN if not yet)."""
    dd = drawdown(nav)
    under = dd < 0
    rows = []
    for _, g in dd[under].groupby((~under).cumsum()[under]):
        i0, it, i1 = nav.index.get_loc(g.index[0]), nav.index.get_loc(g.idxmin()), nav.index.get_loc(g.index[-1]) + 1
        rec = nav.index[i1] if i1 < len(nav) else pd.NaT
        rows.append({"peak": nav.index[i0 - 1], "trough": g.idxmin(), "recovered": rec, "depth": g.min(),
                     "days down": it - (i0 - 1), "days to recover": i1 - it if i1 < len(nav) else np.nan})
    cols = ["peak", "trough", "recovered", "depth", "days down", "days to recover"]
    return pd.DataFrame(rows, columns=cols).nsmallest(n, "depth").reset_index(drop=True)


def trigger_spans(flog, days, derisk):
    """Replay a trigger log (fill dates) on days -> DataFrame: tight (the tight caps were on: from a VIX or vol onset
    to the next "calm again") and derisked (share of the stock sleeve held in cash: a drawdown fire sets it to derisk,
    each re-entry takes off half of derisk)."""
    tight, out, level = pd.Series(np.nan, index=days), pd.Series(np.nan, index=days), 0.0
    for e in flog:
        if e["level"] != "Portfolio" or e["fill"] not in days:
            continue
        if e["action"] == "tighten caps":
            tight[e["fill"]] = 1.0
        elif e["trigger"] == "calm again":
            tight[e["fill"]] = 0.0
        if e["trigger"].startswith("drawdown"):
            level = derisk
        elif e["trigger"] == "re-entry":
            level = max(0.0, level - derisk / 2)
        else:
            continue
        out[e["fill"]] = level
    return pd.DataFrame({"tight": tight.ffill().fillna(0.0) > 0, "derisked": out.ffill().fillna(0.0)})


def trade_reasons(trades, names, flog, monthly):
    """Why each stock trade happened: a name change from the name log (names: records with date, ticker, reason), else
    the portfolio trigger that filled that day (flog: trigger log records), the monthly rebalance (monthly: its fill
    days), or a daily cap trim."""
    nm = {(e["date"], e["ticker"]): e["reason"] for e in names}
    trig = {}
    for e in flog:
        if e["level"] == "Portfolio":
            trig.setdefault(e["fill"], f"{e['trigger']}: {e['action']}")
    return [nm.get((d, x)) or trig.get(d) or ("monthly rebalance" if d in monthly else "cap trim")
            for d, x in zip(trades["date"], trades["ticker"])]


def monthly_returns(nav):
    """Month-end to month-end; the first month runs from the first day."""
    m = nav.resample("ME").last()
    return m / m.shift(fill_value=nav.iloc[0]) - 1


def metrics(nav, rf, bench_ret, trades=None):
    """Headline numbers. Returns over cash (rf) for Sharpe/Sortino; bench_ret = SPY daily returns for beta."""
    r = nav.pct_change().dropna()
    ex = r - rf[r.index]
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / years) - 1
    dd = drawdown(nav)
    under = (dd < 0).astype(int)
    spells = under.groupby((under == 0).cumsum()).sum()  # trading days in each stretch below the peak
    b = bench_ret[r.index]
    later = trades[trades["date"] > nav.index[0]] if trades is not None else pd.DataFrame(columns=["notional"])
    turnover = later["notional"].abs().sum() / 2 / nav.mean() / years  # one-way, initial purchase excluded
    with np.errstate(divide="ignore", invalid="ignore"):  # flat series (no vol / drawdown) -> inf or NaN, quietly
        return {
            "CAGR": cagr,
            "Volatility": r.std() * np.sqrt(252),
            "Sharpe": ex.mean() / r.std() * np.sqrt(252),
            "Sortino": ex.mean() / np.sqrt((ex.clip(upper=0) ** 2).mean()) * np.sqrt(252),
            "Max drawdown": dd.min(),
            "Longest drawdown (days)": int(spells.max()),
            "Calmar": cagr / -dd.min(),
            "Beta": r.cov(b) / b.var(),
            "Turnover / yr": turnover,
            "Costs paid": 0.0 if trades is None else trades["cost"].sum(),
            "Positive months": (monthly_returns(nav) > 0).mean(),
            "Final value": nav.iloc[-1],
        }


def spy_from_dividends(days):
    """SPY total return rebuilt from close + cash dividends (independent of Yahoo's adj_close), indexed to days."""
    f = data.load_prices("SPY")
    tr = ((f["close"] + f["dividends"]) / f["close"].shift()).fillna(1.0).cumprod()
    return tr.reindex(days)


# ---------- variants ----------

def equal_weight(names, last_real, d, invest):
    """Equal weight over names still trading on fill day d; a name absent from the result is sold at its last price."""
    alive = [t for t in names if last_real[t] >= d]
    return pd.Series(invest / len(alive), index=alive)


def name_path(start, build=False, rebuild=False, verbose=False):
    """Monthly holdings shared by every optimiser: exits (left the index / stopped trading), then up to
    max_swaps standby swaps, then up to adds_per_month adds until target_holdings. Each year's universe keeps
    the holdings on its selection date, so years run in order. build=False only reads the frozen files.
    -> (unis {asof: table}, path {fill day: (decision day, holdings)}, log DataFrame)."""
    sel = universe.selection_dates(start)
    all_days = data.load_prices("SPY").index
    days = all_days[all_days >= sel[0]]
    decisions = rebalance_dates(days)
    m = data.membership()
    unis, path, log, holdings = {}, {}, [], []
    for i, asof in enumerate(sel):
        uni = (universe.year_universe(start, asof, holdings, i == 0, rebuild, verbose) if build
               else universe.frozen(start, asof, holdings))
        unis[asof] = uni
        names = uni["ticker"].tolist()
        raw = prices(names, asof - pd.DateOffset(years=2), days[-1])
        last_real = raw.apply(pd.Series.last_valid_index)
        if i == 0:
            holdings = uni.loc[uni["role"] == "core", "ticker"].tolist()
            path[days[0]] = (all_days[all_days < asof][-1], holdings)  # universe used prices before asof
            log += [{"date": days[0], "ticker": t, "action": "Buy", "reason": "core 10"} for t in holdings]
        end = sel[i + 1] if i + 1 < len(sel) else days[-1] + pd.Timedelta(days=1)
        for d in decisions[(decisions >= asof) & (decisions < end)]:
            fill = next_day(days, d)
            if fill is None or fill <= days[0]:
                continue
            members = set(m.loc[m["date"] == m.loc[m["date"] <= d, "date"].max(), "ticker"])
            alive = {t for t in names if last_real[t] >= fill}
            exits = {t: "left the index" if t not in members else "stopped trading"
                     for t in holdings if t not in members or t not in alive}
            kept = [t for t in holdings if t not in exits]
            holdings, swaps, adds = portfolio.step(kept, portfolio.scores(raw, d), sorted(members & alive))
            log += [{"date": fill, "ticker": t, "action": "Sell", "reason": r} for t, r in exits.items()]
            log += [{"date": fill, "ticker": o, "action": "Sell", "reason": f"swapped for {n}"} for o, n in swaps]
            log += [{"date": fill, "ticker": n, "action": "Buy", "reason": f"swapped in for {o}"} for o, n in swaps]
            log += [{"date": fill, "ticker": t, "action": "Buy", "reason": "added (growing to target)"} for t in adds]
            path[fill] = (d, holdings)
    return unis, path, pd.DataFrame(log, columns=["date", "ticker", "action", "reason"])


def sector_lookup():
    """d -> point-in-time sectors (Series), cached per month (the 2018 and 2023 reclassifications fall mid-year)."""
    tl, cache = data.sector_timeline(data.sector_snapshots()), {}

    def at(d):
        key = (d.year, d.month)
        if key not in cache:
            cache[key] = data.sectors_on(pd.Timestamp(d.year, d.month, 1), tl)  # month start: no lookahead
        return cache[key]
    return at


def fill_or_trim(target, current, sec, invest, exempt=(), first=False, daily_trim=True, caps=None, limit=None):
    """One day of cap keeping. With a target: blend toward it within the turnover limit (first purchase and names
    in `exempt` skip it), reset the stock sleeve to `invest`, clip to caps; names over a cap always trade. Without:
    sell back to the caps if a stock or sector drifted above them (excess to cash). -> (weights or None, force)."""
    if target is not None:
        w = target if first else portfolio.blend(target, current, invest, exempt, limit)
        w = portfolio.trim_to_caps(w, sec, caps)
        # names over a cap now, or that would be if their small trims were skipped, must trade
        return w, portfolio.breaches(current, sec, caps) | portfolio.breaches(
            portfolio.after_skips(w, current, COSTS["min_trade"]), sec, caps)
    over = portfolio.breaches(current, sec, caps) if daily_trim else set()
    return (portfolio.trim_to_caps(current, sec, caps), over) if over else (None, ())


def cap_keeper(sectors_at, invest, first_fill, daily_trim, exempt=None):
    """The engine's adjust hook for the plain variants: fill_or_trim every day (exempt[fill] = names whose trades
    skip the turnover limit)."""
    def adjust(d, target, current, total=None):
        return fill_or_trim(target, current, sectors_at(d), invest, (exempt or {}).get(d, ()), d == first_fill, daily_trim)
    return adjust


def stock_signals(hist, T=None):
    """Stock trigger per name and day (PLAN.md §5): 3-day return <= stock_3d, or close below its dma-day average
    while 20d vol > 252d vol. Fires on the first day of each spell. -> (fire DataFrame of bool, reason DataFrame).
    T: the [triggers] values for this run."""
    TRIG = T or globals()["TRIG"]
    drop = hist / hist.shift(3) - 1 <= TRIG["stock_3d"]
    r = np.log(hist).diff()
    weak = (hist < hist.rolling(TRIG["dma"]).mean()) & (r.rolling(20).std() > r.rolling(252).std())
    on = drop | weak
    reason = pd.DataFrame(np.where(drop, f"3-day return <= {TRIG['stock_3d']:.0%}",
                                   f"below {TRIG['dma']}DMA, rising vol"), index=hist.index, columns=hist.columns)
    return on & ~on.shift(fill_value=False), reason


def optimise(k, cov, sec, invest):
    opt = portfolio.OPTIMISERS[k]
    return opt(cov, sec, invest) if k == "Min variance" else opt(cov, sec)


def trigger_keeper(sectors_at, invest, first_fill, exempt, hist, vix, last_real, k, log, trig=None):
    """fill_or_trim plus the PLAN.md §5 triggers, for optimiser k. Every signal is read on the previous trading
    day's close (the decision) and acted on today (the fill). Appends events to `log`.
    Portfolio level (one cooldown clock): 3-day return or drawdown -> emergency rebalance of the names held, weights
    from `emergency_window` days of returns, `emergency_turnover` limit; the drawdown also moves `derisk` of the
    sleeve to cash (re-armed once the drawdown is back above the threshold). VIX or vol spike -> tight caps while on.
    Re-entry: at monthly rebalances, in two halves. Stock level (a clock per name, skipped within the portfolio
    cooldown): trim toward min_weight, excess to cash until the next rebalance.
    SPY below its spy_dma-day average (0 = off): logged on its onset only; the hedge book buys a top-up on it.
    trig: overrides of [triggers] for this run (dashboard Settings, comparison variants)."""
    TRIG = globals()["TRIG"] | (trig or {})
    fire_on, reason = stock_signals(hist, TRIG)
    spy_low = (hist["SPY"] < hist["SPY"].rolling(TRIG["spy_dma"]).mean()) if TRIG["spy_dma"] else None
    tight = (TRIG["tight_max_weight"], TRIG["tight_max_sector"])
    s = {"navs": [], "prev": None, "last_port": -10**9, "last_stock": {}, "out": 0.0, "armed": True,
         "vix_on": False, "vol_on": False, "spy_low": False}

    def note(dec, fill, level, trigger, action, ticker=""):
        log.append({"decision": dec, "fill": fill, "level": level, "trigger": trigger, "ticker": ticker, "action": action})

    def adjust(d, target, current, total):
        s["navs"].append(total)  # close value of d, before d's trades
        prev, s["prev"] = s["prev"], d
        sec = sectors_at(d)
        if prev is None:
            return fill_or_trim(target, current, sec, invest, first=True)
        i, nav = len(s["navs"]) - 1, np.array(s["navs"][:-1])  # values up to the decision day's close
        ret = nav[1:] / nav[:-1] - 1
        r3 = nav[-1] / nav[-4] - 1 if len(nav) >= 4 else 0.0
        dd = nav[-1] / nav.max() - 1
        rv = ret[-20:].std() / ret[-252:].std() if len(ret) >= 252 else 0.0

        vix_on, vol_on = vix[prev] > TRIG["vix"], rv > TRIG["rv_ratio"]
        if vix_on and not s["vix_on"]:
            note(prev, d, "Portfolio", f"VIX > {TRIG['vix']}", "tighten caps")
        if vol_on and not s["vol_on"]:
            note(prev, d, "Portfolio", f"20d vol > {TRIG['rv_ratio']:g}x 1y", "tighten caps")
        if (s["vix_on"] or s["vol_on"]) and not (vix_on or vol_on):
            note(prev, d, "Portfolio", "calm again", f"caps back to {portfolio.P['max_weight']:.0%} / {portfolio.P['max_sector']:.0%}")
        s["vix_on"], s["vol_on"] = vix_on, vol_on
        if spy_low is not None:
            low = bool(spy_low[prev])
            if low and not s["spy_low"]:
                note(prev, d, "Portfolio", f"SPY < {TRIG['spy_dma']}DMA", "SPY put spread")
            s["spy_low"] = low
        caps = tight if vix_on or vol_on else None
        if caps:
            adjust.tight_days.append(d)

        if dd > TRIG["drawdown"]:
            s["armed"] = True
        fire3, firedd = r3 <= TRIG["port_3d"], dd <= TRIG["drawdown"] and s["armed"]
        emergency = (fire3 or firedd) and i - s["last_port"] >= TRIG["cooldown"]
        if emergency:
            s["last_port"] = i
            if fire3:
                note(prev, d, "Portfolio", f"3-day return <= {TRIG['port_3d']:.0%}",
                     "emergency rebalance on recent vol")
            if firedd:
                s["armed"], s["out"] = False, TRIG["derisk"]
                note(prev, d, "Portfolio", f"drawdown >= {-TRIG['drawdown']:.0%}",
                     f"emergency rebalance, {TRIG['derisk']:.0%} of stocks held in cash")
        elif (target is not None and s["out"] > 0 and i - s["last_port"] >= TRIG["cooldown"] and caps is None
              and vix[prev] < TRIG["reentry_vix"]):
            s["out"] = max(0.0, s["out"] - TRIG["derisk"] / 2)
            note(prev, d, "Portfolio", "re-entry", f"buy back {TRIG['derisk'] / 2:.0%} of stocks ({s['out']:.0%} still in cash)")
        inv = invest * (1 - s["out"])

        if emergency:
            names = list(target.index) if target is not None else [t for t in current.index if last_real[t] >= d]
            cov = portfolio.covariance(portfolio.returns_window(hist, prev, names, TRIG["emergency_window"]))
            goal = portfolio.apply_caps(optimise(k, cov, sectors_at(prev), inv), sec, inv, caps)
            w, force = fill_or_trim(goal, current, sec, inv, exempt.get(d, ()), caps=caps, limit=TRIG["emergency_turnover"])
        else:
            goal = target if target is None or (inv == invest and caps is None) else portfolio.apply_caps(target, sec, inv, caps)
            w, force = fill_or_trim(goal, current, sec, inv, exempt.get(d, ()), caps=caps)

        if TRIG["stock_level"] and i - s["last_port"] >= TRIG["cooldown"]:  # portfolio level overrides stock level
            mn = portfolio.P["min_weight"]
            base = current if w is None else w  # skip names leaving today or already at min_weight
            hit = [t for t in current.index if base.get(t, 0.0) > mn and fire_on.at[prev, t]
                   and i - s["last_stock"].get(t, -10**9) >= TRIG["cooldown"]]
            if hit:
                w = base.copy()
                for t in hit:
                    s["last_stock"][t] = i
                    w[t] = mn + (w[t] - mn) * TRIG["stock_trim"]
                    note(prev, d, "Stock", reason.at[prev, t], f"trim toward {mn:.0%}", t)
                force = set(force) | set(hit)
        return w, force
    adjust.tight_days = []  # days the tight caps applied (checked in variants)
    adjust.s = s  # state, saved and restored by full_run for stress runs
    return adjust


def daily_weights(trades, px, nav):
    """Weights on total value every day, rebuilt from the trades log."""
    signed = trades["shares"].where(trades["side"] == "Buy", -trades["shares"])
    sh = signed.groupby([trades["date"], trades["ticker"]]).sum().unstack(fill_value=0.0).cumsum()
    sh = sh.reindex(px.index).ffill().fillna(0.0)
    return (sh * px[sh.columns]).div(nav, axis=0)


def cap_check(w, sectors_at, caps=None):
    """Largest stock and sector weight on any day, and the days above each cap (default the portfolio caps)."""
    mw, ms = caps or (portfolio.P["max_weight"], portfolio.P["max_sector"])
    sec_max = pd.Series(0.0, index=w.index)
    for _, g in w.groupby([w.index.year, w.index.month]):
        sec = sectors_at(g.index[0]).reindex(g.columns).fillna("Unknown")
        sec_max[g.index] = g.T.groupby(sec).sum().max()
    stock_max = w.max(axis=1)
    return {"max stock": stock_max.max(), "stock days over": int((stock_max > mw + portfolio.CAP_TOL).sum()),
            "max sector": sec_max.max(), "sector days over": int((sec_max > ms + portfolio.CAP_TOL).sum())}


def monthly_targets(path, hist, last_real, sectors_at, ks, window=None):
    """Target weights per optimiser in ks at every fill of the name path, covariance on `window` days (default
    cov_window) ending on the decision day. -> {k: {fill: weights}}."""
    invest, targets = 1 - CAP["reserve"], {k: {} for k in ks}
    for fill, (d, held) in path.items():
        alive = [t for t in held if last_real[t] >= fill]
        cov = portfolio.covariance(portfolio.returns_window(hist, d, alive, window))
        sec = sectors_at(d)
        for k in ks:
            targets[k][fill] = portfolio.apply_caps(optimise(k, cov, sec, invest), sec, invest)
    return targets


def variants(start=None, daily_trim=True, trig=None, hedge=None, port=None):
    """Phase 3 variants plus the five optimisers on the shared name path (read-only: needs the frozen universe
    files from `uv run backtest.py`), Risk parity + triggers and the FULL_STRATEGIES. trig / hedge / port: overrides
    of [triggers] / [hedging] / [portfolio] (dashboard Settings); kept in extra, so full_run (stress, comparisons)
    uses them too. -> (runs {name: (nav, cash, trades)}, metrics DataFrame, extra dict)."""
    port = dict(port or {})
    with portfolio_settings(port):
        runs, table, extra = _variants(start, daily_trim, dict(trig or {}), dict(hedge or {}))
    extra["port"] = port
    return runs, table, extra


def _variants(start, daily_trim, trig, hedge):
    start = start or data.CFG["dates"]["start"]
    sectors_at = sector_lookup()
    # cached on disk (cache.py): the base runs by start, portfolio and trigger settings; each hedged strategy also
    # by the hedging settings, so changing hedge settings or sandbox legs reruns only the hedged strategies
    base_key = cache.key(cache.inputs(start), start, daily_trim, dict(portfolio.P), trig)
    b = cache.load_or_run("base", base_key, lambda: _base(start, daily_trim, trig, sectors_at))
    runs, weights, px, names, rf = dict(b["runs"]), dict(b["weights"]), b["px"], b["names"], b["rf"]
    inputs = {"px": px[names], "hist": b["hist"], "rf": rf, "vix": b["vix"], "targets": b["targets"],
              "exempt": b["exempt"], "last_real": b["last_real"], "unis": b["unis"], "uhist": b["uhist"],
              "trig": trig, "hedge_cfg": hedge, "cache_key": base_key}
    hedge_runs, full_logs = {}, {}
    strategies = {k: v for k, v in ALL_STRATEGIES.items() if k != SANDBOX or hedge.get("sandbox_legs")}
    for k, cfg in strategies.items():
        runs[k], flog, hedge_runs[k] = cached_full_run(inputs, cfg)
        full_logs[k] = pd.DataFrame(flog, columns=["decision", "fill", "level", "trigger", "ticker", "action"])
        weights[k] = daily_weights(runs[k][2], px[names], runs[k][0])
    full = "Hedged: fixed puts"
    hlog, hbook, hdaily = hedge_runs[full]
    spy_ret = px["SPY"].pct_change()
    rows = {k: metrics(nav, rf, spy_ret, trades) for k, (nav, _, trades) in runs.items()}
    for k, (hl, _, hd) in hedge_runs.items():
        rows[k] = with_hedge(rows[k], hl, hd, runs[k][0])
    table = pd.DataFrame(rows).T
    caps = pd.DataFrame({k: cap_check(w, sectors_at) for k, w in weights.items()}).T
    triggers = pd.DataFrame(b["tlog"], columns=["decision", "fill", "level", "trigger", "ticker", "action"])
    extra = inputs | {"unis": b["unis"], "path": b["path"], "log": b["log"], "weights": weights, "caps": caps,
             "triggers": triggers, "trigger_variant": b["trig_v"], "tight_caps": b["tight"], "full_variant": full,
             "full_triggers": full_logs[full], "hedge_log": hlog, "hedge_book": hbook, "hedge_daily": hdaily,
             "full_strategies": list(strategies), "hedge_runs": hedge_runs, "full_trigger_logs": full_logs}
    return runs, table, extra


def _base(start, daily_trim, trig, sectors_at):
    """Everything in variants() before the hedged strategies: prices, the name path, the Phase 3 baselines, the
    five optimisers and Risk parity + triggers. -> dict (saved by cache.load_or_run)."""
    unis, path, log = name_path(start)
    first = next(iter(unis.values()))
    core = first.loc[first["role"] == "core", "ticker"].tolist()
    asof = pd.Timestamp(first["asof"].iloc[0])
    names = sorted({t for _, h in path.values() for t in h})
    raw = prices(names + ["SPY"], asof - pd.DateOffset(years=2), data.load_prices("SPY").index[-1])
    last_real = raw.apply(pd.Series.last_valid_index)
    hist = raw.ffill()  # a name that stops trading keeps its last price until it is sold
    px = hist[hist.index >= asof]
    assert px[core].iloc[0].notna().all(), f"no price on {px.index[0]:%Y-%m-%d} for part of the core"
    days = px.index
    rf, vix = rf_daily(days), vix_on(days)
    invest = 1 - CAP["reserve"]

    # Phase 3 baselines on the year-0 core 10.
    # shortcut: buy & hold never sells a name that stops trading (it sits at its last price, no interest).
    fills = [d for d in (next_day(days, x) for x in rebalance_dates(days)) if d is not None and d > days[0]]
    runs = {
        "SPY buy & hold": run(px[["SPY"]], {days[0]: pd.Series({"SPY": 1.0})}, rf, vix),
        "Core 10 buy & hold": run(px[core], {days[0]: equal_weight(core, last_real, days[0], invest)}, rf, vix),
        "Core 10 monthly rebalance": run(px[core], {d: equal_weight(core, last_real, d, invest) for d in [days[0], *fills]}, rf, vix),
    }

    # Phase 4: same names every month, five ways to weight them. Covariance ends on the decision day.
    targets = monthly_targets(path, hist, last_real, sectors_at, portfolio.OPTIMISERS)
    # swaps count against the turnover limit; index exits, stopped trading and adds while growing do not
    free = log[log["reason"].isin(["left the index", "stopped trading", "added (growing to target)"])]
    exempt = free.groupby("date")["ticker"].agg(set).to_dict()
    weights = {}
    for k in portfolio.OPTIMISERS:
        runs[k] = run(px[names], targets[k], rf, vix, adjust=cap_keeper(sectors_at, invest, days[0], daily_trim, exempt))
        weights[k] = daily_weights(runs[k][2], px[names], runs[k][0])
    # Phase 5: the main optimiser with triggers (same names, same monthly targets)
    main = portfolio.main()
    trig_v, tlog = f"{main} + triggers", []
    keeper = trigger_keeper(sectors_at, invest, days[0], exempt, hist, vix, last_real, main, tlog, trig)
    runs[trig_v] = run(px[names], targets[main], rf, vix, adjust=keeper)
    weights[trig_v] = daily_weights(runs[trig_v][2], px[names], runs[trig_v][0])
    T = TRIG | trig
    tight = cap_check(weights[trig_v].loc[keeper.tight_days], sectors_at, (T["tight_max_weight"], T["tight_max_sector"]))
    tight["days"] = len(keeper.tight_days)
    uni_names = sorted({t for u in unis.values() for t in u["ticker"]} | set(names))
    uhist = prices(uni_names + ["SPY"], asof - pd.DateOffset(years=2), days[-1]).ffill()
    return {"unis": unis, "path": path, "log": log, "names": names, "last_real": last_real, "hist": hist, "px": px,
            "rf": rf, "vix": vix, "runs": runs, "weights": weights, "targets": targets, "exempt": exempt,
            "trig_v": trig_v, "tlog": tlog, "tight": tight, "uhist": uhist}


def cached_full_run(extra, cfg=None):
    """full_run(extra, cfg) from the disk cache when extra came from variants() (it carries the base runs' cache
    key; the hedging settings and cfg complete it), else computed as usual."""
    if "cache_key" not in extra:
        return full_run(extra, cfg)
    k = cache.key(extra["cache_key"], extra.get("hedge_cfg", {}), cfg or {})
    return cache.load_or_run("strategy", k, lambda: full_run(extra, cfg))


def full_run(extra, cfg=None, hedged=True, state=None, opt=None):
    """Risk parity + triggers + the hedge book, on the inputs variants() keeps in `extra`. cfg: [hedging] overrides
    (hedging.VARIANTS), on top of extra's own (dashboard Settings); its "triggers" entry overrides [triggers]. opt: another optimiser (a portfolio.OPTIMISERS key; validate.py). hedged=False: no hedge
    book (= "Risk parity + triggers"). state (stress.py): a dict that gets
    the end state (positions, cash, both keepers, last day); if it already holds one, the run carries on from it on
    the days after state["day"] (pass a copy: it is updated in place).
    -> ((nav, cash, trades), trigger log, (hedge log, book, daily) or None)."""
    with portfolio_settings(extra.get("port")):
        return _full_run(extra, cfg, hedged, state, opt)


def _full_run(extra, cfg, hedged, state, opt):
    px, vix, sectors_at = extra["px"], extra["vix"], sector_lookup()
    main, flog = opt or portfolio.main(), []
    cfg = extra.get("hedge_cfg", {}) | (cfg or {})
    trig = extra.get("trig", {}) | cfg.pop("triggers", {})
    keeper = trigger_keeper(sectors_at, 1 - CAP["reserve"], px.index[0], extra["exempt"], extra["hist"], vix,
                            extra["last_real"], main, flog, trig)
    hedge, hout = None, None
    if hedged:
        mark, trade, hout = hedging.keeper(px.index, extra["uhist"], extra["unis"], flog, vix, cfg, sectors_at)
        hedge = (mark, trade)
    if state and "day" in state:
        keeper.s.update(state["trig"])
        if hedged:
            hout["state"].update(state["hedge"])
        px = px[px.index > state["day"]]
    res = run(px, extra["targets"][main], extra["rf"], vix, adjust=keeper, hedge=hedge, state=state)
    if state is not None:
        state.update(day=px.index[-1], trig=keeper.s, hedge=hout["state"] if hedged else None)
    return res, flog, hedging.frames(hout) if hedged else None


def with_hedge(row, hlog, hdaily, nav):
    """Metrics row plus option costs (bid-ask, commissions), hedge cost and hedge P&L per year of average value."""
    s = hedging.summary(hlog, hdaily, nav)
    return row | {"Costs paid": row["Costs paid"] + s["costs"], "Hedge cost / yr": s["cost / yr of avg value"],
                  "Hedge P&L / yr": s["P&L / yr of avg value"]}


def hedge_variants(extra):
    """The full strategy once per hedging.VARIANTS entry (~30 s each). -> (metrics DataFrame with
    "Budget used (max)", navs DataFrame)."""
    spy_ret = extra["hist"]["SPY"].reindex(extra["px"].index).pct_change()
    rows, navs = {}, {}
    for k, cfg in hedging.VARIANTS.items():
        (nav, _, trades), _, (hlog, _, hdaily) = cached_full_run(extra, cfg)
        rows[k] = with_hedge(metrics(nav, extra["rf"], spy_ret, trades), hlog, hdaily, nav) | {
            "Budget used (max)": hedging.budget_check(hlog)}
        navs[k] = nav
    return pd.DataFrame(rows).T, pd.DataFrame(navs)


def main():
    start = data.CFG["dates"]["start"]
    name_path(start, build=True, rebuild="--rebuild" in sys.argv, verbose=True)  # builds missing universe years
    runs, table, extra = variants(start)
    nav = runs["SPY buy & hold"][0]
    print(f"\nBacktest {nav.index[0]:%Y-%m-%d} -> {nav.index[-1]:%Y-%m-%d}, ${CAP['total']:,.0f} start. "
          f"SPY: 100% SPY. Core variants: {1 - CAP['reserve']:.0%} stocks + {CAP['reserve']:.0%} cash reserve at the "
          f"T-bill rate (buy & hold lets it drift, monthly resets it on the fill day after each 2nd Friday).\n")
    fmt = {c: "{:.2%}".format for c in ["CAGR", "Volatility", "Max drawdown", "Turnover / yr", "Positive months"]}
    fmt |= {c: "{:.2f}".format for c in ["Sharpe", "Sortino", "Calmar", "Beta"]}
    fmt |= {c: lambda x: "-" if pd.isna(x) else f"{x:+.2%}" for c in ["Hedge cost / yr", "Hedge P&L / yr"]}
    fmt |= {"Costs paid": "${:,.0f}".format, "Final value": "${:,.0f}".format, "Longest drawdown (days)": "{:.0f}".format}
    print(table.T.apply(lambda row: row.map(fmt[row.name]), axis=1).to_string())

    ref = spy_from_dividends(nav.index)
    years = (nav.index[-1] - nav.index[0]).days / 365.25
    ref_cagr = (ref.iloc[-1] / ref.iloc[0]) ** (1 / years) - 1
    gap = table.at["SPY buy & hold", "CAGR"] - ref_cagr
    print(f"\nCheck: SPY rebuilt from close + dividends CAGR {ref_cagr:.3%}, engine {table.at['SPY buy & hold', 'CAGR']:.3%}, "
          f"gap {gap:+.3%}/yr -> {'OK' if abs(gap) < 0.001 else 'FAIL'} (limit 0.1%/yr)")

    caps, log, P = extra["caps"], extra["log"], portfolio.P
    ok = (caps["stock days over"] == 0) & (caps["sector days over"] == 0)
    print(f"\nCaps on total value, every day (stock {P['max_weight']:.0%}, sector {P['max_sector']:.0%}):")
    print(caps.assign(**{"max stock": caps["max stock"].map("{:.2%}".format),
                         "max sector": caps["max sector"].map("{:.2%}".format), "check": ok.map({True: "OK", False: "FAIL"})}).to_string())
    held = pd.Series({f: len(h) for f, (_, h) in extra["path"].items()})
    print(f"\nName path: {held.iloc[0]} -> {held.iloc[-1]} holdings, {len(log[log['reason'].str.startswith('swapped for')])} swaps, "
          f"{(log['reason'] == 'left the index').sum()} index exits, {(log['reason'] == 'stopped trading').sum()} stopped trading.")
    trigger_report(extra["triggers"], extra["trigger_variant"], extra["vix"], extra["tight_caps"])


def trigger_report(tl, name, vix, tight):
    """Event counts per year, first fire per known episode, the Feb-Apr 2020 log and the done-when check:
    every trigger fires between 20 Feb and 31 Mar 2020, and the VIX trigger on the first VIX close above 30."""
    tl = tl.assign(decision=pd.to_datetime(tl["decision"]))
    print(f"\nTrigger events, {name} (decided at close, filled next day):")
    print(pd.crosstab(tl["decision"].dt.year, tl["trigger"]).to_string())
    episodes = {"Q1 2018": ("2018-01-15", "2018-04-30"), "Q4 2018": ("2018-10-01", "2018-12-31"),
                "2022": ("2022-01-01", "2022-12-31"), "Apr 2025": ("2025-03-01", "2025-05-31")}
    first = {e: tl[tl["decision"].between(a, b)].groupby("trigger")["decision"].min().dt.strftime("%Y-%m-%d")
             for e, (a, b) in episodes.items()}
    print("\nFirst fire per episode:\n" + pd.DataFrame(first).fillna("-").to_string())
    covid = tl[tl["decision"].between("2020-02-01", "2020-04-30")]
    port = covid[covid["level"] == "Portfolio"]
    print(f"\nFeb-Apr 2020, portfolio level ({len(covid) - len(port)} stock trims not shown):")
    print(port.assign(decision=port["decision"].dt.date, fill=port["fill"].dt.date).drop(columns=["level", "ticker"]).to_string(index=False))
    window = tl[tl["decision"].between("2020-02-20", "2020-03-31")]
    kinds = [f"3-day return <= {TRIG['port_3d']:.0%}", f"drawdown >= {-TRIG['drawdown']:.0%}", f"VIX > {TRIG['vix']}",
             f"20d vol > {TRIG['rv_ratio']:g}x 1y"]
    if TRIG["stock_level"]:
        kinds += [f"3-day return <= {TRIG['stock_3d']:.0%}", f"below {TRIG['dma']}DMA, rising vol"]
    missing = [k for k in kinds if k not in set(window["trigger"])]
    v20 = vix[(vix.index.year == 2020) & (vix > TRIG["vix"])].index[0]
    got = tl.loc[(tl["trigger"] == f"VIX > {TRIG['vix']}") & (tl["decision"].dt.year == 2020), "decision"].min()
    print(f"\nCheck: {len(kinds) - len(missing)}/{len(kinds)} triggers fire 20 Feb - 31 Mar 2020"
          f"{' (missing: ' + ', '.join(missing) + ')' if missing else ''}; first VIX close > {TRIG['vix']} in 2020 "
          f"{v20:%Y-%m-%d}, trigger decided {got:%Y-%m-%d} -> {'OK' if not missing and got == v20 else 'FAIL'}")
    ok = tight["stock days over"] == 0 and tight["sector days over"] == 0
    print(f"Check: tight caps ({TRIG['tight_max_weight']:.0%} / {TRIG['tight_max_sector']:.0%}) on {tight['days']} days: "
          f"max stock {tight['max stock']:.2%}, max sector {tight['max sector']:.2%} -> {'OK' if ok else 'FAIL'}")
    if not TRIG["stock_level"]:
        print("Stock-level trims are off (config triggers.stock_level).")
    print("Not built: earnings trigger (no verified earnings-date source). Puts: fixed-puts strategy, `uv run hedging.py`.")


if __name__ == "__main__":
    main()
