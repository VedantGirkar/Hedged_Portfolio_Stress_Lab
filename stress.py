"""Phase 8 — stress engine (PLAN.md §9).

    uv run stress.py               # every preset on the portfolio at the injection date, hedged and unhedged: max
                                   # drawdown, recovery, hedge P&L; the in-sample crashes as they happened; saves
                                   # data/stress/ (summary, paths, events, trades, holdings) for the dashboard
    uv run stress.py --paths 100   # + a Monte Carlo fan per preset (~5 s a path, so long: run it yourself)
    uv run stress.py --check       # plumbing check: real prices replayed from a saved mid-backtest state = baseline

Scenarios move factors: SPY, the 11 SPDR sector ETFs, semiconductors (SOXX), the 10-year Treasury yield and the
US dollar index. Each non-market factor enters stocks as its residual vs SPY (SOXX also vs XLK), so
    r = beta_mkt × SPY + beta_sec × sector + beta_semis × semis (tech names only) + beta_rates × rates
        + beta_usd × dollar + noise
with betas from `beta_window` days ending on the injection date (no lookahead). The portfolio, triggers and hedge
book at the injection date are the Full strategy's real ones (a saved state, backtest.full_run(state=...)); the
stress days run through the same engine: monthly swaps and adds on shocked scores, risk parity on shocked
covariance, option prices and cash on the shocked market and rates (options.use, backtest.rf_daily(shift)).
"""
import copy
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

import backtest
import data
import hedging
import options
import portfolio

S = data.CFG["stress"]
OUT = data.DATA / "stress"
SECTORS = hedging.SECTOR_ETF  # GICS sector -> SPDR ETF
ETFS = list(SECTORS.values())
MACRO = ["SOXX", "RATES", "USD"]
FACTORS = ["SPY", *ETFS, *MACRO]
LABELS = {"SPY": "Market (SPY)", **{etf: f"{sec} ({etf})" for sec, etf in SECTORS.items()},
          "SOXX": "Semiconductors (SOXX)", "RATES": "10-year Treasury yield", "USD": "US dollar index (DXY)"}
SEMIS = "Information Technology"  # only these names get a semis beta
PROXY = {"XLC": ["IYZ", "XLK"], "XLRE": ["IYR"], "SOXX": ["XLK"]}  # before the ETF existed; then SPY's return
SHAPES = ["linear", "front-loaded", "V", "L", "stair-step"]
MAIN = portfolio.main()
VARIANT = {True: "Full strategy", False: f"{MAIN} + triggers"}  # the saved presets' two runs (uv run stress.py)


def strategy(name):
    """Strategy name -> (hedged, [hedging] overrides) for backtest.full_run: one of backtest.FULL_STRATEGIES, or
    "<optimiser> + triggers" (no hedge book)."""
    return (True, backtest.FULL_STRATEGIES[name]) if name in backtest.FULL_STRATEGIES else (False, {})

# Historical episodes, first stress day -> trough. In-sample ones are also shown as they happened.
HISTORY = {
    "2000 dot-com bust": ("2000-09-01", "2001-04-04"),
    "2008 financial crisis": ("2008-09-02", "2009-03-09"),
    "2011 US downgrade": ("2011-07-22", "2011-10-03"),
    "2015 China devaluation": ("2015-07-21", "2016-02-11"),
    "2018 Q4 sell-off": ("2018-09-21", "2018-12-24"),
    "2020 COVID crash": ("2020-02-20", "2020-03-23"),
    "2022 rate hikes": ("2022-01-04", "2022-10-12"),
    "2023 regional banks": ("2023-03-07", "2023-03-17"),
    "2025 tariff shock": ("2025-02-20", "2025-04-08"),
}
# Hypothetical: total moves over `days` (prices: total return; RATES: yield change, 0.03 = +300bp); the other
# factors follow by conditional Gaussian (PLAN.md §9).
SHOCKS = {
    "AI / tech bust": dict(shocks={"SOXX": -0.55, "XLK": -0.40, "XLC": -0.30}, days=126, shape="front-loaded",
                           vol=1.5, corr=0.3, iv=2.0),
    "Rate shock +300bp": dict(shocks={"RATES": 0.03, "SPY": -0.15}, days=126, shape="linear", vol=1.3, corr=0.2,
                              iv=1.6, note="cash and option rates rise with the 10-year yield"),
    "Oil spike / stagflation": dict(shocks={"XLE": 0.30, "XLY": -0.25, "SPY": -0.20}, days=126, shape="stair-step",
                                    vol=1.3, corr=0.2, iv=1.7, note="no oil factor: the energy ETF carries it"),
    "China-Taiwan conflict": dict(shocks={"SOXX": -0.55, "SPY": -0.30}, days=63, shape="front-loaded", vol=2.0,
                                  corr=0.5, iv=2.5),
    "Pandemic 2.0": dict(shocks={"SPY": -0.34}, days=42, shape="V", vol=2.5, corr=0.6, iv=3.0,
                         note="falls for 21 days, climbs back for 21"),
    "Regional banking crisis": dict(shocks={"XLF": -0.30, "XLRE": -0.15}, days=42, shape="linear", vol=1.5,
                                    corr=0.3, iv=1.8),
    "USD spike": dict(shocks={"USD": 0.12, "SPY": -0.10}, days=63, shape="linear", vol=1.2, corr=0.1, iv=1.4),
    "Flash crash": dict(shocks={"SPY": -0.10}, days=6, shape="V", vol=3.0, corr=0.8, iv=2.5),
}
PRESETS = list(HISTORY) + list(SHOCKS)


def spec(name):
    """Full scenario settings for a preset. kind: history (replay factor returns) or shock."""
    base = dict(vol=1.0, corr=0.0, iv=1.0, recovery=S["recovery"], note="")
    if name in HISTORY:
        a, b = HISTORY[name]
        in_sample = pd.Timestamp(a) >= pd.Timestamp(data.CFG["dates"]["start"])
        return base | dict(name=name, kind="history", window=(a, b), in_sample=in_sample,
                           note="sector ETFs, semis, 10-year yield, dollar and VIX replayed; the cash rate moves with "
                                "the yield" + ("" if a >= "2001-07" else "; SOXX = XLK, XLC = XLK, real estate = SPY"))
    return base | dict(name=name, kind="shock") | SHOCKS[name]


def to_log(k, v):
    """A total move as a factor's daily unit: log return, or the yield change itself for RATES."""
    return v if k == "RATES" else np.log1p(v)


def from_log(k, x):
    return x if k == "RATES" else np.expm1(x)


def move_text(k, v):
    return f"{v * 1e4:+.0f}bp" if k == "RATES" else f"{v:+.1%}"


# ---------- factors ----------

@lru_cache(maxsize=None)
def factor_returns():
    """Daily factor moves on SPY's days: log returns of SPY, the sector ETFs, SOXX and the dollar index; the change
    in the 10-year yield (decimal). A missing ETF takes its proxy, then SPY's return; missing rates/dollar: 0."""
    spy = data.load_prices("SPY")
    tickers = ["SPY", *ETFS, "SOXX", *[a for alts in PROXY.values() for a in alts]]
    px = pd.DataFrame({t: data.load_prices(t)["adj_close"] for t in dict.fromkeys(tickers)}).reindex(spy.index)
    r = np.log(px).diff()
    for etf, alts in PROXY.items():
        for a in alts:
            r[etf] = r[etf].fillna(r[a])

    def on_spy_days(s):
        return s.reindex(s.index.union(spy.index)).ffill().reindex(spy.index)
    r["USD"] = np.log(on_spy_days(data.load_prices("DX-Y.NYB")["close"])).diff()
    r["RATES"] = on_spy_days(data.fred(data.CFG["data"]["rates_series"])).diff() / 100
    r = r.iloc[1:]
    return r[FACTORS].apply(lambda c: c.fillna(0.0 if c.name in ("RATES", "USD") else r["SPY"]))


def resid_coefs(f):
    """How each non-market factor loads on SPY (SOXX also on XLK). Its residual is what stocks load on, so the
    market isn't counted twice. -> DataFrame (factor × [SPY, XLK])."""
    coef = pd.DataFrame(0.0, index=FACTORS[1:], columns=["SPY", "XLK"])
    for k in coef.index:
        cols = ["SPY", "XLK"] if k == "SOXX" else ["SPY"]
        x = np.column_stack([np.ones(len(f)), f[cols]])
        coef.loc[k, cols] = np.linalg.lstsq(x, f[k].to_numpy(), rcond=None)[0][1:]
    return coef


def residuals(f, coef):
    """Non-market factors net of their SPY (and XLK) part."""
    return f[coef.index] - np.outer(f["SPY"], coef["SPY"]) - np.outer(f["XLK"], coef["XLK"])


def betas(uhist, T, sectors):
    """Per name, on `beta_window` days ending T: beta_mkt (SPY), beta_sec (its sector ETF's residual), SOXX (tech
    names only), RATES, USD (residuals), daily residual vol, and the ETF. Names with under half a window of returns:
    beta 1, nothing else, median noise. -> (DataFrame, resid_coefs)."""
    f = factor_returns().loc[:T].iloc[-S["beta_window"]:]
    coef = resid_coefs(f)
    e = residuals(f, coef)
    r = np.log(uhist.loc[:T]).diff().reindex(f.index)
    cols = ["beta_mkt", "beta_sec", *MACRO]
    rows = {}
    for t in r.columns.drop("SPY"):
        y, sec = r[t].dropna(), sectors.get(t)
        etf = SECTORS.get(sec)
        row = dict.fromkeys(cols, 0.0) | {"etf": etf, "resid_vol": np.nan}
        if len(y) < S["beta_window"] // 2:
            rows[t] = row | {"beta_mkt": 1.0, "etf": None}
            continue
        use = {"beta_mkt": f["SPY"]} | ({"beta_sec": e[etf]} if etf else {}) | (
            {"SOXX": e["SOXX"]} if sec == SEMIS else {}) | {"RATES": e["RATES"], "USD": e["USD"]}
        x = np.column_stack([np.ones(len(y))] + [s[y.index].to_numpy() for s in use.values()])
        b, *_ = np.linalg.lstsq(x, y.to_numpy(), rcond=None)
        rows[t] = row | dict(zip(use, b[1:])) | {"resid_vol": (y.to_numpy() - x @ b).std()}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out["resid_vol"] = out["resid_vol"].fillna(out["resid_vol"].median())
    return out, coef


def shape_weights(shape, n):
    """Share of the total move on each of n days: sums to 1, except V (falls over the first half, climbs back over
    the second: sums to 0, the trough is the full move)."""
    t = np.arange(n)
    if shape == "V":
        h = max(n // 2, 1)
        return np.where(t < h, 1 / h, -1 / max(n - h, 1))
    w = {"front-loaded": np.exp(-4 * t / n), "L": (t < max(n // 4, 1)) * 1.0,
         "stair-step": ((t % max(n // 3, 1)) < max(n // 9, 1)) * 1.0}.get(shape, np.ones(n))
    return w / w.sum()


def conditional(shocks, cov):
    """Total moves of every factor given some of them: E[x_o | x_s] = Σ_os Σ_ss⁻¹ x_s (the shocked ones come back
    unchanged). In daily units: log returns, yield change for RATES."""
    s = pd.Series({k: to_log(k, v) for k, v in shocks.items()})
    return pd.Series(cov.loc[:, s.index].to_numpy() @ np.linalg.solve(cov.loc[s.index, s.index], s), index=cov.index)


def boosted(cov, vol, corr):
    """Covariance with vols × vol and correlations pulled toward 1 by corr."""
    sd = np.sqrt(np.diag(cov))
    c = (1 - corr) * cov / np.outer(sd, sd) + corr
    return c * np.outer(sd * vol, sd * vol)


def bridge(rng, cov, n):
    """n days of factor noise that sums to zero (a Brownian bridge): paths wiggle but end where the scenario says."""
    z = rng.multivariate_normal(np.zeros(len(cov)), cov, n)
    return z - z.mean(axis=0)


def factor_path(sp, T, rng, spread=False):
    """Daily factor moves: the stress days, then `recovery` days that climb back to the pre-stress level.
    Shocks: totals = conditional mean on the stress covariance (vols × vol, correlations boosted), spread=True
    (Monte Carlo) draws the unshocked factors' totals from the conditional covariance instead; daily noise is a
    bridge, so it never changes the totals. History: the real factor days, no noise.
    -> (DataFrame days × FACTORS, number of stress days, VIX as a multiple of VIX on T per day)."""
    f = factor_returns()
    cov = f.loc[:T].iloc[-S["beta_window"]:].cov()
    if sp["kind"] == "history":
        a, b = sp["window"]
        path = f.loc[a:b].to_numpy()
        vix = data.load_prices("^VIX")["close"]
        ratio = (vix.reindex(f.loc[a:b].index).ffill() / vix[vix.index < a].iloc[-1]).to_numpy()
    else:
        n, cs = sp["days"], boosted(cov, sp["vol"], sp["corr"])
        total = conditional(sp["shocks"], cs)
        s = list(sp["shocks"])
        o = [k for k in FACTORS if k not in s]
        if spread and o:  # every factor set by hand: nothing left to draw
            c = (cs.loc[o, o].to_numpy()
                 - cs.loc[o, s].to_numpy() @ np.linalg.solve(cs.loc[s, s].to_numpy(), cs.loc[s, o].to_numpy()))
            total[o] += rng.multivariate_normal(np.zeros(len(o)), c * n)
        path = np.outer(shape_weights(sp["shape"], n), total) + bridge(rng, cs, n)
        spy = np.cumsum(path[:, 0])
        fall = np.clip(-spy / max(-spy.min(), 1e-12), 0, 1)  # share of the path's worst fall reached so far
        ratio = 1 + (sp["iv"] - 1) * fall
    n, R = len(path), sp["recovery"]
    if R:
        back = np.tile(-path.sum(axis=0) / R, (R, 1))
        path = np.vstack([path, back + (bridge(rng, cov, R) if sp["kind"] == "shock" else 0.0)])
        ratio = np.concatenate([ratio, np.linspace(ratio[-1], 1, R + 1)[1:]])
    return pd.DataFrame(path, columns=FACTORS), n, ratio


def scenario_days(T, n):
    """The n trading days after T: real SPY days while there are any, then business days."""
    real = data.load_prices("SPY").index
    after = real[real > T][:n]
    more = pd.bdate_range(real[-1] + pd.offsets.BDay(), periods=n - len(after)) if len(after) < n else []
    return after.append(pd.DatetimeIndex(more))


def stock_returns(fpath, beta, coef, rng, vol):
    """Daily log returns of every name with betas: factor part + normal noise at residual vol × vol."""
    e = residuals(fpath, coef)
    zero = np.zeros(len(fpath))
    sec = np.column_stack([e[etf].to_numpy() if etf else zero for etf in beta["etf"]])
    r = np.outer(fpath["SPY"], beta["beta_mkt"]) + sec * beta["beta_sec"].to_numpy()
    for k in MACRO:
        r += np.outer(e[k], beta[k])
    r += rng.normal(0.0, 1.0, r.shape) * beta["resid_vol"].to_numpy() * vol
    return pd.DataFrame(r, index=fpath.index, columns=beta.index)


def scenario_frame(f, T, growth):
    """A cached price frame cut at T plus the scenario days (close and adj_close × growth, no dividends or splits).
    Close and dividends are put in units as traded on T: the cache adjusts them for splits after T, which no
    longer happen."""
    later = f.loc[f.index > T, "splits"]
    k = later[later > 0].prod()
    past = f.loc[:T].copy()
    past[["close", "dividends"]] *= k
    new = pd.DataFrame({"close": past["close"].iloc[-1] * growth, "adj_close": past["adj_close"].iloc[-1] * growth,
                        "dividends": 0.0, "splits": 0.0}, index=growth.index)
    return pd.concat([past, new])


# ---------- one scenario path ----------

def saved(extra, T, names=tuple(VARIANT.values())):
    """Each strategy in `names` (see strategy()) run up to the last trading day <= T. Stress paths start from deep
    copies of these end states. -> {"T", "state": {name: state}, "nav": {name: nav}, "cash": {name: cash}}."""
    ex = extra | {"px": extra["px"].loc[:T]}
    out = {"T": ex["px"].index[-1], "state": {}, "nav": {}, "cash": {}}
    for name in names:
        hedged, cfg = strategy(name)
        st = {}
        (nav, cash, _), _, _ = backtest.full_run(ex, cfg, hedged=hedged, state=st)
        out["state"][name], out["nav"][name], out["cash"][name] = st, nav, cash
    return out


def book_value(state, spy):
    """Hedge book value in a saved state (marked on its last day): the options plus any overlay SPY shares (spy:
    SPY's adj_close on that day)."""
    h = state["hedge"]
    return (sum(p["shares"] * float(p["sg"] @ p["m"]["price"]) for p in h["pos"]) + h.get("q", 0.0) * spy) if h else 0.0


def name_path(holdings, eligible, uhist, last_real, decisions, days, sectors_at):
    """Monthly name decisions during a stress, as backtest.name_path does them (exits, swaps, adds), on shocked
    scores, and risk parity targets on shocked covariance.
    shortcut: the universe and index membership stay as on T (no new selection year, no index changes).
    -> (targets {fill: weights}, exempt {fill: names}, log [{date, ticker, reason}])."""
    targets, exempt, log, invest = {}, {}, [], 1 - backtest.CAP["reserve"]
    for d in decisions:
        fill = backtest.next_day(days, d)
        if fill is None:
            continue
        kept = [t for t in holdings if last_real[t] >= fill]
        stopped = [t for t in holdings if t not in kept]
        log += [{"date": fill, "ticker": t, "reason": "stopped trading"} for t in stopped]
        alive = [t for t in eligible if last_real[t] >= fill]
        holdings, swaps, adds = portfolio.step(kept, portfolio.scores(uhist[alive], d), alive)
        log += [{"date": fill, "ticker": o, "reason": f"swapped for {n} (score)"} for o, n in swaps]
        log += [{"date": fill, "ticker": n, "reason": f"swapped in for {o} (score)"} for o, n in swaps]
        log += [{"date": fill, "ticker": t, "reason": "added (growing to target)"} for t in adds]
        exempt[fill] = set(adds) | set(stopped)  # as in backtest: adds and exits skip the turnover limit
        cov = portfolio.covariance(portfolio.returns_window(uhist, d, holdings))
        sec = sectors_at(d)
        targets[fill] = portfolio.apply_caps(backtest.optimise(MAIN, cov, sec, invest), sec, invest)
    return targets, exempt, log


def market(extra, base, sp, seed, spread=False):
    """Shocked inputs for backtest.full_run, the option pricer's frames and rate, for one path.
    -> (inputs dict, frames, info {n, rate, moves, names, traded, sectors})."""
    T, rng = base["T"], np.random.default_rng(seed)
    fpath, n, ratio = factor_path(sp, T, rng, spread)
    days = scenario_days(T, len(fpath))
    fpath.index = days
    sectors_at = backtest.sector_lookup()
    sec_T = sectors_at(T)
    uh = extra["uhist"]
    beta, coef = betas(uh, T, sec_T)
    r = stock_returns(fpath, beta, coef, rng, sp["vol"])
    r["SPY"] = fpath["SPY"]
    growth = np.exp(r.cumsum())
    uhist = pd.concat([uh.loc[:T], uh.loc[T] * growth.reindex(columns=uh.columns)]).ffill()

    uni = extra["unis"][max(a for a in extra["unis"] if a <= T)]
    eligible = [t for t in uni["ticker"] if t in uhist.columns]
    names = sorted(set(extra["px"].columns) | set(eligible))
    px = uhist.loc[extra["px"].index[0]:, names]
    last_real = extra["last_real"].reindex(names)
    last_real = last_real.mask(last_real.isna() | (last_real >= T), days[-1])  # the shocked world keeps them trading
    vix = pd.concat([extra["vix"].loc[:T], pd.Series(extra["vix"].loc[T] * ratio, index=days)])

    short = data.risk_free()
    real = short.reindex(short.index.union(px.index)).ffill().reindex(px.index)
    rate_T = real.loc[T]
    target = (rate_T + pd.Series(np.cumsum(fpath["RATES"].to_numpy()) * 100, index=days)).clip(lower=0.0)
    rate = pd.concat([real.loc[:T], target])  # 3M rate in percent: real up to T, then T's level + the yield move
    rf = backtest.rf_daily(px.index, rate - real)

    held = sorted(set().union(*(st["shares"].index[st["shares"] > 1e-9] for st in base["state"].values())))
    allx = px.index
    targets, exempt, nlog = name_path(held, eligible, uhist, last_real, backtest.rebalance_dates(allx[allx >= T]),
                                      allx, sectors_at)
    inputs = extra | {"px": px, "hist": uhist, "uhist": uhist, "vix": vix, "rf": rf, "last_real": last_real,
                      "targets": {MAIN: targets}, "exempt": exempt}
    frames = {t: scenario_frame(options.cached_frame(t), T, growth[t]) for t in ["SPY", *names] if t in growth}
    last = {t: f.loc[:T].iloc[-1] for t, f in frames.items()}
    traded = pd.Series({t: x["close"] / x["adj_close"] for t, x in last.items()})  # adj_close -> price as traded
    moves = pd.Series({k: from_log(k, fpath[k].iloc[:n].sum()) for k in FACTORS})
    info = {"n": n, "rate": rate, "moves": moves, "names": nlog, "traded": traded,
            "sectors": sec_T.reindex(names).fillna("Unknown")}
    return inputs, frames, info


def run_path(extra, base, sp, seed, spread=False):
    """One path from the saved states through each saved strategy.
    -> ({name: {nav, cash, trades, flog, hedge, start}}, spy path from T, inputs, info)."""
    inputs, frames, info = market(extra, base, sp, seed, spread)
    out, T = {}, base["T"]
    # options.SCENARIO is module-wide: hold the run lock so no other dashboard run prices on the stressed market
    with backtest._SETTINGS_LOCK:
        options.use(frames, inputs["vix"], info["rate"])
        try:
            for name, state in base["state"].items():
                hedged, cfg = strategy(name)
                st = copy.deepcopy(state)
                start = st["shares"].copy()
                (nav, cash, trades), flog, h = backtest.full_run(inputs, cfg, hedged=hedged, state=st)
                out[name] = {"nav": pd.concat([base["nav"][name].iloc[-1:], nav]),
                             "cash": pd.concat([base["cash"][name].iloc[-1:], cash]),
                             "trades": trades, "flog": flog, "hedge": h, "start": start}
        finally:
            options.use()
    return out, inputs["hist"]["SPY"].loc[T:], inputs, info


def summary(nav, n, spy, flog, hedge=None, book0=0.0):
    """Path from T (nav[0]) with n stress days. Max drawdown from the value on T; recovery = trading days from T
    until the value is back to it after the trough (NaN: not within the path); hedge P&L over the stress days."""
    dd = nav / nav.cummax() - 1
    trough = dd.idxmin()
    back = nav[(nav.index > trough) & (nav >= nav.iloc[0])]
    end = nav.index[min(n, len(nav) - 1)]
    row = {"Stress return": nav[end] / nav.iloc[0] - 1, "Max drawdown": dd.min(),
           "Recovery (days)": nav.index.get_loc(back.index[0]) if len(back) and dd.min() < 0 else np.nan,
           "SPY": spy[end] / spy.iloc[0] - 1,
           "Portfolio triggers": sum(1 for e in flog if e["level"] == "Portfolio" and nav.index[0] < e["fill"] <= end)}
    if hedge is not None:
        log, _, daily = hedge
        days = (log["date"] > nav.index[0]) & (log["date"] <= end)
        cash = log.loc[days, "cash"].sum()
        book = daily.loc[:end, "book"].iloc[-1]
        if "overlay_flow" in daily:  # SPY overlay: its trades' cash and its value, like the options'
            cash += daily.loc[(daily.index > nav.index[0]) & (daily.index <= end), "overlay_flow"].sum()
            book += daily.loc[:end, "overlay_value"].iloc[-1]
        row["Hedge P&L"] = (cash + book - book0) / nav.iloc[0]
    return row


def trade_log(res, inputs, info):
    """Stock trades of one path with prices as traded and a reason: a name change (swap, add, stopped trading),
    else the portfolio trigger that filled that day, the monthly rebalance, or a daily cap trim."""
    t = res["trades"]
    t = t[t["notional"] >= 1.0]  # float dust left by a full sale, not a real trade
    names = {(e["date"], e["ticker"]): e["reason"] for e in info["names"]}
    trig = {}
    for e in res["flog"]:
        if e["level"] == "Portfolio":
            trig.setdefault(e["fill"], f"{e['trigger']}: {e['action']}")
    monthly = set(inputs["targets"][MAIN])
    k = info["traded"].reindex(t["ticker"]).fillna(1.0).to_numpy()
    return pd.DataFrame({
        "date": t["date"], "ticker": t["ticker"], "sector": info["sectors"].reindex(t["ticker"]).to_numpy(),
        "side": t["side"], "shares": t["shares"] / k, "price": t["price"] * k, "notional": t["notional"],
        "reason": [names.get((d, x)) or trig.get(d) or ("monthly rebalance" if d in monthly else "cap trim")
                   for d, x in zip(t["date"], t["ticker"])]}).reset_index(drop=True)


def holdings(res, px, info):
    """Every day from T: each name held (shares and price as traded, value, weight, price return since T), plus
    cash and the puts."""
    nav, t = res["nav"], res["trades"]
    days = nav.index
    signed = t["shares"].where(t["side"] == "Buy", -t["shares"])
    delta = signed.groupby([t["date"], t["ticker"]]).sum().unstack(fill_value=0.0)
    sh = delta.reindex(days, fill_value=0.0).cumsum().add(res["start"][res["start"].abs() > 1e-9], fill_value=0.0)
    sh = sh.fillna(0.0)
    value = sh * px.loc[days, sh.columns]
    k = info["traded"].reindex(sh.columns).fillna(1.0)
    ret0 = px.loc[days, sh.columns] / px.loc[days[0], sh.columns] - 1  # price move since the injection day
    long = pd.DataFrame({"shares": (sh / k).stack(), "price": (px.loc[days, sh.columns] * k).stack(),
                         "value": value.stack(), "return": ret0.stack()})
    long = long[long["shares"] > 1e-6]
    other = pd.DataFrame({"Cash": res["cash"], "Puts": nav - value.sum(axis=1) - res["cash"]}).stack()
    other = other[other.abs() > 0.5]  # no puts row for the unhedged variant
    long = pd.concat([long, pd.DataFrame({"value": other})]).rename_axis(["date", "ticker"]).reset_index()
    long["sector"] = info["sectors"].reindex(long["ticker"]).fillna("").to_numpy()
    long["weight"] = long["value"] / nav.reindex(long["date"]).to_numpy()
    return long.sort_values(["date", "value"], ascending=[True, False]).reset_index(drop=True)


def scenario(extra, base, sp, seed=None):
    """Deterministic path (seed) for one scenario. -> dict: rows {variant: summary}, navs, events (the first hedged
    strategy), trades and holdings {variant: DataFrame}, moves (each factor's move over the stress days), n."""
    seed = sp.get("seed", data.CFG["seed"]) if seed is None else seed
    out, spy, inputs, info = run_path(extra, base, sp, seed)
    n, first = info["n"], next(iter(out.values()))
    spy0 = extra["uhist"]["SPY"].loc[:base["T"]].iloc[-1]
    res = {"rows": {}, "navs": {"SPY": spy / spy.iloc[0] * first["nav"].iloc[0]}, "trades": {}, "holdings": {},
           "n": n, "moves": pd.DataFrame({"factor": [LABELS[k] for k in FACTORS],
                                          "move": [move_text(k, v) for k, v in info["moves"].items()],
                                          "given": [k in sp.get("shocks", {}) for k in FACTORS]})}
    for v, o in out.items():
        res["rows"][v] = summary(o["nav"], n, spy, o["flog"], o["hedge"], book_value(base["state"][v], spy0))
        res["navs"][v] = o["nav"]
        res["trades"][v] = trade_log(o, inputs, info)
        res["holdings"][v] = holdings(o, inputs["px"], info)
    res["navs"] = pd.DataFrame(res["navs"])
    hedged = [v for v in out if strategy(v)[0]]
    res["events"] = events(out[hedged[0]], n) if hedged else pd.DataFrame(columns=["date", "what", "detail"])
    res["events_of"] = hedged[0] if hedged else None
    return res


def events(o, n):
    """Trigger events and hedge trades during the stress days of the Full strategy path."""
    nav, flog, (hlog, _, _) = o["nav"], o["flog"], o["hedge"]
    end = nav.index[min(n, len(nav) - 1)]
    trig = pd.DataFrame([{"date": e["fill"], "what": "trigger", "detail": f"{e['trigger']}: {e['action']}"}
                         for e in flog if e["fill"] <= end and e["level"] == "Portfolio"], columns=["date", "what", "detail"])
    h = hlog[hlog["date"] <= end]
    hedge = pd.DataFrame({"date": h["date"], "what": "hedge " + h["layer"].astype(str), "detail": [
        f"{r.action} {r.contracts:.0f} {r.ticker} {r.strike:.1f}" + ("" if pd.isna(r.short) else f"/{r.short:.1f}") +
        f" exp {pd.Timestamp(r.expiry):%Y-%m-%d}, cash ${r.cash:+,.0f}" for r in h.itertuples()]})
    return pd.concat([trig, hedge]).sort_values("date", kind="stable").reset_index(drop=True)


def monte_carlo(extra, base, sp, paths, seed=None):
    """`paths` paths with seeds seed+1... -> (navs {variant: DataFrame days × path}, summaries DataFrame)."""
    seed = sp.get("seed", data.CFG["seed"]) if seed is None else seed
    navs, rows = {v: {} for v in base["state"]}, []
    spy0 = extra["uhist"]["SPY"].loc[:base["T"]].iloc[-1]
    for i in range(paths):
        out, spy, _, info = run_path(extra, base, sp, seed + 1 + i, spread=True)
        for v, o in out.items():
            navs[v][i] = o["nav"]
            rows.append({"path": i, "variant": v} | summary(o["nav"], info["n"], spy, o["flog"], o["hedge"],
                                                             book_value(base["state"][v], spy0)))
    return {v: pd.DataFrame(p) for v, p in navs.items()}, pd.DataFrame(rows)


def fan(navs, q=(0.05, 0.25, 0.5, 0.75, 0.95)):
    """Percentiles across paths per day (values as multiples of the value on T)."""
    return (navs / navs.iloc[0]).quantile(list(q), axis=1).T


def as_happened(runs, extra, name):
    """An in-sample crash on its own dates, from the baseline runs (real stock returns). -> {variant: summary}."""
    a, b = HISTORY[name]
    days = extra["px"].index
    T = days[days < a][-1]
    n = len(days[(days > T) & (days <= b)])
    end = days[min(days.get_loc(T) + n + S["recovery"], len(days) - 1)]
    spy = extra["hist"]["SPY"].loc[T:end]
    hlog, hdaily = extra["hedge_log"], extra["hedge_daily"]
    rows = {}
    for hedged, v in VARIANT.items():
        nav = runs[v][0].loc[T:end]
        flog = (extra["full_triggers"] if hedged else extra["triggers"]).to_dict("records")
        rows[v] = summary(nav, n, spy, flog, (hlog, None, hdaily) if hedged else None,
                          hdaily.loc[T, "book"] if hedged else 0.0)
    return rows


# ---------- terminal ----------

def check(runs, extra, days=60):
    """Done-when plumbing check: from a saved state in mid backtest, the real prices and targets through the same
    engine must give the baseline values to 1e-6 (both variants)."""
    full = runs[VARIANT[True]][0]
    T = full.index[len(full) // 2]
    end = full.index[full.index.get_loc(T) + days]
    base = saved(extra, T)
    ok = True
    for v in base["state"]:
        hedged, cfg = strategy(v)
        st = copy.deepcopy(base["state"][v])
        (nav, _, _), _, _ = backtest.full_run(extra | {"px": extra["px"].loc[:end]}, cfg, hedged=hedged, state=st)
        gap = (nav - runs[v][0].reindex(nav.index)).abs().max() / nav.iloc[0]
        ok &= gap < 1e-6
        print(f"Check: {v} from a saved state on {T:%Y-%m-%d}, {days} days: max gap {gap:.1e} of value -> "
              f"{'OK' if gap < 1e-6 else 'FAIL'}")
    return ok


def injection_date(extra):
    d = pd.Timestamp(S["date"]) if S["date"] else extra["px"].index[-1]
    return extra["px"].index[extra["px"].index <= d][-1]


def main():
    runs, _, extra = backtest.variants()
    pd.set_option("display.width", 200)
    if "--check" in sys.argv:
        check(runs, extra)
        return
    T = injection_date(extra)
    print(f"\nStress engine: presets injected on {T:%Y-%m-%d} with the Full strategy's holdings, triggers and puts "
          f"(seed {data.CFG['seed']}, {S['recovery']} recovery days)")
    base = saved(extra, T)
    rows, keep = [], {k: [] for k in ["navs", "events", "trades", "holdings", "moves"]}
    for name in PRESETS:
        sp = spec(name)
        res = scenario(extra, base, sp)
        rows += [{"scenario": name, "variant": v, "kind": sp["kind"]} | x for v, x in res["rows"].items()]
        keep["navs"].append(res["navs"].assign(scenario=name))
        keep["events"].append(res["events"].assign(scenario=name))
        keep["moves"].append(res["moves"].assign(scenario=name))
        for k in ["trades", "holdings"]:
            keep[k] += [x.assign(scenario=name, variant=v) for v, x in res[k].items()]
        if sp["kind"] == "history" and sp["in_sample"]:
            rows += [{"scenario": name, "variant": v, "kind": "as it happened"} | x
                     for v, x in as_happened(runs, extra, name).items()]
        print(f"  {name}: done", flush=True)
    table = pd.DataFrame(rows)
    fmt = {c: "{:+.1%}".format for c in ["Stress return", "Max drawdown", "SPY", "Hedge P&L"]}
    show = table.copy()
    for c, f in fmt.items():
        show[c] = show[c].map(lambda x, f=f: "-" if pd.isna(x) else f(x))
    show["Recovery (days)"] = show["Recovery (days)"].map(lambda x: "not yet" if pd.isna(x) else f"{x:.0f}")
    print(show.to_string(index=False))
    full, unh = (table[table["variant"] == VARIANT[h]].set_index(["scenario", "kind"]) for h in (True, False))
    better = (full["Max drawdown"] > unh["Max drawdown"]).mean()
    print(f"\nHedged beats unhedged on max drawdown in {better:.0%} of {len(full)} scenario runs. "
          f"Hedge P&L and recovery: stress days only / until back to the value on {T:%Y-%m-%d}.")
    OUT.mkdir(exist_ok=True)
    (OUT / "start.txt").write_text(data.CFG["dates"]["start"])  # the dashboard shows results for this start only
    table.assign(T=T).to_parquet(OUT / "summary.parquet")
    pd.concat(keep["navs"]).rename_axis("date").reset_index().to_parquet(OUT / "paths.parquet")
    for k in ["events", "trades", "holdings", "moves"]:
        pd.concat(keep[k]).to_parquet(OUT / f"{k}.parquet")
    if "--paths" in sys.argv:
        k = int(sys.argv[sys.argv.index("--paths") + 1]) if len(sys.argv) > sys.argv.index("--paths") + 1 else S["paths"]
        fans = []
        for name in PRESETS:
            nv, summ = monte_carlo(extra, base, spec(name), k)
            fans += [fan(p).rename(columns=str).assign(scenario=name, variant=v) for v, p in nv.items()]
            q = summ.groupby("variant")["Max drawdown"].quantile([0.05, 0.5]).unstack()
            print(f"{name}: {k} paths, max drawdown median / 5th pct: " +
                  ", ".join(f"{v} {r[0.5]:+.1%} / {r[0.05]:+.1%}" for v, r in q.iterrows()), flush=True)
            pd.concat(fans).rename_axis("date").reset_index().to_parquet(OUT / "fan.parquet")  # after each preset
    print(f"Saved to {OUT}. Dashboard: Stress tab.")


if __name__ == "__main__":
    main()
