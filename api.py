"""HTTP API over the engine for the React front end (web/). Run: uv run uvicorn api:app --port 8000
Every number comes from the same engine calls and views.py tables as the Streamlit app (app.py).

A run is backtest.variants() for one start date and set of Settings overrides. It takes 75 s to 4 min cold, so it
runs in the background: POST /api/runs starts it (or finds it), GET /api/runs/{id} says when it is done, and the
screen endpoints read it. Engine runs take turns (backtest.portfolio_settings holds a lock around portfolio.P).
shortcut: runs are kept in memory for the life of the process; restart after changing engine code or data."""
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import backtest
import cache
import data
import hedging
import options
import portfolio
import risk
import sandbox
import stress
import universe
import validate
import views

app = FastAPI(title="Stress Lab API")
app.add_middleware(GZipMiddleware, minimum_size=2000)
POOL = ThreadPoolExecutor(max_workers=1)
RUNS = {}  # run id -> Future of (navs, table, trades, extra)
RUN_START = {}  # run id -> its start date
SPY = "SPY buy & hold"
DEFAULT_START = data.CFG["dates"]["start"]  # config.toml's; data.CFG's is switched by runs on another start


# ---------- JSON helpers: NaN / NaT -> null, dates -> YYYY-MM-DD ----------

def num(x, n=None):
    """A JSON-safe value; floats rounded to n decimals (None: kept whole, so formats match app.py exactly)."""
    if x is None or (isinstance(x, float) and not math.isfinite(x)) or x is pd.NaT:
        return None
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return f"{pd.Timestamp(x):%Y-%m-%d}"
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x) if n is None else round(float(x), n)
    return x


def col(values, n=6):  # n=None keeps full precision, for numbers shown as text
    return [num(v, n) for v in values]


def day(ix):
    return [f"{d:%Y-%m-%d}" for d in ix]


def rows(df, n=None):
    """DataFrame -> list of {column: value}."""
    return [{k: num(v, n) for k, v in r.items()} for r in df.to_dict("records")]


# ---------- runs ----------

class RunIn(BaseModel):
    start: str | None = None
    port: dict = {}
    trig: dict = {}
    hedge: dict = {}


def _run(start, port, trig, hedge):
    runs, table, extra = backtest.variants(start, trig=trig, hedge=hedge, port=port)
    navs = pd.DataFrame({k: nav for k, (nav, _, _) in runs.items()})
    trades = {k: t for k, (_, _, t) in runs.items()}
    return navs, table, trades, extra


ALLOWED = {part: {k for sec, k, *_ in views.SETTING_FIELDS if views.SECTION_OF[sec] == cfg}
           for part, cfg in [("port", "portfolio"), ("trig", "triggers"), ("hedge", "hedging")]}


def built_starts():
    """Every start date with a built universe (`START=<date> uv run backtest.py` builds one)."""
    return sorted(p.name for p in universe.SELECTIONS.iterdir() if (p / f"keep_{p.name[:4]}.txt").exists())


def start_run(r: RunIn):
    start = r.start or DEFAULT_START
    if start not in built_starts():
        raise HTTPException(400, f"No backtest built for {start}")
    for part, keys in ALLOWED.items():  # trust boundary: only the Settings fields reach the engine's config
        bad = set(getattr(r, part)) - keys - ({"sandbox_legs"} if part == "hedge" else set())
        if bad:
            raise HTTPException(400, f"Unknown {part} settings: {', '.join(sorted(bad))}")
    # shortcut: module-wide, as in app.py (saved stress and walk-forward results follow it); one start at a time
    data.CFG["dates"]["start"] = start
    if r.hedge.get("sandbox_legs"):  # "Hedged: sandbox": the legs as the engine takes them (sandbox.to_engine)
        r.hedge["sandbox_legs"] = tuple(tuple(x) for x in r.hedge["sandbox_legs"])
    rid = cache.key(start, r.port, r.trig, r.hedge)
    if rid not in RUNS or (RUNS[rid].done() and RUNS[rid].exception()):  # a failed run is tried again
        RUNS[rid] = POOL.submit(_run, start, r.port, r.trig, r.hedge)
    RUN_START[rid] = start
    return rid


def status(rid):
    f = RUNS.get(rid)
    if f is None:
        return "missing"
    if not f.done():
        return "running"
    return "error" if f.exception() else "done"


def result(rid):
    s = status(rid)
    if s == "missing":
        raise HTTPException(404, "No such run: start it with POST /api/runs")
    if s == "running":
        raise HTTPException(409, "Still running")
    if s == "error":
        raise HTTPException(500, f"The run failed: {RUNS[rid].exception()}")
    return RUNS[rid].result()


@app.post("/api/runs")
def post_run(r: RunIn):
    rid = start_run(r)
    return {"run": rid, "status": status(rid), "start": RUN_START.get(rid)}


@app.get("/api/runs/{rid}")
def get_run(rid: str):
    s = status(rid)
    out = {"run": rid, "status": s, "start": RUN_START.get(rid)}
    if s == "error":
        out["error"] = str(RUNS[rid].exception())
    return out


# ---------- Performance ----------

PERF = {}  # run id -> payload


@app.get("/api/runs/{rid}/performance")
def performance(rid: str):
    if rid in PERF:
        return PERF[rid]
    navs, table, trades, extra = result(rid)
    full, trig = extra["full_variant"], extra["trigger_variant"]
    with backtest.portfolio_settings(extra["port"]):
        main = portfolio.main()
    tl = extra["full_triggers"]
    port_ev = tl[tl["level"] == "Portfolio"]
    dfn, TT = views.defence(navs, extra)
    eps = views.episodes(navs, full)
    grids = {k: views.monthly_grid(navs[k]) for k in navs}
    turn = {}
    for k in views.strategies(extra):
        traded, costs = views.turnover(navs, trades, extra, k)
        ix = traded.index.union(costs.index)
        turn[k] = {"months": day(ix), "traded": {c: col(traded[c].reindex(ix, fill_value=0.0), 2) for c in traded},
                   "costs": {c: col(costs[c].reindex(ix, fill_value=0.0), 2) for c in costs}}
    PERF[rid] = out = {
        "meta": {"start": day(navs.index[:1])[0], "end": day(navs.index[-1:])[0], "full": full, "trig": trig,
                 "main": main, "strategies": list(navs), "hedged": list(extra["full_strategies"]),
                 "optimisers": list(portfolio.OPTIMISERS), "with_weights": views.strategies(extra),
                 "shown": [k for k in navs if k in set(backtest.ALL_STRATEGIES) | {SPY}],
                 "cap": backtest.CAP["total"], "reserve": backtest.CAP["reserve"],
                 "slippage_bps": backtest.COSTS["slippage_bps"], "slippage_bps_stress": backtest.COSTS["slippage_bps_stress"],
                 "stress_vix": backtest.COSTS["stress_vix"], "target_holdings": portfolio.P["target_holdings"],
                 "triggers": {k: num(v) for k, v in TT.items()}},
        "dates": day(navs.index),
        "nav": {k: col(navs[k], 2) for k in navs},
        "dd": {k: col(backtest.drawdown(navs[k])) for k in navs},
        "events": rows(port_ev[["decision", "fill", "trigger", "action"]].assign(nav=navs[full].reindex(port_ev["fill"]).values), 2),
        "trigger_log": rows(tl),
        "stock_events": int(len(tl) - len(port_ev)),
        "defence": {"vix_hi": col(dfn["vix_hi"].astype(float), 0), "tight": col(dfn["tight"].astype(float), 0),
                    "derisked": col(dfn["derisked"], 4),
                    "share": {"tight": num(dfn["tight"].mean()), "some_cash": num((dfn["derisked"] > 0).mean()),
                              "avg_cash": num(dfn["derisked"].mean()), "vix_hi": num(dfn["vix_hi"].mean())}},
        "episodes": rows(eps),
        "metrics": {"cols": list(table.columns), "rows": {k: col(table.loc[k].values, None) for k in table.index}},
        "monthly": {k: {"years": [int(y) for y in g.index], "cells": [col(r_) for r_ in g.values]} for k, g in grids.items()},
        "turnover": turn,
    }
    return out


@app.get("/api/runs/{rid}/trades/{name}")
def trades_of(rid: str, name: str):
    trades = result(rid)[2]
    if name not in trades:
        raise HTTPException(404, f"No strategy named {name}")
    return rows(trades[name])


# ---------- Risk ----------

def strategy(rid, name):
    navs, table, trades, extra = result(rid)
    if name not in navs:
        raise HTTPException(404, f"No strategy named {name}")
    return navs, table, trades, extra


@app.get("/api/runs/{rid}/risk/{name}")
def risk_of(rid: str, name: str):
    navs, _, _, extra = strategy(rid, name)
    nav, rv = navs[name], views.rolling(navs, extra, name)
    var = {}
    for lv in (0.95, 0.99):
        vc = risk.var_cvar(nav, lv)
        var[str(lv)] = {"dates": day(vc.index), **{c: col(vc[c]) for c in ["return", "hist_var", "hist_cvar", "norm_var"]},
                        "breach": [bool(b) for b in vc["breach"]]}
    r = nav.pct_change().dropna()
    held = name in extra["weights"]
    weekly = list(nav.index[::5]) + ([nav.index[-1]] if (len(nav) - 1) % 5 else [])
    return {"dates": day(rv.index), **{k: col(rv[k]) for k in ["20d", "EWMA", "252d", "sharpe", "beta"]},
            "var": var, "var_window": risk.R["var_window"], "returns": col(r), "skew": num(r.skew()), "kurt": num(r.kurt()),
            "fills": day(extra["path"]) if held else [], "weekly": day(weekly) if held else []}


@app.get("/api/runs/{rid}/riskc/{name}/{fill}")
def riskc_of(rid: str, name: str, fill: str):
    _, _, _, extra = strategy(rid, name)
    rc = views.risk_contributions(extra, name, pd.Timestamp(fill))
    return {"names": views.full_names(list(rc.index)), "weight": col(rc["weight"]), "risk": col(rc["risk"])}


@app.get("/api/runs/{rid}/norebal/{name}")
def norebal_of(rid: str, name: str, d0: str, d1: str):
    navs, _, _, extra = strategy(rid, name)
    reb, drift = views.no_rebalance(navs, extra, name, pd.Timestamp(d0), pd.Timestamp(d1))
    return {"dates": day(reb.index), "rebalanced": col(reb, 2), "held_dates": day(drift.index), "held": col(drift, 2),
            "gap": num(reb.iloc[-1] / drift.iloc[-1] - 1)}


# ---------- Frontiers ----------

EF1 = {}  # (run id, fill) -> risk.ef1 output


def ef1_on(rid, fill):
    if (rid, fill) not in EF1:
        extra = result(rid)[3]
        with backtest.portfolio_settings(extra["port"]):  # the Settings tab's caps and risk lookback
            EF1[rid, fill] = risk.ef1(extra["hist"], extra["path"], backtest.sector_lookup(), fill)
    return EF1[rid, fill]


def ef1_json(rid, fill, name):
    e, extra = ef1_on(rid, fill), result(rid)[3]
    return {"date": day([fill])[0], "tickers": list(e["stocks"].index), "vol": col(e["stocks"]["vol"]), "ret": col(e["stocks"]["ret"]),
            "free": {"vol": col(e["free"]["vol"]), "ret": col(e["free"]["ret"])},
            "capped": {"vol": col(e["capped"]["vol"]), "ret": col(e["capped"]["ret"])},
            "min_var": [num(x) for x in e["min_var"]], "max_sharpe": [num(x) for x in e["max_sharpe"]], "rf": num(e["rf"]),
            "actual": [num(x) for x in risk.actual_point(e, extra["weights"][name].loc[fill])]}


@app.get("/api/runs/{rid}/ef1")
def ef1(rid: str, name: str, fill: str | None = None, all: bool = False):
    """One rebalance (fill; the last when left out), or every rebalance with all=true (the animation; about a minute
    the first time)."""
    extra = result(rid)[3]
    if name not in extra["weights"]:
        raise HTTPException(404, f"{name} has no daily weights")
    fills = list(extra["path"])
    with backtest.portfolio_settings(extra["port"]):
        cov_window = portfolio.P["cov_window"]
    pick = fills if all else [pd.Timestamp(fill)] if fill else fills[-1:]
    return {"fills": day(fills), "cov_window": cov_window, "frames": [ef1_json(rid, f, name) for f in pick]}


EF2 = {}


@app.get("/api/runs/{rid}/ef2")
def ef2(rid: str):
    navs, table, trades, extra = result(rid)
    if rid not in EF2:
        with backtest.portfolio_settings(extra["port"]):  # the Settings tab's caps
            EF2[rid] = risk.ef2(extra)
    rand, strat, pctl = EF2[rid]
    real = table.loc[extra["full_strategies"]]
    beats = lambda c, v: num((rand[c] < v).mean())
    return {"rand": {c: col(rand[c]) for c in ["Volatility", "CAGR", "Sharpe", "Max drawdown"]},
            "strat": [{"name": k, **{c: num(strat.at[k, c]) for c in ["Volatility", "CAGR", "Sharpe", "Max drawdown"]},
                       "beats_sharpe": num(pctl.at[k, "Sharpe beats"]), "beats_dd": num(pctl.at[k, "Max DD beats"])} for k in strat.index],
            "real": [{"name": k, **{c: num(real.at[k, c]) for c in ["Volatility", "CAGR", "Sharpe", "Max drawdown"]},
                      "beats_sharpe": beats("Sharpe", real.at[k, "Sharpe"]), "beats_dd": beats("Max drawdown", real.at[k, "Max drawdown"])}
                     for k in real.index],
            "spy": {c: num(table.at[SPY, c]) for c in ["Volatility", "CAGR"]}, "full": extra["full_variant"],
            "n": len(rand), "median_cagr": num(rand["CAGR"].median()), "reserve": backtest.CAP["reserve"], "seed": data.CFG["seed"]}


# ---------- Portfolio ----------

def replay_json(h, nav, trades):
    """A replay (Portfolio and Stress): holdings per frame day with their colour group, the value line, and each
    frame day's buys and sells."""
    hg, top, order = views.sector_groups(h)
    days = sorted(hg["date"].unique())
    tr = {}
    for d in days:
        t = trades[trades["date"] == d]
        tr[day([d])[0]] = {"b": list(dict.fromkeys(t.loc[t["side"] == "Buy", "ticker"])),
                           "s": list(dict.fromkeys(t.loc[t["side"] == "Sell", "ticker"]))}
    tickers = [t for t in hg["ticker"].unique() if t not in views.OFF_BOOK]
    return {"days": day(days), "top": top, "order": order, "rel": {"dates": day(nav.index), "y": col(nav / nav.iloc[0])},
            "h": {"d": day(hg["date"]), "t": list(hg["ticker"]), "w": col(hg["weight"]), "g": list(hg["group"]),
                  "s": list(hg["sector"]),  # stress holdings also carry value, shares, price and return
                  **{c: col(hg[c]) for c in ["value", "shares", "price", "return"] if c in hg}},
            "names": dict(zip(tickers, views.full_names(tickers))), "trades": tr}


@app.get("/api/runs/{rid}/portfolio/{name}")
def portfolio_of(rid: str, name: str):
    navs, table, trades, extra = strategy(rid, name)
    if name not in extra["weights"]:
        raise HTTPException(404, f"{name} has no daily weights")
    w = extra["weights"][name]
    held = pd.Series({f: len(h) for f, (_, h) in extra["path"].items()})
    log = extra["log"]
    P = portfolio.P | extra["port"]  # with the Settings overrides
    c = extra["caps"].loc[name]
    order = [t for t in w.mean().sort_values(ascending=False).index if w[t].max() > 0]
    sw = views.sector_weights(extra, name)
    return {
        "rules": {k: num(P[k]) for k in ["max_swaps", "swap_margin", "adds_per_month", "target_holdings", "max_weight", "max_sector", "turnover"]},
        "stats": {"names_now": int((w.iloc[-1] > 1e-6).sum()), "held_last": int(held.iloc[-1]),
                  "swaps": int(log["reason"].str.startswith("swapped for").sum()), "max_stock": num(c["max stock"]),
                  "max_sector": num(c["max sector"]), "days_over": int(c["stock days over"] + c["sector days over"])},
        "weights": {"dates": day(w.index), "order": order, "w": {t: col(w[t], 4) for t in order}, "cash": col(1 - w.sum(axis=1), 4)},
        "sectors": {"dates": day(sw.index), "order": list(sw.mean().sort_values(ascending=False).index),
                    "w": {k: col(sw[k], 4) for k in sw.columns}},
        "log": rows(log.iloc[::-1]),
        "replay": replay_json(views.rebalance_holdings(extra, name), navs[name], trades[name]),
    }


# ---------- Hedging ----------

HV = {}  # (run id, strategy) -> views.hedge_views


def hedge_views(rid, name):
    if (rid, name) not in HV:
        navs, _, _, extra = result(rid)
        HV[rid, name] = views.hedge_views(navs, extra, name)
    return HV[rid, name]


def hedged(rid, name):
    navs, table, trades, extra = result(rid)
    if name not in extra["hedge_runs"]:
        raise HTTPException(404, f"{name} is not a hedged strategy")
    return navs, table, trades, extra


HEDGE_COLS = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar", "Beta", "Hedge cost / yr", "Hedge P&L / yr", "Final value"]


@app.get("/api/runs/{rid}/hedging/{name}")
def hedging_of(rid: str, name: str):
    """Everything on the Hedging section for one hedged strategy that doesn't depend on a picked date or period."""
    navs, table, trades, extra = hedged(rid, name)
    twin = extra["trigger_variant"]
    with backtest.portfolio_settings(extra["port"]):
        main = portfolio.main()
    HG = views.hedge_config(extra, name)
    hlog, hbook, hdaily = extra["hedge_runs"][name]
    hs = hedging.summary(hlog, hdaily, navs[name])
    hv = hedge_views(rid, name)
    regime = {}
    if HG["regime"] and "regime" in hdaily:
        rs = hdaily["regime"].dropna().value_counts(normalize=True)
        regime = {k: num(v) for k, v in rs.reindex(list(hedging.REGIMES)).dropna().items()}
    gap_r, gap_d = views.hedge_gaps(navs, name, twin)
    paid, got, by_layer = views.cost_payoff(hlog, hdaily)
    episodes = views.in_sample_episodes(navs)
    periods = views.ladder_periods(navs, episodes)
    pos = hv["positions"]
    spy_pos = pos[pos["ticker"] == "SPY"]
    x, y, avg, bad, offset = views.down_days(hv, navs[name])
    ex = hv["exposure"]
    gk = views.greeks(hbook, hdaily)
    used = hdaily["spent_12m"] / hdaily["total"]
    groups = {}
    for by in ["Year", "Market episode"]:
        g = views.pnl_groups(hv["pnl"], by, episodes)
        groups[by] = {"labels": list(g.index), "layers": {c: col(g[c], 2) for c in g.columns}, "net": col(g.sum(axis=1), 2)}
    cfg = {k: (list(v) if isinstance(v, (tuple, list)) else num(v) if not isinstance(v, str) else v) for k, v in HG.items()
           if k in ["delta_target", "delta_band", "gamma_band", "overlay", "regime", "base_moneyness", "base_ratio", "topup_strikes",
                    "topup_ratio", "stock_strikes", "stock_min_weight", "stock_min_score", "monetise", "budget", "reserve_floor"]}
    return {
        "twin": twin, "main": main, "hedged": list(extra["full_strategies"]), "cfg": cfg, "regime": regime,
        "summary": {k: num(v) for k, v in hs.items()},
        "table": {"cols": HEDGE_COLS, "rows": {k: [num(table.at[k, c]) for c in HEDGE_COLS] for k in [main, twin, *extra["full_strategies"]]}},
        "dates": day(navs.index), "gap_r": col(gap_r), "gap_d": col(gap_d),
        "ahead": num((gap_r.dropna() > 0).mean()), "shallower": num((gap_d > 1e-9).mean()),
        "budget": {"dates": day(used.index), "used": col(used), "max": num(hedging.budget_check(hlog)), "blocked": int(hdaily["blocked"].sum())},
        "cost": {"dates": day(hdaily.index), "paid": col(paid, 2), "got_book": col(got + hdaily["book"], 2), "net": col(got + hdaily["book"] - paid, 2),
                 "layers": [{"layer": k, **{c: num(r[c]) for c in ["trades", "paid", "received", "costs"]}} for k, r in by_layer.iterrows()]},
        "groups": groups,
        "periods": {k: day([a, b]) for k, (a, b) in periods.items()},
        "spy_positions": rows(spy_pos[["layer", "strike", "short", "opened", "closed", "outcome", "net", "contracts", "paid", "received", "value"]]),
        "spy_px": (lambda p: {"dates": day(p.index), "px": col(p, 4)})(views.spy_traded(navs.index[0], navs.index[-1])),
        "down": {"dates": day(x.index), "x": col(x), "y": col(y), "avg_x": col(avg["x"]), "avg_y": col(avg["y"]),
                 "n_bad": int(bad.sum()), "offset": num(offset), "cost": num(-y[~bad].mean() * 252)},
        "exposure": {"dates": day(ex.index), **{c: col(ex[c]) for c in ex.columns}},
        "greeks": {"dates": day(gk.index), **{c: col(gk[c], 2) for c in gk.columns}},
        "stock_today": num((navs[name] * (1 - backtest.CAP["reserve"])).iloc[-1]),
        "book_days": day(sorted(hbook["date"].unique())), "n_log": len(hlog),
    }


@app.get("/api/runs/{rid}/hedging/{name}/book")
def hedge_book_on(rid: str, name: str, d: str):
    """The positions open on day d, the spot × vol repricing grid, and the payoff at expiry per layer."""
    extra = hedged(rid, name)[3]
    hbook = extra["hedge_runs"][name][1]
    ob = hbook[hbook["date"] == pd.Timestamp(d)]
    moves, shifts, grid = views.book_grid(ob, d)
    xs, pay = views.book_payoff(ob)
    return {"open": rows(ob[["layer", "ticker", "contracts", "strike", "short", "expiry", "spot", "vol", "value", "delta", "vega", "theta"]]),
            "grid": {"moves": [f"{m:+.0%}" for m in moves], "shifts": [f"{v * 100:+.0f} pts" for v in shifts], "z": [col(r_, 2) for r_ in grid]},
            "payoff": {"x": col(xs), "layers": {k: col(v, 2) for k, v in pay.items()}}}


@app.get("/api/runs/{rid}/hedging/{name}/frames")
def hedge_frames(rid: str, name: str, a: str, b: str):
    """The hedge book animation for [a, b]: every open option per frame, what traded since the last frame, and the
    hedge P&L and open book value over the period."""
    navs, _, _, extra = hedged(rid, name)
    hdaily = extra["hedge_runs"][name][2]
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    fr, notes, days = views.book_frames(extra, name, a, b)
    cum = hedge_views(rid, name)["pnl"].sum(axis=1).loc[a:b].cumsum()
    bookv = hdaily["book"].loc[a:b]
    return {"days": day(days), "notes": {day([k])[0]: v for k, v in notes.items()},
            "rows": {"d": day(fr["date"]), **{c: col(fr[c]) for c in ["m", "m_short", "dte", "contracts", "strike", "value", "delta"]},
                     "layer": list(fr["layer"]), "ticker": list(fr["ticker"])},
            "cum": {"dates": day(cum.index), "y": col(cum, 2), "at": {day([d])[0]: num(cum.asof(d), 2) for d in days}},
            "book": {"dates": day(bookv.index), "y": col(bookv, 2)}}


@app.get("/api/runs/{rid}/hedge-log/{name}")
def hedge_log(rid: str, name: str):
    return rows(hedged(rid, name)[3]["hedge_runs"][name][0])


COMPARE = {}


@app.get("/api/runs/{rid}/hedge-compare")
def hedge_compare(rid: str):
    """The other hedge designs (hedging.VARIANTS through the full strategy; about 3 minutes the first time)."""
    navs, table, _, extra = result(rid)
    if rid not in COMPARE:
        COMPARE[rid] = backtest.hedge_variants(extra)
    comp, comp_navs = COMPARE[rid]
    twin, full = extra["trigger_variant"], extra["full_variant"]
    rows_ = pd.concat([table.loc[[twin, full], HEDGE_COLS], comp[HEDGE_COLS]])
    budget = {k: num(comp.at[k, "Budget used (max)"]) for k in comp.index} | {full: num(hedging.budget_check(extra["hedge_runs"][full][0]))}
    return {"cols": HEDGE_COLS, "rows": {k: [num(rows_.at[k, c]) for c in HEDGE_COLS] for k in rows_.index}, "budget": budget,
            "navs": {"dates": day(navs.index), twin: col(navs[twin], 2), full: col(navs[full], 2)},
            "comp": {"dates": day(comp_navs.index), **{k: col(comp_navs[k], 2) for k in comp_navs}}}


# ---------- Option pricer (no run needed) ----------

OM = {}


@app.get("/api/option-model")
def option_model():
    if "om" not in OM:
        OM["om"] = views.option_model()
    om = OM["om"]
    if om is None:
        return {"saved": False}
    fit, _, err = om
    o = options.OPT
    buckets = [{"bucket": b, **{k: num(fit[b].get(k, 0)) for k in ["premium", "power", "vix_power", "skew", "curv"]},
                "smiles": int(fit[b].get("smiles", 0)),
                "start": {k: str(o.get(f"{k}_{b}", 0)) for k in ["premium", "power", "vix_power", "skew", "curv"]},  # as written in config
                "vol_err": num(g["vol_err"].abs().median()), "price_err": num(g["price_err"].abs().median()), "inside": num(g["inside"].mean())}
               for b, g in err.groupby("bucket")]
    names = sorted(err["ticker"].unique(), key=lambda t: (t != "SPY", t))
    by = err.groupby(["bucket", "date"]).agg(vol_err=("vol_err", "median"), price_err=("price_err", "median"))
    over = {bk: {"dates": day(by.loc[bk].index), "vol_err": col(by.loc[bk]["vol_err"]), "price_err": col(by.loc[bk]["price_err"])}
            for bk in ["index", "stock"] if bk in by.index.get_level_values(0)}
    spy = err[err["ticker"] == "SPY"].groupby("date").agg(ratio=("vix_ratio", "first"), err=("vol_err", "median"))
    lo, hi = o["vix_clip"]
    outside = [{"name": n, "days": len(g), "err": num(g["err"].median())} for n, g in
               [("above the cap", spy[spy["ratio"] > hi]), ("below the floor", spy[spy["ratio"] < lo])] if len(g)]
    return {"saved": True, "buckets": buckets, "names": names,
            "days": {t: day(sorted(err.loc[err["ticker"] == t, "date"].unique())) for t in names},
            "over_time": over, "vix": {"dates": day(spy.index), "ratio": col(spy["ratio"]), "clip": [lo, hi], "n": len(spy), "outside": outside}}


@app.get("/api/option-model/smile")
def option_smile(t: str, d: str):
    err = option_model() and OM["om"][2]
    g, grid, model = views.smile(err, t, pd.Timestamp(d))
    return {"real": {"m": col(g["moneyness"]), "vol": col(g["vol"])}, "grid": col(grid), "model": col(model),
            "expiry": day([g["expiration"].iloc[0]])[0], "dte": int(g["dte"].iloc[0]), "spot": num(g["spot"].iloc[0])}


# ---------- Stress ----------

def stress_json(sp, day_, res, fans, ps=None):
    """A scenario result for the Stress section: value paths, results table, factor moves, the trigger and hedge log,
    and per strategy the replay (holdings with values) and the stock trades."""
    rel = res["navs"] / res["navs"].iloc[0]
    out = {"name": sp["name"], "day": day([day_])[0], "note": views.scenario_note(sp, day_), "n": int(res["n"]),
           "paths": {"dates": day(rel.index), **{c: col(rel[c]) for c in rel.columns}},
           "rows": {k: {c: num(v) for c, v in r.items() if not isinstance(v, (pd.Timestamp, str))} for k, r in res["rows"].items()},
           "moves": rows(res["moves"]), "events": rows(res["events"]), "events_of": res.get("events_of") or stress.VARIANT[True],
           "variants": {}}
    if fans:
        first = next(iter(fans))
        f = fans[first]
        out["fan"] = {"name": first, "dates": day(f.index), **{str(q): col(f[q]) for q in f.columns}}
    for v, h in res["holdings"].items():
        nav = h.groupby("date")["value"].sum()
        tr = res["trades"][v]
        out["variants"][v] = {"replay": replay_json(h, nav, tr), "trades": rows(tr)}
    if ps is not None:
        q = ps.groupby("variant")[["Max drawdown", "Stress return", "Hedge P&L"]].quantile([0.05, 0.5, 0.95]).unstack()
        out["percentiles"] = {v: {f"{m}|{p}": num(q.at[v, (m, p)]) for m, p in q.columns} for v in q.index}
    return out


@app.get("/api/stress")
def stress_presets(start: str | None = None):
    """The saved presets (uv run stress.py): the max-drawdown table and the injection day, and the builder's choices."""
    saved = views.stress_saved(start)
    base = {"presets": list(stress.PRESETS), "factors": list(stress.FACTORS), "labels": dict(stress.LABELS),
            "shapes": list(stress.SHAPES), "recovery": stress.S["recovery"], "preview": stress.S["preview"], "seed": data.CFG["seed"]}
    if saved is None:
        return base | {"saved": False}
    summ = saved["summary"]
    wide = summ.pivot_table(index=["scenario", "kind"], columns="variant", values="Max drawdown", sort=False)
    spy = summ.groupby(["scenario", "kind"], sort=False)["SPY"].first()
    return base | {"saved": True, "day": day([saved["day"]])[0], "variants": list(wide.columns),
                   "table": [{"scenario": s_, "kind": k_, "dd": col(r_, None), "spy": num(spy[(s_, k_)])} for (s_, k_), r_ in wide.iterrows()]}


PRESET = {}


@app.get("/api/stress/preset/{name}")
def stress_preset(name: str, start: str | None = None):
    if name not in stress.PRESETS:
        raise HTTPException(404, f"No preset named {name}")
    key = (start or data.CFG["dates"]["start"], name)
    if key not in PRESET:
        saved = views.stress_saved(key[0])
        if saved is None:
            raise HTTPException(404, "No saved preset results: run `uv run stress.py`")
        sp, res, fans = views.preset_result(saved, name)
        PRESET[key] = stress_json(sp, saved["day"], res, fans)
    return PRESET[key]


class StressIn(BaseModel):
    preset: str | None = None  # a preset keeps its own settings; only the day, recovery and paths apply
    day: str
    names: list[str]
    paths: int = 0
    months: int = 3
    shape: str = "linear"
    recovery_months: int = 3
    seed: int = 0
    vol: float = 1.5
    corr: float = 0.3
    iv: float = 2.0
    moves: dict[str, float] = {}  # factor -> total move: % for prices, bp for RATES


SCEN = {}


@app.post("/api/runs/{rid}/stress")
def stress_build(rid: str, r: StressIn):
    """The scenario builder: one scenario through the chosen strategies (about a minute to reach the injection day the
    first time, then about 2 s a path each).
    shortcut: runs inside the request (no job); fine for one user at a time, a job queue if that changes."""
    navs, _, _, extra = result(rid)
    choices = {*extra["full_strategies"], extra["trigger_variant"]}
    if not r.names or not set(r.names) <= choices:
        raise HTTPException(400, "Pick at least one hedged strategy or the triggered one")
    if r.preset and r.preset in stress.PRESETS:
        sp = stress.spec(r.preset) | {"recovery": r.recovery_months * 21}
    else:
        given = {k: m / (1e4 if k == "RATES" else 100) for k, m in r.moves.items() if k in stress.FACTORS}
        if not given:
            raise HTTPException(400, "Give at least one factor a total move")
        sp = stress.spec("Flash crash") | dict(name="Custom", shocks=given, days=r.months * 21, shape=r.shape, vol=r.vol,
                                                corr=r.corr, iv=r.iv, recovery=r.recovery_months * 21, note="")
    days = extra["px"].index
    if pd.Timestamp(r.day) < days[300]:  # as Classic's date box: 300 trading days of history before the injection day
        raise HTTPException(400, f"Pick an injection day on or after {day([days[300]])[0]}")
    T = days[days <= pd.Timestamp(r.day)][-1]
    sp = sp | {"seed": r.seed}
    k = cache.key(rid, day([T])[0], sp, r.paths, r.names)
    if k not in SCEN:
        def build():
            base = stress.saved(extra, T, tuple(r.names))
            res = stress.scenario(extra, base, sp)
            fans = ps = None
            if r.paths:
                mc, ps = stress.monte_carlo(extra, base, sp, r.paths)
                fans = {v: stress.fan(p) for v, p in mc.items()}
            return stress_json(sp, T, res, fans, ps) | {"paths_n": r.paths}
        # on disk too, so a server restart doesn't rebuild it; stress.py is not in cache.CODE, so its text joins the key
        disk = cache.key(cache.inputs(RUN_START.get(rid, DEFAULT_START)), (data.ROOT / "stress.py").read_text(), k)
        SCEN[k] = cache.load_or_run("scenario", disk, build)
    return SCEN[k]


# ---------- Options Sandbox ----------

@app.get("/api/runs/{rid}/sandbox")
def sandbox_meta(rid: str):
    navs, _, _, extra = result(rid)
    last = navs.index[-1]
    unds = ["SPY", *sorted(t for t in extra["px"].columns if t != "SPY")]
    return {"goals": sandbox.GOALS, "templates": {k: {"legs": [dict(zip(sandbox.COLS, l)) for l in v[0]], "with_port": v[1], "about": v[2]}
                                                  for k, v in sandbox.TEMPLATES.items()},
            "underlyings": unds, "first": day([max(navs.index[0], pd.Timestamp(options.OPT["chains_start"]))])[0],
            "last": day([last])[0], "glossary": sandbox.GLOSSARY, "cap": backtest.CAP["total"], "budget": hedging.H["budget"],
            "portfolio": backtest.CAP["total"] * (1 - backtest.CAP["reserve"])}


class Leg(BaseModel):
    side: int
    kind: str
    strike: float
    months: int
    size: float


class SandboxIn(BaseModel):
    und: str = "SPY"
    day: str
    legs: list[Leg]
    with_port: bool = True


@app.post("/api/sandbox/price")
def sandbox_price(r: SandboxIn):
    if not r.legs:
        raise HTTPException(400, "Add at least one leg")
    legs = pd.DataFrame([l.model_dump() for l in r.legs], columns=sandbox.COLS)
    d = views.sandbox_day(r.und, r.day)
    v = views.sandbox_view(r.und, d, legs, r.with_port)
    p, sm = v["priced"], v["summary"]
    return {"day": day([d])[0], "S0": num(v["S0"]), "too_small": bool((p["contracts"] == 0).any()), "has_call": bool((p["kind"] == "call").any()),
            "summary": {"cost": num(sm["cost"]), "max_loss": num(sm["max loss"]), "max_gain": num(sm["max gain"])},
            "describe": sandbox.describe(sm, v["S0"]), "yearly": num(v["yearly"] / backtest.CAP["total"]), "first_m": v["first_m"],
            "grid": col(v["grid"]), "at_exp": col(v["at_exp"], 2), "now": col(v["now"], 2),
            "options_only": None if v["options_only"] is None else col(v["options_only"], 2),
            "legs_alone": {k: col(c, 2) for k, c in v["legs_alone"].items()},
            "priced": rows(p[["side", "kind", "strike", "months", "contracts", "strike $", "vol", "price", "cost", "delta $", "vega", "theta"]]),
            "plain": [[k, num(x)] for k, x in v["plain"]], "what_if": [[num(m), num(x)] for m, x in v["what_if"].items()],
            "engine": [list(x) for x in sandbox.to_engine(legs)]}


# ---------- Backtesting ----------

@app.get("/api/runs/{rid}/backtesting")
def backtesting(rid: str):
    navs, table, _, extra = result(rid)
    full, twin, spy = extra["full_variant"], extra["trigger_variant"], SPY
    with backtest.portfolio_settings(extra["port"]):
        main = portfolio.main()
    C, H = backtest.COSTS, hedging.H | extra["hedge_cfg"]
    bf = views.backtest_facts(navs, table, extra)
    a, b = pd.Timestamp("2020-02-14"), pd.Timestamp("2020-06-30")
    win = navs.loc[a:b]
    ev = extra["full_triggers"]
    ev = ev[(ev["level"] == "Portfolio") & ev["fill"].between(a, b)]
    cap = extra["caps"].loc[full]
    ladder = [spy, "Core 10 buy & hold", main, twin, full]
    return {
        "full": full, "twin": twin, "main": main, "d0": day(navs.index[:1])[0], "d1": day(navs.index[-1:])[0],
        "cap": backtest.CAP["total"], "reserve": backtest.CAP["reserve"], "target_holdings": portfolio.P["target_holdings"],
        "costs": {k: num(C[k]) for k in ["slippage_bps", "slippage_bps_stress", "stress_vix", "min_trade"]},
        "budget": num(H["budget"]), "commission": num(H["commission"]),
        "covid": {"dates": day(win.index), **{k: col(win[k] / win[k].iloc[0] * 1e6, 2) for k in [spy, main, full] if k in win},
                  "events": rows(ev[["decision", "fill", "trigger", "action"]].assign(y=(win[full] / win[full].iloc[0] * 1e6).reindex(ev["fill"]).values))},
        "hs": {k: num(v) for k, v in bf["hs"].items()}, "held_end": num(bf["held_end"]),
        "ladder": [{"name": k, **{c: num(table.at[k, c]) for c in ["CAGR", "Max drawdown", "Sharpe", "Final value"]}} for k in ladder if k in table.index],
        "costs_paid": num(table.at[full, "Costs paid"]),
        "years": {"year": [int(y) for y in bf["paid"].index], "paid": col(bf["paid"], 2), "got": col(bf["got"], 2)},
        "checks": {"spy_gap": num(bf["spy_gap"]), "max_stock": num(cap["max stock"]), "max_sector": num(cap["max sector"]),
                   "days_over": int(cap["stock days over"] + cap["sector days over"]), "max_weight": num(portfolio.P["max_weight"]),
                   "max_sector_cap": num(portfolio.P["max_sector"])},
        "custom": bool(extra["port"] or extra["trig"] or {k for k in extra["hedge_cfg"] if k != "sandbox_legs"}),  # Settings overrides on
    }


# ---------- Market data (no run needed) ----------

@app.get("/api/market")
def market():
    tickers = views.cached_tickers()
    vix, rf = data.load_prices("^VIX"), data.risk_free()
    cov_path = data.DATA / "coverage.csv"
    cov = pd.read_csv(cov_path) if cov_path.exists() else None
    out = {"tickers": tickers, "rf": {"dates": day(rf.index), "y": col(rf, 4)}}
    if vix is not None:
        out["vix"] = {"dates": day(vix.index), "y": col(vix["close"], 2)}
    if cov is not None:
        bad = cov[cov["status"] != "ok"]
        out["coverage"] = {"ok": int((cov["status"] == "ok").sum()), "n": len(cov), "cols": list(bad.columns), "rows": [[str(v) for v in r] for r in bad.astype(str).values]}  # str(nan) = "nan", as app.py prints it
    return out


@app.get("/api/market/today")
def market_today(run: str | None = None, name: str | None = None):
    """Last close and change on the day before it: SPY, VIX and the 11 sector ETFs (Workspace header). With a
    finished run and one of its strategies, each sector also lists that strategy's holdings on its last day."""
    def last(ticker):
        s = data.load_prices(ticker)["adj_close"].dropna()
        return s.index[-1], float(s.iloc[-1]), float(s.iloc[-1] / s.iloc[-2] - 1)
    d, spy, spy_ch = last("SPY")
    _, vix, vix_ch = last("^VIX")
    held = {}
    w = result(run)[3]["weights"].get(name) if run and name else None
    if w is not None:
        now, tmap = w.iloc[-1][w.iloc[-1] > 1e-6], data.ticker_map()
        at = backtest.sector_lookup()(w.index[-1])
        for t in now.index:
            held.setdefault(at.get(t), []).append({"ticker": t, "change": last(data.price_ticker(t, tmap))[2]})
    sectors = sorted(({"name": n, "change": last(t)[2], "holdings": sorted(held.get(n, []), key=lambda x: -x["change"])}
                      for n, t in hedging.SECTOR_ETF.items()), key=lambda x: -x["change"])
    return {"date": f"{d:%Y-%m-%d}", "spy": spy, "spy_change": spy_ch, "vix": vix, "vix_change": vix_ch, "sectors": sectors}


@app.get("/api/market/{ticker}")
def market_ticker(ticker: str):
    if ticker not in views.cached_tickers():
        raise HTTPException(404, f"No cached prices for {ticker}")
    df = data.load_prices(ticker)
    return {"dates": day(df.index), "adj_close": col(df["adj_close"], 4), "close": col(df["close"], 4)}


# ---------- Settings ----------

@app.get("/api/settings")
def settings():
    """The Settings form: every field with its config default (in form units), the sections, the presets, the
    start dates and the saved-results folder."""
    D = {k: dict(v) for k, v in views.CONFIG.items()}
    sensitive = {k: dict(v) for k, v in D.items()}
    sensitive["triggers"] |= hedging.VARIANTS["Sensitive triggers"]["triggers"]
    form = lambda vals: {key: views.to_widget(kind, vals[views.SECTION_OF[sec]][key]) for sec, key, _, kind, _ in views.SETTING_FIELDS}
    used, n = cache.size()
    return {"starts": built_starts(), "start": DEFAULT_START,
            "fields": [{"sec": sec, "part": {"portfolio": "port", "triggers": "trig"}.get(views.SECTION_OF[sec], "hedge"), "key": key,
                        "label": label, "kind": kind, "help": help_} for sec, key, label, kind, help_ in views.SETTING_FIELDS],
            "sections": [{"title": t, "sec": sec, "note": note} for t, sec, note in views.SECTIONS],
            "optimisers": views.OPT_KEYS, "defaults": form(D), "sensitive": form(sensitive),
            "cache": {"mb": round(used / 1e6), "n": n, "max_gb": data.CFG["cache"]["max_gb"]}}


@app.post("/api/cache/clear")
def clear_cache():
    """Delete the engine results saved on disk (cache.py) and this server's in-memory results."""
    cache.clear()
    for d in (RUNS, PERF, EF1, EF2, HV, COMPARE, SCEN, PRESET, UNI):
        d.clear()
    return {"cleared": True}


@app.get("/api/runs/{rid}/vs-defaults")
def vs_defaults(rid: str):
    """The hedged strategies with these settings against the defaults (the defaults run is started if needed)."""
    navs, table, _, extra = result(rid)
    base_id = start_run(RunIn(start=RUN_START.get(rid, DEFAULT_START)))  # the defaults on the same start
    if status(base_id) != "done":
        return {"status": status(base_id)}
    base = result(base_id)[1]
    cols = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar", "Hedge cost / yr", "Hedge P&L / yr"]
    return {"status": "done", "cols": cols, "rows": [{"name": k, "defaults": [num(base.at[k, c]) for c in cols], "yours": [num(table.at[k, c]) for c in cols]}
                                                     for k in extra["full_strategies"]]}


# ---------- Universe (the frozen yearly selections; no run needed) ----------

UNI = {}  # (start, year) -> payload


@app.get("/api/universe")
def universe_years(start: str | None = None):
    start = start or data.CFG["dates"]["start"]
    return {"start": start, "years": list(views.frozen_universes(start))}


@app.get("/api/universe/{year}")
def universe_year(year: int, start: str | None = None):
    """Everything the Universe section shows for one selection year, computed as app.py's universe_tab does."""
    start = start or data.CFG["dates"]["start"]
    if (start, year) in UNI:
        return UNI[start, year]
    unis = views.frozen_universes(start)
    if year not in unis:
        raise HTTPException(404, f"No universe for {year}: run `uv run universe.py`")
    years = list(unis)
    uni = unis[year]
    asof = uni["asof"].iloc[0]
    later = [unis[y]["asof"].iloc[0] for y in years if y > year]
    end = later[0] if later else data.load_prices("SPY").index[-1]
    core, standby = uni[uni["role"] == "core"], uni[uni["role"] == "standby"]
    members = views.index_members(asof)
    ex = views.excluded(start, year)
    n_illiquid = int((ex["reason"] == "illiquid").sum())
    n_checked = len(members) - (len(ex) - n_illiquid)
    prices, spy = views.daily_prices(tuple(uni["ticker"]), asof, end)
    growth = prices / prices.iloc[0]
    ret = growth.iloc[-1] - 1
    bt = views.betas(asof, tuple(uni["ticker"]))
    mix = pd.DataFrame({"S&P 500": members["sector"].value_counts(normalize=True),
                        "Universe": uni["sector"].value_counts(normalize=True),
                        "Core": core["sector"].value_counts(normalize=True)}).fillna(0).sort_values("S&P 500")
    # the dendrogram exactly as app.py draws it (plotly's figure factory), then the correlation in leaf order
    import plotly.figure_factory as ff
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform
    z, dist = views.clustering(asof, tuple(uni["ticker"]))
    labels = list(dist.index)
    dg = ff.create_dendrogram(dist.values, labels=labels, distfun=lambda x: squareform(x, checks=False),
                              linkagefun=lambda d: linkage(d, "ward"), color_threshold=0)
    leaf = dendrogram(z, no_plot=True, labels=labels)["ivl"]
    corr = 1 - 2 * dist.loc[leaf, leaf] ** 2  # back from distance to correlation
    counts = ex["reason"].value_counts()
    stocks = uni.assign(beta=uni["ticker"].map(bt["beta"]), corr=uni["ticker"].map(bt["corr"]), ret=uni["ticker"].map(ret))
    UNI[start, year] = out = {
        "year": year, "start": start, "first": year == years[0], "asof": day([asof])[0], "end": day([end])[0],
        "funnel": {"stage": ["In the S&P 500", "Pass data checks", "Most traded", "Universe", "Core"],
                   "n": [len(members), n_checked, n_checked - n_illiquid, len(uni), len(core)]},
        "n_sectors": int(uni["sector"].nunique()),
        "stocks": rows(stocks[["ticker", "company", "sector", "role", "score", "momentum", "vol", "dollar_vol", "beta", "corr", "ret"]]),
        "spy_ret": num(spy.iloc[-1] / spy.iloc[0] - 1),
        "growth": {"dates": day(spy.index), "spy": col(spy / spy.iloc[0] * 100),
                   "standby": col(growth[standby["ticker"]].mean(axis=1) * 100), "core": col(growth[core["ticker"]].mean(axis=1) * 100)},
        "mix": {"sectors": list(mix.index), **{c: col(mix[c]) for c in mix}},
        "dendro": {"lines": [{"x": col(t.x), "y": col(t.y)} for t in dg.data],
                   "tickvals": col(dg.layout.xaxis.tickvals), "ticktext": list(dg.layout.xaxis.ticktext)},
        "corr": {"order": leaf, "z": [col(r_, 4) for r_ in corr.values]},
        "excluded": {"n": len(ex), "reasons": [{"reason": k, "n": int(v), "examples": list(ex.loc[ex["reason"] == k, "ticker"].head(8))}
                                               for k, v in counts.items()]},
    }
    return out


@app.get("/api/universe/{year}/stock/{ticker}")
def universe_stock(year: int, ticker: str, start: str | None = None):
    """One stock and SPY, both 100 on the selection date, from a year before selection to the next one."""
    u = universe_year(year, start)
    asof, end = pd.Timestamp(u["asof"]), pd.Timestamp(u["end"])
    lp, ls = views.daily_prices((ticker,), asof - pd.DateOffset(years=1), end)
    s, m = lp[ticker] / lp[ticker].loc[asof] * 100, ls / ls.loc[asof] * 100
    return {"dates": day(s.index), "stock": col(s), "spy": col(m), "rel": num(s.iloc[-1] / 100 - 1)}


@app.get("/api/walkforward")
def walkforward(start: str | None = None):
    """The saved walk-forward runs (uv run validate.py), if they were run on the current start date."""
    p = validate.OUT / "start.txt"
    if not (p.exists() and p.read_text().strip() == (start or data.CFG["dates"]["start"])):
        return {"saved": False}
    navs_, grid = validate.load()
    wf = validate.report_data(navs_, grid)
    cols = list(grid.columns)
    picks = wf["picks"]
    # labels written exactly as app.py writes them (1.0 is "100%" in the picks and "1.0" on the sensitivity axes)
    picks_text = {k: [f"{v:.0%}" if isinstance(v, float) else str(v) for v in picks[k]] for k in cols}
    axis = {k: {"values": [num(v) for v in sorted(wf["full"][k].unique())], "labels": [str(v) for v in sorted(wf["full"][k].unique())]}
            for k in cols}
    return {"saved": True, "metric": wf["metric"], "n_settings": len(grid), "first_test": validate.V["first_test"],
            "from": day(navs_.index[:1])[0], "to": day(navs_.index[-1:])[0],
            "curves": {"dates": day(wf["curves"].index), **{k: col(wf["curves"][k]) for k in wf["curves"]}},
            "oos": {"cols": list(wf["oos"].columns), "rows": {k: col(wf["oos"].loc[k].values, None) for k in wf["oos"].index}},
            "grid": {k: list(validate.V["grid"][k]) for k in cols}, "grid_cols": cols,
            "picks": rows(picks.reset_index()), "picks_text": picks_text, "axis": axis, "full": rows(wf["full"])}


# the built front end (cd web && npm run build), so one process serves both
DIST = Path(__file__).parent / "web" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
