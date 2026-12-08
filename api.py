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
import portfolio
import validate
import views

app = FastAPI(title="Stress Lab API")
app.add_middleware(GZipMiddleware, minimum_size=2000)
POOL = ThreadPoolExecutor(max_workers=1)
RUNS = {}  # run id -> Future of (navs, table, trades, extra)
SPY = "SPY buy & hold"


# ---------- JSON helpers: NaN / NaT -> null, dates -> YYYY-MM-DD ----------

def num(x, n=6):
    if x is None or (isinstance(x, float) and not math.isfinite(x)) or x is pd.NaT:
        return None
    if isinstance(x, (pd.Timestamp, np.datetime64)):
        return f"{pd.Timestamp(x):%Y-%m-%d}"
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else round(float(x), n)
    return x


def col(values, n=6):
    return [num(v, n) for v in values]


def day(ix):
    return [f"{d:%Y-%m-%d}" for d in ix]


def rows(df, n=6):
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


def start_run(r: RunIn):
    start = r.start or data.CFG["dates"]["start"]
    rid = cache.key(start, r.port, r.trig, r.hedge)
    if rid not in RUNS or (RUNS[rid].done() and RUNS[rid].exception()):  # a failed run is tried again
        RUNS[rid] = POOL.submit(_run, start, r.port, r.trig, r.hedge)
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
    return {"run": rid, "status": status(rid)}


@app.get("/api/runs/{rid}")
def get_run(rid: str):
    s = status(rid)
    out = {"run": rid, "status": s}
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
        "metrics": {"cols": list(table.columns), "rows": {k: col(table.loc[k].values) for k in table.index}},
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


@app.get("/api/walkforward")
def walkforward():
    """The saved walk-forward runs (uv run validate.py), if they were run on the current start date."""
    p = validate.OUT / "start.txt"
    if not (p.exists() and p.read_text().strip() == data.CFG["dates"]["start"]):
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
            "oos": {"cols": list(wf["oos"].columns), "rows": {k: col(wf["oos"].loc[k].values) for k in wf["oos"].index}},
            "grid": {k: list(validate.V["grid"][k]) for k in cols}, "grid_cols": cols,
            "picks": rows(picks.reset_index()), "picks_text": picks_text, "axis": axis, "full": rows(wf["full"])}


# the built front end (cd web && npm run build), so one process serves both
DIST = Path(__file__).parent / "web" / "dist"
if DIST.exists():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="web")
