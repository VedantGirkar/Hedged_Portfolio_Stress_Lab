"""Phase 9 — walk-forward validation (PLAN.md §8). Lives here, not in backtest.py, which is past ~500 lines (§12).

    uv run validate.py            # run every grid combo (48 × ~40 s), save data/walkforward/, print the report
    uv run validate.py --report   # the report from the saved runs
    uv run validate.py --quick    # 2 combos, a smoke test (~3 min with the setup)
    uv run validate.py --check    # one combo run only to the end of first_test - 1 matches the full run (causal)

Anchored windows: train from the start to the end of year Y, test Y + 1, for every Y from first_test - 1 on. Each
combo runs once over the whole history: the engine decides at t and fills at t + 1, and option prices use the fit
on smiles up to the 1st of each month (options.month_fit), so its value up to Y-end is what a run that stopped at
Y-end would have. The training score is then metrics() on that slice. The combo with the best training score is
frozen and its next-year returns become the out-of-sample (OOS) curve.
"""
import itertools
import sys
import time

import pandas as pd

import backtest
import data
import hedging

V = data.CFG["validation"]
OUT = data.ROOT / "data" / "walkforward"


def combos():
    """Every grid combination as a DataFrame, one row per combo (index = its id)."""
    g = V["grid"]
    return pd.DataFrame(list(itertools.product(*g.values())), columns=list(g))


def label(c):
    return (f"{c['optimiser']}, {c['cov_window']}d cov, DD {c['drawdown']:.0%}, "
            f"puts {c['base_ratio']:.0%} @ {c['base_moneyness']:.0%}")


def run_combo(extra, c, px=None):
    """One combo through the full strategy (backtest.full_run). [triggers] keys are set on the shared dict for the
    run and put back after. px: a shorter price frame (the causality check). -> nav Series."""
    trig = {k: c[k] for k in c.index if k in backtest.TRIG}
    cfg = {k: c[k] for k in c.index if k in hedging.H}
    old = {k: backtest.TRIG[k] for k in trig}
    tg = backtest.monthly_targets(extra["path"], extra["hist"], extra["last_real"], backtest.sector_lookup(),
                                  [c["optimiser"]], int(c["cov_window"]))
    ex = extra | {"targets": tg} | ({"px": px} if px is not None else {})
    try:
        backtest.TRIG.update(trig)
        (nav, _, _), _, _ = backtest.full_run(ex, cfg, opt=c["optimiser"])
    finally:
        backtest.TRIG.update(old)
    return nav


def run_grid(grid):
    """Every combo in grid, saved to data/walkforward/ as they finish (navs.parquet, combos.parquet)."""
    _, _, extra = backtest.variants()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "start.txt").write_text(data.CFG["dates"]["start"])  # the dashboard shows results for this start only
    grid.to_parquet(OUT / "combos.parquet")
    navs = {}
    for n, (i, c) in enumerate(grid.iterrows(), 1):
        t = time.time()
        navs[str(i)] = run_combo(extra, c)
        pd.DataFrame(navs).to_parquet(OUT / "navs.parquet")
        print(f"{n}/{len(grid)} {label(c)}: {time.time() - t:.0f} s", flush=True)
    return pd.DataFrame(navs)


def load():
    """Saved (navs, combos) or None."""
    if not (OUT / "navs.parquet").exists():
        return None
    navs, grid = pd.read_parquet(OUT / "navs.parquet"), pd.read_parquet(OUT / "combos.parquet")
    grid.index = grid.index.astype(str)
    return navs, grid.loc[navs.columns]


def inputs(days):
    """Cash rate and SPY daily returns on days (what metrics() needs)."""
    return backtest.rf_daily(days), data.load_prices("SPY")["adj_close"].reindex(days).pct_change()


def walk_forward(navs, rf, bench, first_test=None, metric=None, switch_cost=None):
    """Anchored walk-forward on finished runs (navs: one column per combo, same days).
    -> (picks DataFrame per test year: training end, chosen combo, its training score, test-year return;
        scores DataFrame: training score of every combo, one row per test year;
        oos Series: the chosen combos' test-year returns chained, starting at 1 on the last training day).
    A change of combo at a year end costs switch_cost of value on the first test day: by default a full round trip
    of the stock sleeve at the normal slippage, an upper bound (the combos hold the same names, only weights move).
    shortcut: re-striking the base puts on a switch is not charged (~0.02% of value: 2 × 3% spread on ~0.3%)."""
    first_test, metric = first_test or V["first_test"], metric or V["metric"]
    if switch_cost is None:
        switch_cost = 2 * backtest.COSTS["slippage_bps"] / 1e4 * (1 - backtest.CAP["reserve"])
    years = sorted({y for y in navs.index.year if y >= first_test})
    picks, scores, parts = [], {}, []
    for y in years:
        train = navs[navs.index.year < y]
        s = train.apply(lambda n: backtest.metrics(n, rf, bench)[metric])
        best = s.idxmax()
        test = navs.loc[navs.index.year <= y, best].iloc[len(train) - 1:]  # last training day + the test year
        r = test.pct_change().iloc[1:]
        cost = switch_cost if picks and best != picks[-1]["combo"] else 0.0
        r.iloc[0] = (1 + r.iloc[0]) * (1 - cost) - 1
        parts.append(r)
        scores[y] = s
        picks.append({"test year": y, "train end": train.index[-1], "combo": best, "train " + metric: s[best],
                      "switch cost": cost, "test return": (1 + r).prod() - 1})
    r = pd.concat(parts)
    oos = pd.concat([pd.Series([1.0], index=[picks[0]["train end"]]), (1 + r).cumprod()])
    return pd.DataFrame(picks).set_index("test year"), pd.DataFrame(scores).T, oos


def default_combo(grid):
    """Id of the combo equal to config.toml's own settings (None if the grid doesn't contain them)."""
    now = {"optimiser": backtest.portfolio.P["optimiser"].replace("_", " ").capitalize(),
           "cov_window": backtest.portfolio.P["cov_window"]} | backtest.TRIG | hedging.H
    hit = grid[(grid == pd.Series({k: now[k] for k in grid.columns})).all(axis=1)]
    return hit.index[0] if len(hit) else None


def report_data(navs, grid):
    """Everything the report and the Performance tab show. -> dict."""
    rf, bench = inputs(navs.index)
    picks, scores, oos = walk_forward(navs, rf, bench)
    full = pd.DataFrame({k: backtest.metrics(n, rf, bench) for k, n in navs.items()}).T  # whole period, in-sample
    hindsight, dflt = full[V["metric"]].idxmax(), default_combo(grid)
    start = oos.index[0]
    curves = {"Walk-forward (out of sample)": oos}
    curves[f"Best in hindsight ({label(grid.loc[hindsight])})"] = navs[hindsight]
    if dflt is not None:
        curves["Config defaults"] = navs[dflt]
    spy = data.load_prices("SPY")["adj_close"].reindex(navs.index)
    curves["SPY buy & hold"] = spy
    curves = pd.DataFrame({k: c[c.index >= start] / c[start] for k, c in curves.items()})
    oos_table = pd.DataFrame({k: backtest.metrics(c, rf, bench) for k, c in curves.items()}).T
    return {"picks": picks.join(grid, on="combo"), "scores": scores, "curves": curves, "oos": oos_table,
            "full": full.join(grid), "hindsight": hindsight, "default": dflt, "metric": V["metric"]}


def report(navs, grid):
    r = report_data(navs, grid)
    m = r["metric"]
    print(f"\nWalk-forward, anchored: train {navs.index[0]:%Y-%m-%d} -> end of year Y, test Y + 1; pick = best training "
          f"{m} of {len(grid)} combos.\n")
    p = r["picks"]
    show = p.assign(**{"train end": p["train end"].dt.date, f"train {m}": p[f"train {m}"].map("{:.2f}".format),
                       "switch cost": p["switch cost"].map("{:.2%}".format),
                       "test return": p["test return"].map("{:+.1%}".format)})
    print(show.drop(columns=["combo"]).to_string())
    print(f"\nOut of sample {r['curves'].index[0]:%Y-%m-%d} -> {r['curves'].index[-1]:%Y-%m-%d} "
          "(hindsight and defaults are in-sample references, rebased on the same day):")
    cols = ["CAGR", "Volatility", "Sharpe", "Max drawdown", "Calmar"]
    fmt = {"CAGR": "{:.2%}", "Volatility": "{:.2%}", "Max drawdown": "{:.2%}", "Sharpe": "{:.2f}", "Calmar": "{:.2f}"}
    print(r["oos"][cols].apply(lambda col: col.map(fmt[col.name].format)).to_string())
    changes = (p[list(grid.columns)] != p[list(grid.columns)].shift()).iloc[1:].sum()
    print("\nSetting changes between consecutive picks:", ", ".join(f"{k} {v}" for k, v in changes.items()))
    full = r["full"]
    print(f"\nSensitivity, whole period {m} (mean over the other settings):")
    for k in grid.columns:
        print(f"  {k}: " + ", ".join(f"{v}: {x:.2f}" for v, x in full.groupby(k)[m].mean().items()))


def check(extra):
    """The causality claim: the default combo run only to the end of first_test - 1 equals the full run there."""
    grid = combos()
    c = grid.loc[default_combo(grid) or 0]
    cut = pd.Timestamp(V["first_test"] - 1, 12, 31)
    full, short = run_combo(extra, c), run_combo(extra, c, extra["px"].loc[:cut])
    gap = (short / full.reindex(short.index) - 1).abs()
    early = gap[gap.index <= cut - pd.Timedelta(days=45)].max()
    print(f"Check ({label(c)}): run to {cut:%Y-%m-%d} vs the full run, max |gap| {gap.max():.2e} "
          f"(before the last 45 days {early:.2e}) -> {'OK' if early < 1e-9 else 'FAIL'}")


def main():
    if "--check" in sys.argv:
        check(backtest.variants()[2])
        return
    if "--report" not in sys.argv:
        grid = combos()
        run_grid(grid.loc[[default_combo(grid) or 0, len(grid) - 1]] if "--quick" in sys.argv else grid)
    saved = load()
    if saved is None:
        sys.exit("No saved runs: uv run validate.py")
    report(*saved)


if __name__ == "__main__":
    main()
