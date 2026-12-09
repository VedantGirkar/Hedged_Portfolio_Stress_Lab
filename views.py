"""Tables behind the dashboard's charts, shared by the Streamlit app (app.py) and the API (api.py), so every UI
shows the same numbers. Pure pandas on backtest.variants() output: no Streamlit, no plotting."""
import numpy as np
import pandas as pd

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


def strategies(extra):
    """Every strategy with daily weights, the fixed-puts strategy first: the hedged ones, the triggered one, the optimisers."""
    return [*extra["full_strategies"], extra["trigger_variant"], *portfolio.OPTIMISERS]


def defence(navs, extra):
    """The flagship's defences per fill day: VIX above its trigger, tight caps, share of stocks in cash.
    -> (DataFrame vix_hi / tight / derisked, trigger settings TT)."""
    TT = backtest.TRIG | extra["trig"]
    spans = backtest.trigger_spans(extra["full_triggers"].to_dict("records"), navs.index, TT["derisk"])
    vix_hi = extra["vix"].shift().reindex(navs.index) > TT["vix"]  # the caps on a fill day read the decision day's VIX
    return pd.DataFrame({"vix_hi": vix_hi, "tight": spans["tight"], "derisked": spans["derisked"]}), TT


def episodes(navs, full):
    """The five deepest drawdowns of `full`, with SPY over the same days (peak to bottom, and its own max drawdown)."""
    eps = backtest.drawdown_episodes(navs[full])
    spy = navs["SPY buy & hold"]
    eps["spy_fall"] = [spy[t] / spy[p] - 1 for p, t in zip(eps["peak"], eps["trough"])]
    eps["spy_dd"] = [backtest.drawdown(spy.loc[p:(r if pd.notna(r) else spy.index[-1])]).min()
                     for p, r in zip(eps["peak"], eps["recovered"])]
    return eps


def monthly_grid(nav):
    """Monthly returns as year x month (1-12), plus a Year column from the first day / to the last price."""
    mr = backtest.monthly_returns(nav)
    grid = mr.groupby([mr.index.year, mr.index.month]).first().unstack()
    yearly = nav.resample("YE").last()
    grid["Year"] = (yearly / yearly.shift(fill_value=nav.iloc[0]) - 1).values
    return grid


def turnover(navs, trades, extra, name):
    """Stock value traded per month by reason, and costs per month (stock slippage, option bid-ask + commissions),
    first purchase left out. -> (traded, costs) DataFrames indexed by month start."""
    tt = trades[name][trades[name]["date"] > navs.index[0]]
    flog = (extra["full_trigger_logs"][name].to_dict("records") if name in extra["full_trigger_logs"]
            else extra["triggers"].to_dict("records") if name == extra["trigger_variant"] else [])
    why = pd.Series(backtest.trade_reasons(tt, extra["log"].to_dict("records"), flog, set(extra["path"])), index=tt.index)
    bucket = np.select([why.str.startswith("swapped"), why.str.startswith("added"),
                        why.isin(["left the index", "stopped trading"]), why == "monthly rebalance", why == "cap trim"],
                       ["Swaps", "Adds", "Exits", "Monthly rebalance", "Cap trims"], default="Triggers")
    month = tt["date"].dt.to_period("M").dt.to_timestamp()
    traded = tt.groupby([month, bucket])["notional"].sum().unstack(fill_value=0.0)
    costs = pd.DataFrame({"Stock slippage": tt.groupby(month)["cost"].sum()})
    if name in extra["hedge_runs"]:
        hl = extra["hedge_runs"][name][0]
        costs["Option bid-ask + commissions"] = hl.groupby(hl["date"].dt.to_period("M").dt.to_timestamp())["cost"].sum()
    return traded, costs.fillna(0.0)


def full_names(tickers):
    """Chart labels: 'Coca-Cola Company [KO]', the snapshot name without its bracketed part; the ticker alone when there's no name."""
    names = data.company_names().str.replace(r"\s*\(.*?\)", "", regex=True).str.strip()
    names["LLY"] = "Eli Lilly"  # snapshot says "Lilly (Eli)"
    return [f"{names[t]} [{t}]" if names.get(t) else t for t in tickers]


def rolling(navs, extra, name):
    """Rolling 20-day, EWMA and 252-day volatility, and 252-day Sharpe (over the T-bill rate) and beta to SPY."""
    nav = navs[name]
    r, spy = nav.pct_change(), navs["SPY buy & hold"].pct_change()
    out = risk.rolling_vol(nav)
    out["sharpe"] = (r - extra["rf"]).rolling(252).mean() / r.rolling(252).std() * np.sqrt(252)
    out["beta"] = r.rolling(252).cov(spy) / spy.rolling(252).var()
    return out


def risk_contributions(extra, name, fill):
    """The stocks held after the trades on rebalance `fill`, with each one's share of the stocks and of the stock
    sleeve's variance (risk lookback from the decision day), smallest share of risk first."""
    d, _ = extra["path"][fill]
    wt = extra["weights"][name].loc[:fill].iloc[-1]  # puts and cash left out
    wt = wt[wt > 1e-6]
    with backtest.portfolio_settings(extra["port"]):  # the Settings tab's risk lookback
        cov = portfolio.covariance(portfolio.returns_window(extra["hist"], d, list(wt.index)))
    rc = portfolio.risk_contributions(wt, cov).sort_values()
    return pd.DataFrame({"weight": wt[rc.index] / wt.sum(), "risk": rc})


def no_rebalance(navs, extra, name, d0, d1):
    """The strategy from d0 to d1 as run, and buying d0's holdings and never trading again. -> (rebalanced, held)."""
    nav = navs[name]
    w0 = extra["weights"][name].loc[d0]
    w0 = w0[w0 > 0]
    px = extra["px"].loc[d0:d1]
    drift, _, _ = backtest.run(px[w0.index], {d0: w0}, extra["rf"][px.index], extra["vix"][px.index], capital=float(nav[d0]))
    return nav.loc[d0:d1], drift


# ---------- Universe ----------

def frozen_universes(start):
    """The frozen yearly universes ({year: DataFrame}); building them is `uv run universe.py`."""
    out, names = {}, data.company_names()
    for p in sorted((universe.SELECTIONS / start).glob("universe_*.csv")):
        df = pd.read_csv(p)
        out[int(p.stem[-4:])] = df.assign(asof=pd.to_datetime(df["asof"]), company=df["ticker"].map(names).fillna(""))
    return out


def excluded(start, year):
    p = universe.SELECTIONS / start / f"excluded_{year}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame(columns=["ticker", "reason"])


def index_members(asof):
    """Index members on `asof` with their sector then."""
    m = pd.DataFrame({"ticker": universe.members_on(asof)})
    return m.assign(sector=m["ticker"].map(data.sectors_on(asof)).fillna("Unknown"))


def daily_prices(tickers, start, end):
    """adj_close per index ticker on SPY trading days in [start, end]; a name that stops trading keeps its last
    price (cashed out). Returns (stocks, spy)."""
    px = backtest.prices(list(tickers) + ["SPY"], start, end).ffill()
    return px.drop(columns="SPY"), px["SPY"]


def betas(asof, tickers):
    """Beta and correlation vs SPY over the 252 trading days before selection."""
    p = universe.window_prices(asof, list(tickers) + ["SPY"], universe.load_frames(list(tickers)) |
                               {"SPY": data.load_prices("SPY")})
    r = np.log(p).diff().dropna(how="all")
    m = r.pop("SPY")
    return pd.DataFrame({"beta": r.apply(lambda s: s.cov(m) / m.var()), "corr": r.corrwith(m)})


def clustering(asof, tickers):
    r = np.log(universe.window_prices(asof, list(tickers))).diff().dropna()
    _, z, dist = universe.cluster(r, universe.U["core_size"])
    return z, dist


# ---------- Portfolio ----------

def sector_weights(extra, variant):
    """Daily weight per point-in-time sector."""
    w = extra["weights"][variant]
    at, out = backtest.sector_lookup(), []
    for _, g in w.groupby([w.index.year, w.index.month]):
        out.append(g.T.groupby(at(g.index[0]).reindex(g.columns).fillna("Unknown")).sum().T)
    return pd.concat(out).fillna(0.0)


def rebalance_holdings(extra, variant):
    """Holdings on each rebalance fill day and the last day, for the Portfolio tab's replay: stocks with their
    point-in-time sector, and the rest of the value (cash, and puts for the hedged strategies) as Cash."""
    w, at, rows = extra["weights"][variant], backtest.sector_lookup(), []
    for d in sorted((set(extra["path"]) & set(w.index)) | {w.index[-1]}):
        s = w.loc[d]
        s = s[s > 1e-6]
        rows.append(pd.DataFrame({"date": d, "ticker": [*s.index, "Cash"], "weight": [*s, 1 - s.sum()],
                                  "sector": [*at(d).reindex(s.index).fillna("Unknown"), ""]}))
    return pd.concat(rows, ignore_index=True)


OFF_BOOK = ["Cash", "Puts"]


def sector_groups(h):
    """Colour groups for a replay: the 7 sectors with the most weight on any day keep their own group (fixed for the
    whole replay, so a sector never changes colour), the rest fold into "Other sectors"; cash and puts their own.
    -> (holdings with a `group` column, the 7 sectors in colour order, group order)."""
    stocks = h[~h["ticker"].isin(OFF_BOOK)]
    peak = stocks.groupby(["date", "sector"])["weight"].sum().groupby(level="sector").max().sort_values(ascending=False)
    top = list(peak.index[:7])
    group = h["sector"].where(h["sector"].isin(top), "Other sectors")
    group = group.mask(h["ticker"] == "Cash", "Cash").mask(h["ticker"] == "Puts", "Puts")
    order = top + [g for g in ["Other sectors", *OFF_BOOK] if g in set(group)]
    return h.assign(group=group), top, order


# ---------- Hedging ----------

def hedge_views(navs, extra, strategy):
    """One hedged strategy: positions (one row per option position), daily hedge P&L per layer, market exposure,
    and the stock sleeve's daily P&L (yesterday's holdings × today's returns)."""
    hlog, hbook, hdaily = extra["hedge_runs"][strategy]
    nav, w = navs[strategy], extra["weights"][strategy]
    stock_pnl = (w.shift().mul(nav.shift(), axis=0) * extra["px"][w.columns].pct_change()).sum(axis=1)
    return {"positions": hedging.positions(hlog, hbook), "pnl": hedging.daily_pnl(hlog, hbook, hdaily),
            "exposure": hedging.exposures(w, nav, extra["uhist"], hbook, hdaily), "stock_pnl": stock_pnl}


def hedge_config(extra, strategy):
    return hedging.H | extra["hedge_cfg"] | backtest.ALL_STRATEGIES[strategy]


def hedge_gaps(navs, strategy, twin):
    """Hedged minus unhedged: trailing 1-year return and drawdown from peak."""
    gap_r = navs[strategy].pct_change(252) - navs[twin].pct_change(252)
    gap_d = backtest.drawdown(navs[strategy]) - backtest.drawdown(navs[twin])
    return gap_r, gap_d


def cost_payoff(hlog, hdaily):
    """Cumulative premium paid and received (both with costs), and paid / received / costs per layer."""
    paid = (-hlog["cash"].clip(upper=0)).groupby(hlog["date"]).sum().reindex(hdaily.index, fill_value=0).cumsum()
    got = hlog["cash"].clip(lower=0).groupby(hlog["date"]).sum().reindex(hdaily.index, fill_value=0).cumsum()
    by_layer = hlog.groupby("layer").agg(trades=("cash", "size"), paid=("cash", lambda c: -c[c < 0].sum()),
                                         received=("cash", lambda c: c[c > 0].sum()), costs=("cost", "sum"))
    return paid, got, by_layer


CALM = "Calm markets (every other day)"


def in_sample_episodes(navs):
    """The Stress tab's historical episodes inside the backtest: {name: (first stress day, trough)}."""
    return {k: v for k, v in stress.HISTORY.items() if pd.Timestamp(v[0]) >= navs.index[0]}


def pnl_groups(pnl, by, episodes):
    """Daily hedge P&L per layer summed by year, or by market episode (everything else is calm markets)."""
    if by == "Year":
        label = pnl.index.year.astype(str)
    else:
        label = pd.Series(CALM, index=pnl.index)
        for name, (a, b) in episodes.items():
            label[(pnl.index >= a) & (pnl.index <= b)] = name
    grp = pnl.groupby(np.asarray(label)).sum()
    if by != "Year":
        grp = grp.reindex([*[k for k in episodes if k in grp.index], CALM])
    return grp


def ladder_periods(navs, episodes):
    """The strike ladder's periods: the whole backtest, and each episode from a month before to three months after."""
    return {"Whole backtest": (navs.index[0], navs.index[-1])} | {
        k: (pd.Timestamp(a) - pd.Timedelta(days=30), min(pd.Timestamp(b) + pd.Timedelta(days=90), navs.index[-1]))
        for k, (a, b) in episodes.items()}


def spy_traded(a, b):
    """SPY's close as traded (not split-adjusted), since strikes are in traded units."""
    f = data.load_prices("SPY")
    later = f["splits"].where(f["splits"] > 0, 1.0)[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
    return (f["close"] * later).loc[a:b]


def down_days(hv, nav):
    """Each day's stock sleeve and hedge book gain as a share of the previous day's value, the average hedge gain per
    band of stock moves, and on days stocks fell more than 2% the share of the loss the hedges gave back.
    -> (x, y, band averages, bad-day mask, offset)."""
    prev = nav.shift()
    x = (hv["stock_pnl"] / prev).iloc[1:]
    y = hv["pnl"].sum(axis=1).reindex(x.index, fill_value=0.0) / prev.reindex(x.index)
    band = pd.cut(x, [-np.inf, -0.04, -0.03, -0.02, -0.01, 0, 0.01, 0.02, np.inf])
    avg = pd.DataFrame({"x": x, "y": y}).groupby(band, observed=True).mean()
    bad = x < -0.02
    offset = -y[bad].sum() / x[bad].sum() if bad.any() else np.nan
    return x, y, avg, bad, offset


def greeks(hbook, hdaily):
    return hbook.groupby("date")[["delta", "vega", "theta"]].sum().reindex(hdaily.index, fill_value=0.0)


VERBS = {"Buy": "bought", "Rebuy": "re-bought", "Roll": "rolled", "Close (roll date)": "closed",
         "Close (stock sold)": "closed", "Monetise": "monetised", "Expire": "expired"}


def book_frames(extra, strategy, a, b):
    """The hedge book on each animation frame in [a, b]: the last trading day of each week, or every day when the
    range is under a year. -> (book rows with frame, moneyness and days left; {frame: what traded since the last})."""
    hlog, hbook, hdaily = extra["hedge_runs"][strategy]
    days = hdaily.index[(hdaily.index >= a) & (hdaily.index <= b)]
    if len(days) > 260:
        days = pd.DatetimeIndex(days.to_series().groupby(days.to_period("W")).max().to_numpy())
    rows = hbook[hbook["date"].isin(days)].assign(
        m=lambda x: x["strike"] / x["spot"], m_short=lambda x: x["short"] / x["spot"],
        dte=lambda x: (x["expiry"] - x["date"]).dt.days)
    notes, prev = {}, days[0] - pd.Timedelta(days=1)
    for d in days:
        t = hlog[(hlog["date"] > prev) & (hlog["date"] <= d)]
        verb = t["action"].map(VERBS) + np.where((t["action"] == "Expire") & (t["cash"] > 0), " paying", "")
        notes[d] = ", ".join(f"{v} {n} {lay}" for (v, lay), n in t.groupby([verb, t["layer"]]).size().items())
        prev = d
    return rows, notes, days


def book_grid(ob, d):
    """Every position open on d repriced with its underlying moved by the same % and its vol shifted, minus its value
    today. -> (moves, vol shifts, grid[shift, move])."""
    moves, shifts = np.arange(-6, 3) * 0.05, np.arange(-2, 7) * 0.05
    d = pd.Timestamp(d)
    grid = np.zeros((len(shifts), len(moves)))
    for _, r in ob.iterrows():
        T = max((r["expiry"] - d).days, 1) / 365
        rr, qq = options.rate(d), options.div_yield(r["ticker"], d)
        # second leg has the opposite sign: short put of a put spread, long call of the overwrite's call spread
        for k, vol, sg in [(r["strike"], r["vol"], r["sign"]), (r["short"], r["short_vol"], -r["sign"])]:
            if np.isnan(k):
                continue
            S = r["spot"] * (1 + moves)
            grid += sg * r["shares"] * np.array([options.bs(S, k, T, rr, qq, max(vol + dv, 0.01), r["kind"]) for dv in shifts])
    return moves, shifts, grid - ob["value"].sum()


def book_payoff(ob):
    """What the positions open on a day pay at their own expiry minus their value that day, per layer.
    -> (moves, {layer: payoff})."""
    xs = np.linspace(-0.30, 0.10, 81)
    pay = {}
    for _, r in ob.iterrows():
        S = r["spot"] * (1 + xs)
        legs = [(r["strike"], r["sign"], r["kind"]), (r["short"], -r["sign"], r["kind"])]
        v = sum(sg * np.maximum(k - S if kd == "put" else S - k, 0.0) for k, sg, kd in legs if not np.isnan(k))
        pay[r["layer"]] = pay.get(r["layer"], 0.0) + r["shares"] * v - r["value"]
    return xs, pay


def _option_model():
    df = options.chains()
    if df.empty:
        return None
    obs = options.observations(df)
    f = options.load_fit()  # the saved fit the pricer uses (puts + calls), not a refit on puts only
    return f, pd.read_parquet(options.FIT_PATH), options.errors_asof(obs)


def option_model():
    """Cached chains -> (fit, per-smile fit, per-put model errors). Saved on disk (cache.py, ~30 s to compute), keyed
    by the engine inputs and the chain files.
    shortcut: cache.inputs also covers backtest-only code, so an edit there recomputes this once; fine as is."""
    files = sorted(options.CHAINS.glob("*.parquet")) if options.CHAINS.exists() else []
    k = cache.key(cache.inputs(data.CFG["dates"]["start"]),
                  [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files])
    return cache.load_or_run("option_model", k, _option_model)


def smile(err, t, d):
    """Real implied vols of name t on day d, and the model smile the backtest had that day. -> (real rows, grid, model)."""
    g = err[(err["ticker"] == t) & (err["date"] == d)].sort_values("moneyness")
    grid = np.linspace(g["moneyness"].min(), g["moneyness"].max(), 60)
    fd = options.month_fit(pd.Timestamp(d))[options.bucket(t)]  # the fit the backtest had on that date
    model = options.smile(options.model_atm(g["base"].iloc[0], fd, g["vix"].iloc[0], g["p"].iloc[0], g["jump"].iloc[0],
                                            g["dte"].iloc[0]), grid, fd["skew"], fd["curv"], g["dte"].iloc[0],
                          *options.wing(fd, g["vix"].iloc[0]))
    return g, grid, model


# ---------- Stress ----------

def long_date(d):
    return f"{d.day} {d:%B %Y}"


def stress_days(sp):
    return len(stress.factor_returns().loc[slice(*sp["window"])]) if sp["kind"] == "history" else sp["days"]


def scenario_note(sp, day):
    """One line on what a scenario does (plain text)."""
    if sp["kind"] == "history":
        text = f"{sp['window'][0]} → {sp['window'][1]} replayed from {long_date(day)}"
    else:
        text = (", ".join(f"{stress.LABELS[k]} {stress.move_text(k, v)}" for k, v in sp["shocks"].items()) +
                f" over {sp['days']} trading days, {sp['shape']}, vol × {sp['vol']:g}, correlation boost {sp['corr']:g}, "
                f"VIX up to × {sp['iv']:g}")
    return f"{text}. {sp['note'][:1].upper() + sp['note'][1:] + '.' if sp['note'] else ''}"


def stress_saved(start=None):
    """The saved preset results of `uv run stress.py` for this start date (default: the current one), or None.
    -> {"summary", "day", "files": {paths, events, trades, holdings, moves}, "fans" (or None)}."""
    p = stress.OUT / "start.txt"
    if not ((stress.OUT / "holdings.parquet").exists() and p.exists() and p.read_text().strip() == (start or data.CFG["dates"]["start"])):
        return None
    load = lambda f: pd.read_parquet(f).rename(columns=stress.RENAMED).replace(stress.RENAMED)
    summ = load(stress.OUT / "summary.parquet")
    fan_path = stress.OUT / "fan.parquet"
    return {"summary": summ, "day": pd.Timestamp(summ["T"].iloc[0]),
            "files": {k: load(stress.OUT / f"{k}.parquet") for k in ["paths", "events", "trades", "holdings", "moves"]},
            "fans": load(fan_path) if fan_path.exists() else None}


def preset_result(saved, pick):
    """One saved preset as a scenario result (like stress.scenario's) and its Monte Carlo fans (or None)."""
    sp = stress.spec(pick)
    summ, files = saved["summary"], saved["files"]
    mine = summ[summ["scenario"] == pick]
    label = mine["variant"] + np.where(mine["kind"] == "as it happened", " (as it happened)", "")
    of = {k: f[f["scenario"] == pick].drop(columns="scenario") for k, f in files.items()}
    res = {"navs": of["paths"].set_index("date").dropna(how="all"), "n": stress_days(sp),
           "rows": mine.set_index(label).to_dict("index"), "moves": of["moves"], "events": of["events"],
           "trades": {v: g.drop(columns="variant") for v, g in of["trades"].groupby("variant", sort=False)},
           "holdings": {v: g.drop(columns="variant") for v, g in of["holdings"].groupby("variant", sort=False)}}
    fans = None
    fa = saved["fans"]
    if fa is not None and pick in set(fa["scenario"]):
        g = fa[fa["scenario"] == pick]
        fans = {v: x.set_index("date").drop(columns=["scenario", "variant"]).rename(columns=float) for v, x in g.groupby("variant")}
    return sp, res, fans


# ---------- Options Sandbox ----------

def sandbox_day(und, day):
    """The last trading day of `und` on or before `day`."""
    return options.frame(und).index.asof(pd.Timestamp(day))


def sandbox_view(und, d, legs, with_port):
    """Everything the sandbox shows for legs (DataFrame of sandbox.COLS) on `und`, priced on trading day d: the legs
    priced, the summary, the profit curves (at the first expiry, today, options only, each leg) and the plain-words
    and what-if tables."""
    P = backtest.CAP["total"] * (1 - backtest.CAP["reserve"])  # the stock portfolio that size % refers to
    priced, S0 = sandbox.price_legs(und, d, legs, P)
    rr, qq = options.rate(d), options.div_yield(und, d)
    stocks = P if with_port else 0.0
    wide = np.linspace(0.001, 3.0, 3001) * S0  # summary: far enough to see what keeps growing
    summ = sandbox.summarise(priced, wide, sandbox.curves(priced, S0, rr, qq, wide, stocks)[0])
    grid = np.linspace(0.6, 1.4, 321) * S0
    at_exp, now = sandbox.curves(priced, S0, rr, qq, grid, stocks)
    legs_alone = {}
    if len(priced) > 1:  # each leg on its own, so the combined line reads as their sum
        for i in priced.index:
            nm = f"{'Buy' if priced.at[i, 'side'] > 0 else 'Sell'} {priced.at[i, 'kind']} {priced.at[i, 'strike']:.0f}%"
            legs_alone[nm] = sandbox.curves(priced.loc[[i]], S0, rr, qq, grid, 0.0)[0]
    moves = [-0.3, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2]
    return {"P": P, "priced": priced, "S0": S0, "stocks": stocks, "summary": summ,
            "yearly": (priced["cost"] * 12 / priced["months"]).sum(),  # each leg bought again when it ends
            "grid": grid, "at_exp": at_exp, "now": now, "first_m": int(priced["months"].min()),
            "options_only": sandbox.curves(priced, S0, rr, qq, grid, 0.0)[0] if with_port else None, "legs_alone": legs_alone,
            "plain": sandbox.plain(priced, S0, stocks), "what_if": sandbox.what_if(priced, S0, rr, qq, moves, stocks)}


# ---------- Backtesting ----------

def backtest_facts(navs, table, extra):
    """The numbers the Backtesting section explains: the flagship's hedge summary and what its puts are still worth,
    option cash paid and got back per year, and the SPY price check."""
    full = extra["full_variant"]
    hlog, _, hdaily = extra["hedge_runs"][full]
    hs = hedging.summary(hlog, hdaily, navs[full])
    held_end = hs["hedge P&L"] - hs["received"] + hs["premium paid"] - hs["overlay P&L"]  # puts still open at the end
    yr = hlog.assign(year=pd.to_datetime(hlog["date"]).dt.year).groupby("year")["cash"]
    paid, got = yr.apply(lambda c: -c[c < 0].sum()), yr.apply(lambda c: c[c > 0].sum())
    ref = backtest.spy_from_dividends(navs.index)
    years = (navs.index[-1] - navs.index[0]).days / 365.25
    gap = table.at["SPY buy & hold", "CAGR"] - ((ref.iloc[-1] / ref.iloc[0]) ** (1 / years) - 1)
    return {"hs": hs, "held_end": held_end, "paid": paid, "got": got, "spy_gap": gap}


def cached_tickers():
    return sorted(p.stem for p in data.PRICES.glob("*.parquet")) if data.PRICES.exists() else []


# ---------- Settings: the overrides a run can take (the Classic Settings tab and the API share them) ----------
# (section, key, label, kind, help). kind: pct (shown ×100), num, int, bool, or a list of choices.
OPT_KEYS = {k.lower().replace(" ", "_"): k for k in portfolio.OPTIMISERS}  # config value -> display name
SETTING_FIELDS = [
    ("portfolio", "optimiser", "Optimiser (main strategy and the strategies built on it)", list(OPT_KEYS), None),
    ("portfolio", "max_weight", "Max weight per stock (%)", "pct", "On total value"),
    ("portfolio", "max_sector", "Max weight per sector (%)", "pct", None),
    ("portfolio", "min_weight", "Min weight per stock (%)", "pct", "Below this a name gets no weight"),
    ("portfolio", "turnover", "Max one-way turnover per monthly rebalance (%)", "pct", "Swaps count; exits and adds don't"),
    ("portfolio", "cov_window", "Risk lookback (trading days)", "int", "Covariance window for the weights"),
    ("triggers", "port_3d", "3-day portfolio return at or below (%)", "pct",
     "Emergency rebalance on recent volatility, and a SPY put spread in the hedged strategies"),
    ("triggers", "drawdown", "Drawdown from peak at or beyond (%)", "pct",
     "Same as the 3-day trigger, plus part of the stocks moved to cash"),
    ("triggers", "vix", "VIX above", "num", "Tighter caps while on, and a SPY put spread when it starts"),
    ("triggers", "rv_ratio", "20-day vol above × its 1-year vol", "num", "Same as the VIX trigger"),
    ("triggers", "spy_dma", "SPY below its N-day average (0 = off)", "int",
     "Catches slow falls: buys a SPY put spread when SPY first closes below the average"),
    ("triggers", "cooldown", "Cooldown between portfolio fires (trading days)", "int", None),
    ("triggers", "derisk", "Stocks moved to cash on the drawdown trigger (%)", "pct", None),
    ("triggers", "reentry_vix", "Buy back from cash only when VIX is below", "num", None),
    ("triggers", "tight_max_weight", "Tight cap per stock while VIX / vol is on (%)", "pct", None),
    ("triggers", "tight_max_sector", "Tight cap per sector while VIX / vol is on (%)", "pct", None),
    ("triggers", "stock_level", "Single-stock trims", "bool", "Off by default: they cost a lot of return"),
    ("triggers", "stock_3d", "Stock 3-day return at or below (%)", "pct", "Only with single-stock trims on"),
    ("hedging", "base_moneyness", "Base put strike (% of SPY)", "pct", "90 = 10% out of the money"),
    ("hedging", "base_ratio", "Base put size (× beta-adjusted stocks)", "num", "0 = no base puts"),
    ("hedging", "topup_ratio", "Trigger put spread size (× beta-adjusted stocks)", "num", "0 = no top-ups"),
    ("hedging", "budget", "Premium budget (% of value per 12 months)", "pct", None),
    ("hedging", "monetise", "Sell puts this far in the money (%)", "pct", None),
    ("hedging", "stock_min_score", "Single-stock put spread: at-risk score at least", "num", None),
    ("delta", "delta_target", "Target market exposure (× beta-adjusted stocks)", "num",
     "SPY shares keep stocks + puts + shares at this; 1.0 = only offset the puts"),
    ("delta", "delta_band", "Re-hedge band (% of stock value)", "pct", "Trade only when this far off target"),
    ("gamma", "gamma_band", "Re-hedge band (% of stock value)", "pct", "Trade only when the puts' delta drifted this far"),
    ("regime", "regime_dma", "Trend: SPY vs its N-day average", "int", "Above = up, below = down"),
    ("regime", "regime_band", "Sideways band around the average (%)", "pct", "Within ± this = sideways (collar)"),
    ("regime", "regime_vix", "Up market is 'fearful' when VIX is above", "num",
     "Up + fearful = collar; up + calm = a 90/80 put spread on half the exposure"),
]
SECTIONS = [("Portfolio", "portfolio", "Every strategy: the optimisers, triggers and hedged ones. Which names are "
             "held each month is fixed by the saved yearly universes (target holdings, swaps and adds can't change "
             "here)."),
            ("Triggers", "triggers", "Risk parity + triggers and the hedged strategies."),
            ("Hedge", "hedging", "The hedged strategies. Regime puts reshape the base put each month (below)."),
            ("Hedged: fixed puts + delta hedge", "delta", None), ("Hedged: fixed puts + gamma scalp", "gamma", None),
            ("Hedged: regime puts", "regime", "Each monthly roll reads the market: down = the plain base put, "
             "sideways or up with high VIX = base put + a 105% call sold to pay for it (collar), up and calm = a cheap "
             "90/80 put spread on half the exposure.")]
CONFIG = {"portfolio": portfolio.P, "triggers": backtest.TRIG, "hedging": hedging.H}
SECTION_OF = {"portfolio": "portfolio", "triggers": "triggers", "hedging": "hedging", "delta": "hedging",
              "gamma": "hedging", "regime": "hedging"}  # form section -> config section


def to_widget(kind, v):
    return round(v * 100, 4) if kind == "pct" else float(v) if kind == "num" else v


def from_widget(kind, v):
    v = v / 100 if kind == "pct" else v
    return int(v) if kind == "int" else v  # not by the config's type: vix = 30 would turn 27.5 into 27
