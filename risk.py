"""Phase 4 — risk numbers and the two efficient frontiers (PLAN.md §8, §10).

    uv run risk.py   # VaR/CVaR breaches per variant, EF2 percentile of each variant among random portfolios

Every risk estimate on day t uses returns up to t-1 only, so a breach on t is a real out-of-sample miss.
"""
import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier
from scipy.stats import norm

import backtest
import data
import portfolio

R, P = data.CFG["risk"], portfolio.P


# ---------- volatility, VaR, CVaR ----------

def rolling_vol(nav):
    """Annualised realised vol: 20d, 252d and EWMA (lambda from config)."""
    r = nav.pct_change()
    ewma = np.sqrt((r ** 2).ewm(alpha=1 - R["ewma"], adjust=False).mean() * 252)
    return pd.DataFrame({"20d": r.rolling(20).std() * np.sqrt(252), "252d": r.rolling(252).std() * np.sqrt(252),
                         "EWMA": ewma})


def var_cvar(nav, level=0.95, window=None):
    """One-day VaR and CVaR as positive loss fractions, historical and normal, from the `window` returns
    ending the day before. -> DataFrame with return, hist_var, hist_cvar, norm_var, norm_cvar, breach."""
    window = window or R["var_window"]
    r = nav.pct_change()
    past = r.shift()
    q = past.rolling(window).quantile(1 - level)
    tail = past.rolling(window).apply(lambda x: x[x <= np.quantile(x, 1 - level)].mean(), raw=True)
    mu, sd = past.rolling(window).mean(), past.rolling(window).std()
    z = norm.ppf(1 - level)
    out = pd.DataFrame({"return": r, "hist_var": -q, "hist_cvar": -tail, "norm_var": -(mu + z * sd),
                        "norm_cvar": -(mu - sd * norm.pdf(z) / (1 - level))}).dropna()
    return out.assign(breach=out["return"] < -out["hist_var"])


def breach_table(navs, levels=(0.95, 0.99)):
    """Days the loss beat historical VaR, against what the level expects."""
    rows = {}
    for k, nav in navs.items():
        for lv in levels:
            v = var_cvar(nav, lv)
            rows[(k, f"{lv:.0%}")] = {"days": len(v), "breaches": int(v["breach"].sum()),
                                      "expected": len(v) * (1 - lv), "breach rate": v["breach"].mean(),
                                      "avg VaR": v["hist_var"].mean(), "avg CVaR": v["hist_cvar"].mean()}
    return pd.DataFrame(rows).T


# ---------- EF1: frontier of the holdings on a date ----------

def holdings_on(path, date):
    """(decision day, holdings) in force on `date`: the last fill on or before it."""
    fills = [f for f in path if f <= date]
    return path[fills[-1]]


def frontier(mu, cov, sectors=None, invest=1.0, rf=0.0, n=30):
    """Long-only frontier points (vol, ret), capped when `sectors` is given (stock + sector caps on the stock
    sleeve, scaled by invest), plus the min-variance and max-Sharpe weights."""
    def ef():
        # CLARABEL: the default OSQP returns "optimal_inaccurate" on ~1 in 400 frontier points (14 warnings over 108 dates)
        e = EfficientFrontier(mu, cov, weight_bounds=(0, min(1.0, P["max_weight"] / invest) if sectors is not None else 1),
                              solver="CLARABEL")
        if sectors is not None:
            sec = sectors.reindex(cov.index).fillna("Unknown")
            e.add_sector_constraints(sec.to_dict(), {}, {s: min(1.0, P["max_sector"] / invest) for s in sec.unique()})
        return e
    e = ef()
    w_min = pd.Series(e.min_volatility())
    r_min = float(w_min @ mu)
    pts = []
    for target in np.linspace(r_min, mu.max(), n):
        try:
            e = ef()
            w = pd.Series(e.efficient_return(target))
        except Exception:  # above the best return the caps allow
            break
        pts.append((np.sqrt(w @ cov @ w), w @ mu))
    try:
        w_sh = pd.Series(ef().max_sharpe(risk_free_rate=rf))
    except Exception:
        w_sh = w_min
    return pd.DataFrame(pts, columns=["vol", "ret"]), w_min, w_sh


def ef1(hist, path, sectors_at, date, actual=None):
    """Everything the EF1 chart needs on `date`: per-stock (vol, ret), capped and uncapped frontiers, special
    points. Lookback = cov_window days ending on the decision day; ret = mean daily return x 252."""
    d, held = holdings_on(path, date)
    rets = portfolio.returns_window(hist, d, held).dropna(axis=1)
    cov, mu = portfolio.covariance(rets), rets.mean() * 252
    invest = 1 - backtest.CAP["reserve"]
    r = data.risk_free()
    rf = float(r[r.index <= d].iloc[-1]) / 100
    capped, w_min, w_sh = frontier(mu, cov, sectors_at(d), invest, rf)
    free, _, _ = frontier(mu, cov, rf=rf)
    point = lambda w: (float(np.sqrt(w @ cov @ w)), float(w @ mu))
    out = {"decision": d, "stocks": pd.DataFrame({"vol": np.sqrt(np.diag(cov)), "ret": mu}, index=cov.index),
           "capped": capped, "free": free, "min_var": point(w_min), "max_sharpe": point(w_sh), "rf": rf,
           "cov": cov, "mu": mu}
    if actual is not None:
        out["actual"] = actual_point(out, actual)
    return out


def actual_point(e, weights):
    """(vol, ret) of the stock sleeve of `weights` (total-value weights) on the frontier's cov and mu."""
    a = weights.reindex(e["cov"].index, fill_value=0.0)
    a = a / a.sum()
    return float(np.sqrt(a @ e["cov"] @ a)), float(a @ e["mu"])


# ---------- EF2: the strategy against random portfolios ----------

def cap_random(W, S, invest, iters=60):
    """Vectorised cap projection for many portfolios: W (n x k) weights summing to 1, S (n x k) sector ids.
    shortcut: skips the min_weight drop that apply_caps does; fine for random weights."""
    W = W * invest
    onehot = np.eye(S.max() + 1)[S]  # n x k x sectors
    for _ in range(iters):
        ssum = np.einsum("nk,nks->ns", W, onehot)
        W = np.minimum(W * np.minimum(1, P["max_sector"] / np.maximum(ssum, 1e-12))[np.arange(len(W))[:, None], S],
                       P["max_weight"])
        ssum = np.einsum("nk,nks->ns", W, onehot)[np.arange(len(W))[:, None], S]
        room = (W < P["max_weight"] - 1e-9) & (ssum < P["max_sector"] - 1e-9)
        excess = invest - W.sum(1)
        if (excess < 1e-9).all():
            break
        base = np.where(room, W, 0)
        W = W + base * (excess / np.maximum(base.sum(1), 1e-12))[:, None]
    ssum = np.einsum("nk,nks->ns", W, onehot)[np.arange(len(W))[:, None], S]  # last clip
    return np.minimum(W * np.minimum(1, P["max_sector"] / np.maximum(ssum, 1e-12)), P["max_weight"])


def simulate(px, rf, fills, weights):
    """Frictionless buy-and-hold between fills, many portfolios at once. px: prices (days x names), fills: fill
    days, weights[i]: (n x names) total-value weights set at fills[i]; the rest is cash at rf. -> navs (n x days)."""
    days = px.index[px.index >= fills[0]]
    nav, out = np.ones(len(weights[0])), [np.ones((len(weights[0]), 1))]
    for i, f in enumerate(fills):
        nxt = fills[i + 1] if i + 1 < len(fills) else days[-1]
        seg = days[(days > f) & (days <= nxt)]  # valued with these weights up to the next fill's close
        if len(seg) == 0:
            continue
        g = np.nan_to_num((px.loc[seg] / px.loc[f]).values, nan=1.0)  # days x names; NaN = not listed, weight 0
        cash = np.cumprod(1 + rf[seg].values)
        W = weights[i]
        seg_nav = nav[:, None] * (W @ g.T + (1 - W.sum(1))[:, None] * cash[None, :])
        out.append(seg_nav)
        nav = seg_nav[:, -1]
    return pd.DataFrame(np.hstack(out).T, index=days)


def summary(navs, rf):
    """Per column: CAGR, vol, Sharpe (over rf), max drawdown."""
    r = navs.pct_change().iloc[1:]
    years = (navs.index[-1] - navs.index[0]).days / 365.25
    ex = r.sub(rf[r.index], axis=0)
    return pd.DataFrame({"CAGR": (navs.iloc[-1] / navs.iloc[0]) ** (1 / years) - 1,
                         "Volatility": r.std() * np.sqrt(252), "Sharpe": ex.mean() / r.std() * np.sqrt(252),
                         "Max drawdown": (navs / navs.cummax() - 1).min()})


def ef2(extra, n=None, seed=None):
    """Random portfolios from each month's point-in-time universe, same name count and caps as the strategy,
    rebalanced on the same fill days; the strategy's own target weights go through the same simulator.
    -> (random summary, strategy summary, percentile table)."""
    n, seed = n or R["random_portfolios"], data.CFG["seed"] if seed is None else seed
    path, unis, hist, rf = extra["path"], extra["unis"], extra["hist"], extra["rf"]
    invest = 1 - backtest.CAP["reserve"]
    sectors_at = backtest.sector_lookup()
    fills = sorted(path)
    asofs = sorted(unis)
    cols = sorted({t for u in unis.values() for t in u["ticker"]} | {t for _, h in path.values() for t in h})
    raw = backtest.prices(cols, fills[0], hist.index[-1])
    last_real = raw.apply(pd.Series.last_valid_index)
    px = raw.ffill()
    col_ix = {t: i for i, t in enumerate(cols)}
    rng = np.random.default_rng(seed)
    rand_w = []
    for f in fills:
        d, held = path[f]
        uni = unis[[a for a in asofs if a <= f][-1]]
        elig = [t for t in uni["ticker"] if pd.notna(px.at[f, t]) and last_real[t] >= f]
        k = len(held)
        pick = np.argsort(rng.random((n, len(elig))), axis=1)[:, :k]
        sec_codes = pd.Series(sectors_at(d).reindex(elig).fillna("Unknown").values)
        codes = pd.factorize(sec_codes)[0]
        Wk = cap_random(rng.dirichlet(np.ones(k), size=n), codes[pick], invest)
        W = np.zeros((n, len(cols)))
        np.put_along_axis(W, np.array([[col_ix[elig[j]] for j in row] for row in pick]), Wk, axis=1)
        rand_w.append(W)
    rand = summary(simulate(px, rf, fills, rand_w), rf)
    strat = {}
    for k, tg in extra["targets"].items():
        ws = [tg[f].reindex(cols, fill_value=0.0).values[None, :] for f in fills]
        strat[k] = summary(simulate(px, rf, fills, ws), rf).iloc[0]
    ew = []  # every name in that year's universe that is trading, equal weight, same reserve
    for f in fills:
        uni = unis[[a for a in asofs if a <= f][-1]]
        elig = [t for t in uni["ticker"] if pd.notna(px.at[f, t]) and last_real[t] >= f]
        ew.append(pd.Series(invest / len(elig), index=elig).reindex(cols, fill_value=0.0).values[None, :])
    strat["Equal-weight universe"] = summary(simulate(px, rf, fills, ew), rf).iloc[0]
    strat = pd.DataFrame(strat).T
    pct = pd.DataFrame({"Sharpe beats": [(rand["Sharpe"] < s).mean() for s in strat["Sharpe"]],
                        "CAGR beats": [(rand["CAGR"] < s).mean() for s in strat["CAGR"]],
                        "Max DD beats": [(rand["Max drawdown"] < s).mean() for s in strat["Max drawdown"]]},
                       index=strat.index)
    return rand, strat, pct


def main():
    runs, table, extra = backtest.variants()
    navs = {k: nav for k, (nav, _, _) in runs.items()}
    bt = breach_table(navs)
    print("\nHistorical one-day VaR, 252 days ending the day before; breach = loss bigger than VaR:\n")
    print(bt.assign(**{c: bt[c].map("{:.2%}".format) for c in ["breach rate", "avg VaR", "avg CVaR"]},
                    expected=bt["expected"].map("{:.0f}".format)).to_string())
    rand, strat, pct = ef2(extra)
    print(f"\nEF2: {len(rand)} random portfolios (seed {data.CFG['seed']}), same universe, name count, caps and "
          f"fill days, frictionless; the strategies' target weights through the same simulator:\n")
    show = strat.join(pct)
    print(show.apply(lambda c: c.map("{:.2f}".format if c.name == "Sharpe" else "{:.1%}".format)).to_string())
    print(f"\nRandom portfolios: median Sharpe {rand['Sharpe'].median():.2f}, median CAGR {rand['CAGR'].median():.1%}, "
          f"median max DD {rand['Max drawdown'].median():.1%}")
    m = portfolio.P["optimiser"].replace("_", " ").capitalize()
    print(f"Headline: {m} beats {pct.at[m, 'Sharpe beats']:.0%} of random portfolios on Sharpe and "
          f"{pct.at[m, 'Max DD beats']:.0%} on max drawdown.")


if __name__ == "__main__":
    main()
