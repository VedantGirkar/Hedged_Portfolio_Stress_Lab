"""Phase 4 — which names to hold and how much of each (PLAN.md §3, §16).

Names: one path shared by every optimiser, driven by scores and index membership only (so each year's frozen
universe has one keep list). Weights: five optimisers, then one cap projection. All weights are on total value
(stocks + the cash reserve), so a 15% cap means 15% of the whole portfolio.
"""
import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

import data

P, U = data.CFG["portfolio"], data.CFG["universe"]
EPS = 1e-9
CAP_TOL = 5e-4  # fill-day costs lift names bought up to a cap by up to ~0.03 pct points; not a breach


# ---------- scores and covariance ----------

def scores(px, d):
    """12-1 momentum / 252d vol as a percentile, from adj_close up to and including decision day d.
    Names without a full window get no score."""
    w = px[px.index <= d].iloc[-(U["window"] + 1):].dropna(axis=1)
    raw = (w.iloc[-1 - U["skip"]] / w.iloc[0] - 1) / (np.log(w).diff().std() * np.sqrt(252))
    return raw.rank(pct=True)


def returns_window(px, d, names, window=None):
    """Daily simple returns of `names` over the cov window (or `window` days) ending at d."""
    w = px.loc[px.index <= d, list(names)].iloc[-((window or P["cov_window"]) + 1):]
    return w.pct_change().iloc[1:]


def covariance(rets):
    """Annualised Ledoit-Wolf covariance on returns winsorised at winsor / 1 - winsor."""
    r = rets.clip(rets.quantile(P["winsor"]), rets.quantile(1 - P["winsor"]), axis=1)
    return pd.DataFrame(LedoitWolf().fit(r.values).covariance_ * 252, index=rets.columns, columns=rets.columns)


# ---------- optimisers: covariance (+ sectors) -> weights summing to 1 ----------

def equal_weight(cov, sectors=None):
    return pd.Series(1 / len(cov), index=cov.index)


def inverse_vol(cov, sectors=None):
    iv = 1 / np.sqrt(np.diag(cov))
    return pd.Series(iv / iv.sum(), index=cov.index)


def risk_parity(cov, sectors=None):
    """Equal risk contribution: minimise 0.5 y'Σy - mean(ln y) (convex, Spinu 2013), w = y / sum(y)."""
    s, n = cov.values, len(cov)
    res = minimize(lambda y: 0.5 * y @ s @ y - np.log(y).sum() / n, np.full(n, 1 / n),
                   jac=lambda y: s @ y - 1 / (n * y), bounds=[(1e-10, None)] * n, method="L-BFGS-B",
                   options={"ftol": 1e-15, "gtol": 1e-12})
    return pd.Series(res.x / res.x.sum(), index=cov.index)


def min_variance(cov, sectors, invest=1.0):
    """Long-only min variance with the stock and sector caps inside the optimiser (scaled to the stock sleeve)."""
    ef = EfficientFrontier(None, cov, weight_bounds=(0, min(1.0, P["max_weight"] / invest)))
    sec = sectors[cov.index]
    ef.add_sector_constraints(sec.to_dict(), {}, {s: min(1.0, P["max_sector"] / invest) for s in sec.unique()})
    ef.min_volatility()
    return pd.Series(ef.clean_weights(cutoff=0, rounding=None))


def hrp(cov, sectors=None):
    """Hierarchical risk parity (Lopez de Prado 2016): single-linkage tree on correlation distance, then split the
    leaf order in halves, giving each half weight inversely to its inverse-variance portfolio variance.
    (pypfopt's HRPOpt breaks on scipy >= 1.18.)"""
    sd = np.sqrt(np.diag(cov))
    dist = np.sqrt((0.5 * (1 - cov.values / np.outer(sd, sd))).clip(0))
    order = list(leaves_list(linkage(squareform(dist, checks=False), "single")))
    w, stack = np.ones(len(cov)), [order]
    while stack:
        items = stack.pop()
        if len(items) < 2:
            continue
        halves = items[:len(items) // 2], items[len(items) // 2:]
        var = []
        for h in halves:
            c = cov.values[np.ix_(h, h)]
            iv = 1 / np.diag(c)
            iv /= iv.sum()
            var.append(iv @ c @ iv)
        a = 1 - var[0] / (var[0] + var[1])
        w[halves[0]] *= a
        w[halves[1]] *= 1 - a
        stack += halves
    return pd.Series(w, index=cov.index)


OPTIMISERS = {"Equal weight": equal_weight, "Inverse vol": inverse_vol, "Risk parity": risk_parity,
              "Min variance": min_variance, "HRP": hrp}


def main():
    """The main optimiser's OPTIMISERS key ([portfolio] optimiser is snake case: risk_parity -> "Risk parity",
    hrp -> "HRP")."""
    return next(k for k in OPTIMISERS if k.lower().replace(" ", "_") == P["optimiser"])


def risk_contributions(w, cov):
    """Share of portfolio variance from each name (sums to 1)."""
    w = w.reindex(cov.index, fill_value=0.0)
    m = cov.values @ w.values
    return pd.Series(w.values * m / (w.values @ m), index=cov.index)


# ---------- caps ----------

def apply_caps(w, sectors, invest, caps=None):
    """Scale weights to `invest`, drop names below min_weight, then clip stocks at max_weight and sectors at
    max_sector (or caps = (stock, sector)), handing the excess to names with room. What no name can take stays in cash."""
    mw, ms = caps or (P["max_weight"], P["max_sector"])
    w = w[w > 0] / w[w > 0].sum() * invest
    small = w < P["min_weight"]
    if small.any() and not small.all():  # shortcut: drops sub-1% names once, before the caps move weights
        w = w[~small] / w[~small].sum() * invest
    sec = sectors.reindex(w.index).fillna("Unknown")
    for _ in range(500):  # clip, hand the excess to names with room, repeat; converges geometrically
        sec_sum = w.groupby(sec).transform("sum")
        w = w.where(sec_sum <= ms + EPS, w * ms / sec_sum).clip(upper=mw)
        sec_sum = w.groupby(sec).transform("sum")
        room = (w < mw - EPS) & (sec_sum < ms - EPS)
        excess = invest - w.sum()
        if excess < EPS or not room.any():
            break
        w[room] += excess * w[room] / w[room].sum()
    return trim_to_caps(w, sectors, caps)  # a last clip in case the loop ran out mid-way


def trim_to_caps(w, sectors, caps=None):
    """Clip only (no redistribution): stocks above max_weight and sectors above max_sector, excess to cash."""
    mw, ms = caps or (P["max_weight"], P["max_sector"])
    w = w.clip(upper=mw)
    sec_sum = w.groupby(sectors.reindex(w.index).fillna("Unknown")).transform("sum")
    return w.where(sec_sum <= ms + EPS, w * ms / sec_sum)


def breaches(w, sectors, caps=None):
    """Names to sell because they or their sector sit above a cap (these trades skip the min_trade filter)."""
    mw, ms = caps or (P["max_weight"], P["max_sector"])
    sec = sectors.reindex(w.index).fillna("Unknown")
    sec_over = w.groupby(sec).transform("sum") > ms + CAP_TOL
    return set(w.index[((w > mw + CAP_TOL) | sec_over) & (w > 0)])


def after_skips(w, current, min_trade):
    """The weights the engine ends with if it skips changes below min_trade (full exits still trade)."""
    names = w.index.union(current.index)
    w, c = w.reindex(names, fill_value=0.0), current.reindex(names, fill_value=0.0)
    return w.where(((w - c).abs() >= min_trade) | (w == 0), c)


# ---------- turnover ----------

def blend(target, current, invest, exempt=(), limit=None):
    """Move from current toward target within a one-way turnover limit. Names in `exempt` (index exits, stopped
    trading, adds while growing to target) and dust below min_weight trade in full; every other change, swaps
    included, is scaled by one factor to fit what is left. A swap that does not fit is phased in over the next
    months. Then the stock sleeve is reset to `invest` (the reserve reset beats the turnover limit) by rescaling
    the scaled names that stay in the target."""
    limit = P["turnover"] if limit is None else limit
    names = target.index.union(current.index[current > 0])
    t, c = target.reindex(names, fill_value=0.0), current.reindex(names, fill_value=0.0)
    free = names.isin(list(exempt)) | ((t == 0) & (c < P["min_weight"]))
    chg = t - c
    moving = chg[~free].abs().sum() / 2
    alpha = 1.0 if moving < EPS else min(1.0, max(limit - chg[free].abs().sum() / 2, 0.0) / moving)
    w = t.where(free, c + alpha * chg)
    fill = ~free & (t > 0)
    rest = invest - w[~fill].sum()
    if fill.any() and w[fill].sum() > EPS:
        w[fill] *= max(rest, 0.0) / w[fill].sum()
    return w[w > 0]


# ---------- name path ----------

def step(holdings, score, eligible, target_n=None):
    """One monthly name decision. holdings: names held after exits; score: percentile per name; eligible:
    standbys that may come in. -> (new holdings, [(out, in) swaps], [adds])."""
    target_n = target_n or P["target_holdings"]
    held = sorted([t for t in holdings if t in score.index], key=lambda t: score[t])  # worst first
    bench = sorted([t for t in eligible if t in score.index and t not in holdings], key=lambda t: -score[t])
    swaps = []
    for out, new in zip(held[:P["max_swaps"]], bench[:P["max_swaps"]]):
        if score[new] >= score[out] + P["swap_margin"]:
            swaps.append((out, new))
    gone, came = {o for o, _ in swaps}, [n for _, n in swaps]
    now = [t for t in holdings if t not in gone] + came
    adds = [t for t in bench if t not in came][:max(0, min(P["adds_per_month"], target_n - len(now)))]
    return now + adds, swaps, adds
