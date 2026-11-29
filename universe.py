"""Phase 2 — yearly 100-name universe and the core 10 (PLAN.md §2, §16).

    uv run universe.py            # load (or build if missing) selections/<start>/universe_<year>.csv, print them
    uv run universe.py --rebuild  # rebuild and overwrite them (after changing [universe] settings)

Each selection date (start + yearly anniversaries) uses only prices before that day.
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import data

U = data.CFG["universe"]
SELECTIONS = data.ROOT / "selections"


def selection_dates(start):
    """Start date and its yearly anniversaries, rolled forward to a SPY trading day, up to the last membership date."""
    days, last = data.load_prices("SPY").index, data.membership()["date"].max()
    out = []
    for d in pd.date_range(start, last, freq=pd.DateOffset(years=1)):
        later = days[days >= d]
        if len(later) and later[0] <= last:
            out.append(later[0])
    return out


def members_on(asof):
    """Index members on `asof`: the last membership change row on or before it."""
    m = data.membership()
    return m.loc[m["date"] == m.loc[m["date"] <= asof, "date"].max(), "ticker"].tolist()


def load_frames(tickers):
    """Index ticker -> cached price frame (renames applied)."""
    tmap = data.ticker_map()
    return {t: df for t in tickers if (df := data.load_prices(data.price_ticker(t, tmap))) is not None}


def window_prices(asof, tickers, frames=None):
    """adj_close for the last window+1 SPY trading days before `asof` (NaN where a name has no row)."""
    frames = frames or load_frames(tickers)
    days = data.load_prices("SPY").index
    days = days[days < asof][-(U["window"] + 1):]
    return pd.DataFrame({t: frames[t]["adj_close"] for t in tickers if t in frames}).reindex(days)


def traded_close(f, d):
    """Close on d as it traded: the cache's close is split-adjusted, so undo the splits after d (no lookahead:
    otherwise NVDA's ~$200 in 2018 reads as ~$5 after its later splits)."""
    later = f.loc[f.index > d, "splits"]
    return f.at[d, "close"] * later[later > 0].prod()


def screen(asof, tickers, frames, sectors, keep=()):
    """-> (eligible names with sector, dollar_vol, momentum, vol, score_raw; excluded names with a reason; window prices).
    Names in `keep` skip the soft checks (history, price, liquidity) but still need prices and a sector."""
    min_first = asof - pd.DateOffset(years=U["min_history_years"])
    reasons, dollar_vol = {}, {}
    for t in tickers:
        df = frames.get(t)
        df = None if df is None else df[df.index < asof]
        if df is None or df.empty:
            reasons[t] = "no prices"
        elif t not in sectors.index:
            reasons[t] = "no sector"
        elif (asof - df.index[-1]).days > U["max_stale_days"]:
            reasons[t] = "stale prices"
        elif t not in keep and df.index[0] > min_first:
            reasons[t] = "short history"
        elif t not in keep and traded_close(frames[t], df.index[-1]) < U["min_price"]:
            reasons[t] = "price below min"
        else:
            dollar_vol[t] = (df["close"] * df["volume"]).iloc[-U["dollar_vol_days"]:].mean()
    px = window_prices(asof, list(dollar_vol), frames)
    for t in px.columns[px.isna().any()]:
        reasons[t] = "gaps in window"
    px = px.dropna(axis=1)
    twins = share_class_twins(list(px.columns), dollar_vol, keep)
    for t, twin in twins.items():
        reasons[t] = f"same company as {twin}"
    px = px.drop(columns=list(twins))
    dv = pd.Series(dollar_vol)[px.columns]
    liquid = dv.index.isin(dv.nlargest(U["liquidity_top"]).index) | dv.index.isin(keep)
    for t in dv.index[~liquid]:
        reasons[t] = "illiquid"
    px = px.loc[:, liquid]
    elig = pd.DataFrame({
        "sector": sectors[px.columns],
        "dollar_vol": dv[px.columns],
        "momentum": px.iloc[-1 - U["skip"]] / px.iloc[0] - 1,  # 12-1: 252d ago -> 21d ago
        "vol": np.log(px).diff().std() * np.sqrt(252),
    })
    elig["score_raw"] = elig["momentum"] / elig["vol"]
    excluded = pd.DataFrame({"ticker": list(reasons), "reason": list(reasons.values())})
    return elig, excluded, px


def share_class_twins(tickers, dollar_vol, keep=(), classes=None):
    """Index tickers that are one company on the same date: another share class (data/share_classes.csv) or two
    tickers on one price series (the index file lists both KORS and CPRI in 2016-18). Held names win, then the
    more liquid. -> {dropped: kept twin}. Correlation can't tell these apart: PRU/MET hit 0.96 in 2020."""
    if classes is None:
        classes = pd.read_csv(data.DATA / "share_classes.csv").set_index("ticker")["same_company_as"].to_dict()
    tmap = data.ticker_map()
    first, twins = {}, {}
    for t in sorted(tickers, key=lambda t: (t not in keep, -dollar_vol[t])):
        company = data.price_ticker(classes.get(t, t), tmap)
        if company in first:
            twins[t] = first[company]
        else:
            first[company] = t
    return twins


def pick_universe(elig, size, keep=()):
    """Most liquid names per sector up to an equal quota; `keep` names always in; unused slots go round-robin
    to the sectors with the most eligible names."""
    e = elig.assign(kept=elig.index.isin(keep)).sort_values(["kept", "dollar_vol"], ascending=False)
    e["sector_rank"] = e.groupby("sector").cumcount()
    chosen = e[(e["sector_rank"] < size // e["sector"].nunique()) | e["kept"]]
    n_sector = e["sector"].map(e["sector"].value_counts())
    rest = e.drop(chosen.index).assign(n=n_sector).sort_values(["sector_rank", "n"], ascending=[True, False])
    return pd.concat([chosen, rest.drop(columns="n").head(size - len(chosen))])


def cluster(returns, n):
    """Correlation distance sqrt(0.5(1-rho)) -> Ward linkage -> n clusters. Returns (labels, linkage matrix, distance)."""
    dist = np.sqrt((0.5 * (1 - returns.corr())).clip(lower=0))
    z = linkage(squareform(dist.values, checks=False), "ward")
    return pd.Series(fcluster(z, n, "maxclust"), index=dist.index), z, dist


def pick_core(uni, labels, n, max_per_sector):
    """Best score per cluster (clusters taken in order of their best score), max per sector; if clusters run out,
    fill with the best remaining scores under the same sector cap."""
    ranked = uni.assign(cluster=labels).sort_values("score_raw", ascending=False)
    core, per = [], Counter()
    for _, g in ranked.groupby("cluster", sort=False):
        t = next((t for t in g.index if per[g.at[t, "sector"]] < max_per_sector), None)
        if t:
            core.append(t)
            per[g.at[t, "sector"]] += 1
    for t in ranked.index:
        if len(core) < n and t not in core and per[ranked.at[t, "sector"]] < max_per_sector:
            core.append(t)
            per[ranked.at[t, "sector"]] += 1
    return core[:n]


def build_year(asof, keep=(), pick_core_names=True):
    """One selection date -> (universe table, excluded table)."""
    tickers = members_on(asof)
    keep = [t for t in keep if t in tickers]  # holdings that left the index are not kept
    frames = load_frames(tickers)
    elig, excluded, px = screen(asof, tickers, frames, data.sectors_on(asof), keep)
    uni = pick_universe(elig, U["size"], keep)
    uni["score"] = uni["score_raw"].rank(pct=True)
    labels, _, _ = cluster(np.log(px[uni.index]).diff().dropna(), U["core_size"])
    uni["cluster"] = labels
    core = pick_core(uni, labels, U["core_size"], U["core_max_per_sector"]) if pick_core_names else list(keep)
    uni["role"] = np.where(uni.index.isin(core), "core", "standby")
    tmap = data.ticker_map()
    uni["price_ticker"] = [data.price_ticker(t, tmap) for t in uni.index]
    uni["asof"] = asof.date()
    cols = ["price_ticker", "sector", "role", "score", "score_raw", "momentum", "vol", "dollar_vol", "cluster", "kept", "asof"]
    uni = uni[cols].rename_axis("ticker").sort_values(["role", "sector", "score"], ascending=[True, True, False])
    return uni.reset_index(), excluded


def year_universe(start, asof, keep, first, rebuild=False, verbose=False):
    """Load selections/<start>/universe_<year>.csv, or build and write it when it is missing, `rebuild` is set or
    its saved keep list differs from `keep` (the holdings on `asof`). Year 0 (`first`) picks the core 10."""
    folder = SELECTIONS / start
    folder.mkdir(parents=True, exist_ok=True)
    path, keep_path = folder / f"universe_{asof.year}.csv", folder / f"keep_{asof.year}.txt"
    if not rebuild and path.exists() and keep_path.exists() and keep_path.read_text().split() == sorted(keep):
        uni, how = pd.read_csv(path), "loaded"
    else:
        uni, excluded = build_year(asof, keep, pick_core_names=first)
        uni.to_csv(path, index=False)
        excluded.to_csv(folder / f"excluded_{asof.year}.csv", index=False)
        keep_path.write_text("\n".join(sorted(keep)))
        how = "computed"
    if verbose:
        print(f"{asof:%Y-%m-%d}: {how} {path.relative_to(data.ROOT)}")
    return uni


def frozen(start, asof, keep):
    """Read-only: the frozen universe for `asof`; fails if it is missing or was built for other holdings."""
    folder = SELECTIONS / start
    path, keep_path = folder / f"universe_{asof.year}.csv", folder / f"keep_{asof.year}.txt"
    if not (path.exists() and keep_path.exists() and keep_path.read_text().split() == sorted(keep)):
        raise RuntimeError(f"{path.name} is missing or out of date for the current holdings: run `uv run backtest.py`")
    return pd.read_csv(path)


def universes(start=None, verbose=False, rebuild=False):
    """{selection date: universe table}, building any missing years. Each year keeps the holdings on its
    selection date, which come from the monthly name path in backtest.name_path, so the years build in order."""
    import backtest  # backtest imports this module
    return backtest.name_path(start or data.CFG["dates"]["start"], build=True, rebuild=rebuild, verbose=verbose)[0]


def main():
    start = data.CFG["dates"]["start"]
    unis = universes(start, verbose=True, rebuild="--rebuild" in sys.argv)
    for asof, uni in unis.items():
        ex = pd.read_csv(SELECTIONS / start / f"excluded_{asof.year}.csv")
        print(f"\n=== {asof:%Y-%m-%d}: {len(uni)} names, {uni['sector'].nunique()} sectors ===")
        for sector, g in uni.groupby("sector"):
            print(f"  {sector:24s} {len(g):3d}  {' '.join(g['ticker'])}")
        core = uni[uni["role"] == "core"]
        print("  core: " + ", ".join(f"{t} ({s[:14]}, c{c})" for t, s, c in zip(core["ticker"], core["sector"], core["cluster"])))
        print("  excluded: " + ", ".join(f"{r} {n}" for r, n in ex["reason"].value_counts().items()))


if __name__ == "__main__":
    main()
