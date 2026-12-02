"""Phase 6 — option pricer (PLAN.md §7, §16).

    uv run options.py             # download missing DoltHub chains, then print sample prices & Greeks,
                                  # the put-call parity check, the calibration and the model-vs-DoltHub error table
    uv run options.py --report    # same, no downloads
    uv run options.py --calls     # only download calls (SPY + held names, every month) into data/chains/calls/

Black-Scholes, European, continuous dividend yield q. Implied vol model:
    index (SPY, ETFs): ATM = premium × base^power,  base = GARCH_SPY × clip(VIX / GARCH_SPY, 0.8, 2.0)
    stocks:            ATM = e^drift × √(diff² + p·jump_k·J²·365/days),  diff = premium × GARCH_i^power × VIX^vix_power
                       (p = share of the reporting season in the option's life, J = the name's own past earnings
                       jumps, drift = the fit's median error over its last 3 months of smiles; see summarise())
    IV(K) = ATM − skew_b·x + curv_b·x²,  x = ln(K/S) × (35 / days)^tenor_alpha
    above spot (x > 0) the call wing: skew_up_b + skew_up_vix_b·VIX, curv_up_b + curv_up_vix_b·VIX (same IV for a
    put and a call at one strike; OTM calls get cheaper vs ATM when VIX is high)
premium, power, skew and curv are fitted per bucket on real puts from DoltHub `post-no-preference/options`
(chains from ~Jan 2020), skew_up and curv_up on real calls (`uv run options.py --calls` downloads them);
`uv run options.py` saves the fit, load_fit() reads it.
"""
import sys
import time
import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from arch import arch_model
from arch.utility.exceptions import ConvergenceWarning
from scipy.stats import norm

import data

OPT = data.CFG["options"]
CHAINS = data.DATA / "chains"
FIT_PATH = data.DATA / "option_fit.parquet"  # per-smile fits, written by main()
DOLT_URL = "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master"


# ---------- Black-Scholes ----------

def _d1d2(S, K, T, r, q, vol):
    d1 = (np.log(S / K) + (r - q + vol * vol / 2) * T) / (vol * np.sqrt(T))
    return d1, d1 - vol * np.sqrt(T)


def bs(S, K, T, r, q, vol, kind="put"):
    """European price; works on numbers or numpy arrays."""
    d1, d2 = _d1d2(S, K, T, r, q, vol)
    if kind == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def implied_vol(price, S, K, T, r, q, kind="put", lo=0.01, hi=5.0):
    """Black-Scholes implied vol by bisection, vectorised. NaN where the price is outside [price at lo, price at hi]
    (e.g. below intrinsic value)."""
    price, lo, hi = np.asarray(price, float), np.full(np.shape(price), lo), np.full(np.shape(price), hi)
    ok = (bs(S, K, T, r, q, lo, kind) <= price) & (price <= bs(S, K, T, r, q, hi, kind))
    for _ in range(60):  # halves the bracket each time: 5 / 2^60, far below a hundredth of a vol point
        mid = (lo + hi) / 2
        above = bs(S, K, T, r, q, mid, kind) > price
        hi, lo = np.where(above, mid, hi), np.where(above, lo, mid)
    return np.where(ok, (lo + hi) / 2, np.nan)


def greeks(S, K, T, r, q, vol, kind="put"):
    """Analytic Greeks. vega per 1.00 of vol, theta per year (divide by 100 / 365 for per-point / per-day)."""
    d1, d2 = _d1d2(S, K, T, r, q, vol)
    eq, er, pdf = np.exp(-q * T), np.exp(-r * T), norm.pdf(d1)
    gamma = eq * pdf / (S * vol * np.sqrt(T))
    vega = S * eq * pdf * np.sqrt(T)
    decay = -S * eq * pdf * vol / (2 * np.sqrt(T))
    if kind == "call":
        delta = eq * norm.cdf(d1)
        theta = decay + q * S * eq * norm.cdf(d1) - r * K * er * norm.cdf(d2)
    else:
        delta = -eq * norm.cdf(-d1)
        theta = decay - q * S * eq * norm.cdf(-d1) + r * K * er * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


# ---------- market inputs on a date ----------

def asof(s, d):
    """Last value of a dated series on or before d."""
    return s.loc[:d].iloc[-1]


@lru_cache(maxsize=None)
def real_series(name):
    """The real 3M rate or VIX close series, read from disk once per process (not on every option priced: that
    was ~40 s of a 4-minute run)."""
    return data.risk_free() if name == "rate" else data.load_prices("^VIX")["close"]


def rate(d):
    return asof(real_series("rate") if SCENARIO.get("rate") is None else SCENARIO["rate"], d) / 100


# shortcut: one module-wide scenario at a time (stress.py), not safe for two Streamlit sessions stressing at once
SCENARIO = {}


def use(frames=None, vix_close=None, rate_pct=None):
    """Price on a stress scenario: {index ticker: price frame} replaces the cache for those tickers, vix_close the
    VIX closes, rate_pct the 3M rate in percent. use() goes back to the real cache. Clears the GARCH caches."""
    SCENARIO.clear()
    if frames is not None:
        SCENARIO.update(frames=frames, vix=vix_close, rate=rate_pct)
    for f in (returns, garch_params, garch):
        f.cache_clear()


def vix(d):
    return asof(SCENARIO["vix"] if SCENARIO else real_series("vix"), d) / 100


def frame(ticker):
    f = SCENARIO.get("frames", {}).get(ticker)
    return cached_frame(ticker) if f is None else f


@lru_cache(maxsize=None)
def cached_frame(ticker):
    tmap = data.ticker_map()
    f = data.load_prices(data.price_ticker(ticker, tmap))
    if f is None:
        raise KeyError(f"no cached prices for {ticker}")
    return f


def spot(ticker, d):
    """Close as traded on d: the cache's close is split-adjusted, so undo the splits after d (option strikes aren't)."""
    f = frame(ticker)
    later = f.loc[f.index > d, "splits"]
    return asof(f["close"], d) * later[later > 0].prod()


def div_yield(ticker, d):
    """Trailing 12-month dividends ÷ close (both split-adjusted, so the ratio is right)."""
    f = frame(ticker).loc[:d]
    return f.loc[f.index > d - pd.Timedelta(days=365), "dividends"].sum() / f["close"].iloc[-1]


@lru_cache(maxsize=None)
def returns(ticker):
    return frame(ticker)["adj_close"].pct_change().dropna() * 100


@lru_cache(maxsize=None)
def garch_params(ticker, month):
    """GARCH(1,1) parameters refitted monthly: on the last `garch_window` returns before `month` starts."""
    r = returns(ticker).loc[:month.start_time - pd.Timedelta(days=1)].iloc[-OPT["garch_window"]:]
    with warnings.catch_warnings():  # fits on stress months sometimes warn; the params were checked sane (PLAN §9)
        warnings.simplefilter("ignore", ConvergenceWarning)
        return arch_model(r, vol="GARCH", p=1, q=1, rescale=False).fit(disp="off").params


@lru_cache(maxsize=None)
def garch(ticker, d, horizon=None):
    """Annualised GARCH(1,1) vol forecast on close d, averaged over the next `horizon` trading days (default
    [options] horizon, ~35 calendar days): this month's parameters run through the returns up to d (1 ms, vs 11 ms
    for a full fit, so puts can be marked daily). Longer horizons mean-revert toward the long-run vol (term())."""
    r = returns(ticker).loc[:d].iloc[-OPT["garch_window"]:]
    res = arch_model(r, vol="GARCH", p=1, q=1, rescale=False).fix(garch_params(ticker, d.to_period("M")))
    var = res.forecast(horizon=horizon or OPT["horizon"], reindex=False).variance.iloc[-1].mean()
    return float(np.sqrt(var * 252) / 100)


TERM_DAYS = np.array([30.0, 91.0, 182.0])  # calendar days behind VIX, VIX3M, VIX6M


@lru_cache(maxsize=None)
def term_curve():
    """Daily VIX, VIX3M and VIX6M closes, days with all three (VIX6M starts 2008)."""
    return pd.concat({t: data.load_prices(t)["close"] for t in ["^VIX", "^VIX3M", "^VIX6M"]}, axis=1).dropna()


def curve_vol(vols, days):
    """Vol at `days` from vols at TERM_DAYS: total variance (vol² × time) linear in time, vol flat outside."""
    t = float(np.clip(days, TERM_DAYS[0], TERM_DAYS[-1]))
    return float(np.sqrt(np.interp(t, TERM_DAYS, np.square(vols) * TERM_DAYS) / t))


def term(ticker, d, days):
    """ATM vol at `days` ÷ ATM vol at 35 days (the tenor the fit is anchored on). Real market term structure
    (VIX / VIX3M / VIX6M on close d; stocks use the market's), so 6-month puts cost more than 1-month ones when
    calm (VIX6M/VIX averaged 1.33 at VIX < 15, 2018–26) and less in panics (0.71 on 2020-03-13). Stress scenarios
    and dates before VIX6M: GARCH mean reversion of `ticker` (tracks the real ratio less well: 6-month mean abs
    error 0.17 vs 0.24 with no term structure; checked 2026-11-29)."""
    if not SCENARIO:
        c = term_curve()
        if len(c) and d >= c.index[0]:
            vols = c.loc[:d].iloc[-1].to_numpy() / 100
            return curve_vol(vols, days) / curve_vol(vols, 35)
    h = max(1, round(OPT["horizon"] * days / 35))
    return garch(ticker, d, h) / garch(ticker, d)


def bucket(ticker):
    """SPY and the other ETFs/indices in data.yahoo_extra (sector ETF puts) price with the index fit."""
    return "index" if ticker in data.CFG["data"]["yahoo_extra"] else "stock"


def base_vol(ticker, d):
    """Index: GARCH × clip(VIX / GARCH_SPY), its forecast scaled to the market's fear level. Stocks: GARCH alone;
    VIX enters model_atm with its own power (the clipped ratio under-reacted: stock ATMs −6 vol pts too cheap at
    VIX > 25 and +1 too dear at VIX < 15; the VIX power leaves −0.7 / −0.6, out of sample, checked 2026-12-02)."""
    if bucket(ticker) == "stock":
        return garch(ticker, d)
    return garch(ticker, d) * np.clip(vix(d) / garch("SPY", d), OPT["vix_clip"][0], OPT["vix_clip"][1])


def model_atm(base, b, vix_level=1.0, p=0.0, jump=0.0, days=35):
    """e^drift × √(diff² + p·jump_k·jump²·365/days), diff = premium × base^power × VIX^vix_power. The index has
    vix_power, jump_k and drift 0: premium × base^power. power < 1 for stocks: high-vol names' options trade below
    their GARCH vol, low-vol names' above it. The jump term is the earnings move spread over the option's life."""
    diff = b["premium"] * base ** b["power"] * vix_level ** b.get("vix_power", 0.0)
    return np.exp(b.get("drift", 0.0)) * np.sqrt(diff ** 2 + p * b.get("jump_k", 0.0) * jump ** 2 * 365 / days)


def season_share(d, days):
    """Share of a reporting season (15th of Jan/Apr/Jul/Oct to the 15th of the next month, when most S&P names
    report) that falls inside the option's life (d, d + days]: the chance its earnings date is in there.
    shortcut: a calendar proxy, no earnings dates (no source); upgrade if one is found."""
    end = d + pd.Timedelta(days=int(days))
    best = 0.0
    for y in (d.year, d.year + 1):
        for m in (1, 4, 7, 10):
            a, b = pd.Timestamp(y, m, 15), pd.Timestamp(y, m + 1, 15)
            best = max(best, max(0, (min(end, b) - max(d, a)).days) / (b - a).days)
    return min(best, 1.0)


@lru_cache(maxsize=None)
def season_jumps(ticker):
    """Largest |daily return| in each finished reporting season, dated at the season's end: the earnings move."""
    r = returns(ticker) / 100
    out = {}
    for y in range(r.index[0].year, r.index[-1].year + 1):
        for m in (1, 4, 7, 10):
            a, b = pd.Timestamp(y, m, 15), pd.Timestamp(y, m + 1, 15)
            w = r[(r.index >= a) & (r.index < b)]
            if len(w) > 15 and b <= r.index[-1]:
                out[b] = w.abs().max()
    return pd.Series(out, dtype=float)


def earnings_jump(ticker, d):
    """RMS of the name's last `jump_seasons` earnings moves known on d (needs 4; else NaN: no jump term)."""
    x = season_jumps(ticker)
    x = x[x.index <= d].iloc[-OPT["jump_seasons"]:]
    return float(np.sqrt((x ** 2).mean())) if len(x) >= 4 else np.nan


def atm_vol(ticker, d, fit=None, days=35):
    """ATM vol at `days`. Stocks: term structure on the diffusion part only (the earnings term has its own 1/days)."""
    b = (fit or month_fit(d))[bucket(ticker)]
    tr = term(ticker, d, days)
    if b.get("jump_k", 0.0) == 0.0:
        return model_atm(base_vol(ticker, d), b, vix(d)) * tr
    j = earnings_jump(ticker, d)
    p = 0.0 if np.isnan(j) else season_share(d, days)
    # observations() fit on base = GARCH × term, so the pricer feeds the same product
    return model_atm(base_vol(ticker, d) * tr, b, vix(d), p, 0.0 if np.isnan(j) else j, days)


def scaled_x(moneyness, days):
    """ln(K/S) scaled to a 35-day option: skew flattens as expiry gets longer. tenor_alpha picked on SPY 40–75 DTE
    puts: 0.3 without an ATM term structure; 0.5 (the textbook square root) once term() was added (2026-11-29:
    0.3 then made 85–92.5% puts 21% too dear, 0.5 left +5%, and <85% puts +7.5% vs +24.5% before)."""
    return np.log(moneyness) * (35 / np.asarray(days, dtype=float)) ** OPT["tenor_alpha"]


def smile(atm, moneyness, skew, curv=0.0, days=35, skew_up=None, curv_up=None):
    """IV at strike/spot = moneyness: ATM − skew·x + curv·x², x = scaled_x, skew and curv in vol units.
    Additive, not ATM × (1 − skew·x): real SPY skew is about the same in vol points whether ATM is 10% or 30%, so
    a relative skew is far too steep in calm markets and too flat in panics (40% vs 9% price error at 85–92.5%).
    Above spot the call wing's skew_up / curv_up (fitted on calls; None = carry the put side over, as before).
    Floored at 20% of ATM so far-OTM calls can't go to zero vol."""
    x = scaled_x(moneyness, days)
    up = x > 0
    skew = np.where(up, skew if skew_up is None else skew_up, skew)
    curv = np.where(up, curv if curv_up is None else curv_up, curv)
    return np.maximum(atm - skew * x + curv * x * x, 0.2 * atm)


def wing(b, vix_level):
    """Call-wing (skew_up, curv_up) at this VIX: linear in VIX, which is clipped to wing_vix_clip, the range the
    fit saw (2020–26 SPY smiles: VIX 12–57; SPY curv_up would turn negative far above it). Out of sample on SPY
    103–115% calls, median price error −29% (one all-history median) -> −6%; checked 2026-12-02."""
    v = np.clip(vix_level, *OPT["wing_vix_clip"])
    return b["skew_up"] + b.get("skew_up_vix", 0.0) * v, b["curv_up"] + b.get("curv_up_vix", 0.0) * v


def month_fit(d):
    """The saved fit on smiles up to the 1st of d's month: no lookahead (Phase 9 walk-forward needs it)."""
    return _month_fit(d.year, d.month)


@lru_cache(maxsize=None)
def _month_fit(year, month):
    return load_fit(pd.Timestamp(year, month, 1))


def default_fit():
    return {b: {k: OPT.get(f"{k}_{b}", 0.0) for k in ["premium", "power", "vix_power", "jump_k", "drift", "skew", "curv",
                                                     "skew_up", "skew_up_vix", "curv_up", "curv_up_vix"]}
            for b in ["index", "stock"]}


def price(ticker, d, moneyness, days, kind="put", fit=None):
    """Model price and Greeks of a European option on `ticker` decided at close d, strike = moneyness × spot,
    expiring in `days` calendar days. Prices in dollars per share. fit: from load_fit(); default month_fit(d)."""
    fit = fit or month_fit(d)
    S, T = spot(ticker, d), days / 365
    b = fit[bucket(ticker)]
    vol = smile(atm_vol(ticker, d, fit, days), moneyness, b["skew"], b["curv"], days, *wing(b, vix(d)))
    r, q = rate(d), div_yield(ticker, d)
    out = {"spot": S, "strike": moneyness * S, "vol": vol, "price": bs(S, moneyness * S, T, r, q, vol, kind)}
    return out | greeks(S, moneyness * S, T, r, q, vol, kind)


# ---------- DoltHub chains ----------

def dolt(sql):
    """One query against the DoltHub SQL API. Range filters on date time out, so callers use date = '...'."""
    for attempt in range(3):
        try:
            j = requests.get(DOLT_URL, params={"q": sql}, timeout=60).json()
        except (requests.RequestException, ValueError):
            time.sleep(5)
            continue
        if j["query_execution_status"] in ("Success", "RowLimit"):
            return pd.DataFrame(j["rows"])
        time.sleep(5)
    raise RuntimeError(f"DoltHub query failed: {sql}")


def chain_path(d, ticker, kind="Put"):
    # calls live in chains/calls/ so chains() and the put fit never see them
    return (CHAINS if kind == "Put" else CHAINS / "calls") / f"{d:%Y-%m-%d}_{ticker}.parquet"


def fetch_chains(d, tickers, expiration=None, kind="Put"):
    """Puts (or kind="Call") for several names on one day in one query (each query takes 10–40 s, so batch), optionally one
    expiry only (keeps a 20-name batch under the API's 1,000-row cap). Cached per name; an empty file marks
    'no data', so it isn't asked again. Returns {ticker: frame}."""
    todo = [t for t in tickers if not chain_path(d, t, kind).exists()]
    if todo:
        names = "','".join(todo)
        exp = f" AND expiration = '{expiration:%Y-%m-%d}'" if expiration is not None else ""
        df = dolt("SELECT date, act_symbol, expiration, strike, bid, ask, vol FROM option_chain "
                  f"WHERE date = '{d:%Y-%m-%d}' AND call_put = '{kind}' AND act_symbol IN ('{names}'){exp}")
        df = df.reindex(columns=["date", "act_symbol", "expiration", "strike", "bid", "ask", "vol"])
        if len(df) >= 1000:
            print(f"\nWarning: {d:%Y-%m-%d} {kind}s hit DoltHub's 1,000-row cap, some strikes are missing")
        chain_path(d, "x", kind).parent.mkdir(parents=True, exist_ok=True)
        for t in todo:
            df[df["act_symbol"] == t].to_parquet(chain_path(d, t, kind))
        time.sleep(OPT["dolt_pause_s"])
    return {t: pd.read_parquet(chain_path(d, t, kind)) for t in tickers}


def keep_names(d):
    p = data.ROOT / "selections" / data.CFG["dates"]["start"] / f"keep_{d.year}.txt"
    return p.read_text().split() if p.exists() else []


def sample_plan():
    """(month, candidate days) for every month with chains: the 2nd-Friday decision day and up to 4 trading days
    before it (DoltHub skips days). SPY every month; held names every `stock_every` months."""
    days = data.load_prices("SPY").index
    fridays = pd.date_range(OPT["chains_start"], days[-1], freq="WOM-2FRI")
    return [(f, list(days[days <= f][-5:][::-1])) for f in fridays]


def spy_day(cands):
    """First candidate day with SPY puts, and the SPY expiry nearest 35 DTE that day (None, None if none)."""
    day = next((d for d in cands if len(fetch_chains(d, ["SPY"])["SPY"])), None)
    if day is None:
        return None, None
    exps = pd.to_datetime(fetch_chains(day, ["SPY"])["SPY"]["expiration"].unique())
    return day, exps[np.abs((exps - day).days - 35).argmin()]


def download():
    """Find the first candidate day with SPY data each month, then fetch the held names on that day, on the
    SPY expiry nearest 35 DTE (DoltHub lists the same expiries for every name on a day)."""
    plan = sample_plan()
    for i, (f, cands) in enumerate(plan):
        day, exp = spy_day(cands)
        if day is not None and f.month % OPT["stock_every"] == 1 % OPT["stock_every"]:
            fetch_chains(day, keep_names(day), exp)
        print(f"\r{i + 1}/{len(plan)} months", end="", flush=True)
    print()


def download_calls():
    """Calls for SPY and every held name, EVERY month, on the same day as the puts, all listed expiries (DoltHub
    keeps ~11 strikes per expiry, and many names lack SPY's weekly expiry). Batches of 5 names keep a query under
    the 1,000-row cap. Resumable: cached per name, so a stopped run picks up where it left off."""
    plan = sample_plan()
    for i, (f, cands) in enumerate(plan):
        day, _ = spy_day(cands)
        if day is not None:
            names = ["SPY"] + keep_names(day)
            for j in range(0, len(names), 5):
                fetch_chains(day, names[j:j + 5], kind="Call")
        print(f"\r{i + 1}/{len(plan)} months", end="", flush=True)
    print()


def chains(kind="Put"):
    """All cached non-empty puts (or kind="Call"), numeric columns, with days to expiry."""
    folder = chain_path(pd.Timestamp(0), "x", kind).parent
    files = sorted(folder.glob("*.parquet")) if folder.exists() else []
    df = pd.concat([pd.read_parquet(p) for p in files] or [pd.DataFrame()], ignore_index=True)
    if df.empty:
        return df
    df = df.dropna(subset=["strike"])
    for c in ["strike", "bid", "ask", "vol"]:
        df[c] = pd.to_numeric(df[c])
    df["date"], df["expiration"] = pd.to_datetime(df["date"]), pd.to_datetime(df["expiration"])
    df["dte"] = (df["expiration"] - df["date"]).dt.days
    return df


# ---------- calibration & validation ----------

def observations(df, kind="put"):
    """Per put (or kind="call") on the expiry nearest 35 DTE: spot, moneyness, real IV, model inputs. One row each.
    Calls use fit_moneyness_call: just below spot (so the ATM is interpolated, not taken from one edge) to far OTM.
    Real IV is backed out of the bid-ask mid with our own Black-Scholes, r and q, not taken from DoltHub's `vol`
    column: that column is sometimes garbage (2021-11-12 SPY: 74% at the money for a ~14% vol price), and our
    own IV is exactly what the pricer has to reproduce. DoltHub's value is kept as dolt_vol."""
    rows = []
    for (d, t), g in df.groupby(["date", "act_symbol"]):
        try:
            S = spot(t, d)
            g_i, g_spy = garch(t, d), garch("SPY", d)
        except (KeyError, IndexError, ValueError):
            continue  # no cached prices for that name (or too short a history)
        exp = g.loc[(g["dte"] - 35).abs().idxmin(), "expiration"]
        g = g[g["expiration"] == exp].rename(columns={"vol": "dolt_vol"})
        g = g.assign(moneyness=g["strike"] / S, mid=(g["bid"] + g["ask"]) / 2)
        band = OPT["fit_moneyness_call" if kind == "call" else "fit_moneyness"]
        g = g[g["moneyness"].between(*band) & (g["mid"] >= 0.05)]
        r, q = rate(d), div_yield(t, d)
        g = g.assign(vol=implied_vol(g["mid"], S, g["strike"], g["dte"] / 365, r, q, kind),
                     kind=kind).dropna(subset=["vol"])
        if len(g) < 3:
            continue
        ratio = np.clip(vix(d) / g_spy, OPT["vix_clip"][0], OPT["vix_clip"][1]) if bucket(t) == "index" else 1.0
        tr = term(t, d, int(g["dte"].iloc[0]))  # the pricer applies it too: the fit must see the same base
        j = earnings_jump(t, d) if bucket(t) == "stock" else np.nan
        p = season_share(d, int(g["dte"].iloc[0])) if not np.isnan(j) else 0.0
        rows.append(g.assign(ticker=t, bucket=bucket(t), spot=S, base=g_i * ratio * tr, vix_ratio=vix(d) / g_spy,
                             vix=vix(d), p=p, jump=0.0 if np.isnan(j) else j, r=r, q=q))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def atm_real(g):
    """Real ATM IV of one smile: linear interpolation in ln(K/S) at 0 (nearest edge if no strike straddles spot)."""
    g = g.sort_values("moneyness")
    return float(np.interp(0.0, np.log(g["moneyness"]), g["vol"]))


def fit(obs):
    """Per smile: real ATM, model base, and the least-squares fit of IV − ATM = −skew·x + curv·x² (x = scaled_x;
    no intercept: 0 at the money). Then summarise() per bucket."""
    per = []
    for (d, t, side), g in obs.assign(kind=obs.get("kind", "put")).groupby(["date", "ticker", "kind"]):
        a, x = atm_real(g), scaled_x(g["moneyness"].to_numpy(), g["dte"].to_numpy())
        (neg_skew, curv), *_ = np.linalg.lstsq(np.column_stack([x, x * x]), g["vol"].to_numpy() - a, rcond=None)
        per.append({"date": d, "ticker": t, "bucket": g["bucket"].iloc[0], "atm_real": a, "base": g["base"].iloc[0],
                    "vix": g["vix"].iloc[0] if "vix" in g else np.nan, "dte": int(g["dte"].iloc[0]),
                    "p": g["p"].iloc[0] if "p" in g else 0.0, "jump": g["jump"].iloc[0] if "jump" in g else 0.0,
                    "skew": float(-neg_skew), "curv": float(curv), "side": side})
    per = pd.DataFrame(per)
    return summarise(per), per


def summarise(per):
    """Per-smile fits -> per bucket: log ATM = log premium + power·log base (least squares over smiles; power 1
    and the median ratio if a bucket has under 10 smiles), skew and curv = medians. No smiles: config defaults.
    Put smiles set all of that; call smiles only the call wing: skew_up and curv_up each linear in VIX (least
    squares over call smiles, from 10; fewer: config defaults = the full 2020–26 fit).
    Stocks, on put AND call smiles (calls come monthly, puts quarterly), from stock_min_smiles smiles (fewer:
    config defaults = the full 2020–26 fit, drift 0; with only Jan–Feb 2020 the fit was 33 vol pts too cheap in
    March 2020): (1) log ATM = log premium + power·log GARCH + vix_power·log VIX on smiles with little reporting
    season (p < 0.2); (2) jump_k = median of (ATM² − diff²)·T / (p·J²) on smiles with p > 0.5; (3) drift = median
    log(real ATM / model) over the last `drift_months` of smiles. Out of sample (expanding monthly fit, 2020–26):
    median |error| 3.7 -> 3.1 vol pts, every year's bias within ±0.7 (2026: −6.2 -> −0.4, earnings months were
    −3.4); checked 2026-12-02."""
    out = default_fit()
    side = per["side"] if "side" in per else pd.Series("put", index=per.index)  # fits saved before calls: puts
    calls, puts = per[side == "call"], per[side != "call"]
    st = per[(per["bucket"] == "stock")]
    if "jump" in st and st["vix"].notna().all() and len(st) >= OPT["stock_min_smiles"]:
        out["stock"] |= stock_atm_fit(st)
    for b, g in puts.groupby("bucket"):
        if b == "stock":
            out[b] |= {"skew": float(g["skew"].median()), "curv": float(g["curv"].median()), "smiles": len(g)}
            continue
        if len(g) >= 10:
            power, log_prem = np.polyfit(np.log(g["base"]), np.log(g["atm_real"]), 1)
        else:
            power, log_prem = 1.0, np.log((g["atm_real"] / g["base"]).median())
        out[b] |= {"premium": float(np.exp(log_prem)), "power": float(power), "skew": float(g["skew"].median()),
                  "curv": float(g["curv"].median()), "smiles": len(g)}
    for b in out:
        c = calls[calls["bucket"] == b]
        up = len(c) >= 10
        if up:
            X = np.column_stack([np.ones(len(c)), c["vix"]])
            (k0, k1), (c0, c1) = (np.linalg.lstsq(X, c[k], rcond=None)[0] for k in ["skew", "curv"])
            out[b] |= {"skew_up": float(k0), "skew_up_vix": float(k1), "curv_up": float(c0), "curv_up_vix": float(c1)}
        out[b]["call_smiles"] = len(c)
    return out


def stock_atm_fit(st):
    """Steps (1)–(3) of summarise() for the stock bucket: premium, power, vix_power, jump_k, drift."""
    lo, hi = st[st["p"] < 0.2], st[(st["p"] > 0.5) & (st["jump"] > 0)]
    X = np.column_stack([np.ones(len(lo)), np.log(lo["base"]), np.log(lo["vix"])])
    (log_prem, power, vix_power), *_ = np.linalg.lstsq(X, np.log(lo["atm_real"]), rcond=None)
    b = {"premium": float(np.exp(log_prem)), "power": float(power), "vix_power": float(vix_power), "drift": 0.0}
    diff = model_atm(hi["base"], b, hi["vix"])
    b["jump_k"] = float(np.median((hi["atm_real"] ** 2 - diff ** 2) * hi["dte"] / 365 / (hi["p"] * hi["jump"] ** 2)))
    recent = st[st["date"] > st["date"].max() - pd.DateOffset(months=OPT["drift_months"])]
    model = model_atm(recent["base"], b, recent["vix"], recent["p"], recent["jump"], recent["dte"])
    b["drift"] = float(np.median(np.log(recent["atm_real"] / model)))
    return b


def load_fit(asof=None):
    """The fit saved by `uv run options.py` (config defaults if none). asof: only smiles on or before that date
    (walk-forward, no lookahead); before the first DoltHub chain (2018–19) that is all of them — there is
    nothing earlier to fit on, a known lookahead (PLAN.md §7)."""
    if not FIT_PATH.exists():
        return default_fit()
    per = pd.read_parquet(FIT_PATH)
    if asof is not None and (per["date"] <= asof).any():
        per = per[per["date"] <= asof]
    return summarise(per)


def errors(obs, f):
    """Model vs real for each option: IV error in vol points, price error vs mid, inside the bid-ask or not."""
    o = obs.copy()
    par = {k: o["bucket"].map({b: f[b].get(k, f[b].get(k.removesuffix("_up"), 0.0)) for b in f})
           for k in ["premium", "power", "vix_power", "jump_k", "drift", "skew", "curv"]}
    w = pd.DataFrame([wing(f[b], v) for b, v in zip(o["bucket"], o["vix"])], index=o.index)
    atm = model_atm(o["base"], par, o["vix"], o["p"], o["jump"], o["dte"])
    o["model_vol"] = smile(atm, o["moneyness"], par["skew"], par["curv"], o["dte"], w[0], w[1])
    args = (o["spot"], o["strike"], o["dte"] / 365, o["r"], o["q"], o["model_vol"])
    o["model"] = np.where(o.get("kind", "put") == "call", bs(*args, "call"), bs(*args))
    o["vol_err"] = o["model_vol"] - o["vol"]
    o["price_err"] = o["model"] / o["mid"] - 1
    o["inside"] = o["model"].between(o["bid"], o["ask"])
    return o


def errors_asof(obs):
    """errors() with each date priced by the fit the backtest had on it (month_fit: smiles before that month), so
    out of sample. One fit for every date would apply today's recent-drift correction to 2020 as well."""
    return pd.concat([errors(g, month_fit(d)) for d, g in obs.groupby("date")], ignore_index=True)


def error_table(e, by):
    return e.groupby(by).agg(puts=("price_err", "size"),
                             vol_err=("vol_err", "median"), abs_vol_err=("vol_err", lambda s: s.abs().median()),
                             price_err=("price_err", "median"), abs_price_err=("price_err", lambda s: s.abs().median()),
                             inside=("inside", "mean"))


def moneyness_band(m):
    return pd.cut(m, [0, 0.85, 0.925, 0.975, 1.025, 9], labels=["<85%", "85-92.5%", "92.5-97.5%", "97.5-102.5%", ">102.5%"])


# ---------- report ----------

def parity_check(S=100.0, T=35 / 365, r=0.04, q=0.013, vol=0.2):
    """Max |C − P − (S e^-qT − K e^-rT)| over a strike grid."""
    K = np.linspace(70, 130, 25)
    return float(np.abs(bs(S, K, T, r, q, vol, "call") - bs(S, K, T, r, q, vol) - (S * np.exp(-q * T) - K * np.exp(-r * T))).max())


def main():
    if "--calls" in sys.argv:
        download_calls()
        return
    if "--report" not in sys.argv:
        download()
    pd.set_option("display.width", 160)
    print(f"Put-call parity: max error {parity_check():.2e}")

    df = chains()
    if df.empty:
        print("No chains cached; run without --report.")
        return
    obs = observations(df)
    calls = chains("Call")
    obs_c = observations(calls, "call") if len(calls) else pd.DataFrame()
    f, per = fit(pd.concat([obs, obs_c], ignore_index=True))
    per.to_parquet(FIT_PATH)
    print(f"\nChains: {df['date'].nunique()} days, {df['act_symbol'].nunique()} names, {len(obs)} puts used "
          f"(expiry nearest 35 DTE, moneyness {OPT['fit_moneyness'][0]}–{OPT['fit_moneyness'][1]})")
    print("\nCalibration (config defaults in brackets):")
    for b in ["index", "stock"]:
        print(f"  {b:5}  premium {f[b]['premium']:.3f} [{OPT['premium_' + b]}]   power {f[b]['power']:.2f} "
              f"[{OPT['power_' + b]}]   vix_power {f[b].get('vix_power', 0):.2f} [{OPT.get('vix_power_' + b, 0)}]"
              f"   jump_k {f[b].get('jump_k', 0):.2f}   drift {f[b].get('drift', 0):+.3f}"
              f"   skew {f[b]['skew']:.2f} [{OPT['skew_' + b]}]   curv {f[b]['curv']:.1f} "
              f"[{OPT['curv_' + b]}]   smiles {f[b].get('smiles', 0)}")
        print(f"         call wing: skew_up {f[b]['skew_up']:.2f} {f[b]['skew_up_vix']:+.2f}·VIX   "
              f"curv_up {f[b]['curv_up']:.1f} {f[b]['curv_up_vix']:+.1f}·VIX   "
              f"call smiles {f[b]['call_smiles']}")
    capped = obs.groupby(["date", "ticker"])["vix_ratio"].first() > OPT["vix_clip"][1]
    print(f"  VIX/GARCH_SPY above the {OPT['vix_clip'][1]} cap on {capped.mean():.0%} of smiles")

    d = df["date"].max()
    print(f"\nSample SPY puts on {d:%Y-%m-%d}, 35 days, fitted model (per share):")
    for m in [1.0, 0.95, 0.90]:
        p = price("SPY", d, m, 35, fit=f)
        print(f"  {m:.0%} strike {p['strike']:8.2f}  vol {p['vol']:.1%}  price {p['price']:6.2f}  delta {p['delta']:+.3f}"
              f"  gamma {p['gamma']:.4f}  vega/pt {p['vega'] / 100:.3f}  theta/day {p['theta'] / 365:+.3f}")

    e = errors_asof(obs)
    e["year"] = e["date"].dt.year
    print("\nModel vs DoltHub, out of sample: each date priced with the fit the backtest had then (month_fit)")
    print("By year and bucket (medians; inside = share of model prices inside bid-ask):")
    print(error_table(e, ["bucket", "year"]).round(3).to_string())
    print("\nBy moneyness:")
    print(error_table(e, ["bucket", moneyness_band(e["moneyness"])]).round(3).to_string())

    if len(obs_c):
        band = pd.cut(obs_c["moneyness"], [0, 1.0, 1.03, 1.07, 1.15, 9],
                      labels=["<100%", "100-103%", "103-107%", "107-115%", ">115%"])
        print("\nCalls, out of sample:")
        print(error_table(errors_asof(obs_c), ["bucket", band]).round(3).to_string())

    # Out-of-tenor check: the fit only sees the expiry nearest 35 DTE; trigger top-ups buy ~50–60 DTE
    lo = errors_asof(observations(df[(df["act_symbol"] == "SPY") & df["dte"].between(40, 75)]))
    print(f"\nSPY on 40–75 DTE expiries (not used in the fit; median {lo['dte'].median():.0f} days):")
    print(error_table(lo, [moneyness_band(lo["moneyness"])]).round(3).to_string())


if __name__ == "__main__":
    main()
