"""Phase 1 — download everything once and cache it as parquet.

    uv run data.py          # fill the cache (re-runs skip what is already there), print coverage
    uv run data.py --report # coverage report only, no downloads
    uv run data.py --refresh # re-download membership, rates and still-trading prices up to today

Sources (PLAN.md §15): fja05680/sp500 membership, FRED DGS3MO, Yahoo for stocks/ETFs/VIX,
Tiingo (needs TIINGO_API_KEY) for stocks Yahoo does not have (delisted, acquired).
"""
import io
import os
import sys
import time
import tomllib
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).parent
CFG = tomllib.loads((ROOT / "config.toml").read_text())

# Load KEY=value lines from .env (secrets) without overriding variables already set in the shell
if (ROOT / ".env").exists():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())
# Another start date for one run, e.g. `START=2020-01-02 uv run backtest.py` (the dashboard picks among built ones)
CFG["dates"]["start"] = os.environ.get("START", CFG["dates"]["start"])
DATA = ROOT / "data"
PRICES = DATA / "prices"
MEMBERSHIP_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
                  "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
TIINGO_URL = "https://api.tiingo.com/tiingo/daily/{}/prices"
REFRESH = "--refresh" in sys.argv
COLS = ["close", "adj_close", "volume", "dividends", "splits"]  # close is split-adjusted only; splits 0 = none


# ---------- membership ----------

def parse_membership(text):
    """fja05680 CSV (date, "T1,T2,...") -> long table (date, ticker)."""
    df = pd.read_csv(io.StringIO(text), parse_dates=["date"])
    df["ticker"] = df["tickers"].str.split(",")
    return df.explode("ticker")[["date", "ticker"]].reset_index(drop=True)


def membership():
    path = DATA / "membership.parquet"
    if REFRESH or not path.exists():
        text = requests.get(MEMBERSHIP_URL, timeout=60).text
        parse_membership(text).to_parquet(path)
    return pd.read_parquet(path)


def member_spans(start):
    """First and last membership date per index ticker, from `start` on."""
    m = membership()
    m = m[m["date"] >= start]
    return m.groupby("ticker")["date"].agg(first="min", last="max")


# ---------- sectors (point-in-time GICS) ----------
# Git history of datasets/s-and-p-500-companies = dated snapshots of member sectors (2012 on).
SECTOR_COMMITS_URL = "https://api.github.com/repos/datasets/s-and-p-500-companies/commits"
SECTOR_RAW_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/{}/data/constituents.csv"
GICS_SECTORS = {"Communication Services", "Consumer Discretionary", "Consumer Staples", "Energy", "Financials",
                "Health Care", "Industrials", "Information Technology", "Materials", "Real Estate", "Utilities",
                "Telecommunication Services"}  # Telecom became Communication Services on 2018-09-24
GICS_RECLASS_DATES = ["2018-09-24", "2023-03-20"]


def parse_sector_snapshot(text):
    """One constituents.csv version -> (ticker, name, sector). Some old versions put sub-industries in 'Sector':
    dropped."""
    df = pd.read_csv(io.StringIO(text), on_bad_lines="skip")
    col = "GICS Sector" if "GICS Sector" in df else "Sector"
    df = df.rename(columns={"Symbol": "ticker", "Security": "name", "Name": "name", col: "sector"})
    df["sector"] = df["sector"].replace("Telecommunications Services", "Telecommunication Services")
    return df.loc[df["sector"].isin(GICS_SECTORS), ["ticker", "name", "sector"]]


def sector_snapshots():
    """(date, ticker, name, sector), last snapshot of each month, plus data/sectors_manual.csv. Cached."""
    path = DATA / "sector_snapshots.parquet"
    if not path.exists() or "name" not in pd.read_parquet(path).columns:  # caches from before names were kept
        commits, page = [], 1
        while batch := requests.get(SECTOR_COMMITS_URL, timeout=60, params={
                "path": "data/constituents.csv", "per_page": 100, "page": page}).json():
            commits += [(c["commit"]["author"]["date"][:10], c["sha"]) for c in batch]
            page += 1
        c = pd.DataFrame(commits, columns=["date", "sha"]).sort_values("date")
        c = c.groupby(c["date"].str[:7]).last()
        rows = [parse_sector_snapshot(requests.get(SECTOR_RAW_URL.format(sha), timeout=60).text).assign(date=d)
                for d, sha in zip(c["date"], c["sha"])]
        pd.concat(rows).assign(date=lambda x: pd.to_datetime(x["date"])).to_parquet(path)
    manual = pd.read_csv(DATA / "sectors_manual.csv").assign(date=pd.Timestamp("1900-01-01"))
    return pd.concat([pd.read_parquet(path), manual[["ticker", "name", "sector", "date"]]])


def sector_timeline(snaps):
    """Snapshots -> (ticker, sector, effective). Each ticker's first sector back-fills. A change between two
    snapshots is dated at the GICS reclassification inside that gap, else at the later snapshot.
    shortcut: the 2018-04 -> 2020-05 snapshot gap dates any other change in it at 2018-09-24 too."""
    s = snaps.sort_values(["ticker", "date"])
    prev_sector, prev_date = s.groupby("ticker")["sector"].shift(), s.groupby("ticker")["date"].shift()
    keep = prev_sector.isna() | (s["sector"] != prev_sector)
    eff = s["date"].where(prev_sector.notna(), pd.Timestamp("1900-01-01"))
    for r in pd.to_datetime(GICS_RECLASS_DATES):
        eff = eff.mask(prev_sector.notna() & (prev_date < r) & (s["date"] >= r), r)
    return s.assign(effective=eff)[keep][["ticker", "sector", "effective"]].reset_index(drop=True)


def sectors_on(date, timeline=None):
    """Index ticker -> GICS sector in force on `date`."""
    tl = sector_timeline(sector_snapshots()) if timeline is None else timeline
    tl = tl[tl["effective"] <= pd.Timestamp(date)].sort_values("effective")
    return tl.groupby("ticker")["sector"].last()


def company_names():
    """Index ticker -> company name, from the latest snapshot that lists the ticker."""
    return sector_snapshots().sort_values("date").groupby("ticker")["name"].last()


# ---------- risk-free rate ----------

def parse_fred(text):
    """FRED CSV -> Series in percent. Missing days are '.' in the file."""
    df = pd.read_csv(io.StringIO(text), index_col=0, parse_dates=True)
    return pd.to_numeric(df.iloc[:, 0], errors="coerce").dropna()


def fred(sid):
    """A FRED series in percent, downloaded once and cached."""
    path = DATA / f"{sid}.parquet"
    if REFRESH or not path.exists():
        s = parse_fred(requests.get(FRED_URL.format(sid), timeout=60).text)
        s.rename(sid).to_frame().to_parquet(path)
    return pd.read_parquet(path)[sid]


def risk_free():
    return fred(CFG["data"]["risk_free_series"])


# ---------- tickers ----------

def ticker_map():
    """Index-file ticker -> price-source ticker (renames). shortcut: no date ranges, so a ticker
    recycled by a different company is only caught by the coverage check; add ranges if one bites."""
    df = pd.read_csv(DATA / "ticker_map.csv")
    return dict(zip(df["index_ticker"], df["price_ticker"]))


def price_ticker(ticker, tmap):
    return tmap.get(ticker, ticker).replace(".", "-")  # BRK.B -> BRK-B (Yahoo and Tiingo)


# ---------- prices ----------

def price_path(ticker):
    return PRICES / f"{ticker}.parquet"


def load_prices(ticker):
    """Cached daily prices for a price-source ticker, or None."""
    p = price_path(ticker)
    return pd.read_parquet(p) if p.exists() else None


def yahoo_download(tickers, start, batch=None):
    """Batch download from Yahoo; saves one parquet per ticker, keeping whichever copy has more rows
    (throttled batches sometimes return a stub of 1 row)."""
    batch, pause = batch or CFG["data"]["yahoo_batch"], CFG["data"]["yahoo_pause_s"]
    for i in range(0, len(tickers), batch):
        chunk = tickers[i:i + batch]
        raw = yf.download(chunk, start=start, auto_adjust=False, actions=True,
                          group_by="ticker", progress=False, threads=True)
        for t in chunk:
            if t not in raw.columns.get_level_values(0):
                continue
            df = raw[t].rename(columns={"Close": "close", "Adj Close": "adj_close", "Volume": "volume",
                                        "Dividends": "dividends", "Stock Splits": "splits"})
            df = df.reindex(columns=COLS).dropna(subset=["close"])  # indices have no dividend/split columns
            df[["dividends", "splits"]] = df[["dividends", "splits"]].fillna(0.0)
            old = load_prices(t)
            if len(df) and (old is None or len(df) > len(old)):
                df.index.name = "date"
                df.to_parquet(price_path(t))
        print(f"  yahoo {i + len(chunk)}/{len(tickers)}")
        time.sleep(pause)


def tiingo_to_frame(rows):
    """Tiingo JSON rows -> our columns. Tiingo close/volume are raw, so split-adjust them like Yahoo."""
    df = pd.DataFrame(rows)
    df.index = pd.to_datetime(df["date"]).dt.tz_localize(None).rename("date")
    later_splits = df["splitFactor"][::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
    return pd.DataFrame({
        "close": df["close"] / later_splits,
        "adj_close": df["adjClose"],
        "volume": df["volume"] * later_splits,
        "dividends": df["divCash"],
        "splits": df["splitFactor"].where(df["splitFactor"] != 1.0, 0.0),
    })


def tiingo_download(tickers, start, key):
    """One request per ticker, paced for the free tier. Misses are remembered so re-runs don't spend requests."""
    miss_file = DATA / "tiingo_missing.txt"
    missed = set(miss_file.read_text().split()) if miss_file.exists() else set()
    todo = [t for t in tickers if t not in missed]
    for n, t in enumerate(todo, 1):
        r = requests.get(TIINGO_URL.format(t), params={"startDate": start, "token": key}, timeout=60)
        if r.status_code == 200 and r.json():
            tiingo_to_frame(r.json()).to_parquet(price_path(t))
            print(f"  tiingo {n}/{len(todo)} {t} ok")
        elif r.status_code == 429:
            sys.exit("Tiingo rate limit hit; re-run later (finished tickers are cached).")
        else:
            missed.add(t)
            miss_file.write_text("\n".join(sorted(missed)))
            print(f"  tiingo {n}/{len(todo)} {t} missing ({r.status_code})")
        if n < len(todo):
            time.sleep(CFG["data"]["tiingo_pause_s"])


# ---------- coverage ----------

def coverage(start):
    """One row per index ticker: membership span vs cached price span. ok = prices cover the whole span."""
    tmap, rows = ticker_map(), []
    for t, span in member_spans(start).iterrows():
        pt = price_ticker(t, tmap)
        df = load_prices(pt)
        first = df.index.min() if df is not None else pd.NaT
        last = df.index.max() if df is not None else pd.NaT
        if df is None:
            status = "missing"
        elif first > span["first"] or last < span["last"] - pd.Timedelta(days=10):
            status = "partial"  # starts late (recycled ticker / wrong company) or ends early
        else:
            status = "ok"
        rows.append({"ticker": t, "price_ticker": pt, "renamed": pt != t.replace(".", "-"),
                     "member_first": span["first"], "member_last": span["last"],
                     "price_first": first, "price_last": last, "status": status})
    return pd.DataFrame(rows)


def report(start):
    cov = coverage(start)
    cov.to_csv(DATA / "coverage.csv", index=False)
    m = membership()
    print(f"\nMembership: {m['date'].min():%Y-%m-%d} -> {m['date'].max():%Y-%m-%d}, "
          f"{m.groupby('date').size().min()}-{m.groupby('date').size().max()} names/day")
    rf = risk_free()
    print(f"T-bill {rf.name}: {rf.index.min():%Y-%m-%d} -> {rf.index.max():%Y-%m-%d}, last {rf.iloc[-1]:.2f}%")
    print("\nIndices / ETFs:")
    for t in CFG["data"]["yahoo_extra"]:
        df = load_prices(t)
        print(f"  {t:7s} " + (f"{df.index.min():%Y-%m-%d} -> {df.index.max():%Y-%m-%d}" if df is not None else "MISSING"))
    print(f"\nStocks that were index members since {start}: {len(cov)}")
    print(cov["status"].value_counts().to_string())
    renamed = cov[cov["renamed"]]
    print(f"\nRenames applied ({len(renamed)}): " + ", ".join(f"{a}->{b}" for a, b in zip(renamed["ticker"], renamed["price_ticker"])))
    for status in ["missing", "partial"]:
        bad = cov[cov["status"] == status]
        if len(bad):
            print(f"\n{status.upper()} ({len(bad)}):")
            print(bad[["ticker", "price_ticker", "member_first", "member_last", "price_first", "price_last"]]
                  .to_string(index=False))
    return cov


def main():
    DATA.mkdir(exist_ok=True)
    PRICES.mkdir(exist_ok=True)
    start = CFG["dates"]["start"]
    if "--report" not in sys.argv:
        if REFRESH:  # names whose cached prices reach the last cached day are still trading: fetch them again
            last = load_prices("SPY").index.max() - pd.Timedelta(days=10)
            live = [t for t in (p.name.removesuffix(".parquet") for p in sorted(PRICES.glob("*.parquet")))
                    if load_prices(t).index.max() >= last]
            print(f"Refreshing {len(live)} still-trading tickers")
            yahoo_download([t for t in live if t in CFG["data"]["yahoo_extra"]], CFG["dates"]["etf_history_start"])
            yahoo_download([t for t in live if t not in CFG["data"]["yahoo_extra"]], CFG["dates"]["stock_history_start"])
        membership()
        sector_snapshots()
        risk_free()
        fred(CFG["data"]["rates_series"])
        extra = [t for t in CFG["data"]["yahoo_extra"] if load_prices(t) is None]
        if extra:
            print(f"Yahoo indices/ETFs: {len(extra)}")
            yahoo_download(extra, CFG["dates"]["etf_history_start"])
        tmap = ticker_map()
        stocks = sorted({price_ticker(t, tmap) for t in member_spans(start).index})
        todo = [t for t in stocks if load_prices(t) is None]
        print(f"Yahoo stocks: {len(todo)} of {len(stocks)} not cached")
        yahoo_download(todo, CFG["dates"]["stock_history_start"])
        bad = coverage(start).query("status != 'ok'")["price_ticker"].unique().tolist()
        print(f"Yahoo retry one at a time: {len(bad)}")
        yahoo_download(bad, CFG["dates"]["stock_history_start"], batch=1)
        bad = coverage(start).query("status != 'ok'")["price_ticker"].unique().tolist()
        key = os.environ.get("TIINGO_API_KEY")
        if bad and key:
            print(f"Tiingo for {len(bad)} names Yahoo lacks (~{len(bad) * CFG['data']['tiingo_pause_s'] / 3600:.1f} h)")
            tiingo_download(bad, CFG["dates"]["stock_history_start"], key)
        elif bad:
            print(f"\n{len(bad)} names not covered by Yahoo. Set TIINGO_API_KEY and re-run to fill them.")
    report(start)


if __name__ == "__main__":
    main()
