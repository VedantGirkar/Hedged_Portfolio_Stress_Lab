"""Disk cache for engine results, so a dashboard restart or a script rerun loads them instead of rerunning the
engine (~4 min cold for backtest.variants, 2026-12-01). Used for the base runs and for each hedged strategy run.

A result is saved as data/cache/<name>-<key>.pkl. The key is a SHA-256 of everything that can change the answer:
    inputs(start)  the contents of the engine code and config.toml, the data files the engine reads (option fit,
                   membership, sectors, ticker map, rates, the start date's frozen selection files), the size and
                   time of every cached price file, and the numpy / pandas versions
    the caller's   the run's own settings (portfolio, triggers, hedging overrides, the strategy's settings)
Change any of them and the old file is simply not found (no stale results). Least recently used files are
deleted once the folder is over [cache] max_gb. Off with `--no-cache` on a script's command line, or NO_CACHE=1.
"""
import hashlib
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

import data

DIR = data.DATA / "cache"
CODE = ["backtest.py", "portfolio.py", "hedging.py", "options.py", "universe.py", "data.py", "config.toml"]
DATA_FILES = ["option_fit.parquet", "membership.parquet", "sector_snapshots.parquet", "sectors_manual.csv",
              "ticker_map.csv", "share_classes.csv", "DGS3MO.parquet", "DGS10.parquet"]


def enabled():
    return "--no-cache" not in sys.argv and os.environ.get("NO_CACHE") != "1"


def inputs(start):
    """Hash of what the engine reads for this start date, apart from the run's own settings (~50 ms)."""
    h = hashlib.sha256(f"numpy {np.__version__} pandas {pd.__version__}".encode())
    files = [data.ROOT / f for f in CODE] + [data.DATA / f for f in DATA_FILES]
    for p in files + sorted((data.ROOT / "selections" / start).glob("*")):
        h.update(p.name.encode())
        h.update(p.read_bytes() if p.exists() else b"missing")
    for p in sorted(data.PRICES.glob("*.parquet")):  # shortcut: size + time, not contents (~700 files)
        s = p.stat()
        h.update(f"{p.name} {s.st_size} {s.st_mtime_ns}".encode())
    return h.hexdigest()


def key(*parts):
    """Key from settings: dicts, lists, tuples, numbers and strings (sorted, so dict order doesn't matter)."""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:24]


def load_or_run(name, k, fn):
    """fn()'s result, from data/cache/<name>-<k>.pkl when there, else computed and saved."""
    path = DIR / f"{name}-{k}.pkl"
    if enabled() and path.exists():
        try:
            with open(path, "rb") as f:
                out = pickle.load(f)
            os.utime(path)  # recently used: prune() keeps it
            return out
        except Exception:  # a damaged or half-written file: compute again
            path.unlink(missing_ok=True)
    out = fn()
    if enabled():
        DIR.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")  # write then rename: a reader never sees half a file
        with open(tmp, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
        prune()
    return out


def prune(max_bytes=None):
    """Delete the least recently used files once the folder is over max_bytes (default [cache] max_gb)."""
    max_bytes = data.CFG["cache"]["max_gb"] * 1e9 if max_bytes is None else max_bytes
    total = 0
    for p in sorted(DIR.glob("*.pkl"), key=lambda p: p.stat().st_mtime, reverse=True):
        total += p.stat().st_size
        if total > max_bytes:
            p.unlink(missing_ok=True)


def size():
    """Bytes in the cache folder, and the number of results."""
    files = list(DIR.glob("*.pkl")) if DIR.exists() else []
    return sum(p.stat().st_size for p in files), len(files)


def clear():
    for p in DIR.glob("*") if DIR.exists() else []:
        p.unlink(missing_ok=True)
