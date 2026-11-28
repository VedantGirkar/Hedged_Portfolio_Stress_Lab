import pandas as pd
import pytest

import data

# Published SPY calendar-year total returns, % (Yahoo Finance / etfreplay, checked 2026-11-24)
SPY_PUBLISHED = {2018: -4.56, 2019: 31.22, 2020: 18.37, 2021: 28.75,
                 2022: -18.17, 2023: 26.19, 2024: 24.89, 2025: 17.72}


def test_config_loads():
    assert data.CFG["dates"]["start"] == "2018-01-02"


def test_parse_membership():
    text = 'date,tickers\n2018-01-02,"AAPL,FB,BRK.B"\n2018-01-03,"AAPL,FB"\n'
    m = data.parse_membership(text)
    assert len(m) == 5
    assert set(m["ticker"]) == {"AAPL", "FB", "BRK.B"}


def test_parse_fred_drops_dots():
    s = data.parse_fred("observation_date,DGS3MO\n2018-01-01,.\n2018-01-02,1.44\n")
    assert list(s) == [1.44]


def test_price_ticker_renames_and_dots():
    tmap = {"FB": "META"}
    assert data.price_ticker("FB", tmap) == "META"
    assert data.price_ticker("BRK.B", tmap) == "BRK-B"


def test_tiingo_split_adjust():
    rows = [
        {"date": "2020-08-28", "close": 500.0, "adjClose": 125.0, "volume": 100, "divCash": 0.0, "splitFactor": 1.0},
        {"date": "2020-08-31", "close": 125.0, "adjClose": 125.0, "volume": 400, "divCash": 0.0, "splitFactor": 4.0},
    ]
    df = data.tiingo_to_frame(rows)
    assert list(df["close"]) == [125.0, 125.0]
    assert list(df["volume"]) == [400, 400]
    assert list(df["splits"]) == [0.0, 4.0]


def test_spy_total_return_matches_published():
    spy = data.load_prices("SPY")
    if spy is None:
        pytest.skip("SPY not cached yet: run `uv run data.py`")
    year_end = spy["adj_close"].groupby(spy.index.year).last()
    ours = (year_end.pct_change() * 100).round(2)
    for year, published in SPY_PUBLISHED.items():
        assert abs(ours[year] - published) < 0.3, (year, ours[year], published)


def test_parse_sector_snapshot_drops_subindustries():
    s = data.parse_sector_snapshot("Symbol,Name,Sector\nMMM,3M,Industrials\nAOS,AO Smith,Building Products\n"
                                   "T,AT&T,Telecommunications Services\n")
    assert dict(zip(s["ticker"], s["sector"])) == {"MMM": "Industrials", "T": "Telecommunication Services"}
    assert list(s["name"]) == ["3M", "AT&T"]


def test_sector_timeline_snaps_to_reclass_date():
    snaps = pd.DataFrame({"date": pd.to_datetime(["2018-04-01", "2020-05-01", "2018-04-01", "2020-05-01"]),
                          "ticker": ["GOOGL", "GOOGL", "AAPL", "AAPL"],
                          "sector": ["Information Technology", "Communication Services"] + ["Information Technology"] * 2})
    tl = data.sector_timeline(snaps)
    assert data.sectors_on("2018-09-21", tl)["GOOGL"] == "Information Technology"
    assert data.sectors_on("2018-09-24", tl)["GOOGL"] == "Communication Services"
    assert data.sectors_on("2010-01-01", tl)["AAPL"] == "Information Technology"  # first sector back-fills
