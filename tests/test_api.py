import threading
import time

import api


def test_num_cleans_nan_and_dates():
    assert api.num(float("nan")) is None
    assert api.num(api.pd.Timestamp("2020-01-02")) == "2020-01-02"
    assert api.num(api.np.int64(3)) == 3


def test_start_run_does_not_wait_for_a_running_run(monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(api, "_run", lambda *a: gate.wait(5))
    r = api.RunIn(trig={"vix": 99.5})  # a combination no other test runs
    rid = api.start_run(r)
    t = time.time()
    assert api.start_run(r) == rid  # the same run, found, not restarted
    assert time.time() - t < 0.5
    assert api.status(rid) == "running"
    gate.set()
    api.RUNS[rid].result()
    assert api.status(rid) == "done"
    del api.RUNS[rid]


def test_unknown_settings_are_rejected():
    import pytest
    with pytest.raises(api.HTTPException):
        api.start_run(api.RunIn(port={"not_a_setting": 1}))
    with pytest.raises(api.HTTPException):
        api.start_run(api.RunIn(start="1999-01-01"))


def test_market_today_names_sectors_and_sorts_by_change(monkeypatch):
    days = api.pd.to_datetime(["2026-12-08", "2026-12-09"])
    up = {"XLK": 1.02, "XLP": 0.99}  # every other ticker flat
    monkeypatch.setattr(api.data, "load_prices", lambda t: api.pd.DataFrame({"adj_close": [100.0, 100 * up.get(t, 1.0)]}, index=days))
    r = api.market_today()
    assert r["date"] == "2026-12-09" and len(r["sectors"]) == 11
    assert r["sectors"][0]["name"] == "Information Technology" and r["sectors"][-1]["name"] == "Consumer Staples"
    assert abs(r["sectors"][0]["change"] - 0.02) < 1e-12


def test_market_today_lists_holdings_under_their_sector(monkeypatch):
    days = api.pd.to_datetime(["2026-12-08", "2026-12-09"])
    up = {"AAPL": 1.03, "MSFT": 0.98}
    monkeypatch.setattr(api.data, "load_prices", lambda t: api.pd.DataFrame({"adj_close": [100.0, 100 * up.get(t, 1.0)]}, index=days))
    monkeypatch.setattr(api.data, "ticker_map", lambda: {})
    w = api.pd.DataFrame({"AAPL": [0.5, 0.5], "MSFT": [0.5, 0.4], "XOM": [0.0, 0.0]}, index=days)  # XOM sold: not shown
    monkeypatch.setattr(api, "result", lambda rid: (None, None, None, {"weights": {"S": w}}))
    monkeypatch.setattr(api.backtest, "sector_lookup", lambda: lambda d: api.pd.Series({"AAPL": "Information Technology", "MSFT": "Information Technology", "XOM": "Energy"}))
    r = {s["name"]: s["holdings"] for s in api.market_today(run="r", name="S")["sectors"]}
    assert [h["ticker"] for h in r["Information Technology"]] == ["AAPL", "MSFT"] and r["Energy"] == []
