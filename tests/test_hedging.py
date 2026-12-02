import numpy as np
import pandas as pd
import pytest

import backtest
import hedging
import options


def test_expiry_third_friday_and_holiday_thursday():
    days = pd.bdate_range("2024-01-01", "2024-04-30").drop(pd.Timestamp("2024-03-15"))  # March's 3rd Friday a holiday
    exps = hedging.expiries(days)
    assert list(exps[:4].strftime("%Y-%m-%d")) == ["2024-01-19", "2024-02-16", "2024-03-14", "2024-04-19"]
    # from the Monday after Feb's 2nd Friday: Feb 16 is 4 days away (inside roll_dte) -> next is March
    assert hedging.expiry_after(exps, pd.Timestamp("2024-02-12")) == pd.Timestamp("2024-03-14")
    assert hedging.expiry_after(exps, pd.Timestamp("2024-02-12"), 2) == pd.Timestamp("2024-04-19")


def test_contracts_round_down_and_fit_the_budget():
    assert hedging.contracts(1999, 50.0, 1e9) == 19
    assert hedging.contracts(1999, 50.0, 420.0) == 8  # room pays for 8.4 contracts
    assert hedging.contracts(1999, 50.0, -5.0) == 0


def test_expiry_pays_intrinsic(monkeypatch):
    monkeypatch.setattr(options, "spot", lambda t, d: 80.0)
    d = pd.Timestamp("2024-03-15")
    m = hedging.mark("SPY", d, [95.0, 85.0], d)
    assert float(hedging.signs([95.0, 85.0]) @ m["price"]) == pytest.approx(10.0)  # 95/85 spread capped at 10


def test_hedge_book_counts_in_nav_and_none_changes_nothing():
    days = pd.bdate_range("2024-01-01", periods=5)
    px = pd.DataFrame(100.0, index=days, columns=["A"])
    zero = pd.Series(0.0, index=days)
    targets = {days[0]: pd.Series({"A": 0.9})}
    nav, _, _ = backtest.run(px, targets, zero, zero, capital=1000)
    same, _, _ = backtest.run(px, targets, zero, zero, capital=1000,
                              hedge=(lambda d: (0.0, 0.0), lambda d, c, v, r: (0.0, 0.0)))
    assert nav.equals(same)
    # pay 10 for a put on day 0, it is worth 25 after: nav = start - slippage - 10 + 25
    book = {}
    def trade(d, cash, values, rebalance):
        book.setdefault("v", 0.0)
        flow = -10.0 if rebalance else 0.0
        book["v"] = 10.0 if rebalance else 25.0
        return flow, book["v"]
    hedged, _, _ = backtest.run(px, targets, zero, zero, capital=1000, hedge=(lambda d: (0.0, book.get("v", 0.0)), trade))
    assert hedged.iloc[-1] - nav.iloc[-1] == pytest.approx(15.0)
    assert np.isclose(hedged.iloc[0], nav.iloc[0])


def test_base_sizing_notional_delta_and_delta_gamma():
    h = hedging.H | {"base_ratio": 1.0, "shock": 0.10}
    m = {"spot": 100.0, "delta": np.array([-0.25]), "gamma": np.array([0.02])}
    assert hedging.base_shares(1000.0, m, h | {"sizing": "notional"}) == pytest.approx(10.0)
    assert hedging.base_shares(1000.0, m, h | {"sizing": "delta"}) == pytest.approx(40.0)  # 40 × 0.25 × $100 = $1000
    # gain on a 10% fall per share: 0.25 × 10 + ½ × 0.02 × 10² = 3.5; stocks lose $100 -> 100 / 3.5 shares
    assert hedging.base_shares(1000.0, m, h | {"sizing": "delta_gamma"}) == pytest.approx(100 / 3.5)


def test_short_call_expiry_intrinsic_and_credit_not_cut(monkeypatch):
    monkeypatch.setattr(options, "spot", lambda t, d: 120.0)
    d = pd.Timestamp("2024-03-15")
    m = hedging.mark("SPY", d, [105.0], d, kind="call")
    assert m["price"][0] == pytest.approx(15.0) and m["delta"][0] == 1.0
    assert hedging.contracts(1000, -30.0, -5.0) == 10  # a credit (short call) is never cut by the budget


def overlay_book(monkeypatch, mode):
    """A book with no puts and one stock worth 950 at beta 1 (flat prices: beta NaN -> 1), SPY at 100."""
    days = pd.bdate_range("2024-01-01", periods=10)
    px = pd.DataFrame({"A": 100.0, "SPY": 100.0}, index=days)
    monkeypatch.setattr(options, "spot", lambda t, d: px.at[d, t])
    vix = pd.Series(15.0, index=days)
    _, trade, out = hedging.keeper(days, px, {days[0]: pd.DataFrame({"ticker": ["A"]})}, [], vix,
                                   {"base_ratio": 0.0, "stock_min_weight": 1.0, "overlay": mode})
    return days, trade, out


def test_delta_overlay_shorts_spy_to_the_target_then_waits_inside_the_band(monkeypatch):
    days, trade, out = overlay_book(monkeypatch, "delta")
    flow, book = trade(days[0], 50.0, pd.Series({"A": 950.0}), True)
    # exposure 950, target 0.7 x 950 -> short 285 of SPY; proceeds less 5 bps slippage
    assert out["daily"][-1]["overlay_value"] == pytest.approx(-285.0)
    assert flow == pytest.approx(285.0 - 285.0 * 5e-4)
    assert book == pytest.approx(-285.0)
    # stocks up 4%: the target moves by 0.3 x 38 = 11.4, under the 5% band (49.4) -> no trade
    flow, _ = trade(days[1], 50.0 + flow, pd.Series({"A": 988.0}), False)
    assert flow == 0.0 and out["daily"][-1]["overlay_traded"] == 0.0


def test_gamma_overlay_without_puts_never_trades(monkeypatch):
    days, trade, out = overlay_book(monkeypatch, "gamma")
    flow, book = trade(days[0], 50.0, pd.Series({"A": 950.0}), True)
    assert flow == 0.0 and book == 0.0 and out["daily"][-1]["overlay_shares"] == 0.0


def small_book():
    """Base put: bought d0 for 10, marked 8 then 12, monetised d2 for 15. Top-up: bought d1 for 5, marked 5 then 3,
    expires worthless d3. Base rebuy on d3 for 4, worth 6 at the end (still open)."""
    d = pd.bdate_range("2024-01-01", periods=4)
    row = lambda day, i, layer, cash, action: {"date": d[day], "id": i, "layer": layer, "ticker": "SPY",
                                               "action": action, "contracts": 1, "strike": 90.0, "short": np.nan,
                                               "expiry": d[3], "price": 0.0, "cash": cash, "cost": 0.0}
    log = pd.DataFrame([row(0, 1, "base", -10.0, "Buy"), row(1, 2, "top-up", -5.0, "Buy"),
                        row(2, 1, "base", 15.0, "Monetise"), row(3, 2, "top-up", 0.0, "Expire"),
                        row(3, 3, "base", -4.0, "Rebuy")])
    book = pd.DataFrame([{"date": d[day], "id": i, "layer": layer, "ticker": "SPY", "kind": "put", "value": v,
                          "delta": -50.0} for day, i, layer, v in
                         [(0, 1, "base", 8.0), (1, 1, "base", 12.0), (1, 2, "top-up", 5.0), (2, 2, "top-up", 3.0),
                          (3, 3, "base", 6.0)]])
    daily = pd.DataFrame({"book": [8.0, 17.0, 3.0, 6.0], "overlay_flow": 0.0, "overlay_value": 0.0}, index=d)
    return d, log, book, daily


def test_daily_pnl_by_layer_adds_up_to_the_hedge_pnl():
    d, log, book, daily = small_book()
    pnl = hedging.daily_pnl(log, book, daily)
    assert list(pnl["base"]) == [-2.0, 4.0, 3.0, 2.0]  # -10+8, +4, +15-12, -4+6
    assert list(pnl["top-up"]) == [0.0, 0.0, -2.0, -3.0]
    assert "SPY overlay" not in pnl  # no overlay traded
    nav = pd.Series(1000.0, index=d)
    assert pnl.sum().sum() == pytest.approx(hedging.summary(log, daily, nav)["hedge P&L"])


def test_positions_outcomes_and_net():
    _, log, book, _ = small_book()
    p = hedging.positions(log, book).set_index("id")
    assert list(p["outcome"]) == ["monetised", "expired worthless", "open"]
    assert list(p["net"]) == [5.0, -5.0, 2.0]  # 15 - 10, 0 - 5, 6 (open value) - 4
    assert p.at[3, "closed"] == book["date"].max()


def test_exposures_beta_adjust_stocks_and_count_put_delta():
    days = pd.bdate_range("2024-01-01", periods=60)
    m = np.random.default_rng(0).normal(0, 0.01, 60)
    hist = pd.DataFrame({"SPY": 100 * np.cumprod(1 + m), "A": 100 * np.cumprod(1 + 2 * m)}, index=days)
    weights = pd.DataFrame({"A": 0.5}, index=days)
    nav = pd.Series(1000.0, index=days)
    book = pd.DataFrame({"date": [days[-1]], "ticker": ["SPY"], "delta": [-100.0]})
    daily = pd.DataFrame({"overlay_value": 0.0}, index=days)
    e = hedging.exposures(weights, nav, hist, book, daily, window=20)
    assert e["Stocks (beta-adjusted)"].iloc[-1] == pytest.approx(1.0)  # 0.5 of value at beta 2
    assert e["Options delta"].iloc[-1] == pytest.approx(-0.1)
    assert e["Net"].iloc[-1] == pytest.approx(0.9)


def test_regime_reads_trend_band_and_vix():
    h = hedging.H | {"regime_dma": 4, "regime_band": 0.03, "regime_vix": 25}
    spy = lambda last: pd.Series([100.0, 100.0, 100.0, last])  # average (300 + last) / 4
    assert hedging.regime(spy(90.0), 15, h) == "down"        # 7.5% below its average
    assert hedging.regime(spy(101.0), 40, h) == "sideways"   # within the band, VIX ignored
    assert hedging.regime(spy(110.0), 30, h) == "up fear"
    assert hedging.regime(spy(110.0), 15, h) == "up calm"
    assert set(hedging.REGIMES) == {"down", "sideways", "up fear", "up calm"}


def test_custom_legs_long_put_held_half_its_life_short_put_rolls_monthly(monkeypatch):
    days = pd.bdate_range("2024-01-01", "2024-12-31")
    px = pd.DataFrame({"A": 100.0, "SPY": 100.0}, index=days)
    monkeypatch.setattr(options, "spot", lambda t, d: 100.0)
    one = lambda x: np.atleast_1d(np.asarray(x, float))
    monkeypatch.setattr(options, "price", lambda t, d, m, n, kind="put": {
        "spot": 100.0, "strike": one(m) * 100, "vol": one(m) * 0 + 0.2, "price": one(m) * 0 + 1.0,
        "delta": one(m) * 0 - 0.3, "gamma": one(m) * 0, "vega": one(m) * 0, "theta": one(m) * 0})
    legs = [[1, "put", 0.90, 6, 1.0], [-1, "put", 0.85, 1, 1.0]]
    _, trade, out = hedging.keeper(days, px, {days[0]: pd.DataFrame({"ticker": ["A"]})}, [], pd.Series(15.0, index=days),
                                   {"base_legs": legs, "stock_min_weight": 1.0})
    rebal = pd.date_range("2024-01-01", "2024-08-31", freq="WOM-2FRI")
    for d in rebal:
        trade(d, 50_000.0, pd.Series({"A": 950_000.0}), True)
    log = pd.DataFrame(out["log"])
    long_ = log[log["strike"] == 90.0]
    short = log[log["strike"] == 85.0]
    # Jan put (Jul expiry) kept while > 91 days are left: 98 on Apr 12, 70 on May 10 -> rolled into a Nov put
    assert list(long_["action"]) == ["Buy", "Roll", "Buy"]
    assert list(long_["date"].dt.strftime("%m-%d")) == ["01-12", "05-10", "05-10"]
    assert (short["action"] == "Buy").sum() == len(rebal)  # a new short put every month
    assert (short.loc[short["action"] == "Buy", "cash"] > 0).all()  # sold: cash comes in
    assert long_["contracts"].iloc[0] == 95  # 950k exposure (beta 1) / $100 / 100 shares


def test_sandbox_legs_only_when_switched_on():
    h = hedging.H | {"base_legs": [], "sandbox_legs": [[1, "put", 0.9, 1, 1.0]]}
    assert hedging.legs_of(h) == [] and hedging.legs_of(h | {"use_sandbox": True}) == h["sandbox_legs"]
    assert hedging.roll_at(6, h | {"roll_left": 91}) == 91 and hedging.roll_at(1, h) == pytest.approx(15.2)


def test_call_overwrite_sells_capped_calls_rolls_and_buys_back_on_trim_and_pin(monkeypatch):
    days = pd.bdate_range("2024-01-01", "2024-04-30")
    px = pd.DataFrame({"A": 100.0, "B": 100.0, "SPY": 100.0}, index=days)
    spot = lambda t, d: 100.0 if t != "A" or d < pd.Timestamp("2024-03-08") else (124.0 if d < pd.Timestamp("2024-04-09") else 152.0)
    monkeypatch.setattr(options, "spot", spot)
    one = lambda x: np.atleast_1d(np.asarray(x, float))
    # calls: price 20 × (1.5 − K/S), delta 0.5 − (K/S − 1): the 0.25-delta call is the 125% strike
    monkeypatch.setattr(options, "price", lambda t, d, m, n, kind="put": {
        "spot": spot(t, d), "strike": one(m) * spot(t, d), "vol": one(m) * 0 + 0.3,
        "price": np.maximum(20 * (1.5 - one(m)), 0), "delta": np.maximum(0.5 - (one(m) - 1), 0),
        "gamma": one(m) * 0 + 0.01, "vega": one(m) * 0, "theta": one(m) * 0})
    _, trade, out = hedging.keeper(days, px, {days[0]: pd.DataFrame({"ticker": ["A", "B"]})}, [],
                                   pd.Series(15.0, index=days),
                                   {"base_ratio": 0.0, "stock_min_weight": 1.0, "overwrite_ratio": 0.5})
    vals = pd.Series({"A": 100_000.0, "B": 40_000.0})  # A 10% of 1M (overwritten), B 4% (not)
    trade(pd.Timestamp("2024-01-12"), 860_000.0, vals, True)
    trade(pd.Timestamp("2024-02-09"), 860_000.0, vals, True)  # roll: Feb calls closed, Mar calls sold
    trade(pd.Timestamp("2024-02-14"), 860_000.0, pd.Series({"A": 30_000.0, "B": 40_000.0}), False)  # 300 < 500
    trade(pd.Timestamp("2024-02-15"), 860_000.0, vals, False)  # nothing open, not a rebalance: no new calls
    log = pd.DataFrame(out["log"])
    assert (log["ticker"] == "A").all()
    first = log.iloc[0]
    assert (first["action"], first["layer"], first["contracts"]) == ("Buy", "overwrite", 5)  # 50% of 1,000 shares
    assert (first["strike"], first["short"]) == pytest.approx((125.0, 137.5))
    # credit 20×0.25 − 20×0.125 = 2.5 a share, less 12% bid-ask per leg on 5.0 and 2.5, less commissions
    assert first["cash"] == pytest.approx(500 * (2.5 - 0.12 * 7.5) - 5 * 2 * 0.65)
    assert list(log["action"]) == ["Buy", "Roll", "Buy", "Close (stock trimmed)"]
    # Mar 8 rebalance at spot 124: short strike 155, April expiry. Apr 9 close 152 is within 2% of 155 and on
    # Apr 10 only 9 days are left: bought back (pin risk); Apr 3 (16 days left) is too early
    trade(pd.Timestamp("2024-03-08"), 860_000.0, pd.Series({"A": 124_000.0, "B": 40_000.0}), True)
    trade(pd.Timestamp("2024-04-03"), 860_000.0, pd.Series({"A": 124_000.0, "B": 40_000.0}), False)
    trade(pd.Timestamp("2024-04-10"), 860_000.0, pd.Series({"A": 152_000.0, "B": 40_000.0}), False)
    log = pd.DataFrame(out["log"])
    assert list(log["action"].iloc[-2:]) == ["Buy", "Close (pin risk)"]
    assert log["strike"].iloc[-2] == pytest.approx(155.0) and log["cash"].iloc[-1] < 0  # buying back costs cash
