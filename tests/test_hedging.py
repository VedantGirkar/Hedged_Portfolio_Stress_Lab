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
