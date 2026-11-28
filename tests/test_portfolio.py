import numpy as np
import pandas as pd
import pytest

import backtest
import portfolio

P = portfolio.P


def toy_cov(n=6, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(300, n)) * np.linspace(0.01, 0.03, n)
    names = [f"S{i}" for i in range(n)]
    return pd.DataFrame(np.cov(a.T) * 252, index=names, columns=names)


def test_risk_parity_equal_contributions():
    cov = toy_cov()
    rc = portfolio.risk_contributions(portfolio.risk_parity(cov), cov)
    assert np.allclose(rc, 1 / len(cov), atol=1e-4)


def test_caps_hold_and_money_goes_to_names_with_room():
    w = pd.Series([0.5, 0.2, 0.1, 0.1, 0.04, 0.04, 0.02], index=list("ABCDEFG"))
    sec = pd.Series(["X", "X", "Y", "Y", "Z", "Z", "W"], index=w.index)
    got = portfolio.apply_caps(w, sec, 0.95)
    assert got.max() <= P["max_weight"] + 1e-9
    assert got.groupby(sec).sum().max() <= P["max_sector"] + 1e-9
    assert got.sum() == pytest.approx(0.95)
    assert got.min() >= P["min_weight"]


def test_caps_infeasible_leftover_stays_in_cash():
    w = pd.Series(0.25, index=list("ABCD"))  # 4 names x 15% max = 60% < 95%
    got = portfolio.apply_caps(w, pd.Series(list("WXYZ"), index=w.index), 0.95)
    assert got.sum() == pytest.approx(4 * P["max_weight"])
    w = pd.Series([0.5, 0.2, 0.1, 0.1, 0.05, 0.05], index=list("ABCDEF"))  # 3 sectors x 30% = 90% < 95%
    got = portfolio.apply_caps(w, pd.Series(list("XXYYZZ"), index=w.index), 0.95)
    assert got.sum() == pytest.approx(3 * P["max_sector"], abs=1e-6)


def test_min_variance_respects_caps():
    cov = toy_cov(12)
    sec = pd.Series(["X"] * 6 + list("ABCDEF"), index=cov.index)
    w = portfolio.apply_caps(portfolio.min_variance(cov, sec, 0.95), sec, 0.95)
    assert w.groupby(sec).sum().max() <= P["max_sector"] + 1e-6 and w.max() <= P["max_weight"] + 1e-6


def test_turnover_exempt_names_trade_in_full():
    current = pd.Series({"A": 0.475, "B": 0.475})
    target = pd.Series({"A": 0.15, "B": 0.40, "C": 0.40})  # C is an add: exempt, trades in full
    got = portfolio.blend(target, current, 0.95, exempt={"C"})
    assert got["C"] == pytest.approx(0.40)
    assert got.sum() == pytest.approx(0.95)
    assert got["A"] > 0.15  # A was only partly cut


def test_swaps_count_against_turnover():
    current = pd.Series(0.095, index=list("ABCDEFGHIJ"))
    target = current.drop(["A", "B", "C"]).reindex(list("DEFGHIJKLM"), fill_value=0.095)  # 3 swaps = 28.5%
    got = portfolio.blend(target, current, 0.95)
    names = got.index.union(current.index)
    one_way = (got.reindex(names, fill_value=0) - current.reindex(names, fill_value=0)).abs().sum() / 2
    assert one_way <= P["turnover"] + 1e-9
    assert {"A", "B", "C"} <= set(got.index) and got[["K", "L", "M"]].gt(0).all()  # phased, not skipped


def test_swap_needs_margin_and_adds_fill_to_target():
    score = pd.Series({"A": 0.30, "B": 0.60, "C": 0.55, "D": 0.45, "E": 0.95})
    new, swaps, adds = portfolio.step(["A", "B"], score, ["C", "D", "E"], target_n=3)
    assert swaps == [("A", "E")]  # E beats A by 65 pts; C beats B by -5: no swap
    assert adds == ["C"] and sorted(new) == ["B", "C", "E"]


def test_cap_trim_below_min_trade_still_trades():
    days = pd.bdate_range("2024-01-01", periods=3)
    px = pd.DataFrame({"A": [100.0, 103.0, 103.0], "B": 100.0, "C": 100.0, "D": 100.0, "E": 100.0,
                       "F": 100.0, "G": 100.0}, index=days)
    sec = pd.Series(list("ABCDEFG"), index=px.columns)
    w0 = pd.Series(P["max_weight"], index=list("ABCDEF"))  # A drifts to ~15.4% on day 1: a 0.4% trim
    adjust = backtest.cap_keeper(lambda d: sec, 0.90, days[0], daily_trim=True)
    zero = pd.Series(0.0, index=days)
    nav, _, trades = backtest.run(px, {days[0]: w0}, zero, zero, capital=1000, adjust=adjust)
    trim = trades[trades["date"] == days[1]]
    assert list(trim["ticker"]) == ["A"] and trim["side"].iloc[0] == "Sell"
    w = backtest.daily_weights(trades, px, nav)
    assert w.max().max() <= P["max_weight"] + portfolio.CAP_TOL


def test_hrp_two_uncorrelated_names_is_inverse_variance():
    cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.01]], index=["A", "B"], columns=["A", "B"])
    assert portfolio.hrp(cov).to_dict() == pytest.approx({"A": 0.2, "B": 0.8})


def test_random_caps_and_simulator():
    import risk
    rng = np.random.default_rng(0)
    W = risk.cap_random(rng.dirichlet(np.ones(10) * 0.3, size=500), rng.integers(0, 4, size=(500, 10)), 0.95)
    assert W.max() <= P["max_weight"] + 1e-9
    days = pd.bdate_range("2024-01-01", periods=4)
    px = pd.DataFrame({"A": [100.0, 110.0, 121.0, 121.0], "B": 50.0}, index=days)
    rf = pd.Series(0.0, index=days)
    w = [np.array([[1.0, 0.0]]), np.array([[0.5, 0.0]])]  # all in A, then half in A from day 2
    nav = risk.simulate(px, rf, [days[0], days[2]], w)[0]
    assert np.allclose(nav.values, [1.0, 1.1, 1.21, 1.21])


def test_var_uses_only_past_returns():
    import risk
    days = pd.bdate_range("2023-01-01", periods=300)
    nav = pd.Series(np.cumprod(np.r_[1.0, np.full(299, 1.001)]), index=days)
    nav.iloc[-1] = nav.iloc[-2] * 0.9  # one crash on the last day
    v = risk.var_cvar(nav, 0.95, window=252)
    assert v["hist_var"].iloc[-1] < 0  # the crash is not in its own VaR window (all past returns were gains)
    assert v["breach"].iloc[-1]
