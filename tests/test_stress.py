import copy

import numpy as np
import pandas as pd
import pytest

import backtest
import stress


def test_shapes_move_the_whole_shock_and_v_comes_back():
    for shape in ["linear", "front-loaded", "L", "stair-step"]:
        w = stress.shape_weights(shape, 63)
        assert w.sum() == pytest.approx(1.0) and (w >= 0).all()
    v = stress.shape_weights("V", 21)
    assert v.sum() == pytest.approx(0.0) and np.cumsum(v).max() == pytest.approx(1.0)


def test_conditional_gaussian_keeps_shocks_and_scales_the_rest():
    sa, sb, rho = 0.01, 0.02, 0.5
    cov = pd.DataFrame([[sa * sa, rho * sa * sb], [rho * sa * sb, sb * sb]], index=["A", "B"], columns=["A", "B"])
    got = stress.conditional({"A": -0.2}, cov)
    assert got["A"] == pytest.approx(np.log(0.8))
    assert got["B"] == pytest.approx(rho * sb / sa * np.log(0.8))  # E[B | A] = rho·σB/σA·A


def test_rate_shocks_are_yield_changes_not_returns():
    cov = pd.DataFrame([[1e-4, 0.0], [0.0, 4e-8]], index=["SPY", "RATES"], columns=["SPY", "RATES"])
    got = stress.conditional({"RATES": 0.03}, cov)
    assert got["RATES"] == pytest.approx(0.03) and got["SPY"] == pytest.approx(0.0)
    assert stress.move_text("RATES", 0.03) == "+300bp" and stress.from_log("SPY", np.log(0.8)) == pytest.approx(-0.2)


def test_cash_rate_follows_a_shifted_rate(monkeypatch):
    days = pd.bdate_range("2024-01-01", periods=4)
    monkeypatch.setattr(backtest.data, "risk_free", lambda: pd.Series(4.0, index=days))
    shift = pd.Series([0.0, 1.0, 2.0, -9.0], index=days)  # last day would go below zero: floored
    rf = backtest.rf_daily(days, shift)
    gap = days.to_series().diff().dt.days
    assert rf.iloc[2] == pytest.approx(0.05 * gap.iloc[2] / 360)  # yesterday's 4% + 1pt
    assert rf.iloc[1] == pytest.approx(0.04 * gap.iloc[1] / 360)


def test_bridge_noise_sums_to_zero():
    cov = np.diag([1e-4, 4e-4])
    z = stress.bridge(np.random.default_rng(0), cov, 50)
    assert np.allclose(z.sum(axis=0), 0.0) and z.std() > 0


def test_shock_paths_hit_the_shock_and_monte_carlo_varies_the_rest(monkeypatch):
    rng = np.random.default_rng(2)
    days = pd.bdate_range("2020-01-01", periods=600)
    f = pd.DataFrame(rng.normal(0, 0.01, (600, len(stress.FACTORS))), index=days, columns=stress.FACTORS)
    f = f.add(f["SPY"], axis=0)  # correlated factors
    monkeypatch.setattr(stress, "factor_returns", lambda: f)
    sp = stress.spec("Flash crash") | dict(shocks={"XLK": -0.3}, days=40, shape="linear", recovery=10)
    ends = []
    for spread in (False, True, True):
        path, n, ratio = stress.factor_path(sp, days[-1], np.random.default_rng(len(ends)), spread)
        assert n == 40 and len(path) == 50 and len(ratio) == 50
        assert path["XLK"].iloc[:40].sum() == pytest.approx(np.log(0.7))  # bridge noise keeps the total
        assert path.sum().abs().max() == pytest.approx(0.0, abs=1e-12)  # recovery climbs all the way back
        ends.append(path["XLF"].iloc[:40].sum())
    assert ends[1] != pytest.approx(ends[2])  # Monte Carlo draws the unshocked totals


def test_monte_carlo_with_every_factor_set_by_hand(monkeypatch):
    # every factor shocked: nothing left to draw (used to crash: multivariate_normal on an empty set)
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2020-01-01", periods=600)
    f = pd.DataFrame(rng.normal(0, 0.01, (600, len(stress.FACTORS))), index=days, columns=stress.FACTORS)
    f = f.add(f["SPY"], axis=0)
    monkeypatch.setattr(stress, "factor_returns", lambda: f)
    shocks = {k: (0.01 if k == "RATES" else -0.4) for k in stress.FACTORS}
    sp = stress.spec("Flash crash") | dict(shocks=shocks, days=30, shape="linear", recovery=0)
    path, n, _ = stress.factor_path(sp, days[-1], np.random.default_rng(0), spread=True)
    assert path["SPY"].sum() == pytest.approx(np.log(0.6))


def test_betas_recover_a_known_factor_model(monkeypatch):
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2020-01-01", periods=600)
    f = pd.DataFrame(rng.normal(0, 0.01, (600, len(stress.FACTORS))), index=days, columns=stress.FACTORS)
    monkeypatch.setattr(stress, "factor_returns", lambda: f)
    monkeypatch.setitem(stress.S, "beta_window", 504)
    m = f["SPY"]
    b_etf = f["XLK"].cov(m) / m.var()
    y = 1.2 * m + 0.8 * (f["XLK"] - b_etf * m) + rng.normal(0, 0.002, 600)
    uhist = pd.DataFrame({"A": 100 * np.exp(y.cumsum()), "SPY": 100.0}, index=days)
    beta, _ = stress.betas(uhist, days[-1], pd.Series({"A": "Information Technology"}))
    assert beta.at["A", "beta_mkt"] == pytest.approx(1.2, abs=0.05)
    assert beta.at["A", "beta_sec"] == pytest.approx(0.8, abs=0.05)
    assert beta.at["A", "etf"] == "XLK"


def test_scenario_frame_uses_prices_as_traded_on_t():
    days = pd.bdate_range("2024-01-01", periods=6)
    f = pd.DataFrame({"close": 10.0, "adj_close": 10.0, "dividends": 0.0, "splits": 0.0}, index=days)
    f.loc[days[4], "splits"] = 4.0  # a 4:1 split after T: the cache shows 10, it traded at 40 on T
    T = days[2]
    out = stress.scenario_frame(f, T, pd.Series([0.9, 0.8], index=pd.bdate_range(days[3], periods=2)))
    assert out.loc[T, "close"] == 40.0 and list(out["close"].iloc[-2:]) == [36.0, 32.0]
    assert (out["splits"].iloc[-2:] == 0).all() and out["adj_close"].iloc[-1] == pytest.approx(8.0)


def test_run_carries_on_from_a_saved_state():
    """Run + trigger keeper split at day 120 with a saved state = one run (what stress paths rely on)."""
    names = list("ABCDEF")
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=200)
    r = rng.normal(0.0003, 0.01, (200, 6))
    r[100:106] = -0.03  # fires the portfolio triggers before the split
    hist = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=days, columns=names)
    sec = pd.Series(list("XXYYZZ"), index=names)
    vix, rf = pd.Series(15.0, index=days), pd.Series(0.0001, index=days)
    targets = {days[i]: pd.Series(0.95 / 6, index=names) for i in (0, 60, 130, 170)}

    def keeper():
        return backtest.trigger_keeper(lambda d: sec, 0.95, days[0], {}, hist, vix,
                                       hist.apply(pd.Series.last_valid_index), "Risk parity", [])

    whole, _, _ = backtest.run(hist, targets, rf, vix, capital=1000, adjust=keeper())
    first, st = keeper(), {}
    backtest.run(hist.iloc[:121], targets, rf, vix, capital=1000, adjust=first, state=st)
    st = copy.deepcopy(st)
    second = keeper()
    second.s.update(copy.deepcopy(first.s))
    rest, _, _ = backtest.run(hist.iloc[121:], targets, rf, vix, adjust=second, state=st)
    assert np.allclose(rest, whole.iloc[121:], rtol=0, atol=1e-9)


def test_name_path_adds_names_and_drops_ones_that_stop_trading():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2023-01-02", periods=300)
    names = list("ABCDEF")
    uhist = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (300, 6)), axis=0)), index=days, columns=names)
    last_real = pd.Series(days[-1], index=names)
    last_real["B"] = days[285]  # stops trading before the fill
    sec = pd.Series(list("XXYYZZ"), index=names)
    targets, exempt, log = stress.name_path(["A", "B"], names, uhist, last_real, [days[290]], days, lambda d: sec)
    fill = days[291]
    held = set(targets[fill].index[targets[fill] > 0])
    adds = {e["ticker"] for e in log if e["reason"].startswith("added")}
    assert "B" not in held and {"date": fill, "ticker": "B", "reason": "stopped trading"} in log
    assert len(adds) == 2 and held == {"A"} | adds  # adds_per_month = 2, growing to 20
    assert exempt[fill] == adds | {"B"}
    cap = backtest.portfolio.P["max_weight"]  # 3 names at the 15% cap: 45%, the rest stays cash
    assert targets[fill].sum() == pytest.approx(min(1 - backtest.CAP["reserve"], 3 * cap))


def path_result():
    days = pd.bdate_range("2024-01-01", periods=3)
    px = pd.DataFrame({"A": [10.0, 9.0, 8.0], "B": [20.0, 20.0, 22.0]}, index=days)
    trades = pd.DataFrame({"date": [days[1], days[2], days[2]], "ticker": ["A", "B", "A"],
                           "side": ["Sell", "Buy", "Buy"], "shares": [5.0, 10.0, 0.0001],
                           "price": [9.0, 22.0, 8.0], "notional": [45.0, 220.0, 0.0008]})
    start = pd.Series({"A": 10.0})
    cash = pd.Series([0.0, 45.0, -175.0], index=days)
    nav = pd.Series([100.0, 90.0, 40.0 + 220.0 - 175.0], index=days)  # A, B and cash, day by day
    res = {"nav": nav, "cash": cash, "trades": trades, "start": start,
           "flog": [{"level": "Portfolio", "fill": days[1], "trigger": "3-day return <= -5%", "action": "emergency"}]}
    info = {"names": [{"date": days[2], "ticker": "B", "reason": "added (growing to target)"}],
            "traded": pd.Series({"A": 2.0, "B": 1.0}), "sectors": pd.Series({"A": "Energy", "B": "Utilities"})}
    return days, px, res, info


def test_trade_log_reasons_traded_prices_and_no_dust():
    days, px, res, info = path_result()
    t = stress.trade_log(res, {"targets": {stress.MAIN: {}}}, info)
    assert len(t) == 2  # the $0.0008 dust trade is dropped
    a, b = t.iloc[0], t.iloc[1]
    assert a["reason"] == "3-day return <= -5%: emergency" and a["price"] == 18.0 and a["shares"] == 2.5
    assert b["reason"] == "added (growing to target)" and b["sector"] == "Utilities"


def test_holdings_add_trades_to_the_saved_positions():
    days, px, res, info = path_result()
    h = stress.holdings(res, px, info).set_index(["date", "ticker"])
    assert h.loc[(days[1], "A"), "shares"] == pytest.approx(2.5)  # 5 adj shares at 2× traded price
    assert h.loc[(days[2], "B"), "value"] == pytest.approx(220.0)
    assert h.loc[(days[2], "A"), "return"] == pytest.approx(-0.2)
    assert h.loc[(days[1], "Cash"), "value"] == 45.0
    assert h.xs(days[0], level="date")["weight"].sum() == pytest.approx(1.0)
