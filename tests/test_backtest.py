import numpy as np
import pandas as pd
import pytest

import backtest


def flat(days, cols, price=100.0):
    return pd.DataFrame(price, index=days, columns=cols)


def test_rebalance_second_friday_and_holiday():
    days = pd.bdate_range("2024-01-01", "2024-04-30")
    days = days.drop(pd.Timestamp("2024-02-09"))  # pretend Feb's 2nd Friday is a holiday
    got = backtest.rebalance_dates(days)
    assert list(got.strftime("%Y-%m-%d")) == ["2024-01-12", "2024-02-08", "2024-03-08", "2024-04-12"]


def test_flat_prices_lose_exactly_the_slippage():
    days = pd.bdate_range("2024-01-01", periods=5)
    px = flat(days, ["A", "B"])
    zero = pd.Series(0.0, index=days)
    nav, cash, trades = backtest.run(px, {days[0]: pd.Series({"A": 0.5, "B": 0.5})}, zero, zero, capital=1000)
    bps = backtest.COSTS["slippage_bps"]
    assert nav.iloc[-1] == pytest.approx(1000 * (1 - bps / 1e4))
    assert len(trades) == 2


def test_buy_and_hold_tracks_price_and_cash_earns_interest():
    days = pd.bdate_range("2024-01-01", periods=4)
    px = pd.DataFrame({"A": [100.0, 110.0, 99.0, 121.0]}, index=days)
    rf = pd.Series([0.0, 0.01, 0.01, 0.01], index=days)
    zero = pd.Series(0.0, index=days)
    nav, cash, _ = backtest.run(px, {days[0]: pd.Series({"A": 0.5})}, rf, zero, capital=1000)
    cost = 500 * backtest.COSTS["slippage_bps"] / 1e4
    assert cash.iloc[-1] == pytest.approx((500 - cost) * 1.01 ** 3)
    assert nav.iloc[-1] == pytest.approx(5 * 121 + cash.iloc[-1])


def test_small_changes_skipped_full_exit_kept():
    days = pd.bdate_range("2024-01-01", periods=3)
    px = pd.DataFrame({"A": 100.0, "B": [100.0, 30.0, 30.0]}, index=days)  # B falls to ~0.3% of value
    zero = pd.Series(0.0, index=days)
    targets = {days[0]: pd.Series({"A": 0.5, "B": 0.01}),
               days[1]: pd.Series({"A": 0.502})}  # A +0.002 skipped, B exit (~0.3%) still trades
    _, _, trades = backtest.run(px, targets, zero, zero, capital=1000)
    later = trades[trades["date"] == days[1]]
    assert list(later["ticker"]) == ["B"]


def test_stock_that_stops_trading_is_sold_at_last_price():
    days = pd.bdate_range("2024-01-01", periods=4)
    raw = pd.DataFrame({"A": 100.0, "B": [100.0, 50.0, None, None]}, index=days)  # B last trades on day 2
    last_real = raw.apply(pd.Series.last_valid_index)
    assert backtest.equal_weight(["A", "B"], last_real, days[1], 1.0).to_dict() == {"A": 0.5, "B": 0.5}
    assert backtest.equal_weight(["A", "B"], last_real, days[2], 1.0).to_dict() == {"A": 1.0}
    zero = pd.Series(0.0, index=days)
    targets = {d: backtest.equal_weight(["A", "B"], last_real, d, 1.0) for d in [days[0], days[2]]}
    _, cash, trades = backtest.run(raw.ffill(), targets, zero, zero, capital=1000)
    exit_ = trades[(trades["date"] == days[2]) & (trades["ticker"] == "B")].iloc[0]
    assert exit_["price"] == 50.0 and exit_["shares"] == pytest.approx(5.0)  # all 5 shares, at the last real price
    assert exit_["side"] == "Sell" and exit_["return"] == pytest.approx(-0.5)  # bought at 100


def test_average_cost_across_two_buys_then_trim():
    days = pd.bdate_range("2024-01-01", periods=3)
    px = pd.DataFrame({"A": [100.0, 50.0, 150.0]}, index=days)
    zero = pd.Series(0.0, index=days)
    # day 0: buy $500 (5 sh @100). day 1: A now $250 of ~$750 -> top up to 2/3, ~$250 more (5 sh @50). day 2: trim.
    targets = {days[0]: pd.Series({"A": 0.5}), days[1]: pd.Series({"A": 2 / 3}), days[2]: pd.Series({"A": 0.5})}
    _, _, trades = backtest.run(px, targets, zero, zero, capital=1000)
    buy2, trim = trades.iloc[1], trades.iloc[2]
    assert buy2["side"] == "Buy" and np.isnan(buy2["return"])
    assert trim["side"] == "Sell" and trim["avg_cost"] == pytest.approx(75.0, rel=1e-2)
    assert trim["return"] == pytest.approx(150 / trim["avg_cost"] - 1)
    assert trim["cost_per_share"] == pytest.approx(150 * backtest.COSTS["slippage_bps"] / 1e4)


def test_drawdown_and_metrics():
    days = pd.bdate_range("2024-01-01", periods=5)
    nav = pd.Series([100.0, 120.0, 90.0, 96.0, 130.0], index=days)
    assert backtest.drawdown(nav).min() == pytest.approx(-0.25)
    m = backtest.metrics(nav, pd.Series(0.0, index=days), nav.pct_change())
    assert m["Max drawdown"] == pytest.approx(-0.25)
    assert m["Longest drawdown (days)"] == 2
    assert m["Beta"] == pytest.approx(1.0)


def test_monthly_returns_first_month_from_start():
    days = pd.to_datetime(["2024-01-10", "2024-01-31", "2024-02-29"])
    nav = pd.Series([100.0, 110.0, 99.0], index=days)
    assert np.allclose(backtest.monthly_returns(nav).values, [0.10, -0.10])


# ---------- Phase 5 triggers ----------

def trigger_run(monkeypatch, drop_days, n=200, fills=(), vix_by_day=None, edit=None):
    """8 names in 4 sectors, noisy prices with a fall of 2.2%/day from day 100; the 50DMA stock trigger is off,
    the 3-day stock trigger too unless `edit` (which changes the daily returns) is given."""
    monkeypatch.setitem(backtest.TRIG, "stock_level", edit is not None)
    if edit is None:
        monkeypatch.setitem(backtest.TRIG, "stock_3d", -0.99)
    monkeypatch.setitem(backtest.TRIG, "dma", 1)  # close < its own 1-day average never holds
    names = list("ABCDEFGH")
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=n)
    r = rng.normal(0.0003, 1, (n, 8)) * np.linspace(0.001, 0.008, 8)
    r[100:100 + drop_days] = -0.022
    if edit:
        edit(r)
    hist = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=days, columns=names)
    sec = pd.Series(list("WWXXYYZZ"), index=names)
    vix = pd.Series(vix_by_day if vix_by_day is not None else 15.0, index=days, dtype=float)
    w = pd.Series(0.95 / 8, index=names)
    log = []
    adjust = backtest.trigger_keeper(lambda d: sec, 0.95, days[0], {}, hist, vix, hist.apply(pd.Series.last_valid_index),
                                     "Risk parity", log)
    nav, cash, trades = backtest.run(hist, {days[i]: w for i in (0, *fills)}, pd.Series(0.0, index=days), vix,
                                     capital=1000, adjust=adjust)
    return days, hist, nav, trades, pd.DataFrame(log)


def test_three_day_drop_decided_at_close_filled_next_day(monkeypatch):
    days, _, _, trades, log = trigger_run(monkeypatch, drop_days=3)
    row = log[log["trigger"].str.startswith("3-day")]
    assert list(row["decision"]) == [days[102]] and list(row["fill"]) == [days[103]]
    assert (trades["date"] == days[103]).any() and not (trades["date"] == days[102]).any()


def test_cooldown_blocks_a_second_fire(monkeypatch):
    days, _, _, _, log = trigger_run(monkeypatch, drop_days=6)
    three = log[log["trigger"].str.startswith("3-day")]
    assert (three["decision"].between(days[100], days[106])).sum() == 1
    dd = log[log["trigger"].str.startswith("drawdown")]
    assert dd["decision"].min() >= days[102 + backtest.TRIG["cooldown"]]  # same level, so it waits


def test_derisk_survives_rebalance_and_reenters_in_two_halves(monkeypatch):
    vix = [27.0] * 150 + [20.0] * 50  # above reentry_vix until day 150
    days, hist, nav, trades, log = trigger_run(monkeypatch, drop_days=6, fills=(120, 140, 160, 180), vix_by_day=vix)
    assert (log["trigger"] == "re-entry").sum() == 2
    assert set(log.loc[log["trigger"] == "re-entry", "fill"]) == {days[160], days[180]}
    stocks = backtest.daily_weights(trades, hist, nav).sum(axis=1)
    out = backtest.TRIG["derisk"]
    for i, sleeve in [(120, 1 - out), (140, 1 - out), (160, 1 - out / 2), (180, 1.0)]:
        assert stocks[days[i]] == pytest.approx(0.95 * sleeve, abs=0.01)  # trades under min_trade are skipped


def test_stock_trigger_trims_one_name_then_cools_down(monkeypatch):
    def edit(r):
        r[100:103, 0] = r[104:107, 0] = -0.03  # A: two 3-day falls of ~8.7%, 4 days apart
    days, hist, nav, trades, log = trigger_run(monkeypatch, drop_days=0, edit=edit)
    assert (log["level"] == "Stock").all() and list(log["ticker"]) == ["A"]
    assert list(log["decision"]) == [days[102]] and list(log["fill"]) == [days[103]]  # second spell inside cooldown
    w = backtest.daily_weights(trades, hist, nav)["A"]
    mn = backtest.portfolio.P["min_weight"]
    before = w[days[102]] * hist.at[days[103], "A"] / hist.at[days[102], "A"] * nav[days[102]] / nav[days[103]]
    assert w[days[103]] == pytest.approx(mn + (before - mn) * backtest.TRIG["stock_trim"], abs=0.001)


def test_spy_below_its_average_logs_one_onset_and_is_off_by_default():
    days = pd.bdate_range("2020-01-01", periods=40)
    spy = pd.Series(100.0, index=days)
    spy.iloc[20:] = 90.0  # below its 5-day average on days 20-23, back level from day 24
    hist = pd.DataFrame({"A": 100.0, "SPY": spy})
    zero = pd.Series(0.0, index=days)
    for trig, want in [({"spy_dma": 5}, [(days[20], days[21])]), (None, [])]:
        log = []
        adjust = backtest.trigger_keeper(lambda d: pd.Series({"A": "W"}), 0.95, days[0], {}, hist, zero + 15,
                                         hist.apply(pd.Series.last_valid_index), "Risk parity", log, trig)
        backtest.run(hist[["A"]], {days[0]: pd.Series({"A": 0.95})}, zero, zero + 15, capital=1000, adjust=adjust)
        got = [(e["decision"], e["fill"]) for e in log if e["trigger"].startswith("SPY <")]
        assert got == want


def test_portfolio_settings_restore_and_take_turns():
    import threading, time
    import portfolio
    before = portfolio.P["max_weight"]
    seen = []

    def run(cap, hold):
        with backtest.portfolio_settings({"max_weight": cap}):
            time.sleep(hold)
            seen.append((cap, portfolio.P["max_weight"]))  # nobody else changed it meanwhile

    a = threading.Thread(target=run, args=(0.10, 0.2))
    b = threading.Thread(target=run, args=(0.05, 0.0))
    a.start(); time.sleep(0.05); b.start(); a.join(); b.join()
    assert seen == [(0.10, 0.10), (0.05, 0.05)]
    assert portfolio.P["max_weight"] == before


def test_drawdown_episodes_deepest_first_with_recovery():
    days = pd.bdate_range("2024-01-01", periods=8)
    nav = pd.Series([100.0, 110, 99, 121, 110, 115, 130, 120], index=days)
    e = backtest.drawdown_episodes(nav, n=3)
    assert list(e["peak"]) == [days[1], days[3], days[6]]
    assert e["depth"].tolist() == pytest.approx([-0.10, 110 / 121 - 1, 120 / 130 - 1])
    assert list(e["days down"]) == [1, 1, 1] and e["days to recover"].tolist()[:2] == [1, 2]
    assert pd.isna(e.at[2, "recovered"]) and pd.isna(e.at[2, "days to recover"])  # not back at the peak yet


def test_trigger_spans_replay_tight_caps_and_derisk():
    days = pd.bdate_range("2024-01-01", periods=6)
    ev = lambda i, trigger, action: {"fill": days[i], "level": "Portfolio", "trigger": trigger, "action": action}
    flog = [ev(1, "VIX > 30", "tighten caps"), ev(2, "drawdown >= 10%", "emergency rebalance"),
            ev(4, "calm again", "caps back"), ev(5, "re-entry", "buy back")]
    s = backtest.trigger_spans(flog, days, 0.2)
    assert list(s["tight"]) == [False, True, True, True, False, False]
    assert s["derisked"].tolist() == pytest.approx([0, 0, 0.2, 0.2, 0.2, 0.1])
