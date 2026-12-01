import numpy as np
import pandas as pd
import pytest

import options
import sandbox

GRID = np.linspace(1, 300, 2991)


@pytest.fixture
def flat(monkeypatch):
    """Spot 100; every option costs $2 per share, delta ±0.5."""
    monkeypatch.setattr(options, "spot", lambda t, d: 100.0)
    monkeypatch.setattr(options, "price", lambda t, d, m, days, kind="put": {
        "strike": m * 100.0, "vol": 0.2, "price": 2.0, "delta": -0.5 if kind == "put" else 0.5,
        "gamma": 0.0, "vega": 10.0, "theta": -5.0})


def run(legs, stocks=0.0):
    p, S = sandbox.price_legs("SPY", None, pd.DataFrame(legs, columns=sandbox.COLS), 10_000)  # size 100% = 1 contract
    return p, S, sandbox.summarise(p, GRID, sandbox.curves(p, S, 0.0, 0.0, GRID, stocks)[0])


def test_put_spread_costs_net_and_caps_at_the_width(flat):
    p, _, s = run(sandbox.TEMPLATES["Put spread"][0])
    assert list(p["contracts"]) == [1, 1] and s["cost"] == pytest.approx(0.0)  # buy 2, sell 2
    assert s["max gain"] == pytest.approx(500.0) and s["max loss"] == pytest.approx(0.0)  # (95 − 90) × 100


def test_covered_call_capped_gain_and_naked_call_uncapped_loss(flat):
    _, _, s = run(sandbox.TEMPLATES["Covered call"][0], stocks=10_000)  # 100 shares at $100
    assert s["max gain"] == pytest.approx(700.0)  # (105 − 100 + 2) × 100
    assert s["breakevens"] == [pytest.approx(98.0)]  # a grid point sits exactly on it: counted once
    _, _, s = run(sandbox.TEMPLATES["Covered call"][0])
    assert s["max loss"] is None and s["max gain"] == pytest.approx(200.0)


def test_what_if_and_engine_legs(flat):
    p, S, _ = run([(1, "put", 90, 1, 100)])
    w = sandbox.what_if(p, S, 0.0, 0.0, [-0.2, 0.0])
    assert w[-0.2] == pytest.approx(800.0) and w[0.0] == pytest.approx(-200.0)  # (90 − 80 − 2) × 100
    legs = pd.DataFrame([(-1, "put", 85, 1, 50)], columns=sandbox.COLS)
    assert sandbox.to_engine(legs) == ((-1, "put", 0.85, 1, 0.5),)
