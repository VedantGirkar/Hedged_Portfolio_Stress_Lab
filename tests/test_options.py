import numpy as np
import pandas as pd
import pytest

import options

ARGS = dict(S=100.0, K=95.0, T=35 / 365, r=0.04, q=0.013, vol=0.22)


def test_put_call_parity():
    assert options.parity_check() < 1e-10


def test_known_value():
    # Hull's textbook example: S=42, K=40, r=10%, vol=20%, T=0.5 -> call 4.76, put 0.81
    assert options.bs(42, 40, 0.5, 0.10, 0.0, 0.20, "call") == pytest.approx(4.759, abs=1e-3)
    assert options.bs(42, 40, 0.5, 0.10, 0.0, 0.20) == pytest.approx(0.8086, abs=1e-3)


@pytest.mark.parametrize("kind", ["put", "call"])
def test_greeks_match_finite_differences(kind):
    g, a = options.greeks(**ARGS, kind=kind), ARGS
    p = lambda **kw: options.bs(**(a | kw), kind=kind)
    h = 1e-3
    assert g["delta"] == pytest.approx((p(S=a["S"] + h) - p(S=a["S"] - h)) / (2 * h), rel=1e-5)
    assert g["gamma"] == pytest.approx((p(S=a["S"] + h) - 2 * p() + p(S=a["S"] - h)) / h**2, rel=1e-3)
    assert g["vega"] == pytest.approx((p(vol=a["vol"] + h) - p(vol=a["vol"] - h)) / (2 * h), rel=1e-5)
    # theta = change in value as calendar time passes = −dV/dT
    assert g["theta"] == pytest.approx(-(p(T=a["T"] + h) - p(T=a["T"] - h)) / (2 * h), rel=1e-4)


def test_smile_puts_richer_and_floored():
    iv = options.smile(0.2, np.array([0.9, 1.0, 1.1, 50.0]), 3.0)
    assert iv[0] > iv[1] > iv[2]
    assert iv[3] == pytest.approx(0.04)  # floor at 20% of ATM


def test_spot_undoes_later_splits():
    # AAPL split 4:1 on 2020-08-31; the cache's close is split-adjusted (~77.6), traded price was ~310
    assert options.spot("AAPL", pd.Timestamp("2020-01-10")) == pytest.approx(310.33, abs=0.05)


def test_fit_recovers_known_smile():
    # Fake chain built from the model itself: the fit must give back all four parameters.
    # 12 smiles with different base vols and expiries, all from one known model
    m = np.array([0.8, 0.9, 0.95, 1.0, 1.05])
    true = {"premium": 0.7, "power": 0.8, "skew": 0.9, "curv": 0.5}
    obs = pd.concat([pd.DataFrame({"date": pd.Timestamp("2024-01-12") + pd.Timedelta(days=i), "ticker": "SPY",
                                   "bucket": "index", "moneyness": m, "dte": dte, "base": base,
                                   "vol": options.smile(options.model_atm(base, true), m, 0.9, 0.5, dte)})
                     for i, (base, dte) in enumerate([(b_, d_) for b_ in [0.1, 0.15, 0.2, 0.3] for d_ in [28, 35, 49]])])
    f, _ = options.fit(obs)
    assert f["index"]["vix_power"] == f["index"]["drift"] == 0.0  # fitted buckets keep every key the pricer reads
    obs = obs.assign(spot=100.0, strike=obs["moneyness"] * 100, r=0.04, q=0.0, mid=1.0, bid=0.9, ask=1.1, vix=0.2,
                     p=0.0, jump=0.0)
    assert options.errors(obs, f)["model_vol"].notna().all()  # the report path runs on a real fit
    for k, v in true.items():
        assert f["index"][k] == pytest.approx(v, rel=1e-6)


def test_implied_vol_round_trip_and_bounds():
    K = np.array([80.0, 95.0, 100.0, 110.0])
    vols = np.array([0.45, 0.25, 0.2, 0.15])
    px = options.bs(100.0, K, 35 / 365, 0.04, 0.013, vols)
    assert options.implied_vol(px, 100.0, K, 35 / 365, 0.04, 0.013) == pytest.approx(vols, abs=1e-8)
    # a put priced below intrinsic value has no implied vol
    assert np.isnan(options.implied_vol(np.array([5.0]), 100.0, np.array([110.0]), 35 / 365, 0.04, 0.0))[0]


def test_term_structure_from_vix_curve(monkeypatch):
    v = np.array([0.12, 0.15, 0.18])  # VIX, VIX3M, VIX6M: calm, upward sloping
    assert options.curve_vol(v, 30) == pytest.approx(0.12) and options.curve_vol(v, 20) == pytest.approx(0.12)
    assert options.curve_vol(v, 182) == pytest.approx(0.18) and options.curve_vol(v, 400) == pytest.approx(0.18)
    # total variance linear in time between the points: 61 days = halfway from 30 to 91
    assert options.curve_vol(v, 60.5) ** 2 * 60.5 == pytest.approx((0.12 ** 2 * 30 + 0.15 ** 2 * 91) / 2)
    d = pd.Timestamp("2024-06-14")
    curve = pd.DataFrame([[12.0, 15.0, 18.0]], index=[d], columns=["^VIX", "^VIX3M", "^VIX6M"])
    monkeypatch.setattr(options, "term_curve", lambda: curve)
    assert options.term("SPY", d, 35) == pytest.approx(1.0)
    assert options.term("SPY", d, 182) == pytest.approx(0.18 / options.curve_vol(v, 35))


def test_calls_cached_apart_from_puts(tmp_path, monkeypatch):
    monkeypatch.setattr(options, "CHAINS", tmp_path)
    d = pd.Timestamp("2021-01-08")
    path = options.chain_path(d, "AAPL", "Call")
    assert path.parent == tmp_path / "calls"
    path.parent.mkdir()
    pd.DataFrame({"date": ["2021-01-08"], "act_symbol": ["AAPL"], "expiration": ["2021-02-19"], "strike": [140.0],
                  "bid": [1.0], "ask": [1.2], "vol": [0.3]}).to_parquet(path)
    assert options.chains().empty  # the put fit never reads calls


def test_call_wing_only_moves_strikes_above_spot():
    m = np.array([0.9, 1.0, 1.1])
    same = options.smile(0.2, m, 0.9, 0.3)
    wing = options.smile(0.2, m, 0.9, 0.3, skew_up=0.2, curv_up=1.0)
    assert np.allclose(wing[:2], same[:2]) and wing[2] > same[2]  # flatter call skew: dearer OTM calls
    assert np.allclose(options.smile(0.2, m, 0.9, 0.3, skew_up=None), same)


def test_summarise_fits_wing_linear_in_vix_from_call_smiles_only():
    rows = [{"date": pd.Timestamp("2021-01-08"), "ticker": f"T{i}", "bucket": "stock", "atm_real": 0.2 + i / 100,
             "base": 0.2 + i / 100, "vix": 0.12 + i / 50, "skew": 0.5, "curv": 1.0, "side": "put"} for i in range(12)]
    calls = [r | {"skew": 0.1 + r["vix"], "curv": 2.0, "side": "call"} for r in rows]
    f = options.summarise(pd.DataFrame(rows + calls))["stock"]
    assert (f["skew"], f["curv"], f["call_smiles"]) == (0.5, 1.0, 12)  # put side from puts only
    assert f["skew_up"] == pytest.approx(0.1) and f["skew_up_vix"] == pytest.approx(1.0)
    assert f["curv_up"] == pytest.approx(2.0) and f["curv_up_vix"] == pytest.approx(0, abs=1e-9)
    assert options.wing(f, 0.2) == pytest.approx((0.3, 2.0))
    assert options.wing(f, 0.9) == options.wing(f, options.OPT["wing_vix_clip"][1])  # no extrapolation past the clip
    few = options.summarise(pd.DataFrame(rows + calls[:5]))["stock"]  # under 10 call smiles: config defaults
    assert few["skew_up"] == options.OPT["skew_up_stock"] and few["curv_up_vix"] == options.OPT["curv_up_vix_stock"]

def test_stock_atm_fit_recovers_powers_earnings_jump_and_drift(monkeypatch):
    monkeypatch.setitem(options.OPT, "stock_min_smiles", 10)
    g, v = np.meshgrid([0.15, 0.25, 0.4, 0.6], [0.12, 0.2, 0.35, 0.6])
    lo = pd.DataFrame({"base": g.ravel(), "vix": v.ravel(), "p": 0.0, "jump": 0.05})
    hi = lo.assign(p=0.9, jump=np.tile([0.04, 0.06, 0.08, 0.1], 4))
    per = pd.concat([lo, hi]).assign(date=pd.Timestamp("2022-01-14"), ticker="T", bucket="stock", dte=35,
                                     skew=0.2, curv=1.0, side="call")
    true = {"premium": 1.2, "power": 0.7, "vix_power": 0.3, "jump_k": 0.8}
    per["atm_real"] = options.model_atm(per["base"], true, per["vix"], per["p"], per["jump"], per["dte"])
    f = options.summarise(per)["stock"]
    for k, v_ in true.items():
        assert f[k] == pytest.approx(v_)
    assert f["drift"] == pytest.approx(0, abs=1e-9)
    assert options.summarise(per)["index"]["jump_k"] == 0.0
    monkeypatch.setitem(options.OPT, "stock_min_smiles", 300)  # too few smiles: config defaults
    assert options.summarise(per)["stock"]["premium"] == options.OPT["premium_stock"]


def test_season_share_and_model_atm_without_jump_is_unchanged():
    assert options.season_share(pd.Timestamp("2024-01-12"), 35) == pytest.approx(31 / 31)
    assert options.season_share(pd.Timestamp("2024-03-08"), 35) == 0.0
    assert options.season_share(pd.Timestamp("2024-02-09"), 35) == pytest.approx(6 / 31)
    b = {"premium": 0.8, "power": 1.0}
    assert options.model_atm(0.2, b, 0.3, 0.9, 0.1, 35) == pytest.approx(0.16)  # index: no jump, no drift
