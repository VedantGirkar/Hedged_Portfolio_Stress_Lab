import numpy as np
import pandas as pd

import universe


def toy(n_per_sector):
    rows = [(f"{s}{i}", s, 1000 - i, float(i)) for s, n in n_per_sector.items() for i in range(n)]
    return pd.DataFrame(rows, columns=["ticker", "sector", "dollar_vol", "score_raw"]).set_index("ticker")


def test_pick_universe_quota_and_redistribution():
    # quota = 10 // 2 = 5; B has only 2, so its 3 spare slots go to A
    uni = universe.pick_universe(toy({"A": 20, "B": 2}), 10)
    assert uni["sector"].value_counts().to_dict() == {"A": 8, "B": 2}
    assert "A0" in uni.index and "A19" not in uni.index  # most liquid first


def test_pick_universe_keeps_holdings():
    uni = universe.pick_universe(toy({"A": 20, "B": 20}), 10, keep=["A19"])
    assert "A19" in uni.index and len(uni) == 10


def test_pick_core_one_per_cluster_and_sector_cap():
    uni = toy({"A": 6, "B": 4, "C": 1})
    labels = pd.Series(range(len(uni)), index=uni.index)  # every name its own cluster
    core = universe.pick_core(uni, labels, 5, max_per_sector=2)
    assert len(core) == 5
    assert uni.loc[core, "sector"].value_counts().max() <= 2


def test_cluster_groups_correlated_names():
    rng = np.random.default_rng(0)
    f1, f2 = rng.normal(size=(2, 300))
    r = pd.DataFrame({f"x{i}": f1 + 0.1 * rng.normal(size=300) for i in range(3)}
                     | {f"y{i}": f2 + 0.1 * rng.normal(size=300) for i in range(3)})
    labels, _, _ = universe.cluster(r, 2)
    assert labels[["x0", "x1", "x2"]].nunique() == 1 and labels["x0"] != labels["y0"]


def test_momentum_offsets():
    # 253 prices 0..252: 12-1 momentum = price 21 days ago / price 252 days ago - 1
    px = pd.Series(np.arange(1.0, 254.0))
    assert px.iloc[-1 - universe.U["skip"]] / px.iloc[0] - 1 == 232.0 / 1.0 - 1


def test_traded_close_undoes_later_splits():
    # 4:1 then 10:1 split after day 0: adjusted close 5 traded at 200; a split on or before d is already in the price
    days = pd.date_range("2018-01-01", periods=4)
    f = pd.DataFrame({"close": [5.0, 5.0, 5.0, 5.0], "splits": [2.0, 4.0, 0.0, 10.0]}, index=days)
    assert universe.traded_close(f, days[0]) == 200.0
    assert universe.traded_close(f, days[3]) == 5.0


def test_share_class_twins_keep_liquid_or_held():
    dv = {"GOOG": 5.0, "GOOGL": 9.0, "AAPL": 7.0}
    classes = {"GOOG": "GOOGL"}
    assert universe.share_class_twins(list(dv), dv, classes=classes) == {"GOOG": "GOOGL"}
    assert universe.share_class_twins(list(dv), dv, keep=["GOOG"], classes=classes) == {"GOOGL": "GOOG"}
