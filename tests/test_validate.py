import numpy as np
import pandas as pd

import validate


def test_picks_see_only_the_training_years_and_oos_chains_test_returns():
    # "a" grows smoothly through 2020 then falls 2021; "b" is choppy in 2020 then grows 2021.
    days = pd.bdate_range("2019-01-01", "2021-12-31")
    rng = np.random.default_rng(0)
    ra = np.where(days.year < 2021, 0.001, -0.001)
    rb = np.where(days.year < 2021, rng.normal(0, 0.02, len(days)), 0.002)
    navs = pd.DataFrame({"a": np.cumprod(1 + ra), "b": np.cumprod(1 + rb)}, index=days)
    rf = pd.Series(0.0, index=days)
    bench = navs["a"].pct_change()
    picks, scores, oos = validate.walk_forward(navs, rf, bench, first_test=2021, metric="Sharpe")
    assert picks.loc[2021, "combo"] == "a"  # best on 2019-20, even though it loses in 2021
    assert oos.index[0] == days[days.year < 2021][-1] and oos.iloc[0] == 1.0
    assert np.isclose(oos.iloc[-1], 0.999 ** (days.year == 2021).sum())
    assert np.isclose(picks.loc[2021, "test return"], oos.iloc[-1] - 1)
    assert list(scores.columns) == ["a", "b"]


def test_a_change_of_combo_pays_the_switch_cost_once():
    # "a" wins 2019 (picked for 2020), then "b" wins 2019-20 (picked for 2021): one switch, at the start of 2021.
    days = pd.bdate_range("2019-01-01", "2021-12-31")
    ra = np.where(days.year == 2020, -0.002, 0.001)
    rb = np.where(days.year == 2019, -0.0005, 0.002)
    navs = pd.DataFrame({"a": np.cumprod(1 + ra), "b": np.cumprod(1 + rb)}, index=days)
    rf = pd.Series(0.0, index=days)
    picks, _, oos = validate.walk_forward(navs, rf, navs["a"].pct_change(), first_test=2020, metric="CAGR",
                                          switch_cost=0.01)
    assert list(picks["combo"]) == ["a", "b"] and list(picks["switch cost"]) == [0.0, 0.01]
    assert np.isclose(picks.loc[2021, "test return"], 0.99 * 1.002 ** (days.year == 2021).sum() - 1)
    assert np.isclose(oos.iloc[-1], (1 + picks["test return"]).prod())
