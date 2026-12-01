import os

import pandas as pd
import pytest

import cache
import data


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "DIR", tmp_path / "cache")
    monkeypatch.delenv("NO_CACHE", raising=False)
    return tmp_path / "cache"


def test_key_ignores_dict_order_and_sees_every_setting():
    assert cache.key({"a": 1, "b": [1, "put"]}) == cache.key({"b": [1, "put"], "a": 1})
    assert cache.key({"a": 1}) != cache.key({"a": 2})
    assert cache.key("x", {}) != cache.key("x", {"use_sandbox": True})


def test_saved_then_loaded_without_running_again(tmp_cache):
    calls = []
    fn = lambda: calls.append(1) or pd.Series([1.0, 2.0])
    first = cache.load_or_run("t", "k1", fn)
    again = cache.load_or_run("t", "k1", fn)
    assert len(calls) == 1 and again.equals(first)
    cache.load_or_run("t", "k2", fn)  # another key: computed
    assert len(calls) == 2 and cache.size()[1] == 2


def test_no_cache_and_damaged_files_recompute(tmp_cache, monkeypatch):
    calls = []
    fn = lambda: calls.append(1) or 7
    cache.load_or_run("t", "k", fn)
    (tmp_cache / "t-k.pkl").write_bytes(b"not a pickle")
    assert cache.load_or_run("t", "k", fn) == 7 and len(calls) == 2  # damaged: recomputed and saved again
    monkeypatch.setenv("NO_CACHE", "1")
    cache.load_or_run("t", "k", fn)
    assert len(calls) == 3


def test_prune_keeps_most_recent(tmp_cache):
    for i, k in enumerate(["old", "mid", "new"]):
        cache.load_or_run("t", k, lambda: b"x" * 1000)
        os.utime(tmp_cache / f"t-{k}.pkl", (i, i))
    cache.prune(max_bytes=2500)
    assert sorted(p.stem for p in tmp_cache.glob("*.pkl")) == ["t-mid", "t-new"]


def test_inputs_change_with_code_selections_and_prices(tmp_path, monkeypatch):
    (tmp_path / "selections" / "2018-01-02").mkdir(parents=True)
    (tmp_path / "data" / "prices").mkdir(parents=True)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "DATA", tmp_path / "data")
    monkeypatch.setattr(data, "PRICES", tmp_path / "data" / "prices")
    monkeypatch.setattr(cache, "CODE", ["backtest.py"])
    (tmp_path / "backtest.py").write_text("a = 1")
    h0 = cache.inputs("2018-01-02")
    assert cache.inputs("2018-01-02") == h0
    (tmp_path / "backtest.py").write_text("a = 2")
    h1 = cache.inputs("2018-01-02")
    (tmp_path / "selections" / "2018-01-02" / "keep_2019.txt").write_text("AAPL")
    h2 = cache.inputs("2018-01-02")
    (tmp_path / "data" / "prices" / "AAPL.parquet").write_bytes(b"x")
    h3 = cache.inputs("2018-01-02")
    assert len({h0, h1, h2, h3}) == 4
