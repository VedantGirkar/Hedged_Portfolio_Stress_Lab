import threading
import time

import api


def test_num_cleans_nan_and_dates():
    assert api.num(float("nan")) is None
    assert api.num(api.pd.Timestamp("2020-01-02")) == "2020-01-02"
    assert api.num(api.np.int64(3)) == 3


def test_start_run_does_not_wait_for_a_running_run(monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(api, "_run", lambda *a: gate.wait(5))
    r = api.RunIn(start="1999-01-01")
    rid = api.start_run(r)
    t = time.time()
    assert api.start_run(r) == rid  # the same run, found, not restarted
    assert time.time() - t < 0.5
    assert api.status(rid) == "running"
    gate.set()
    api.RUNS[rid].result()
    assert api.status(rid) == "done"
    del api.RUNS[rid]
