"""The job runner: one worker per job, every start on record (R000019/F56)."""
import json
import multiprocessing as mp
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../experiments/swm3/investigation"))
import run as R  # noqa: E402


def _worker(runs, go, seen, die):
    def job():
        seen.put(os.getpid())
        if die:
            os._exit(1)
        import time
        time.sleep(1.0)
    go.wait()
    R.work(["j"], lambda n: (job, {}), lambda: {}, runs, lambda n, x: json.dump(x, open(os.path.join(runs, n + ".json"), "w")))


def _race(runs, workers, die=False):
    c = mp.get_context("fork")
    go, seen = c.Barrier(workers), c.Queue()
    P = [c.Process(target=_worker, args=(runs, go, seen, die)) for _ in range(workers)]
    [p.start() for p in P]
    [p.join(60) for p in P]
    out = []
    while not seen.empty():
        out.append(seen.get())
    return out


def test_two_workers_at_the_same_moment_run_a_job_once(tmp_path):
    assert len(_race(str(tmp_path), 3)) == 1
    assert len(open(tmp_path / "attempts.jsonl").readlines()) == 1


def test_a_crash_frees_the_job_and_stays_on_record(tmp_path):
    _race(str(tmp_path), 1, die=True)
    assert not os.path.exists(tmp_path / "done_j.json")
    assert len(_race(str(tmp_path), 1)) == 1
    assert len(open(tmp_path / "attempts.jsonl").readlines()) == 2 and os.path.exists(tmp_path / "done_j.json")


def test_a_finished_marker_names_what_was_written_and_damage_shows(tmp_path, monkeypatch):
    """R000026/F72: process success is not a valid record. Missing, cut and earlier results under a finished job are refused by every claim."""
    import pytest
    from swm2.investigation import evidence as V, meta as M
    monkeypatch.setattr(M, "RUNS", str(tmp_path))
    d, go = str(tmp_path), lambda name, x: R.work([name], lambda n: (lambda: M.save("result", x), {}), lambda: {}, d, M.save, M.WROTE)
    M.save("result", {"v": 0})                                                               # left over from an earlier attempt that never finished
    go("a", {"v": 1})
    f, good = tmp_path / "result.json", open(tmp_path / "result.json").read()
    assert R.damaged(d, "a") == [] and V.load(d, "result")["v"] == 1
    for bad in (good[:-4], good.replace("1", "0", 1)):
        f.write_text(bad)
        assert R.damaged(d, "a") == ["result"]
        with pytest.raises(V.Contaminated):
            V.load(d, "result")
    f.unlink()
    assert R.damaged(d, "a") == ["result"]
    with pytest.raises(V.Missing):
        V.load(d, "result")
    go("b", {"v": 2})                                                                        # a second job may write it again; then its digest counts too
    assert V.load(d, "result")["v"] == 2
    json.dump({"job": "old"}, open(tmp_path / "done_old.json", "w"))
    assert R.damaged(d, "old") is None


def test_a_large_file_is_bound_to_the_job_that_wrote_it(tmp_path, monkeypatch):
    """R000027/F72: a consumer must not start from a cut, older or exchanged file, whatever its time stamp says; the marker also names the settings"""
    import numpy as np
    import pytest
    from swm2.investigation import meta as M
    runs, art = tmp_path / "runs", tmp_path / "artifacts"
    runs.mkdir(), art.mkdir()
    monkeypatch.setattr(M, "RUNS", str(runs)), monkeypatch.setattr(M, "ART", str(art))
    f = str(art / "stock.npz")

    def write(steps):
        np.savez(f, x=np.arange(steps))
        M.keep(f)
    write(128)
    older = open(f, "rb").read()
    M.WROTE.clear()
    R.work(["a"], lambda n: (write, {"steps": 256}), lambda: {}, str(runs), M.save, M.WROTE)
    good, mark = open(f, "rb").read(), json.load(open(runs / "done_a.json"))
    assert mark["settings"] == "{'steps': 256}" and R.damaged(str(runs), "a") == [] and M.trusted(f) == f
    for bad in (older, good[:-50], good[:-1] + b"x"):
        open(f, "wb").write(bad)
        os.utime(f)                                                                          # a new time stamp makes nothing better
        assert R.damaged(str(runs), "a") == ["file:stock.npz"]
        with pytest.raises(RuntimeError):
            M.trusted(f)
    open(f, "wb").write(good)
    assert M.trusted(f) == f


def test_a_network_whose_training_stopped_is_no_result(tmp_path, monkeypatch):
    """While it trains, unfinished states lie under the final name (R000027/F72)"""
    import pytest
    import torch
    from swm2.investigation import meta as M
    monkeypatch.setattr(M, "RUNS", str(tmp_path)), monkeypatch.setattr(M, "ART", str(tmp_path))
    m = torch.nn.Linear(2, 2)
    m.cfg = {}
    M._keep("n", m, {"steps": 500}, [(0, 8, 0, 1.0, 1.0)])
    with pytest.raises(RuntimeError, match="stopped after 500 steps"):
        M.load("n")
    assert "file:n.pt" in M.WROTE and "train_n" in M.WROTE
