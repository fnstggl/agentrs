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
