"""One background worker: runs named jobs from a list, skips finished ones, keeps its output. Usage: run.py JOB [JOB ...]   (jobs are defined in jobs.py).

Before every job the supervisor's reviews are fetched. A review that was not read, or a finding without a recorded answer, stops the worker before the job
starts (exit 3). Open blockers do not stop development; they are printed and forbid the claims they name."""
import os
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

torch.set_num_threads(1)


def work(names, find, gate, runs, save):
    """Returns the names that were run."""
    ran = []
    for name in names:
        if os.path.exists(os.path.join(runs, "done_" + name + ".json")):
            print("done already:", name, flush=True)
            continue
        c = gate()                                                                            # raises SystemExit if something is unread
        t = time.time()
        try:
            fn, args = find(name)
            fn(**args)
            save("done_" + name, {"job": name, "seconds": round(time.time() - t, 1), "supervisor": c})
            print("finished", name, round(time.time() - t), "s", flush=True)
        except Exception:
            print("FAILED", name, traceback.format_exc(), flush=True)
        ran.append(name)
    return ran


if __name__ == "__main__":
    import jobs
    from swm2.investigation import meta as M, supervision as V

    def gate():
        while True:                                                                           # a worker waits for the answer instead of losing its queue
            try:
                return V.gate()
            except SystemExit as e:
                print("waiting:", e, flush=True)
                time.sleep(120)
    work(sys.argv[1:], jobs.find, gate, M.RUNS, M.save)
