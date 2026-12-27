"""One background worker: runs named jobs from a list, skips finished ones, keeps its output. Usage: run.py JOB [JOB ...]   (jobs are defined in jobs.py).

Before every job the supervisor's reviews are fetched. A review that was not read, or a finding without a recorded answer, stops the worker before the job
starts (exit 3). Open blockers do not stop development; they are printed and forbid the claims they name."""
import hashlib
import json
import os
import sys
import time
import traceback

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

torch.set_num_threads(1)


SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src", "swm2", "investigation")
SHARED = ("rule.py", "invent.py", "episodes.py", "child.py", "nested.py", "decide.py", "exam.py", "sources.py")


def source():
    """Digest of the shared source, so that a result names the code that made it. A finished job whose code has changed since is reported, not silently reused."""
    return hashlib.sha256(b"".join(open(os.path.join(SRC, f), "rb").read() for f in SHARED)).hexdigest()[:12]


def work(names, find, gate, runs, save):
    """Returns the names that were run."""
    ran, src = [], source()
    for name in names:
        if os.path.exists(os.path.join(runs, "done_" + name + ".json")):
            old = json.load(open(os.path.join(runs, "done_" + name + ".json"))).get("source")
            print("done already:", name, "" if old == src else f"(BY OTHER CODE: {old}, now {src})", flush=True)
            continue
        c = gate()                                                                            # raises SystemExit if something is unread
        t = time.time()
        try:
            fn, args = find(name)
            fn(**args)
            save("done_" + name, {"job": name, "seconds": round(time.time() - t, 1), "source": src, "supervisor": c})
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
