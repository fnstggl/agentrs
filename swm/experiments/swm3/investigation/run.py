"""One background worker: runs named jobs from a list, skips finished ones, keeps its output. Usage: run.py JOB [JOB ...]   (jobs are defined in jobs.py).

Before every job the supervisor's reviews are fetched. A review that was not read, or a finding without a recorded answer, stops the worker before the job
starts (exit 3). Open blockers do not stop development; they are printed and forbid the claims they name."""
import fcntl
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


def M_source():
    """Digest of the code, so that a result names what made it. A finished job whose code has changed since is reported, not silently reused."""
    from swm2.investigation import meta
    return meta.source()


def hold(name, runs):
    """One worker per job (R000019/F56: two workers could both find no finished marker and run the same job). The lock goes with its holder, also in a crash. -> open file or None"""
    os.makedirs(os.path.join(runs, "locks"), exist_ok=True)
    f = open(os.path.join(runs, "locks", name + ".lock"), "a")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close()
        return None
    return f


def damaged(runs, name):
    """Records of a finished job that are missing or no longer what the job wrote. None: the marker is older than this rule and names no records"""
    import hashlib
    wrote = json.load(open(os.path.join(runs, "done_" + name + ".json"))).get("wrote")
    f = lambda n: os.path.join(runs, "..", "artifacts", n[5:]) if n.startswith("file:") else os.path.join(runs, n + ".json")
    return None if wrote is None else [n for n, d in wrote.items() if not os.path.exists(f(n)) or hashlib.sha256(open(f(n), "rb").read()).hexdigest() != d]


def work(names, find, gate, runs, save, wrote=None):
    """Returns the names that were run. Every start is written to ``attempts.jsonl``, so that crashed and repeated runs stay visible."""
    ran, src = [], M_source()
    for name in names:
        held = hold(name, runs)
        if held is None:
            print("runs already in another worker:", name, flush=True)
            continue
        if os.path.exists(os.path.join(runs, "done_" + name + ".json")):
            old = json.load(open(os.path.join(runs, "done_" + name + ".json"))).get("source")
            if damaged(runs, name):
                print("FINISHED BUT ITS RECORDS ARE NOT WHAT IT WROTE:", name, damaged(runs, name), flush=True)
            print("done already:", name, "" if old == src else f"(BY OTHER CODE: {old}, now {src})", flush=True)
            continue
        c = gate()                                                                            # raises SystemExit if something is unread
        t = time.time()
        with open(os.path.join(runs, "attempts.jsonl"), "a") as f:
            f.write(json.dumps({"job": name, "source": src, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid()}) + "\n")
        try:
            fn, args = find(name)
            if wrote is not None:
                wrote.clear()
            fn(**args)
            save("done_" + name, {"wrote": dict(wrote or {}), "settings": repr(args), "job": name, "seconds": round(time.time() - t, 1), "source": src, "supervisor": c})
            print("finished", name, round(time.time() - t), "s", flush=True)
        except Exception:
            print("FAILED", name, traceback.format_exc(), flush=True)
        held.close()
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
    work(sys.argv[1:], jobs.find, gate, M.RUNS, M.save, M.WROTE)
