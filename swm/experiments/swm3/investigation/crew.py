"""Workers on one queue. ``runs/queue.txt`` holds one job name per line; the first line is taken next, so the order can be changed at any time. Every job is a fresh process with
the code as it is then (``run.py`` checks the reviews before it starts). Registered runs start this file from an exported copy of one commit (``freeze.sh``) with a queue of
their own, so that later edits cannot reach them. Usage: crew.py NUMBER   (one process per worker; stops when ``runs/crew.stop`` exists)."""
import fcntl
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(os.path.dirname(os.environ["AGENTRS_ART"]), "runs") if "AGENTRS_ART" in os.environ else os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "swm3", "investigation", "runs"))
QUEUE = os.path.join(RUNS, os.environ.get("AGENTRS_QUEUE", "queue.txt"))


def take(path=QUEUE):
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        L = [x.strip() for x in f if x.strip()]
        f.seek(0)
        f.truncate()
        f.write("".join(x + "\n" for x in L[1:]))
    return L[0] if L else None


def put(jobs, first=False, drop=(), path=QUEUE):
    """Change the queue under the same lock the workers use (writing the file directly lost the list once: 2026-12-27 08:40)."""
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        L = [x.strip() for x in f if x.strip() and x.strip() not in (*drop, *jobs)]        # a job that waits already is moved, not doubled
        L = [*jobs, *L] if first else [*L, *jobs]
        f.seek(0)
        f.truncate()
        f.write("".join(x + "\n" for x in L))
    return L


if __name__ == "__main__" and sys.argv[1] in ("add", "first", "drop", "show"):               # crew.py add|first|drop JOB...
    print(" ".join(put([] if sys.argv[1] in ("drop", "show") else sys.argv[2:], sys.argv[1] == "first", sys.argv[2:] if sys.argv[1] == "drop" else ())))
elif __name__ == "__main__":
    log = open(os.path.join(RUNS, f"log_crew{sys.argv[1]}.txt"), "a", buffering=1)
    while not os.path.exists(os.path.join(RUNS, "crew.stop")):
        job = take()
        if job is None:
            time.sleep(5)
            continue
        log.write(f"--- {time.strftime('%H:%M:%S')} {job}\n")
        subprocess.run([sys.executable, "-u", os.path.join(HERE, "run.py"), job], stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=os.path.abspath(os.path.join(HERE, "..", "..", "..", "src"))))
