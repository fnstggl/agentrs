"""Experiment queue for one GPU. A job starts when its predecessors ended well and its declared memory is free; it cannot take more than it declared (swm2.fleet reads
FLEET_GB), so a mistake kills the job that made it and no other. Jobs whose predecessor failed are marked, not run. A stopped queue continues where it was. Fillers are
put to sleep while another job computes on the GPU and go on while the others compile, load or judge on the processor.

python jobs.py add NAME GB [--after a,b] [--filler] -- script.py args ..      python jobs.py run      python jobs.py show      python jobs.py stop NAME ..
python jobs.py first NAME ..     these waiting jobs come next, in this order          python jobs.py last NAME ..
python jobs.py set NAME [gb=6.4] [after=a,b] [state=waiting]                          never edit queue.json by hand: on 2026-12-28 an edit without the lock took the runner down

Compiled shapes are reused between jobs: networks per call G = rows x problems should be 384, 1024 or 1280 (warm.py), a new shape costs minutes of processor time."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

HERE, RUNS = os.path.dirname(os.path.abspath(__file__)), os.environ["FLEET_RUNS"]
FILE, BUDGET, MOST = f"{RUNS}/queue.json", 43.0, 6


class Book:
    """The list of jobs, changed under a lock because adding and running are separate processes."""

    def __init__(self, always=False):
        self.always = always                                                                 # the runner must not forget a job it has started, whatever goes wrong afterwards

    def __enter__(self):
        self.lock = open(FILE + ".lock", "w")
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        self.jobs = json.load(open(FILE)) if os.path.exists(FILE) else {}
        return self.jobs

    def __exit__(self, *a):
        if a[0] is None or self.always:                                                                     # a command that failed changes nothing
            mine = f"{FILE}.{os.getpid()}.tmp"
            with open(mine, "w") as f:
                json.dump(self.jobs, f, indent=1)
            os.replace(mine, FILE)
        self.lock.close()


def order(jobs, names, front=True):
    """The named waiting jobs before all other waiting ones, or behind them; nothing else changes place."""
    if wrong := [n for n in names if jobs.get(n, {}).get("state") != "waiting"]:
        raise SystemExit(f"not waiting: {wrong}")
    rest = [n for n, j in jobs.items() if j["state"] == "waiting" and n not in names]
    line = [*names, *rest] if front else [*rest, *names]
    new = {**{n: j for n, j in jobs.items() if j["state"] != "waiting"}, **{n: jobs[n] for n in line}}
    jobs.clear()
    jobs.update(new)


def change(jobs, name, **new):
    j = jobs[name]
    if set(new) - {"gb", "after", "state"} or new.get("state", "waiting") != "waiting" or ("state" in new or "after" in new) and j["state"] == "running":
        raise SystemExit("only gb, after and state=waiting; a running job keeps its state and order")
    if "gb" in new:
        j["gb"] = float(new["gb"])
    if "after" in new:
        j["after"] = [a for a in new["after"].split(",") if a]
    if "state" in new:
        jobs[name] = {k: j.get(k, False) for k in ("gb", "after", "cmd", "state", "filler")}
        jobs[name]["state"] = "waiting"


def smi(q):
    return subprocess.run(["nvidia-smi", f"--query-{q}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines()


def alive(pid):
    try:
        return open(f"/proc/{pid}/stat").read().split()[2] != "Z"
    except OSError:
        return False


def share(on):
    """Fillers sleep while any other job of the queue keeps the GPU busy."""
    low = [j for j in on if j.get("filler")]
    if not low:
        return
    sm = {}
    for x in subprocess.run(["nvidia-smi", "pmon", "-c", "2", "-s", "u"], capture_output=True, text=True).stdout.splitlines():
        w = x.split()
        if w and w[0] != "#" and len(w) > 3 and w[3].isdigit():
            sm[int(w[1])] = max(sm.get(int(w[1]), 0), int(w[3]))
    busy = any(sm.get(j["pid"], 0) >= 10 for j in on if not j.get("filler"))
    for j in low:
        try:
            os.killpg(j["pid"], signal.SIGSTOP if busy else signal.SIGCONT)
        except ProcessLookupError:
            pass


def run():
    live, use = {}, []
    while True:
        with Book(always=True) as J:
            for n, j in J.items():
                if j["state"] == "running":
                    code = live[n].poll() if n in live else (None if alive(j["pid"]) else -1)   # after a restart of the queue the exit code is unknown: judged by the log
                    if code is not None:
                        if n not in live:
                            code = 0 if "Traceback" not in open(j["log"]).read()[-4000:] else 1
                        j.update(state="done" if code == 0 else "failed", code=code, end=time.time(), hours=round((time.time() - j["start"]) / 3600, 3))
                        print(time.strftime("%H:%M:%S"), n, j["state"], j["hours"], "h", flush=True)
            for n, j in J.items():
                if j["state"] == "waiting" and any(J.get(a, {}).get("state") in ("failed", "blocked", None) for a in j["after"]):
                    j["state"] = "blocked"
            on = [j for j in J.values() if j["state"] == "running"]
            free = min(BUDGET - sum(j["gb"] for j in on), float(smi("gpu=memory.free")[0]) / 1024 - 1.0 - sum(max(0, j["gb"] - j.get("seen", 0)) for j in on))
            for n, j in J.items():
                if j["state"] == "waiting" and len(on) < MOST and j["gb"] <= free and all(J[a]["state"] == "done" for a in j["after"]):
                    j["log"] = f"{RUNS}/log_{n}.txt"
                    p = subprocess.Popen([sys.executable, "-u", *j["cmd"]], cwd=HERE, stdout=open(j["log"], "w"), stderr=subprocess.STDOUT, env=dict(os.environ, FLEET_GB=str(j["gb"])), start_new_session=True)
                    live[n] = p
                    j.update(state="running", pid=p.pid, start=time.time(), seen=0)
                    on.append(j)
                    free -= j["gb"]
                    print(time.strftime("%H:%M:%S"), n, "started", j["gb"], "GB", flush=True)
            mem = {int(a): float(b) / 1024 for a, b in (x.split(",") for x in smi("compute-apps=pid,used_memory") if "," in x and "N/A" not in x)}
            for j in on:
                j["seen"] = round(max(j.get("seen", 0), mem.get(j["pid"], 0)), 2)
        share(on)
        use.append([round(time.time()), *(float(x) for x in smi("gpu=utilization.gpu,memory.used,power.draw")[0].split(","))])
        if len(use) >= 12:
            with open(f"{RUNS}/gpu_use.csv", "a") as f:
                f.writelines(",".join(map(str, u)) + "\n" for u in use)
            use = []
        time.sleep(5)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "run":
        run()
    elif a[0] == "stop":                                                                     # only jobs this queue started: it leads their process group
        with Book() as J:
            for n in a[1:]:
                if J[n]["state"] == "running":
                    os.killpg(J[n]["pid"], signal.SIGTERM)
                    os.killpg(J[n]["pid"], signal.SIGCONT)
                elif J[n]["state"] == "waiting":
                    J[n]["state"] = "failed"
    elif a[0] == "add":
        i = a.index("--")
        with Book() as J:
            if J.get(a[1], {}).get("state") == "running":
                raise SystemExit("runs already")
            J[a[1]] = {"gb": float(a[2]), "after": a[a.index("--after") + 1].split(",") if "--after" in a[:i] else [], "cmd": a[i + 1:], "state": "waiting", "filler": "--filler" in a[:i]}
    elif a[0] in ("first", "last"):
        with Book() as J:
            order(J, a[1:], a[0] == "first")
    elif a[0] == "set":
        with Book() as J:
            change(J, a[1], **dict(x.split("=", 1) for x in a[2:]))
    else:
        with Book() as J:
            for n, j in J.items():
                last = open(j["log"]).read().strip().splitlines()[-1:] if j.get("log") and os.path.exists(j["log"]) else [""]
                print(f"{n:28s}{j['state']:9s}{j['gb']:5.0f} GB (seen {j.get('seen', 0)}) {(last or [''])[0][:int(a[1]) if len(a) > 1 else 170]}")
