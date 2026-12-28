"""Experiment queue for one GPU. A job starts when its predecessors ended well and its declared memory is free; it cannot take more than it declared (swm2.fleet reads
FLEET_GB), so a mistake kills the job that made it and no other. Jobs whose predecessor failed are marked, not run. A stopped queue continues where it was. Fillers are
put to sleep while another job computes on the GPU and go on while the others compile, load or judge on the processor.

python jobs.py add NAME GB [--after a,b] [--filler] -- script.py args ..      python jobs.py run      python jobs.py show      python jobs.py stop NAME ..
python jobs.py first NAME ..     these waiting jobs come next, in this order          python jobs.py last NAME ..
python jobs.py settle NAME done|failed "what shows it"     after a restart of the queue an ended job without a written exit code is UNRESOLVED and holds back what waits for it (R000025/F72)
python jobs.py set NAME [gb=6.4] [after=a,b] [state=waiting]                          never edit queue.json by hand: on 2026-12-28 an edit without the lock took the runner down

Compiled shapes are reused between jobs: networks per call G = rows x problems should be 384, 1024 or 1280 (warm.py), a new shape costs minutes of processor time."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

import outputs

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
    if set(new) - {"gb", "after", "state", "urgent"} or new.get("state", "waiting") != "waiting" or ("state" in new or "after" in new) and j["state"] == "running":
        raise SystemExit("only gb, after, urgent=1/0 and state=waiting; a running job keeps its state and order")
    if "gb" in new:
        j["gb"] = float(new["gb"])
    if "urgent" in new:
        j["urgent"] = new["urgent"] == "1"
    if "after" in new:
        j["after"] = [a for a in new["after"].split(",") if a]
    if "state" in new:
        jobs[name] = {k: j.get(k, False) for k in ("gb", "after", "cmd", "state", "filler", "urgent", "alone")}
        jobs[name]["state"] = "waiting"


RECEIPT = 2                                                                                  # version of the note that every attempt started from here on must leave: exit code, command, digests


def smi(q):
    return subprocess.run(["nvidia-smi", f"--query-{q}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip().splitlines()


def group(pid):
    """A job and everything it starts are one process group, named after its first process."""
    try:
        return os.getpgid(int(pid))
    except OSError:
        return None


def ended(j):
    """What this very attempt wrote down when it ended, or None: a missing, unreadable or older note says nothing."""
    try:
        d = json.load(open(j["end_note"]))
        return d if d["attempt"] == j["attempt"] and isinstance(d["code"], int) else None
    except (OSError, ValueError, KeyError):
        return None


def child(note, attempt, cmd):
    """Runs the program, waits, and writes down its exit code and the digests of its files before and after, beside the attempt they belong to. Whatever kills this process or the whole group
    leaves no note."""
    before = outputs.digests(cmd, RUNS)
    code = subprocess.Popen([sys.executable, "-u", *cmd]).wait()
    with open(note + ".tmp", "w") as f:
        json.dump({"attempt": attempt, "cmd": cmd, "code": code, "before": before, "after": outputs.digests(cmd, RUNS), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
    os.replace(note + ".tmp", note)
    return code


def verdict(j, note):
    """(state, digests of the files, what is wrong). Done needs the note of this attempt with exit code 0 and, for every program known to outputs.py, the files that this attempt wrote."""
    code = note["code"] if note else None
    good, bad = outputs.made(j["cmd"], RUNS, note)
    if code == 0 and j.get("receipt") and not whole(note, j["cmd"]):
        bad = (bad or []) + ["the receipt is not complete, or of another command"]
    if code is None or code == 0 and bad:
        return "unresolved", good, bad
    return "done" if code == 0 else "failed", good, bad


def whole(note, cmd):
    """A receipt that may say done: exit code 0, this very command, digests before and after for every file that the command leaves."""
    f = outputs.files(cmd)
    return bool(note) and note.get("code") == 0 and note.get("cmd") == list(cmd) and all(isinstance(note.get(k), dict) and set(f) <= set(note[k]) for k in ("before", "after"))


def settle(jobs, name, state, why, historical=False):
    """By hand, for a job that ended ``unresolved``. An attempt that was started under receipts (``receipt`` in the book) is done only with its own note and exit code 0, whatever lies in its files:
    without one it has failed and is run again. ``historical``: the separate way for attempts of before, whose files alone are looked at; it refuses all others (R000028/F72)."""
    j = jobs[name]
    if j["state"] != "unresolved" or state not in ("done", "failed") or not why.strip():
        raise SystemExit("only an unresolved job, as done or failed, with what shows it")
    if historical and j.get("receipt"):
        raise SystemExit("this attempt was started under receipts: only its note can say done")
    note = ended(j)                                                                          # read once: what is judged here is what decides (R000029/F72)
    if state == "done" and not historical and not whole(note, j["cmd"]):
        raise SystemExit("not done: no complete note of this attempt with exit code 0, its command and the digests of its files; if it was started before there were receipts: jobs.py historical NAME done EVIDENCE")
    note = None if historical else note
    good, bad = outputs.made(j["cmd"], RUNS, note)
    if state == "done" and bad:
        raise SystemExit(f"not done: {bad}")
    j.update(state=state, settled=why, records=good, legacy=note is None)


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
            g = group(w[1])
            sm[g] = max(sm.get(g, 0), int(w[3]))
    busy = any(sm.get(j["pid"], 0) >= 10 for j in on if not j.get("filler"))
    for j in low:
        try:
            os.killpg(j["pid"], signal.SIGSTOP if busy else signal.SIGCONT)
        except ProcessLookupError:
            pass


def unpinned():
    """What keeps the v3 contract check from passing, or None."""
    try:
        from swm2.v3gpu import contract
        contract.check()
    except subprocess.CalledProcessError as e:
        return str(e)


def alone(on):
    """While a job that must have the card to itself runs, all others of this queue sleep; afterwards they go on. What sleeps is noted in the book, so that a new runner wakes it (R000031/F75)."""
    boss = any(j.get("alone") for j in on)
    for j in on:
        if not j.get("alone") and (boss or j.get("asleep")):
            try:
                os.killpg(j["pid"], signal.SIGSTOP if boss else signal.SIGCONT)
            except ProcessLookupError:
                pass
            j["slept"] = round(j.get("slept", 0) + (time.time() - j["asleep"] if j.get("asleep") else 0), 1)
            j["asleep"] = time.time() if boss else 0
    return boss


def run():
    live, use = {}, []
    while True:
        with Book(always=True) as J:
            for n, j in J.items():
                if j["state"] == "running":
                    if live[n].poll() is not None if n in live else not alive(j["pid"]):
                        note = ended(j)                                                      # only the note of this attempt counts; a quiet log is no success
                        state, good, bad = verdict(j, note) if note or n not in live else ("failed", {}, None)      # its parent was killed under our eyes
                        j.update(state=state, records=good, wrong=bad, code=note and note["code"], end=time.time(), hours=round((time.time() - j["start"]) / 3600, 3))
                        print(time.strftime("%H:%M:%S"), n, j["state"], j["hours"], "h", flush=True)
            for n, j in J.items():
                if j["state"] == "waiting" and any(J.get(a, {}).get("state") in ("failed", "blocked", None) for a in j["after"]):
                    j["state"] = "blocked"
            on = [j for j in J.values() if j["state"] == "running"]
            boss = alone(on)
            free = min(BUDGET - sum(j["gb"] for j in on), float(smi("gpu=memory.free")[0]) / 1024 - 1.0 - sum(max(0, j["gb"] - j.get("seen", 0)) for j in on))
            for n, j in J.items():
                if boss or any(x.get("alone") for x in on):
                    break
                if j["state"] == "waiting" and j.get("urgent") and not j.get("held") and (j["gb"] > free or len(on) >= MOST) and all(J[a]["state"] == "done" for a in j["after"]):
                    break                                                                    # smaller ones behind it would take its place again and again
                if j["state"] == "waiting" and len(on) < MOST and j["gb"] <= free and all(J[a]["state"] == "done" for a in j["after"]):
                    if changed := [f for a in j["after"] for f in outputs.same(J[a].get("records"), RUNS)]:
                        if j.get("held") != changed:                                         # not the files that were accepted: nothing starts from them
                            print(time.strftime("%H:%M:%S"), n, "unresolved: changed since they were accepted", changed, flush=True)
                        j["held"] = changed
                        continue
                    if j["cmd"][0].startswith("../v3/") and (why := unpinned()):                # the owner's contract: checked before every v3 campaign
                        j["state"] = "blocked"
                        print(time.strftime("%H:%M:%S"), n, "failed: the v3 contract is not what was pinned:", why, flush=True)
                        continue
                    j["log"] = f"{RUNS}/log_{n}.txt"
                    os.makedirs(f"{RUNS}/ends", exist_ok=True)
                    j["attempt"] = f"{n}@{time.time_ns()}"
                    j["end_note"] = f"{RUNS}/ends/{j['attempt']}.json"
                    p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "child", j["end_note"], j["attempt"], "--", *j["cmd"]], cwd=HERE, stdout=open(j["log"], "w"), stderr=subprocess.STDOUT, env=dict(os.environ, FLEET_GB=str(j["gb"])), start_new_session=True)
                    live[n] = p
                    j.update(state="running", pid=p.pid, start=time.time(), seen=0, receipt=RECEIPT)
                    on.append(j)
                    free -= j["gb"]
                    print(time.strftime("%H:%M:%S"), n, "started", j["gb"], "GB", flush=True)
            mem = {}
            for a, b in (x.split(",") for x in smi("compute-apps=pid,used_memory") if "," in x and "N/A" not in x):
                mem[group(a)] = mem.get(group(a), 0) + float(b) / 1024
            for j in on:
                j["seen"] = round(max(j.get("seen", 0), mem.get(j["pid"], 0)), 2)
            boss = alone(on)
        if not boss:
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
    elif a[0] == "child":
        code = child(a[1], a[2], a[4:])
        sys.exit(code if code >= 0 else 1)
    elif a[0] in ("settle", "historical"):
        with Book() as J:
            settle(J, *a[1:4], historical=a[0] == "historical")
        with open(f"{RUNS}/queue_log.txt", "a") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {a[1]} {'settled' if a[0] == 'settle' else 'historical, settled'} {a[2]}: {a[3]}\n")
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
            J[a[1]] = {"gb": float(a[2]), "after": a[a.index("--after") + 1].split(",") if "--after" in a[:i] else [], "cmd": a[i + 1:], "state": "waiting", "filler": "--filler" in a[:i], "alone": "--alone" in a[:i]}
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
