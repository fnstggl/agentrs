"""EXPERIMENT_REGISTRY.md and COST_ACCOUNTING.md from the saved records (nothing here is typed in by hand except the purpose of a family).

    python experiments/swm3/handoff/registry.py          rewrites both files
Counted: every finished job, and every failed or stopped one that left a trace in a log. Time of failed jobs is not known exactly; the last time they reported is used."""
import glob
import json
import os
import re
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "swm3", "investigation"))
RUNS = os.path.join(OUT, "runs")
WHAT = {"researcher": "constructs a learning algorithm for a fresh network; blind, chance and no-trial controls (WS1, 5, 6)", "researcher2": "the same on wider targets with hidden, dark and trial arms (V8)", "inventor": "writes programs of new computations conditioned on its own failure; random, target-only, no-failure, shuffled and screening opponents (WS4, 6)",
        "twins": "delayed value of an experiment; credit rules and their falsifier (WS5)", "recursion": "editors applied to researchers and to editors (WS9)", "sequences": "programs with state for sequences (V9)", "train": "investigator pretraining pilots (WS2, 3)", "spec": "generated specialists against ordinary training (WS3)",
        "lr": "learning rates of the investigator", "building": "judge of new computations from few rows (WS4, 6)", "scouting": "delayed value of inner computations (WS5)", "school": "headroom of a fixed editor (V12)", "remembering": "memory of discovered computations in new combinations (WS7)", "think": "depth of recurrent passes (WS2)",
        "memory": "earlier memory of the editor", "main": "main investigator and its blind control (WS2, 3)", "pilots": "pilot problems", "before": "state before the first repair", "trees": "measured outcomes of real purchases of inputs", "buy": "policies for real purchases with delayed value (WS5)", "climbing": "improvers whose discoveries are the next improver's tools (WS7, 9)",
        "doubting": "rejecting a memory that does not apply (WS4)", "procedures": "improvers that edit their own search settings and learn from the outcomes (WS6, 9)", "crossing": "judge trained in one domain, used in another (WS8)", "choosing": "which task to attempt next without a given order (WS5)",
        "published": "ICPE by its authors' code on the delayed-value problems (WS2, 5)"}


def read(p):
    try:
        return json.load(open(p))
    except ValueError:
        return None


def finished():
    out = []
    for p in sorted(glob.glob(os.path.join(RUNS, "done_*.json"))):
        d = read(p) or {}
        out.append({"job": d.get("job", os.path.basename(p)[5:-5]), "s": float(d.get("seconds") or 0), "code": d.get("source", "not recorded")})
    return out


def failed():
    """Failed attempts from the logs: job name and the last time the job reported before it stopped."""
    out = []
    for p in sorted(glob.glob(os.path.join(RUNS, "log_*.txt"))):
        last = 0.0
        for l in open(p, errors="replace"):
            t = re.search(r"\b(\d+) s\s*$", l)
            if l.startswith(("supervisor:", "finished", "---", "done already")):
                last = 0.0
            elif l.startswith("FAILED"):
                out.append({"job": l.split()[1], "s": last, "log": os.path.basename(p)})
                last = 0.0
            elif t:
                last = float(t.group(1))
    return out


def repeated():
    """A job that ran again overwrote its record: the time of the earlier runs, from the logs (R000014/F43). -> {job: seconds not in the record}"""
    t = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(RUNS, "log_*.txt"))):
        for l in open(p, errors="replace"):
            m = re.match(r"finished (\S+) (\d+) s\s*$", l)
            if m:
                t[m.group(1)].append(float(m.group(2)))
    last = {f["job"]: f["s"] for f in finished()}
    return {j: max(sum(v) - last.get(j, 0.0), 0.0) for j, v in t.items() if len(v) > 1}


def stopped():
    """Starts of workers that never reported an end (stopped by hand, machine trouble): job and at most how long they ran, namely until the same worker started again (R000011/F34)."""
    out, sec = [], lambda t: sum(int(a) * b for a, b in zip(t.split(":"), (3600, 60, 1)))
    for p in sorted(glob.glob(os.path.join(RUNS, "log_crew*.txt"))):
        now = None
        for l in open(p, errors="replace"):
            if re.match(r"--- \d\d:\d\d:\d\d ", l):
                if now:
                    out.append({"job": now[1], "s": (sec(l.split()[1]) - sec(now[0])) % 86400, "log": os.path.basename(p)})
                now = l.split()[1:3]
            elif l.startswith(("finished", "FAILED", "done already")):
                now = None
        if now:                                                                              # the last start in a log: running, or its worker is gone; until the last sign of life
            out.append({"job": now[1], "s": (int(os.path.getmtime(p)) - sec(now[0])) % 86400, "log": os.path.basename(p), "open": True})
    return out


def machine():
    """Processor time of everything that ran on this machine since it started, from the kernel's counters: also scripts run by hand, tests, the independent readers' checks and the tools themselves
    (R000023/F68). Kept in a file: the counter starts again with the machine, and then the highest value of every start is added."""
    p, tick = os.path.join(RUNS, "machine_time.json"), os.sysconf("SC_CLK_TCK")
    A = open("/proc/stat").read().split("\n")
    c, boot = [int(x) for x in A[0].split()[1:]], next(l.split()[1] for l in A if l.startswith("btime"))
    D = (read(p) if os.path.exists(p) else None) or {}
    D[boot] = {"hours": round((sum(c[:3]) + sum(c[5:7])) / tick / 3600, 2), "cores": os.cpu_count(), "since_start_h": round(float(open("/proc/uptime").read().split()[0]) / 3600, 2)}
    json.dump(D, open(p, "w"), indent=1)
    return D


def main():
    F, X, again = finished(), failed(), repeated()
    fam = lambda j: j.split(".")[0]
    G = defaultdict(lambda: {"done": [], "failed": []})
    for f in F:
        G[fam(f["job"])]["done"].append(f)
    for x in X:
        G[fam(x["job"])]["failed"].append(x)
    head = ["Written by `experiments/swm3/handoff/registry.py` from `runs/`. Do not edit by hand.", ""]
    L = ["# Experiment registry", "", *head, f"{len(F)} finished jobs, {len(X)} failed attempts, {len(set(f['code'] for f in F))} versions of the code.", ""]
    for g in sorted(G, key=lambda g: -len(G[g]["done"])):
        d, x = G[g]["done"], G[g]["failed"]
        L += [f"## {g}", "", WHAT.get(g, "no purpose recorded"), "", "| job | seconds | code |", "|---|---|---|"]
        L += [f"| {f['job']} | {f['s']:.0f} | {f['code'][:8]} |" for f in d] + [f"| {f['job']} **failed** | {f['s']:.0f}+ | {f['log']} |" for f in x] + [""]
    open(os.path.join(OUT, "EXPERIMENT_REGISTRY.md"), "w").write("\n".join(L))
    C = ["# Cost accounting", "", *head, "All work ran on 4 CPU cores with one thread per job. Money spent: $0. Failed and rejected runs are included; times of failed runs are lower bounds. Hours in the table are hours *of a process*: with more processes than cores they exceed its processor time.", "",
         "**All processor time of this machine,** scripts run by hand, tests and independent checks included: " + "; ".join(f"{v['hours']:.1f} hours in {v['since_start_h']:.1f} hours since its start ({v['cores']} cores)" for v in machine().values()) + ".", "", "| family | finished | failed | hours |", "|---|---|---|---|"]
    tot = [0, 0, 0.0]
    for g in sorted(G, key=lambda g: -sum(f["s"] for f in G[g]["done"])):
        d, x = G[g]["done"], G[g]["failed"]
        h = (sum(f["s"] for f in d) + sum(f["s"] for f in x) + sum(s for j, s in again.items() if fam(j) == g)) / 3600
        tot = [tot[0] + len(d), tot[1] + len(x), tot[2] + h]
        C.append(f"| {g} | {len(d)} | {len(x)} | {h:.2f} |")
    C += [f"| **sum** | {tot[0]} | {tot[1]} | **{tot[2]:.2f}** |", "", f"Starts that never reported an end: {len(stopped())}, together at most {sum(x['s'] for x in stopped()) / 3600:.2f} hours (until the same worker started again); not in the table: " + ", ".join(f"{x['job']} ({x['s'] / 60:.0f} min)" for x in stopped()) + ".", "", "Jobs that ran more than once, earlier runs included in the table: " + (", ".join(f"{j} ({s:.0f} s more)" for j, s in again.items()) or "none") + ".", "", "Not counted: tests, scratch checks, the time of the assistant that wrote the code, work of the A40 worker (its own records are under `results/swm3/fleet`).", ""]
    C += ["## Meta-cost and break-even", "", "`C_average(N) = C_meta / N + C_adaptation`. Filled per mechanism from its own record; a mechanism without a confirmed advantage has no break-even.", ""]
    p = os.path.join(RUNS, "remembering_0.json")
    d = read(p) if os.path.exists(p) else None
    if d and d.get("experience"):
        C += ["| mechanism | record | what is stored about cost |", "|---|---|---|", f"| memory of computations | remembering_0 | {json.dumps(d['experience'])[:200]} |", ""]
    open(os.path.join(OUT, "COST_ACCOUNTING.md"), "w").write("\n".join(C))
    print(tot)


if __name__ == "__main__":
    sys.exit(main())
