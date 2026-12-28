"""What the whole campaign cost, rejected and failed attempts included (reviews R000009/F28, R000010/F31, R000013/F39). Two books that are not added to each other: updates of small
networks, and hours of the queue on the one GPU (jobs that ran side by side share them, so their hours overlap). One line per run, never per file:
  counted whole         total_updates or updates, reconciled with the counter that sits where updates are made; training and judging apart where the run kept them apart
  training only         an old record that did not count its judging; the total is a lower bound
  by process            since 2026-12-27 14:08 every record has the counter of its process, and those of all processes whose version of it was replaced (`replaced`, R000014/F43); a process is
                        charged once, at its highest value, whatever number of records it wrote
  no count              named, never set to zero
  interrupted looks     a registered look stores nothing before its end; what one that died had made follows from the conditions its log calls finished: a lower bound, with the unfinished
                        condition as what is unknown (R000023/F68). Told apart and not added to the total
python costs.py          writes RUNS/costs.json"""
import glob
import json
import os
import re
import time

RUNS = os.environ.get("FLEET_RUNS", "runs")
MANIFESTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "swm3", "fleet", "manifests")
IS = {"learn": "training researchers", "prepare": "preparing first editors", "pilot": "what the lineage test can detect", "lineages": "lineages", "attempt": "lineages", "replay": "lineages", "opponents": "searching fixed rules",
      "combine": "ways of combining lessons", "confirm": "registered looks"}
READINGS = ("queue", "costs", "prepare_fake", "lineages_devfake")                            # not runs; "verdict" and "audit_records": what a reader said, with the counts of the run it read; "capacity": investigators, whose problems are tables (hours only)


class Wrong(RuntimeError):
    pass


def line(n, d):
    """One run from its record."""
    t = d.get("target_steps")
    if "total_updates" in d:
        made = d.get("made", d["total_updates"])                                             # the counter of the process: with several runs in one process it holds the earlier ones too, and the
        if made < d["total_updates"] or made != d["total_updates"] and made > d.get("process_updates", 0) or (t or 0) > d["total_updates"]:      # books of the process are checked as a whole
            raise Wrong(f"{n}: its bill is not what was made")
        return dict(how="counted whole", training=t, judging=d["total_updates"] - (t or 0), total=d["total_updates"])
    if "updates" in d and isinstance(d["updates"], int):
        return dict(how="counted whole", training=None, judging=None, total=d["updates"])
    if n.startswith("opponents_line"):                                                       # its target_steps was reconciled with the counter before it was stored
        return dict(how="counted whole", training=None, judging=None, total=t)
    return dict(how="training only", training=t, judging=None, total=t) if t is not None else dict(how="no count", training=None, judging=None, total=None)


def earlier(d):
    """Processes that wrote this record before the last one did, with their highest counters. One old record knows only their sum."""
    old = {f"before {d['process']}": d["updates_before_interruption"]} if d.get("updates_before_interruption") else {}
    return {**old, **d.get("replaced", {})}


def lost(log, sets, units=64, each=480, arms=15):
    """A look that died, from the lines of its log: updates of the finished conditions (at least) and with the one that was under way (at most). None if it stored its record."""
    if re.search(r"(?m)^stored", log):
        return None
    per = {k: units * (each // len(v)) * arms * sum(t + 16 for _, t in v) for k, v in sets.items()}
    done = [k for k in per if re.search(rf"(?m)^{k} judged", log)]
    way = [k for k in per if k not in done][:1]
    return {"finished": done, "at least": sum(per[k] for k in done), "at most": sum(per[k] for k in done + way), "unknown": way}


def report(files, rosters=(), log=""):
    """``files``: {name: record}. ``rosters``: names of preparations a registered roster uses; they change what counts as rejected and nothing else."""
    runs, process = {}, {}
    for n, d in sorted(files.items()):
        kind = n.split("_")[0]
        if not isinstance(d, dict) or n in READINGS or kind in ("verdict", "capacity") or n.startswith("audit_records") or re.search(r"at\d+(_|$)", n) and kind == "prepare":      # c100at64 is a snapshot of c100
            continue
        what = IS.get(kind, "checks and headroom")
        if "process" in d:
            for k, made in {**earlier(d), d["process"]: d["process_updates"]}.items():
                p = process.setdefault(k, dict(what=what, records=[], total=0, counted=0))
                p["records"].append(n)
                p["total"] = max(p["total"], made)
                if kind != "attempt":
                    p["what"] = what
            process[d["process"]]["counted"] += line(n, d)["total"] or 0 if kind != "attempt" else 0
        else:
            runs[n] = dict(what=what, **line(n, d))
    for k, p in process.items():
        if p["counted"] > p["total"]:
            raise Wrong(f"process {k}: its records claim {p['counted']} of {p['total']} updates")
        runs[f"process {k}"] = dict(what=p["what"], how="by process", training=None, judging=None, total=p["total"], records=p["records"])
    book = {}
    for n, r in runs.items():
        b = book.setdefault(r["what"], dict(runs=0, updates=0, for_rejected=0, training_only=[], no_count=[]))
        b["runs"], b["updates"] = b["runs"] + 1, b["updates"] + (r["total"] or 0)
        b["training_only"] += [n] * (r["how"] == "training only")
        b["no_count"] += [n] * (r["how"] == "no count")
        names = r.get("records", [n])
        b["for_rejected"] += (r["total"] or 0) if r["what"] == IS["prepare"] and not set(names) & set(rosters) else 0
    hours, count = {"done": 0.0, "failed": 0.0, "unresolved": 0.0}, {"done": 0, "failed": 0, "unresolved": 0}      # an adopted job that ended without a note stays apart, whatever is found out later (R000025/F72)
    for m in re.finditer(r"(?m)^\S+ (\S+) (done|failed|unresolved) ([\d.]+) h", log):
        hours[m[2]] += float(m[3])
        count[m[2]] += 1
    return dict(books=book, total=sum(b["updates"] for b in book.values()), total_is="a lower bound: runs without a count and the judging of those marked training only are missing", runs=runs, queue_hours={k: round(v, 2) for k, v in hours.items()}, queue_jobs=count,
                cutoff=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), note="a preparation counts as rejected until a roster names it; failed includes jobs stopped on purpose; hours of jobs that ran side by side overlap; runs started by hand are missing in the hours")


if __name__ == "__main__":
    files = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{RUNS}/*.json")}
    ro = [json.load(open(p))["manifest"]["prepared"] for p in glob.glob(f"{MANIFESTS}/lineages*.json")]
    r = report(files, ro, open(f"{RUNS}/queue_log.txt").read())
    r["interrupted looks, not in the total"] = {n: lost(open(f"{RUNS}/log_{j}.txt").read(), json.load(open(f"{MANIFESTS}/confirm_{n}.json"))["sets"]) for n, j in (("r3", "look3"),)}
    json.dump(r, open(f"{RUNS}/costs.json", "w"), indent=1)
    out = [f"{k:35s} {b['runs']:3d} runs {b['updates'] / 1e6:9.1f} million updates" + (f", {b['for_rejected'] / 1e6:.1f} for rejected ones" if b["for_rejected"] else "") + f"; judging missing in {len(b['training_only'])}, no count in {len(b['no_count'])}" for k, b in r["books"].items()]
    print("\n".join([*out, f"at least {r['total'] / 1e6:.1f} million; queue {r['queue_hours']} {r['queue_jobs']}"]))
