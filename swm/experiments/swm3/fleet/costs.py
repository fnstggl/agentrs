"""What the whole campaign cost, rejected and failed attempts included (reviews R000009/F28, R000010/F31). Two books that are not added to each other: updates of small networks, from the
records that count them, and hours of the queue on the one GPU (jobs that ran side by side share them, so their hours overlap). What has no count is listed by name, never set to zero.
python costs.py          writes RUNS/costs.json"""
import glob
import json
import os
import re

RUNS = os.environ["FLEET_RUNS"]
IS = {"learn": "training researchers", "prepare": "preparing first editors", "pilot": "what the lineage test can detect", "lineages": "lineages", "attempt": "lineages", "replay": "lineages", "opponents": "searching fixed rules for editors",
      "combine": "ways of combining lessons", "capacity": "investigators (their problems are tables, no small networks are trained)"}


def updates(d):
    return next((d[k] for k in ("updates", "target_steps", "spent") if isinstance(d.get(k), int)), None)


def report():
    book, silent, whole = {}, [], {}
    ro = [json.load(open(p)) for p in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "swm3", "fleet", "manifests", "lineages*.json"))]
    named = {x["manifest"].get("prepared") for x in ro}
    for p in sorted(glob.glob(f"{RUNS}/*.json")):
        n = os.path.basename(p)[:-5]
        kind = re.split("_", n)[0]
        if n in ("queue", "costs") or n.endswith("at64") or n in ("prepare_fake", "lineages_devfake") or kind == "verdict":      # snapshots of runs that are counted, made-up records, readings
            continue
        d = json.load(open(p))
        u = updates(d) if isinstance(d, dict) else None
        if isinstance(d, dict) and "process" in d:                                           # since 2026-12-27 14:08 every record has the counter of its process: its highest value is all that process made
            w = whole.setdefault(d["process"], dict(made=0, counted=0, records=[]))
            w["made"], w["counted"] = max(w["made"], d["process_updates"]), w["counted"] + (u or 0)
            w["records"].append(n)
            u = u or 0
        if kind == "opponents" and "line" not in n:
            kind, what = "opponents researchers", "searching fixed rules for networks"
        else:
            what = IS.get(kind, "checks and headroom")
        if u is None and kind != "capacity":
            silent.append(n)
            continue
        b = book.setdefault(what, dict(records=0, updates=0, of_them_rejected=0, names=[]))
        b["records"], b["updates"], b["names"] = b["records"] + 1, b["updates"] + (u or 0), b["names"] + [n]
        if kind == "prepare" and n[8:] not in named and n not in named:
            b["of_them_rejected"] += u or 0
    rest = {k: v for k, v in whole.items() if v["made"] > v["counted"]}
    if rest:
        book["made by processes beyond what their records count (judging, checks)"] = dict(records=sum(len(v["records"]) for v in rest.values()), updates=sum(v["made"] - v["counted"] for v in rest.values()), of_them_rejected=0, names=sum((v["records"] for v in rest.values()), []))
    hours = {"done": 0.0, "failed": 0.0}
    count = {"done": 0, "failed": 0}
    for l in open(f"{RUNS}/queue_log.txt"):
        m = re.match(r"\S+ (\S+) (done|failed) ([\d.]+) h", l)
        if m:
            hours[m[2]] += float(m[3])
            count[m[2]] += 1
    return dict(updates=book, total=sum(b["updates"] for b in book.values()), records_without_a_count=silent, queue_hours={k: round(v, 2) for k, v in hours.items()}, queue_jobs=count,
                note="a preparation counts as rejected until a roster names it; failed includes jobs that were stopped on purpose; hours of jobs that ran side by side overlap; runs started by hand are missing in the hours")


if __name__ == "__main__":
    r = report()
    json.dump(r, open(f"{RUNS}/costs.json", "w"), indent=1)
    for k, b in r["updates"].items():
        print(f"{k:75s} {b['records']:3d} records {b['updates'] / 1e6:9.1f} million updates", f"({b['of_them_rejected'] / 1e6:.1f} for rejected ones)" if b["of_them_rejected"] else "")
    print("all counted", round(r["total"] / 1e6, 1), "million;", "queue", r["queue_hours"], r["queue_jobs"], "\nwithout a count:", ", ".join(r["records_without_a_count"]))
