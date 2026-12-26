"""Machine-readable tables, rebuilt from the raw records alone: ``python -m swm2.discovery.tables``.

tables/results.csv     one row per measured quantity of every finished job (value, 95% interval where worlds were compared, size, compute, code digest)
tables/curves.csv      learning curves: unexplained share after 0..10 runs, per learner and law
tables/transfer.csv    learner x law matrix (score and long error), development and confirmation sets apart
tables/costs.csv       CPU hours per group of jobs, parameters and checkpoint size per learner
tables/lineage.json    every proposed change of the learning algorithm: parent, edit, measured gain, decision, what the improver did next"""
from __future__ import annotations

import csv
import json
import os

import numpy as np

from . import detect as D
from . import records as R
from .neural_jobs import score

OUT = os.path.join(R.ROOT, "tables")
L = lambda v: np.log(np.asarray(v, float) + 0.01)


def rows(job, rec):
    r = rec.get("result")
    if not isinstance(r, dict):
        return
    if "curve" in r and "family" in r:
        ds, c = r.get("valid") or r.get("dataset"), np.asarray(r["curve"])
        yield "score", ds, *D.boot(score(c), by=r["family"]), len(c)
        yield "log_share_before_any_run", ds, float(L(c[:, 0]).mean()), None, None, len(c)
        if "futures" in r:
            for k, v in zip((1, 3, 6, 10), np.asarray(r["futures"]).T):
                yield f"long_error_after_{k}", ds, *D.boot(v, by=r["family"]), len(v)
    if "difference" in r:
        v = r["difference"]
        yield "difference", r.get("dataset"), *D.boot(v, by=r.get("cluster")), len(v)
    if "behaviour" in r:
        for p in ("behaviour", "positive_control", "negative_control", "fixed_baseline", "adversarial"):
            yield p, "ladder", r[p]["value"], None, None, None
    if "worlds" in r and isinstance(r["worlds"], list) and r["worlds"] and "res" in r["worlds"][0]:
        for k in r["worlds"][0]["res"]:
            v = [w["res"][k]["J"] for w in r["worlds"] if k in w["res"]]
            yield f"J.{k}", r.get("dataset") or r.get("split"), float(np.mean(v)), None, None, len(v)


def lineage(all_):
    out = []
    for j, rec in all_.items():
        r = rec.get("result")
        if not isinstance(r, dict) or not isinstance(r.get("log"), list) or "strategy" not in r or "log" not in r or not j.startswith("X."):
            continue
        out.append({"lineage": j, "strategy": r["strategy"], "start": r["start"], "seed": r["seed"], "rounds": r["log"], "changed_in_the_end": r.get("changed"), "fresh_gain": D.boot(r["difference"], by=r.get("cluster")), "dataset": r.get("dataset")})
    return out


def write(name, head, data):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows([["" if v is None else (f"{v:.5g}" if isinstance(v, float) else v) for v in map(lambda x: float(x) if isinstance(x, np.floating) else x, r)] for r in data])


def build():
    os.makedirs(OUT, exist_ok=True)
    all_ = R.load("")
    write("results.csv", ["job", "measure", "worlds_from", "value", "low", "high", "n", "cpu_s", "code", "at"],
          [(j, *q, v["cpu_s"], v["code"], v["at"]) for j, v in all_.items() for q in rows(j, v)] + [(j, "crashed", "", None, None, None, None, v["cpu_s"], v["code"], v["at"]) for j, v in all_.items() if "error" in v])
    cu, tr, size = [], [], []
    for j, v in all_.items():
        r = v.get("result")
        if isinstance(r, dict) and "curve" in r and "family" in r:
            f, c, ds = np.array(r["family"]), np.asarray(r["curve"]), r.get("valid") or r.get("dataset")
            fut = np.asarray(r["futures"]) if "futures" in r else None
            for q in np.unique(f):
                cu.append((j, ds, q, *np.exp(L(c[f == q]).mean(0)).round(5).tolist()))
                tr.append((j, ds, q, float(score(c[f == q]).mean()), None if fut is None else float(fut[f == q][:, -1].mean()), int((f == q).sum())))
            p = os.path.join(R.ART, f"N_{r.get('tag')}.pkl")
            size.append(("learner", r.get("tag") or j, v["cpu_s"] / 3600, r.get("steps"), r.get("parameters"), os.path.getsize(p) if os.path.exists(p) else None))
    write("curves.csv", ["job", "worlds_from", "law"] + [f"after_{k}" for k in range(11)], [x[:14] for x in cu])
    write("transfer.csv", ["job", "worlds_from", "law", "score", "long_error_after_10", "n"], tr)
    g = {}
    for j, v in all_.items():
        k = ".".join(j.split(".")[:3 if j.startswith("N.") else 2])
        a = g.setdefault(k, [0, 0.0])
        a[0] += 1
        a[1] += v["cpu_s"] / 3600
    write("costs.csv", ["what", "name", "cpu_hours", "jobs_or_steps", "parameters", "checkpoint_bytes"], [("group", k, a[1], a[0], None, None) for k, a in sorted(g.items(), key=lambda q: -q[1][1])] + size)
    json.dump(lineage(all_), open(os.path.join(OUT, "lineage.json"), "w"), indent=1)
    return len(all_)


if __name__ == "__main__":
    print(build(), "records ->", OUT)
