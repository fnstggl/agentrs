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


WORDS = [
    ("Learning worlds", [("beats.known", "declared learner against the best engineered learner, practised laws"), ("transfer.families", "the same on combinations and laws never practised"), ("transfer.simulators", "the same in three independent simulators"),
                         ("transfer.crucible", "the same in Crucible worlds"), ("transfer.untrained", "the untrained architecture against the engineered learner, independent simulators"), ("unseen", "asking for an entity nobody measures, worlds that hide one"),
                         ("unseen_none", "the same question in worlds that hide nothing (may lose 0.05)"), ("doubt.crucible", "doubt about the own experience, fresh Crucible worlds (second freeze)"), ("doubt.known", "doubt in practised laws (may lose 0.05)")]),
    ("Which mechanism", [("mechanism.form_equal", "learned form of laws against none, equal training (4,000 steps each)"), ("mechanism.form_equal_new_laws", "the same on laws never practised"), ("mechanism.form", "with the longer training of the declared line (10,500 against 4,000 steps)"), ("mechanism.form_new_laws", "the same on laws never practised"), ("mechanism.revision", "learned revision of old evidence, long predictions, all laws"),
                         ("representation", "activations grown inside one world")]),
    ("Learning from experience", [("experience.few16", "2,200 practice worlds against 16, practised laws, first guess not counted"), ("experience.few64", "against 64"), ("experience.few256", "against 256"), ("experience_new_laws.few16", "2,200 against 16, laws never practised"),
                                  ("experience_new_laws.few64", "against 64"), ("experience_new_laws.few256", "against 256"), ("experience_new_laws.twin", "control: the same training with another seed")]),
    ("A new kind of world", [("new_kind.new_member", "after 32 worlds of a new law, other worlds of it"), ("new_kind.new_member8", "after 8 worlds"), ("new_kind.new_member128", "after 128 worlds"), ("new_kind.earlier_experience", "start from experience against random start, same 32 worlds"),
                             ("new_kind.no_forgetting", "familiar worlds with the new member (may lose 0.05)"), ("new_kind.forgetting_without_library", "familiar worlds if the learner itself practises the new law"), ("new_kind.rehearsal", "new member against rehearsal of all old worlds, new law"),
                             ("new_kind.rehearsal_known", "the same on familiar worlds (may lose 0.05)"), ("new_kind.wrong_member", "control: a member of another new law"), ("new_kind.unlabelled", "ten new laws in one unlabelled stream"), ("new_kind.unlabelled_known", "familiar worlds after the stream (may lose 0.05)")]),
    ("Choice of experiments", [("selector", "learned choice against the best fixed rule, whole episodes"), ("episodes.engineered", "whole episodes against the engineered learner, practised laws (area under the error of whole courses)"), ("episodes.laws", "the same, laws never practised"), ("episodes.simulators", "the same, other simulators")]),
    ("Real network training", [("ml.scratch24", "physics experience against a random start, 24 worlds"), ("ml.scratch88", "the same, 88 worlds"), ("ml.scratch264", "the same, 264 worlds"), ("ml.shuffled24", "control: physics weights against shuffled ones"), ("ml.steps24", "against a random start with four times the steps")]),
    ("Self-improvement", [("self_improvement.apprentice", "improver with practice: end of its lineages against the untouched ancestor, equal compute"), ("self_improvement.learner", "blank improver"), ("self_improvement.uniform", "guessing improver"), ("self_improvement.told", "improver that knows a good change"),
                          ("self_improvement.twin", "control: the ancestor trained again with another seed"), ("improver.small.apprentice", "improver after its practice against the same one before, one round")])]


def confirmed():
    """CONFIRMED.md: every registered contrast on final worlds, whatever its outcome. Positive = the first named is better."""
    from . import audit as A
    from . import detect as D
    every = R.load("")
    all_ = {k: v for k, v in every.items() if k.startswith("X.")}
    L = ["# Results on the final worlds", "", "Rebuilt from the raw records by `python -m swm2.discovery.tables`. Difference in mean log unexplained error, positive = the first named is better (0.1 is about 10%, 0.7 is half the error), 95% intervals over laws. "
         "*Shown* = lower end above 0, or above the margin named. *Against* = upper end at or below it. Worlds were drawn after the freeze and used once.", ""]
    for head, rows_ in WORDS:
        L += [f"## {head}", "", "| Comparison | Difference | Interval | Worlds | Laws | Outcome |", "|---|---|---|---|---|---|"]
        for k, w in rows_:
            r = next((all_[j]["result"] for j in (f"X.{k}.confirm", f"X.transfer.{k}") if j in all_ and "result" in all_[j]), None)
            if k.startswith("improver."):
                z = [v["result"] for j, v in sorted(all_.items()) if j.startswith(f"X.{k}.") and "result" in v]
                r = z and {"difference": sum((x["difference"] for x in z), []), "cluster": [f"{i}{c.split(':')[0]}" for i, x in enumerate(z) for c in x["cluster"]]}
            if not r:
                L.append(f"| {w} | | | | | not measured |")
                continue
            m, lo, hi = D.boot(r["difference"], by=r["cluster"])
            slack, tw, ctl = A.NOTHING_LOST.get(k, 0.0), A.against_twin(f"{k}.confirm", every), any(f"{k}.confirm".startswith(c) or k.startswith(c) for c in A.CONTROL)
            word = "**shown**" if lo + slack > 0 else "against" if hi + slack <= 0 else "open"
            if tw and tw[1] <= 0 and "shown" in word:
                word = f"open: not beyond the second training ({tw[0]:+.3f}, {tw[1]:+.3f} to {tw[2]:+.3f})"
            if ctl:
                word = "control: " + ("difference" if lo > 0 else "loss" if hi <= 0 else "none")
            L.append(f"| {w} | {m:+.3f} | {lo:+.3f} to {hi:+.3f} | {len(r['difference'])} | {len(set(r['cluster']))} | {word} |")
        L.append("")
    open(os.path.join(R.ROOT, "CONFIRMED.md"), "w").write("\n".join(L))


if __name__ == "__main__":
    print(build(), "records ->", OUT)
    confirmed()
