"""The numbers behind the ledger's development tables, small enough to publish (R000018/F54): for every researcher or rule, arm and condition the mean loss of each of the 16 blocks of problems that
the intervals treat as units, and what each arm was picked by. Nothing is judged here. Every file names the process and the engine that made the record, its updates and those of replaced attempts.
python rows.py             writes results/swm3/fleet/public/rows_NAME.json for every record that is there"""
import json
import os

import numpy as np

RUNS = os.environ.get("FLEET_RUNS", "runs")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "results", "swm3", "fleet", "public")
NAMES = ("why", "why_varied", "why_written", "why_varied_written", "parts_48_write", "parts_48_writeblind", "inside_48_writeblind", "inside_48_writeblind_stateless", "inside_48_write", "decay", "factorial", "cells", "cells_terms", "prefixes_wide", "fixed15_search", "movement", "movement_last", "toggle", "size", "size_improver", "scaled", "orders", "trials", "donor", "donor_joint")
ABOUT = ("tag", "tags", "practised", "seeds", "conditions", "picked", "curve", "strengths", "pick", "movement", "draws", "cells", "complete", "updates", "process", "process_updates", "replaced", "made_by", "device", "torch")


def blocks(x, n=16):
    """[rows, settings x problems] -> [rows, n]: the blocks of ``why.blocks``."""
    x = np.asarray(x, float)
    return x.reshape(len(x), -1, n).mean(1).round(6).tolist()


def winner(rounds, keep=8):
    """The rule a search ends with, from the losses of every round alone (R000019/F58; written again here, not taken from decay.py): lowest sum of the distances to the mean of the round's best
    eight, plus 0.01, over the number of rounds met plus one, among those who met more than one round."""
    far = {}
    for _, now, x in rounds:
        best = sum(sorted(x)[:keep]) / keep
        for i, v in zip(now, x):
            far.setdefault(i, []).append(v - best)
    return min((i for i in far if len(far[i]) > 1), key=lambda i: (sum(far[i]) + 0.01) / (len(far[i]) + 1))


def bill(d):
    """What a search tried and what it cost are three numbers: different rules, entries (a rule entered twice counts twice), scores given (a survivor is scored again in every round)."""
    return {"different rules": len({tuple(v) for v in d["entries"]}), "entries": len(d["entries"]), "scores given": sum(len(x) for _, _, x in d["rounds"]), "updates": d.get("updates")}


def small(name, d):
    out = {"about": {k: d[k] for k in ABOUT if k in d}, "reading": d.get("reading"), "unit": "mean loss relative to the start over the problems of one block; rows are researchers in the order of `seeds`, columns blocks"}
    if name == "fixed15_search":
        return dict(out, unit="rounds: [round, entries scored, their losses on that round's problems]", rounds=d["rounds"], entries=d["entries"], start=d["start"], winner=d["winner"], winner_rebuilt=winner(d["rounds"]), bill=bill(d))
    if name == "decay":
        out["rules"] = d["rules"]
        return dict(out, near={c: np.ravel(v["near"]).tolist() for c, v in d["loss"].items()}, blocks={c: [x and blocks([x])[0] for x in v["develop"]] for c, v in d["loss"].items()})
    if name == "factorial":
        return dict(out, rules=d["rules"], near=d["near"], moved=d["moved"], blocks={"rules": {k: blocks([v])[0] for k, v in d["develop"].items()}, **{k: blocks(v) for k, v in d["writers"].items()}})
    if name.startswith("movement"):
        return dict(out, rules=d["rules"], draws=d["draws"], blocks={k: blocks([v])[0] for k, v in d["loss"].items()}, way={k: [round(float(np.mean(x)), 6) for x in v] for k, v in d["way"].items()})
    if name == "size":
        return dict(out, near=d["near"], near_is=d["near_is"], growth=d["growth"], blocks={k: blocks(v) for k, v in d["loss"].items()}, blocks_running_means={k: blocks(v) for k, v in d["loss_mean"].items()})
    if name == "size_improver":
        return dict(out, unit="blocks[width][outcome][improver][set of recipients or block of problems]", rows=d["rows"], picks=d["picks"], marks=d["marks"], weights=d["weights"], benches=d["benches"], blocks=d["blocks"])
    if name == "donor_joint":
        out |= {k: d[k] for k in ("checks", "changes", "trace", "checkpoints")}
    if name == "trials":
        out |= {k: d[k] for k in ("behaviour", "changes_per_researcher", "trace", "checks", "probes")}
    if name == "orders":
        out |= {k: d[k] for k in ("cost", "sequences")}
    if name == "toggle":
        return dict(out, steps=d["steps"], pull=d["pull"], draws=d["draws"], way=d["way"], way_is=d["way_is"], blocks={t: {k: blocks([v])[0] for k, v in x.items()} for t, x in d["loss"].items()})
    if name.startswith("prefixes"):
        return dict(out, rows=d["rows"], marks=d["marks"], lineages=d["lineages"], unit="as in prefixes.py")
    one = isinstance(next(iter(d["loss"].values())), list)                                   # {arm: losses} or {condition: {arm: losses}}
    return dict(out, blocks={k: blocks(v) for k, v in d["loss"].items()} if one else {c: {k: blocks(v) for k, v in x.items()} for c, x in d["loss"].items()})


if __name__ == "__main__":
    for n in NAMES:
        p = f"{RUNS}/{n}.json"
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        json.dump(small(n, d), open(f"{OUT}/rows_{n}.json", "w"), separators=(",", ":"))
        print(n, os.path.getsize(f"{OUT}/rows_{n}.json"), "complete" if d.get("complete", True) else "not complete")
