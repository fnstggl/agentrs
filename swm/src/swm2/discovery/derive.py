"""Turns stored raw results into the one number per world that a claim of the audit rests on. No learner runs here; the rules were written before the results they are applied to,
except where a docstring says otherwise."""
from __future__ import annotations

import numpy as np

from . import records as R

L = lambda x: np.log(np.asarray(x, float) + 0.01)


def _records(prefix):
    return {k: v["result"] for k, v in R.load(prefix).items() if "result" in v}


def representation(pairs=(("trail-release", "gyro"), ("trail-release", "valve"), ("gyro-valve", "trail"), ("gyro-valve", "release")), prefix="F2.grow", at="10", dataset="dev"):
    """In-world growth, always with a learned start that never met the law it is tested in, over all four laws the learner never practised (not only the one where it works).
    difference = error without the new activations minus error with them (taking them away gives the frozen learner back exactly). The gain must also exceed growth on the runs of an
    unrelated world. The crossing of start and law was chosen before the 20-world test was run."""
    d, u, c = [], [], []
    for start, law in pairs:
        w = R.load(f"{prefix}.{start}.{law}")[f"{prefix}.{start}.{law}"]["result"]["worlds"]
        g = {q: L([x[q][at] for x in w]) for q in ("frozen", "accept", "unrelated")}
        d += (g["frozen"] - g["accept"]).tolist()
        u += (g["unrelated"] - g["accept"]).tolist()
        c += [law] * len(w)
    per = {k: [round(float(np.mean([x for x, q in zip(z, c) if q == k])), 3) for z in (d, u)] for k in dict.fromkeys(c)}
    return {"difference": d, "cluster": c, "dataset": dataset, "per_law_gain_and_gain_over_unrelated": per, "flags": ["growing on an unrelated world helps as much"] if np.mean(u) <= 0 else []}


def experience(many, few):
    """Does practice in more worlds make the *runs* of a new world worth more? Compares how far the error falls from before the first run to the mean afterwards, so a better first guess
    alone does not count. Also returned: the plain difference of the scores."""
    a, b = (_records(f"N.train.{t}")[f"N.train.{t}"] for t in (many, few))
    if a["valid"] != b["valid"] or a["family"] != b["family"] or a["order"] != "stored" or b["order"] != "stored":
        raise ValueError("records of different worlds")
    A, B = L(a["curve"]), L(b["curve"])
    fall = lambda x: x[:, 0] - x[:, 1:].mean(1)
    return {"difference": (fall(A) - fall(B)).tolist(), "cluster": a["family"], "dataset": a["valid"], "worlds_practised": [a["worlds"], b["worlds"]], "steps": [a["steps"], b["steps"]],
            "score_difference": float((B[:, 1:].mean(1) - A[:, 1:].mean(1)).mean()), "first_guess_difference": float((B[:, 0] - A[:, 0]).mean()), "adequate": False}


def selector(prefix, learned, rules, dataset):
    """Learned chooser against the best of the fixed rules on the same worlds (the best one is picked with hindsight, which favours the rules)."""
    w = [x for r in _records(prefix).values() for x in r["worlds"]]
    J = {k: np.array([x["res"][k]["J"] for x in w]) for k in (learned, *rules)}
    best = max(rules, key=lambda k: J[k].mean())
    return {"difference": (J[learned] - J[best]).tolist(), "cluster": [x["family"] for x in w], "dataset": dataset, "best_rule": best, "J": {k: round(float(v.mean()), 4) for k, v in J.items()}}


def chooser_part(tag, value, families, first, n, split="dev5", salt="chooser_dev", planner=True):
    """Whole episodes with the learned chooser, the fixed rules and the privileged planner, same updater, same worlds."""
    from . import compare as CP
    out = []
    for f in families:
        for i in range(first, first + n):
            r = CP.world_job((split, f, i, salt, 0), [("random", tag, "random"), ("fixed", tag, "fixed"), ("disagree", tag, "disagree"), ("learned", tag, "disagree", {"value": value})], (),
                             [("planner", tag, 1)] if planner else ())
            if not r.get("unusable"):
                out.append(r)
    return {"tag": tag, "value": value, "split": split, "worlds": out}
