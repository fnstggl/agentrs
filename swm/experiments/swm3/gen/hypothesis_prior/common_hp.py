"""Shared loading for the hypothesis_prior analyses (experimenter-only; reads $CARC_WORK/analysis)."""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

A = Path("/home/user/carc/runs/analysis")
HAIKU_ARMS = {"A", "B", "B_noR3", "R_exp", "R_gen"}


def load():
    rows = [json.loads(x) for x in (A / "calltable.jsonl").read_text().splitlines()]
    threads = json.loads((A / "hp_threads.json").read_text())
    for r in rows:      # the calltable's conv is the first-message identity; use the real conversation thread
        r["first_msg"] = r["conv"]
        r["conv"] = threads[f"{r['run']}|{r['step']}|{r['order']}"]
    feats = {(d["run"], d["step"], d["order"]): d for d in
             (json.loads(x) for x in (A / "hp_features.jsonl").read_text().splitlines())}
    inst = defaultdict(list)
    for r in rows:
        inst[(r["run"], r["step"])].append(r)
    for k in inst:
        inst[k].sort(key=lambda r: r["order"])
    cons = []
    for (run, st), rs in inst.items():
        for r in rs:
            if not r["consistent_avail"]:
                continue
            f = feats.get((run, st, r["order"]), {})
            na = min(r["n_avail"], r["n_pos"])
            # agreement among EARLIER proposals of the same instance (what a learner could see at this point):
            # distinct conversations whose program, consistent with these na examples, gives the same test answer
            prior = [q for q in rs if q["order"] < r["order"] and all(q["pair_exact"][:na]) and q["test_out_key"]]
            same = {q["conv"] for q in prior if q["test_out_key"] == r["test_out_key"]}
            answers = {q["test_out_key"] for q in prior}
            allc = [q for q in rs if all(q["pair_exact"][:na]) and q["test_out_key"]]
            same_all = {q["conv"] for q in allc if q["test_out_key"] == r["test_out_key"] and q["conv"] != r["conv"]}
            ans_all = Counter(q["test_out_key"] for q in allc)
            d = dict(r)
            d.update({k: v for k, v in f.items() if k not in ("run", "step", "order")})
            d["agree_prior"] = len(same - {r["conv"]})
            d["n_ans_prior"] = len(answers)
            d["agree_all"] = len(same_all)
            d["share_all"] = ans_all[r["test_out_key"]] / max(1, sum(ans_all.values()))
            d["repair"] = int(r["round"] > 1)
            d["na3"] = int(na >= 3)
            d["y"] = int(r["correct_avail"])
            cons.append(d)
    return rows, inst, cons


def auc(scores, ys):
    pos = [s for s, y in zip(scores, ys) if y]
    neg = [s for s, y in zip(scores, ys) if not y]
    if not pos or not neg:
        return float("nan")
    w = 0.0
    for p in pos:
        for n in neg:
            w += 1.0 if p > n else 0.5 if p == n else 0.0
    return w / (len(pos) * len(neg))


def within_auc(scores, ys, groups):
    """pairwise AUC counting only (pos, neg) pairs of the SAME group (instance): the selection-relevant ranking."""
    by = defaultdict(list)
    for s, y, g in zip(scores, ys, groups):
        by[g].append((s, y))
    w = n = 0.0
    for g, v in by.items():
        P = [s for s, y in v if y]
        N = [s for s, y in v if not y]
        for p in P:
            for q in N:
                w += 1.0 if p > q else 0.5 if p == q else 0.0
                n += 1
    return w / n if n else float("nan"), int(n)


def within_auc_parts(scores, ys, groups, fams):
    """per family: (wins, pairs) for the within-instance AUC, for family-clustered bootstrap."""
    by = defaultdict(list)
    for s, y, g, f in zip(scores, ys, groups, fams):
        by[(f, g)].append((s, y))
    per = defaultdict(lambda: [0.0, 0])
    for (f, g), v in by.items():
        P = [s for s, y in v if y]
        N = [s for s, y in v if not y]
        for p in P:
            for q in N:
                per[f][0] += 1.0 if p > q else 0.5 if p == q else 0.0
                per[f][1] += 1
    return dict(per)


def boot_ratio(per: dict, n=2000, seed=0):
    """family-clustered bootstrap of sum(wins)/sum(pairs)."""
    fams = [f for f in per if per[f][1] > 0]
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        smp = [rng.choice(fams) for _ in fams]
        w = sum(per[f][0] for f in smp)
        m = sum(per[f][1] for f in smp)
        if m:
            vals.append(w / m)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)]


def boot_auc_pooled(scores, ys, fams, n=1000, seed=0):
    by = defaultdict(list)
    for s, y, f in zip(scores, ys, fams):
        by[f].append((s, y))
    keys = list(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        smp = [rng.choice(keys) for _ in keys]
        S = [s for f in smp for s, _ in by[f]]
        Y = [y for f in smp for _, y in by[f]]
        a = auc(S, Y)
        if a == a:
            vals.append(a)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 3), round(vals[int(0.975 * len(vals)) - 1], 3)]


def sigmoid(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))
