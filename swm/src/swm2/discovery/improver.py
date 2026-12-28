"""The improver I: typed data that decides which change to a learner is tried, how trials are spent, what is returned, and how I itself is changed.

I never sees worlds, probes or scores of any bank but the ones its ``Tester`` hands out, and the Tester stops it when the budget is used up.
Budget unit: one discovery episode. Replaying stored evidence costs REPLAY_COST episodes (its measured share of the CPU time).
"""
from __future__ import annotations

import copy

import numpy as np

from . import dsl
from . import updaters as U
from .core import digest
from .learner import N_SUM, SUMMARY, Agent, feature, validate_genome

REPLAY_COST = 0.25
SYMPTOMS = ["early_error", "late_error", "unexplained", "memory_belief", "entity_belief", "jump", "invents", "spread"]
STATS = ["mean", "se", "z", "worlds", "size_change", "replay_gain", "worst"]


# ---- edits of a learner -----------------------------------------------------------------------------------------------------------------
def _pick(r, seq):
    return seq[int(r.integers(0, len(seq)))]


def _add(L, term, share, r, where=None):
    f = feature(term, share, "I")
    if f["id"] in {x["id"] for x in L["features"]}:
        raise dsl.TypeErr("duplicate")
    L["features"].append(f)
    keep = len(L["hyps"]) - 1 if where is None else where                      # a new term belongs to the richest hypothesis and to a random half of the others
    for i, h in enumerate(L["hyps"]):
        if i != keep and r.random() < 0.5:
            h["without"] = h["without"] + [f["id"]]
    return {"term": term, "share": share}


def op_add_term(L, I, r, av):
    t, s = dsl.propose_term(r, I["grammar"], av, I["macros"])
    return _add(L, t, s, r)


def op_mutate_term(L, I, r, av):
    f = _pick(r, L["features"])
    t = dsl.mutate_term(f["term"], r, I["grammar"], av, I["macros"])
    if not dsl.valid(t):
        raise dsl.TypeErr("mutation")
    s = f["share"] if f["share"] in dsl.SHARES[dsl.typ(t)] else "one"
    if r.random() < 0.5:
        return _add(L, t, s, r)
    old = f["id"]
    f.update(feature(t, s, "I"))
    for h in L["hyps"]:
        h["without"] = [f["id"] if i == old else i for i in h["without"]]
    return {"replaced": old, "term": t, "share": s}


def op_compose_terms(L, I, r, av):
    """Gate one existing vector term by a scalar taken from another place, or multiply by a fresh scalar."""
    f = _pick(r, L["features"])
    t = dsl.typ(f["term"])
    g = dsl.random_term("N" if t == "V" else "E", r, I["grammar"], av, 2, I["macros"])
    n = ["mul", g, f["term"]]
    if not dsl.valid(n):
        raise dsl.TypeErr("compose")
    return _add(L, n, f["share"], r)


def op_drop_term(L, I, r, av):
    if len(L["features"]) < 5:
        raise dsl.TypeErr("too small")
    f = L["features"].pop(int(r.integers(0, len(L["features"]))))
    for h in L["hyps"]:
        h["without"] = [i for i in h["without"] if i != f["id"]]
    return {"dropped": f["id"]}


def op_share(L, I, r, av):
    f = _pick(r, L["features"])
    s = _pick(r, [x for x in dsl.SHARES[dsl.typ(f["term"])] if x != f["share"]])
    old = f["id"]
    n = feature(f["term"], s, "I")
    if n["id"] in {x["id"] for x in L["features"]}:
        raise dsl.TypeErr("duplicate")
    f.update(n)
    for h in L["hyps"]:
        h["without"] = [f["id"] if i == old else i for i in h["without"]]
    return {"term": f["term"], "from": old, "share": s}


def op_add_hyp(L, I, r, av):
    if len(L["hyps"]) >= 6:
        raise dsl.TypeErr("hyps")
    k = str(_pick(r, ["memory", "entity", "nonlinear", "pair", "random"]))
    test = {"memory": lambda f: bool(dsl.ops(f["term"]) & dsl.STATEFUL), "entity": lambda f: f["share"] != "one",
            "nonlinear": lambda f: bool(dsl.ops(f["term"]) & {"rbf", "inv", "sat", "sq", "mul"}), "pair": lambda f: dsl.typ(f["term"]) == "W",
            "random": lambda f: r.random() < 0.4}[k]
    wo = [f["id"] for f in L["features"] if test(f)]
    if not wo or len(wo) >= len(L["features"]) - 1:
        raise dsl.TypeErr("empty hypothesis")
    h = {"id": f"no-{k}-{digest(wo)[:4]}", "without": wo}
    if any(set(h["without"]) == set(q["without"]) or h["id"] == q["id"] for q in L["hyps"]):
        raise dsl.TypeErr("duplicate")
    L["hyps"].insert(0, h)
    return h


def op_drop_hyp(L, I, r, av):
    if len(L["hyps"]) < 3:
        raise dsl.TypeErr("hyps")
    return {"dropped": L["hyps"].pop(int(r.integers(0, len(L["hyps"]) - 1)))["id"]}


def op_update_prog(L, I, r, av):
    p = L["update"]["prog"]
    L["update"]["prog"] = U.scalar_random(r, U.N_TOK) if p is None or r.random() < 0.3 else U.scalar_mutate(p, r, U.N_TOK)
    return {"prog": L["update"]["prog"]}


def op_update_rule(L, I, r, av):
    k = str(_pick(r, ["forget", "split", "lam", "kind"]))
    u = L["update"]
    if k == "forget":
        u["forget"] = float(_pick(r, [x for x in (0.0, 0.05, 0.12, 0.25) if x != u["forget"]]))
    elif k == "split":
        u["split"] = not u["split"]
    elif k == "lam":
        u["lam"] = float(np.clip(u["lam"] + _pick(r, [-1.0, -0.5, 0.5, 1.0]), 0, 7))
    else:
        u["kind"] = str(_pick(r, [x for x in ("net", "eb", "ridge") if x != u["kind"]]))
    return {k: u[k if k != "kind" else "kind"]}


def op_select_prog(L, I, r, av):
    p = L["select"]["prog"]
    L["select"]["prog"] = U.scalar_random(r, N_SUM) if p is None or r.random() < 0.3 else U.scalar_mutate(p, r, N_SUM)
    return {"prog": L["select"]["prog"], "inputs": SUMMARY}


def op_select_rule(L, I, r, av):
    s = L["select"]
    if r.random() < 0.5:
        s["kind"] = str(_pick(r, [x for x in ("net", "disagree", "eig", "fixed", "random") if x != s["kind"]]))
        return {"kind": s["kind"]}
    s["n"] = int(np.clip(s["n"] + _pick(r, [-6, 8, 14]), 2, 32))
    return {"n": s["n"]}


def op_belief(L, I, r, av):
    b = L["belief"]
    if r.random() < 0.5:
        b["temp"] = float(np.clip(b["temp"] * _pick(r, [0.4, 0.6, 1.7, 2.5]), 0.5, 40))
    else:
        b["decay"] = float(_pick(r, [x for x in (0.4, 0.6, 0.8, 0.95, 1.0) if x != b["decay"]]))
    return dict(b)


def op_invent(L, I, r, av):
    v = L["invent"]
    k = str(_pick(r, ["on", "thr", "n", "after", "accept", "max"]))
    v[k] = {"on": lambda: not v["on"], "thr": lambda: float(np.clip(v["thr"] * _pick(r, [0.4, 0.6, 1.7]), 0.02, 1.0)), "n": lambda: int(np.clip(v["n"] * _pick(r, [0.5, 2]), 5, 120)),
            "after": lambda: int(_pick(r, [x for x in (2, 3, 4, 6) if x != v["after"]])), "accept": lambda: float(np.clip(v["accept"] * _pick(r, [0.4, 2.5]), 0.01, 0.5)),
            "max": lambda: int(_pick(r, [x for x in (1, 2, 3) if x != v["max"]]))}[k]()
    return {k: v[k]}


def op_credit(L, I, r, av):
    c = L["credit"]
    k = str(_pick(r, ["late", "loss"]))
    c[k] = float(_pick(r, [x for x in (-0.7, 0.0, 1.0, 3.0) if x != c["late"]])) if k == "late" else ("raw" if c["loss"] == "log" else "log")
    return {k: c[k]}


def op_simplify(L, I, r, av):
    """Drop several terms of one kind at once."""
    k = str(_pick(r, ["src", "pair", "recv", "stateful"]))
    test = (lambda f: f["share"] == k) if k != "stateful" else (lambda f: bool(dsl.ops(f["term"]) & dsl.STATEFUL))
    out = [f["id"] for f in L["features"] if test(f)]
    if not out or len(L["features"]) - len(out) < 4:
        raise dsl.TypeErr("nothing to drop")
    L["features"] = [f for f in L["features"] if f["id"] not in out]
    for h in L["hyps"]:
        h["without"] = [i for i in h["without"] if i not in out]
    return {"dropped_kind": k, "n": len(out)}


OPS = {f.__name__[3:]: f for f in (op_add_term, op_mutate_term, op_compose_terms, op_drop_term, op_share, op_add_hyp, op_drop_hyp, op_update_prog, op_update_rule,
                                   op_select_prog, op_select_rule, op_belief, op_invent, op_credit, op_simplify)}
NAMES = list(OPS)
PART = {"add_term": "representation", "mutate_term": "representation", "compose_terms": "representation", "drop_term": "representation", "share": "representation",
        "add_hyp": "hypotheses", "drop_hyp": "hypotheses", "update_prog": "update", "update_rule": "update", "select_prog": "selection", "select_rule": "selection",
        "belief": "update", "invent": "invention", "credit": "credit", "simplify": "representation"}


def edit(L, name, I, r, av):
    """Apply one operator (or a learned chain of operators) to a copy. Raises if the result is not a legal program."""
    n = copy.deepcopy(L)
    det = []
    for q in (I["chains"][int(name[5:])] if name.startswith("chain") else [name]):
        det.append(dict(op=q, **OPS[q](n, I, r, av)))
    validate_genome(n)
    ids = [h["id"] for h in n["hyps"]]
    if digest(n) == digest(L) or len(set(ids)) != len(ids):
        raise dsl.TypeErr("no change")
    return n, det


# ---- improver programs --------------------------------------------------------------------------------------------------------------------
def seed_improver(strategy: str = "evolver") -> dict:
    """Three engineered starting strategies that differ in how they diagnose, propose and spend trials."""
    I = {"strategy": strategy, "ops": {n: 0.0 for n in NAMES}, "sym": {n: [0.0] * len(SYMPTOMS) for n in NAMES}, "rate": 0.0, "neg": 0.0, "grammar": dict(dsl.GRAMMAR0),
         "grammar_rate": 0.0, "macros": [], "chains": [], "rank": ["v", 0], "accept_z": 0.5, "focus": 0.0, "steps": 1,
         "alloc": {"n": 8, "first": 4, "eta": 8, "replay": 0, "check": 0.3}, "iops": {}}
    if strategy == "diagnoser":                                                # reads the failure traces, proposes much, screens on stored evidence, then few live trials
        S = I["sym"]
        S["add_term"][2], S["compose_terms"][2], S["invent"][2], S["add_term"][1] = 1.5, 1.5, 1.0, 1.0
        S["update_rule"][5], S["belief"][5] = 2.0, 1.0
        S["simplify"][0], S["drop_term"][0], S["update_prog"][0] = 0.8, 0.8, 0.8
        I.update(focus=0.5)
        I["alloc"].update(n=16, first=6, eta=3, replay=6)
    if strategy == "racer":                                                    # many candidates, successive halving, learns operator weights while it works, chains steps
        I.update(rate=0.6, neg=0.5, grammar_rate=0.2, steps=2)
        I["alloc"].update(n=14, first=2, eta=2, check=0.35)
    return I


def validate_improver(I):
    a = I["alloc"]
    ok = (2 <= a["n"] <= 40 and 1 <= a["first"] <= 12 and 1.3 <= a["eta"] <= 10 and 0 <= a["replay"] <= 12 and 0.1 <= a["check"] <= 0.7 and 0 <= I["rate"] <= 3 and 0 <= I["neg"] <= 1
          and 1 <= I["steps"] <= 4 and 0 <= I["focus"] <= 1 and len(I["macros"]) <= 8 and len(I["chains"]) <= 6 and U.scalar_valid(I["rank"], len(STATS)) and -1 <= I["accept_z"] <= 3
          and all(dsl.valid(m["term"], root=False) for m in I["macros"]) and all(q in OPS for c in I["chains"] for q in c)
          and all(np.isfinite(v) for v in list(I["ops"].values()) + list(I["grammar"].values())))
    if not ok:
        raise dsl.TypeErr("improver")


def op_probs(I, sym):
    names = NAMES + [f"chain{i}" for i in range(len(I["chains"]))]
    z = np.array([I["ops"].get(n, 0.0) + float(np.dot(I["sym"].get(n, np.zeros(len(SYMPTOMS))), sym)) for n in names])
    p = np.exp(z - z.max())
    return names, 0.92 * p / p.sum() + 0.08 / len(p)                           # a little of everything stays possible


def symptoms(eps: list[dict]) -> np.ndarray:
    """Diagnosis input from episode records: no family names, no hidden quantities."""
    if not eps:
        return np.zeros(len(SYMPTOMS))
    e = np.array([x["e"] for x in eps])
    pq = [x["preq"] for x in eps]
    mem = [sum(v for k, v in x["beliefs"].items() if "memory" in k) for x in eps]
    ent = [sum(v for k, v in x["beliefs"].items() if "individual" in k) for x in eps]
    jump = [np.tanh(max([b / (a + 0.02) for a, b in zip(p[1:-1], p[2:])] + [0]) / 10) for p in pq]
    return np.array([np.log(e[:, 2].mean() + 0.02), np.log(e[:, -1].mean() + 0.02) + 1, np.mean([min(np.mean(p[-3:]), 1.5) for p in pq]), np.mean(mem), np.mean(ent),
                     np.mean(jump), np.mean([len(x["invented"]) > 0 for x in eps]), e[:, -1].std()])


class StoredLab:
    """Public side of a finished world, for replaying its measured runs."""

    def __init__(self, spec, start):
        self.spec, self._s = spec, start
        self.start = None if start is None else (lambda: start)

    def spent(self):
        return 0.0


def replay_score(L, weights, rec, seed=0):
    """How well a changed learner would have predicted each stored run before seeing it (belief-weighted, negative log share unexplained)."""
    ag = Agent(L, weights, StoredLab(rec["spec"], rec["start"]), np.random.default_rng([seed, 7]), select="random")
    s = []
    for k, (a, tr) in enumerate(zip(rec["actions"], rec["trials"])):
        if k:
            g = ag.space.gram(tr)
            p = ag.beliefs()
            s.append(-np.log(sum(q * ag.rules[h["id"]].predict_error(g) for q, h in zip(p, ag.hyps)) + 0.01))
        ag.absorb(a, tr)
    return float(np.mean(s)) if s else 0.0


def improve(I, L, weights, tester, r, av, archive=None, log=None):
    """Use the tester's budget to look for a better learner. Returns (candidate or None, archive, log). The parent is never modified."""
    I = copy.deepcopy(I)
    archive = list(archive or [])
    log = [] if log is None else log
    cur, start = L, tester.left()
    applied = []
    learn(I, archive, warm=True)
    for step in range(I["steps"]):
        budget = start / I["steps"]
        used0 = tester.left()
        base = tester.base(cur, max(I["alloc"]["first"], 4))
        sym = symptoms(tester.records(cur))
        names, p = op_probs(I, sym)
        cand = []
        tries = 0
        while len(cand) < I["alloc"]["n"] and tries < 8 * I["alloc"]["n"]:
            tries += 1
            n = str(r.choice(names, p=p))
            try:
                c, det = edit(cur, n, I, r, av)
            except (dsl.TypeErr, ValueError, IndexError):
                continue
            if digest(c) in {x["id"] for x in cand}:
                continue
            cand.append({"id": digest(c), "op": n, "detail": det, "L": c, "d": {}, "replay": 0.0, "size": len(c["features"]) - len(cur["features"])})
        if I["alloc"]["replay"] and len(cand) > 2:                             # cheap screen on stored evidence
            k = I["alloc"]["replay"]
            ref = tester.replay(cur, k)
            for c in cand:
                v = tester.replay(c["L"], k) if ref is not None else None
                c["replay"] = -9.0 if v is None else float(np.mean(v) - np.mean(ref))
            cand.sort(key=lambda c: -c["replay"])
            drop, cand = cand[max(2, len(cand) // 2):], cand[:max(2, len(cand) // 2)]
        else:
            drop = []
        pool_, m = cand, I["alloc"]["first"]
        reserve = I["alloc"]["check"] * budget
        order = tester.order(I["focus"], cur)
        while pool_:                                                           # successive elimination; eta large = one flat pass
            for c in pool_:
                for w in order[:m]:
                    if w not in c["d"] and used0 - tester.left() < budget - reserve:
                        a, b = tester.score(c["L"], w), tester.score(cur, w)
                        c["d"][w] = -1.0 if a is None else a - b
            pool_ = [c for c in pool_ if c["d"]]
            for c in pool_:
                c["stats"] = stats_of(c)
                c["rank"] = float(U.scalar_eval(I["rank"], np.array(c["stats"])[:, None])[0])
            pool_.sort(key=lambda c: -c["rank"])
            if len(pool_) <= 1 or used0 - tester.left() >= budget - reserve - 1 or m >= len(order):
                break
            pool_, m = pool_[:max(1, int(np.ceil(len(pool_) / I["alloc"]["eta"])))], min(len(order), int(np.ceil(m * min(I["alloc"]["eta"], 3))))
        best, chk = None, None
        if pool_ and pool_[0]["rank"] > 0:                                     # check the favourite on worlds nobody has used yet
            c = pool_[0]
            d = []
            for w in tester.fresh():
                if used0 - tester.left() >= budget - 1:
                    break
                a, b = tester.score(c["L"], w), tester.score(cur, w)
                d.append(-1.0 if a is None else a - b)
            if len(d) >= 3:
                z = np.mean(d) / (np.std(d, ddof=1) / np.sqrt(len(d)) + 1e-4)
                chk = {"n": len(d), "mean": round(float(np.mean(d)), 4), "z": round(float(z), 2)}
                if z > I["accept_z"] and np.mean(d) > 0:
                    best = c
        new = []
        for c in cand + drop:
            v = float(np.mean(list(c["d"].values()))) if c["d"] else c["replay"] * 0.1
            new.append({"op": c["op"], "sym": np.round(sym, 3).tolist(), "gain": round(v, 4), "n": len(c["d"]), "kept": c is best,
                        "terms": [x["term"] for x in c["detail"] if "term" in x], "check": chk if c is best else None})
        archive += new
        log.append({"step": step, "symptoms": dict(zip(SYMPTOMS, np.round(sym, 3).tolist())), "op_probs": dict(zip(names, np.round(p, 3).tolist())), "base": round(base, 4),
                    "candidates": [{"id": c["id"], "op": c["op"], "detail": c["detail"], "replay_gain": round(c["replay"], 3), "gain": round(float(np.mean(list(c["d"].values()))), 4) if c["d"] else None,
                                    "worlds": len(c["d"]), "rank": round(c.get("rank", -9), 4)} for c in cand + drop],
                    "check": chk, "chosen": best["id"] if best else None, "chosen_op": best["op"] if best else None, "used": round(used0 - tester.left(), 2)})
        learn(I, new)
        if best is not None:
            cur = best["L"]
            applied.append({"op": best["op"], "detail": best["detail"], "check": chk})
    return (cur if applied else None), archive, {"steps": log, "applied": applied, "I_after": {"ops": {k: round(v, 3) for k, v in I["ops"].items()}}}


def stats_of(c):
    d = np.array(list(c["d"].values()))
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.1
    return [m, se, m / (se + 0.01), len(d) / 10, c["size"] / 5, c["replay"], float(d.min())]


def learn(I, entries, warm=False):
    """Trainable proposal policy: operator preferences (and their dependence on symptoms) follow the measured gain of past edits, rejected ones included."""
    if I["rate"] == 0 and I["grammar_rate"] == 0:
        return
    if not entries:
        return
    g = np.array([e["gain"] for e in entries])
    sc = np.std(g) + 0.01
    for e in entries[-200:]:
        a = float(np.clip((e["gain"] - (g.mean() if warm else 0.0)) / sc, -2, 2))
        if a < 0:
            a *= I["neg"]
        names, p = op_probs(I, np.array(e["sym"]))
        if e["op"] in names:
            for n, q in zip(names, p):
                st = I["rate"] * 0.3 * a * ((n == e["op"]) - q)
                I["ops"][n] = float(np.clip(I["ops"].get(n, 0.0) + st, -4, 4))
                I["sym"][n] = np.clip(np.array(I["sym"].get(n, np.zeros(len(SYMPTOMS)))) + 0.3 * st * np.array(e["sym"]), -3, 3).tolist()
        if a > 0:
            for t in e["terms"]:
                for o in dsl.ops(t):
                    if o in I["grammar"]:
                        I["grammar"][o] = float(min(I["grammar"][o] * (1 + I["grammar_rate"] * 0.2 * a), 6.0))


# ---- edits of an improver --------------------------------------------------------------------------------------------------------------------
def iop_learn_from_archive(I, r, ar):
    """Turn the record of past edits into proposal weights and keep learning from now on."""
    I["rate"] = float(np.clip(I["rate"] + _pick(r, [0.4, 0.8]), 0, 3))
    I["neg"] = float(_pick(r, [0.0, 0.5, 1.0]))
    learn(I, ar, warm=True)
    return {"rate": I["rate"], "neg": I["neg"], "from": len(ar)}


def iop_macro(I, r, ar):
    """A sub-term of an edit that measured well becomes a building block."""
    good = [e for e in ar if e["terms"] and e["gain"] > 0]
    if not good:
        raise dsl.TypeErr("no success to distil")
    w = np.array([e["gain"] for e in good])
    e = good[int(r.choice(len(good), p=w / w.sum()))]
    s = [t for _, t in dsl.subterms(e["terms"][0]) if isinstance(t, (list, tuple)) and 2 <= dsl.size(t) <= 7]
    if not s:
        raise dsl.TypeErr("no sub-term")
    t = s[int(np.argmax([dsl.size(x) for x in s]))] if r.random() < 0.5 else _pick(r, s)
    if dsl.key(t) in {dsl.key(m["term"]) for m in I["macros"]}:
        raise dsl.TypeErr("known")
    I["macros"].append({"type": dsl.typ(t), "term": t, "p": float(_pick(r, [0.15, 0.3]))})
    return {"macro": t}


def iop_chain(I, r, ar):
    """A new proposal operator: two operators that measured best so far, applied together."""
    m = {}
    for e in ar:
        if e["op"] in OPS:
            m.setdefault(e["op"], []).append(e["gain"])
    s = sorted(m, key=lambda k: -np.mean(m[k]))[:5]
    if len(s) < 2:
        raise dsl.TypeErr("archive too small")
    c = [str(x) for x in r.choice(s, 2, replace=bool(r.random() < 0.3))]
    I["chains"].append(c)
    I["ops"][f"chain{len(I['chains']) - 1}"] = 1.0
    return {"chain": c}


def iop_alloc(I, r, ar):
    a = I["alloc"]
    k = str(_pick(r, ["n", "first", "eta", "replay", "check"]))
    a[k] = {"n": lambda: int(np.clip(a["n"] * _pick(r, [0.5, 1.6, 2]), 2, 40)), "first": lambda: int(np.clip(a["first"] + _pick(r, [-2, -1, 2, 4]), 1, 12)),
            "eta": lambda: float(_pick(r, [x for x in (1.5, 2.0, 3.0, 8.0) if x != a["eta"]])), "replay": lambda: int(_pick(r, [x for x in (0, 3, 6, 10) if x != a["replay"]])),
            "check": lambda: float(_pick(r, [x for x in (0.15, 0.3, 0.45, 0.6) if x != a["check"]]))}[k]()
    return {k: a[k]}


def iop_rank(I, r, ar):
    I["rank"] = U.scalar_mutate(I["rank"], r, len(STATS))
    return {"rank": I["rank"], "inputs": STATS}


def iop_accept(I, r, ar):
    I["accept_z"] = float(_pick(r, [x for x in (-0.5, 0.0, 0.5, 1.0, 1.6) if x != I["accept_z"]]))
    return {"accept_z": I["accept_z"]}


def iop_steps(I, r, ar):
    I["steps"] = int(_pick(r, [x for x in (1, 2, 3) if x != I["steps"]]))
    return {"steps": I["steps"]}


def iop_focus(I, r, ar):
    I["focus"] = float(_pick(r, [x for x in (0.0, 0.5, 1.0) if x != I["focus"]]))
    return {"focus": I["focus"]}


def iop_diagnosis(I, r, ar):
    """Rewire which symptom calls for which operator: from the archive (correlation of gain and symptom) or at random."""
    n, s = str(_pick(r, NAMES)), int(r.integers(0, len(SYMPTOMS)))
    v = [e for e in ar if e["op"] == n]
    c = float(np.sign(np.mean([e["gain"] for e in v])) * 1.5) if len(v) >= 3 else float(_pick(r, [-1.5, 1.5]))
    I["sym"][n] = list(I["sym"][n])
    I["sym"][n][s] = float(np.clip(I["sym"][n][s] + c, -3, 3))
    return {"operator": n, "symptom": SYMPTOMS[s], "weight": I["sym"][n][s]}


def iop_ops(I, r, ar):
    n = str(_pick(r, NAMES))
    I["ops"][n] = float(np.clip(I["ops"][n] + _pick(r, [-1.5, 1.5]), -4, 4))
    return {"operator": n, "weight": I["ops"][n]}


IOPS = {f.__name__[4:]: f for f in (iop_learn_from_archive, iop_macro, iop_chain, iop_alloc, iop_rank, iop_accept, iop_steps, iop_focus, iop_diagnosis, iop_ops)}


def propose_self(I, archive, r, n):
    """The current improver proposes its own successors; its table ``iops`` says which of its parts it changes first."""
    out, names = [], list(IOPS)
    z = np.array([I["iops"].get(k, 0.0) for k in names])
    p = np.exp(z - z.max())
    p = p / p.sum()
    for _ in range(20 * n):
        if len(out) >= n:
            break
        k = str(r.choice(names, p=p))
        c = copy.deepcopy(I)
        try:
            d = [dict(op=k, **IOPS[k](c, r, archive))]
            if r.random() < 0.3:
                k2 = str(r.choice(names, p=p))
                d.append(dict(op=k2, **IOPS[k2](c, r, archive)))
            validate_improver(c)
        except (dsl.TypeErr, ValueError, IndexError):
            continue
        if digest(c) not in {digest(I)} | {digest(x["I"]) for x in out} and k not in [x["edit"][0]["op"] for x in out[-2:]]:
            out.append({"I": c, "edit": d})
    return out


def credit_self(I, entries):
    """Outcomes of tried self-edits change which part of I is edited next (applied by the driver to whichever improver survives)."""
    for e in entries:
        k = e["op"]
        I["iops"][k] = float(np.clip(I["iops"].get(k, 0.0) + np.clip(20 * e["gain"], -0.7, 0.7), -2, 2))
