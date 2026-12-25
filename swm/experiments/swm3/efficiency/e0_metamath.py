"""E0 (one-day feasibility diagnostic): does a fixed proof searcher gain more from two sets of earlier theorems together than apart?

    python e0_metamath.py design      # the searcher on the first 300 theorems with the positive control (setting only)
    python e0_metamath.py run         # 200 later targets x {neither, R, E, both, positive control}
    python e0_metamath.py report

set.mm (Metamath, public domain), propositional calculus only: everything before the first quantifier (wal). Axioms and definitions are available to
every arm. R = the 4 theorems just before the target; E = 32 random theorems from before the target's section (excluding R). The target's proof and
its dependency list are used only by the labelled positive control. The searcher is depth-limited backward chaining with unification; every
unification attempt is a node; it stops at 10^5 nodes and records the node count at success, so the result at 10^3 and 10^4 nodes follows from the same run. Raw data under /home/user/carc/metamath.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import effcommon as C                                                                      # noqa: F401

import numpy as np

from effcommon import RAW, RES, boot, run_jobs

SETMM, OUT = Path("/home/user/carc/metamath/x/metamath/set.mm"), RAW / "e0"
BUDGETS, MAXD = (10 ** 3, 10 ** 4, 10 ** 5), 14
_G: dict = {}


# ------------------------------------------------------------------------------------------------ reading set.mm


def read():
    if "db" in _G:
        return _G["db"]
    text = SETMM.read_text()
    text = text[:text.index("wal $a")]
    toks, section = [], 0
    pos = 0
    for m in re.finditer(r"\$\((.*?)\$\)", text, re.S):                                     # comments: subsection headers mark sections
        toks += [(t, section) for t in text[pos:m.start()].split()]
        if "=-=-=-=" in m.group(1) or "#*#*#*" in m.group(1):
            section += 1
        pos = m.end()
    toks += [(t, section) for t in text[pos:].split()]
    syntax, logical, order = [], {}, []
    scopes = [[]]                                                                           # active essential hypotheses per scope
    ehyp, var_type = {}, {}
    i = 0
    while i < len(toks):
        t, sec = toks[i]
        if t == "${":
            scopes.append([])
            i += 1
            continue
        if t == "$}":
            scopes.pop()
            i += 1
            continue
        if t in ("$c", "$v", "$d"):
            j = i + 1
            while toks[j][0] != "$.":
                j += 1
            i = j + 1
            continue
        if i + 1 < len(toks) and toks[i + 1][0] in ("$f", "$e", "$a", "$p"):
            label, kind = t, toks[i + 1][0]
            j = i + 2
            body = []
            while toks[j][0] not in ("$.", "$="):
                body.append(toks[j][0])
                j += 1
            proof = []
            if toks[j][0] == "$=":
                j += 1
                while toks[j][0] != "$.":
                    proof.append(toks[j][0])
                    j += 1
            if kind == "$f":
                var_type[body[1]] = body[0]
            elif kind == "$e":
                ehyp[label] = body
                scopes[-1].append(label)
            elif kind == "$a" and body[0] == "wff":
                syntax.append((label, body[1:]))
            else:
                hyps = [h for s in scopes for h in s]
                deps = []
                if proof:
                    if proof[0] == "(":
                        deps = proof[1:proof.index(")")]
                    else:
                        deps = [p for p in proof if p != "?"]
                logical[label] = {"kind": kind, "stmt": body[1:], "hyps": [ehyp[h] for h in hyps], "hyp_labels": hyps, "deps": deps, "section": sec}
                order.append(label)
            i = j + 1
            continue
        i += 1
    db = {"syntax": syntax, "logical": logical, "order": order, "vars": {v for v, ty in var_type.items() if ty == "wff"}}
    for lab in order:                                                                       # parse every statement into a tree
        L = logical[lab]
        try:
            L["concl"] = parse(db, L["stmt"])
            L["hyps_t"] = [parse(db, h[1:]) for h in L["hyps"]]
            L["ok"] = True
        except ValueError:
            L["ok"] = False
    _G["db"] = db
    return db


def parse(db, toks: list):
    out = _parse(db, tuple(toks), 0, {})
    for tree, p in out:
        if p == len(toks):
            return tree
    raise ValueError(" ".join(toks))


def _parse(db, toks, p, memo):
    if p in memo:
        return memo[p]
    res = []
    if p < len(toks) and toks[p] in db["vars"]:
        res.append((("V", toks[p]), p + 1))
    for label, tpl in db["syntax"]:
        states = [((), p)]
        for t in tpl:
            nxt = []
            for kids, q in states:
                if t in db["vars"]:
                    nxt += [(kids + (sub,), q2) for sub, q2 in _parse(db, toks, q, memo)]
                elif q < len(toks) and toks[q] == t:
                    nxt.append((kids, q + 1))
            states = nxt
            if not states:
                break
        res += [((label,) + kids, q) for kids, q in states]
    memo[p] = res
    return res


# ------------------------------------------------------------------------------------------------ the fixed searcher


class Out(Exception):
    pass


def walk(t, s):
    while isinstance(t, tuple) and t[0] == "?" and t in s:
        t = s[t]
    return t


def resolve(t, s):
    t = walk(t, s)
    if t[0] in ("?", "C"):
        return t
    return (t[0],) + tuple(resolve(c, s) for c in t[1:])


def occurs(v, t, s):
    t = walk(t, s)
    if t == v:
        return True
    return t[0] not in ("?", "C") and any(occurs(v, c, s) for c in t[1:])


def unify(a, b, s):
    a, b = walk(a, s), walk(b, s)
    if a == b:
        return s
    if a[0] == "?":
        if occurs(a, b, s):
            return None
        s2 = dict(s)
        s2[a] = b
        return s2
    if b[0] == "?":
        return unify(b, a, s)
    if a[0] != b[0] or len(a) != len(b) or a[0] == "C":
        return None
    for x, y in zip(a[1:], b[1:]):
        s = unify(x, y, s)
        if s is None:
            return None
    return s


def rename(t, tag, m):
    if t[0] == "V":
        k = (t[1], tag)
        if k not in m:
            m[k] = ("?", len(m), tag)
        return m[k]
    return (t[0],) + tuple(rename(c, tag, m) for c in t[1:])


def ground(t):
    return t if t[0] == "C" else ("C", t[1]) if t[0] == "V" else (t[0],) + tuple(ground(c) for c in t[1:])


def nvars(t, s):
    t = walk(t, s)
    if t[0] == "?":
        return 1
    return 0 if t[0] == "C" else sum(nvars(c, s) for c in t[1:])


def prove(goal, facts, rules, max_nodes=BUDGETS[-1], maxd=MAXD):
    """Iterative deepening; returns (proved, nodes used)."""
    cnt = [0]
    tag = [0]

    def solve(goals, s):
        if not goals:
            yield s
            return
        k = min(range(len(goals)), key=lambda i: (walk(goals[i][0], s)[0] == "?", nvars(goals[i][0], s), -goals[i][1]))
        g, d = goals[k]
        rest = goals[:k] + goals[k + 1:]
        gw = walk(g, s)
        for f in facts:
            cnt[0] += 1                                                       # every unification attempt counts against the budget
            if cnt[0] > max_nodes:
                raise Out
            s2 = unify(gw, f, s)
            if s2 is not None:
                yield from solve(rest, s2)
        if d == 0 or gw[0] == "?":
            return
        for concl, hyps in rules:
            cnt[0] += 1
            if cnt[0] > max_nodes:
                raise Out
            tag[0] += 1
            m = {}
            c = rename(concl, tag[0], m)
            s2 = unify(c, gw, s)
            if s2 is None:
                continue
            yield from solve([(rename(h, tag[0], m), d - 1) for h in hyps] + rest, s2)
    try:
        for depth in range(1, maxd + 1):
            for _ in solve([(goal, depth)], {}):
                return True, cnt[0]
    except Out:
        return False, cnt[0]
    return False, cnt[0]


def rule_of(L):
    return (L["concl"], L["hyps_t"])


def attempt(target: str, memory: list) -> dict:
    db = read()
    L = db["logical"][target]
    base = [lab for lab in db["order"] if db["logical"][lab]["kind"] == "$a" and db["logical"][lab]["ok"]]
    rules = [rule_of(db["logical"][lab]) for lab in base + [m for m in memory if m not in base and db["logical"][m]["ok"]]]
    t0 = time.process_time()
    ok, nodes = prove(ground(L["concl"]), [ground(h) for h in L["hyps_t"]], rules)
    return {"proved": ok, "nodes": nodes, "cpu": round(time.process_time() - t0, 3)}


# ------------------------------------------------------------------------------------------------ experiment


def theorems():
    db = read()
    return [lab for lab in db["order"] if db["logical"][lab]["kind"] == "$p" and db["logical"][lab]["ok"]]


def arms_of(target: str, rng) -> dict:
    db = read()
    th = theorems()
    i = th.index(target)
    R = th[max(0, i - 4):i]
    sec = db["logical"][target]["section"]
    earlier = [t for t in th[:i] if db["logical"][t]["section"] < sec and t not in R]
    E = [earlier[j] for j in rng.choice(len(earlier), min(32, len(earlier)), replace=False)] if earlier else []
    deps = [d for d in db["logical"][target]["deps"] if d in db["logical"] and db["logical"][d]["kind"] == "$p"]
    return {"neither": [], "R": R, "E": E, "both": R + E, "positive control": deps}


def _job(j):
    rng = np.random.default_rng([j["seed"], 7])
    arms = arms_of(j["target"], rng)
    return {"arms": {a: attempt(j["target"], m) for a, m in arms.items() if a in j["arms"]}, "section": read()["logical"][j["target"]]["section"]}


def design(a):
    th = theorems()[:300]
    jobs = [{"target": t, "seed": i, "arms": ["neither", "positive control"]} for i, t in enumerate(th[50::10])]
    R = run_jobs(OUT / "design.jsonl", jobs, _job, a.workers)
    for arm in ("neither", "positive control"):
        print(arm, {b: round(float(np.mean([r["arms"][arm]["proved"] and r["arms"][arm]["nodes"] <= b for r in R])), 3) for b in BUDGETS})


def run(a):
    th = theorems()
    later = th[300:]
    pick = sorted(np.random.default_rng(20261225).choice(len(later), min(200, len(later)), replace=False))
    jobs = [{"target": later[i], "seed": int(i), "arms": ["neither", "R", "E", "both", "positive control"]} for i in pick]
    run_jobs(OUT / "run.jsonl", jobs, _job, a.workers)


def report(a):
    R = [json.loads(l) for l in (OUT / "run.jsonl").open()]
    res = {"targets": len(R), "sections": len({r["section"] for r in R}), "solved fraction": {}, "median nodes when solved": {}, "interaction": {}}
    for b in BUDGETS:
        s = lambda r, arm: int(r["arms"][arm]["proved"] and r["arms"][arm]["nodes"] <= b)
        res["solved fraction"][b] = {arm: round(float(np.mean([s(r, arm) for r in R])), 3) for arm in R[0]["arms"]}
        v = {r["target"]: s(r, "both") - s(r, "E") - s(r, "R") + s(r, "neither") for r in R}
        res["interaction"][b] = boot(v, {r["target"]: r["section"] for r in R})
        res.setdefault("needs both (solved only with both)", {})[b] = int(sum(s(r, "both") and not s(r, "E") and not s(r, "R") for r in R))
    for arm in R[0]["arms"]:
        n = [r["arms"][arm]["nodes"] for r in R if r["arms"][arm]["proved"]]
        res["median nodes when solved"][arm] = int(np.median(n)) if n else None
    res["searcher cpu seconds, total"] = round(sum(x["cpu"] for r in R for x in r["arms"].values()), 1)
    print(json.dumps(res, indent=1))
    (RES / "e0_metamath.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("design", "run", "report"))
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    {"design": design, "run": run, "report": report}[a.cmd](a)
