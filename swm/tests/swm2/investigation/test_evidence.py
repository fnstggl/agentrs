"""EXECUTION_PRIORITIES 10: copies of the records are damaged in the ways that must not pass. Runs on invented records; ``AGENTRS_REAL_RECORDS=1`` runs the same damage on copies of the real ones."""
import copy
import functools
import json
import os
import shutil
import zlib

import numpy as np
import pytest

from swm2.investigation import evidence as V
from swm2.investigation.classic import choice as mixture_digest
from swm2.investigation import procedure as P

REC, EDITOR, FULL = "recursion: evolved editor with its memory beats frozen ancestor without", "recursion: evolved editor beats frozen ancestor at equal memory", "research loop: constructed algorithms beat the best fixed rule on unseen targets"


@functools.lru_cache(None)
def _lives(s):
    """Lineages made by the real code in invented worlds in which two settings matter."""
    def live(p, world):
        z = np.random.default_rng(zlib.crc32(repr((p, world)).encode())).normal(0, 0.03)
        return round(float(-1 - 0.6 * (p["support"] == 1) - 0.4 * p["null"] + 0.2 * abs(np.log(p["worth"] / 0.03)) + 0.1 * (world % 7) + z), 4), 1000
    past = []
    for k in range(4):
        past.append(P.generations("carried", 20000 + 10 * s + k, live=live, past=P.history(past)))
    return json.dumps(({k: P.generations(k, s, live=live, past=P.history(past), start=past[-1][-1]["procedure"] if k == "heir" else None) for k in V_KINDS}, past))


lives, V_KINDS = lambda s: json.loads(_lives(s)), ("recursive", "frozen", "drift", "learned", "carried", "misled", "heir")


def invent(d, gain=0.03, seed=0, better=("live", "live_nomem")):
    """Records of a campaign in which the evolved editor is better by ``gain``."""
    r = np.random.default_rng(seed)
    n = lambda m, k=8: (m + r.normal(0, 0.002, k)).round(5).tolist()
    who = lambda l: {k: [f"{k}{l}{c}" for c in range(3)] for k in ("rules", "models")}

    def cell(v, l, tag):
        e = {"rules_each": [{"unseen": n(v)} for _ in range(3)], "models_each": [{"tables": n(v), "mech": n(v)} for _ in range(3)]}
        e |= {k: {q: np.mean([x[q] for x in e[k + "_each"]], 0).round(5).tolist() for q in e[k + "_each"][0]} for k in ("rules", "models")}
        return e | {"who": who(l), "developed": {k: [f"{x}>{tag}" for x in y] for k, y in who(l).items()}}
    for l in V.LINEAGES:
        rows, before = [], f"i0-{l}"
        for g in V.GENS:
            row = {}
            for a in V.REC_ARMS:
                v = 0.8 * (1 - (gain * g if a in better and g > 1 else 0.0))
                row[a] = {**cell(v, l, f"{a}{g}"), "digest": f"{l}-{g}-{a}", "recipient": before, "edit": {"identity": a == "none", "steps": 96 if a != "none" else 0, "rules": f"{a}{g}"}}
            row["renamed0"] = copy.deepcopy(row["frozen0"])
            if g == 1:
                row["live"] = copy.deepcopy(row["frozen0"])
            before = row["live"]["digest"]
            rows.append(row)
        json.dump({"lineage": l, "cfg": {"M": 96}, "evaluator": f"e1:{l}", "I0": {"digest": f"i0-{l}"}, "R0": {"rules": [{"unseen": n(0.9)} for _ in range(3)], "models": [{"tables": n(0.9), "mech": n(0.9)} for _ in range(3)], "who": who(l)}, "gens": rows}, open(d / f"recursion_{l}.json", "w"))
    for s in V.SEEDS:
        for a, v in {"full": 0.7, "blind": 0.75, "notrial": 0.7, "chance": 0.7}.items():
            json.dump({"arm": a, "seed": s, "evaluator": f"e2:{s}", "curve": {"0": {"unseen": n(0.9)}, "960": {"unseen": n(v)}}}, open(d / f"researcher_{a}_{s}.json", "w"))
        json.dump({"seed": s, "evaluator": f"e2:{s}", "scores": {k: {"unseen": n(0.76)} for k in V.OPPONENTS}}, open(d / f"researcher_opponents_{s}.json", "w"))
    for s in V.INV_SEEDS:
        for a, v in {"full": -1.0, "random": -0.3, "nofailure": -0.4, "targetonly": -1.0, "shuffled": -0.3, "screen": -0.6}.items():
            json.dump({"arm": a, "seed": s, "trained": {k: {"log_ratio": [n(v, 64)] * 6, "counts": {"evaluated": 3000}, "problems": f"{k}{s}", "budget": 8} for k in ("newpairs", "deeper")}}, open(d / f"inventor_{a}_{s}.json", "w"))
    from swm2.investigation import ladder as L
    pool = [str(t) for t in L.short()]
    apart = [t for k, t in enumerate(pool) if not any(V.Y.alike(V.ast.literal_eval(t), V.ast.literal_eval(q), 0.9) for q in pool[:k])]      # behave differently: one cannot pass for another
    for s in V.LADDER_SEEDS:
        k = [apart[(4 * (s - 1001) + j) % len(apart)] for j in range(16)]
        W = [k[4 * g:4 * g + 4] for g in range(4)]
        st = lambda F, c, W=W: {"stages": [{"stage": g + 1, "found": f, "store": W[g][:f], "candidates": c} for g, f in enumerate(F)]}
        T = {"level 3": 1, "level 4": 1, "new 3": 1, "new 4": 1}
        e = lambda v, m=16: {t: {"gain": n(v, m)} for t in T if m == 16 or t[0] == "l"}
        json.dump({"made_by": "v1", "seed": s, "mechanisms": W, "flat_mechanisms": W, "lineages": {"recursive": st((4, 4, 4, 3), 1e6), "ancestor": st((4, 1, 0, 0), 2e6), "first": st((4, 4, 0, 0), 2e6), "unrelated": st((4, 0, 0, 0), 2e6)},
                   "flat": {"recursive": st((4, 0, 0, 0), 1e6), "ancestor": st((4, 0, 0, 0), 2e6)}, "exam": {"recursive": e(-2.5), "ancestor": e(0.3), "first": e(-0.8), "unrelated": e(0.4), "conventional": e(-0.3), "exhaustive": e(0.1, 8)},
                   "producers": {f"I{g} on level {h}": {"found": 4 if g >= h - 1 else 0, "store": W[h - 1] if g >= h - 1 else [], "candidates": 9 - g} for g in range(4) for h in (2, 3, 4)}}, open(d / f"climbing_{s}.json", "w"))
    for s in V.MOVE_SEEDS:
        e = lambda v: {str(z): {"gain": n(v, 192)} for z in (32, 64, 128)}
        json.dump({"made_by": "v1", "seed": s, "key": 2000 + s, "exam": {a: e(v) for a, v in {"none 0": 0.1, "none 150": 0.05, "others 150": -0.08, "others 1500": -0.12, "tables 1500": -0.12, "mixed": -0.1, "none 1500": -0.06, "misled 150": 0.04,
                   "others 0": -0.05, "conventional": -0.05, "scrambled": -0.01}.items()}}, open(d / f"crossing_run_{s}.json", "w"))
    for s in V.LADDER_SEEDS:
        L, early = lives(s)
        done = lambda q, L=L: P.START if q == "I0" else L[q.split()[0]][int(q.split()[1])]["procedure"]
        json.dump({"made_by": "v1", "seed": s, "earlier": early, "lineages": L, "exam": {q: {"procedure": done(q)} | {c: {"gain": n(v, m)} for c, m in V.SIZES.items()} for q, v in
                   {"I0": 0.0, "recursive 1": -0.5, "recursive 3": -1.0, "frozen 3": -0.4, "drift 3": 0.1, "learned 3": -1.3, "carried 1": -1.2, "misled 1": -0.4, "carried 3": -1.5, "heir 1": -0.9}.items()}}, open(d / f"procedures_{s}.json", "w"))
        B = {"right": {"fixed 0": -2.6, "null 0": -3, "tuned broad": -3, "trust broad": -3.2, "trust moved": -2.9}, "wrong": {"fixed 0": 0.6, "null 0": 0, "tuned broad": 0, "trust broad": -0.2, "trust moved": 0.4}, "none": {"fixed 0": 0.2, "null 0": 0}}
        json.dump({"made_by": "v1", "seed": s, "tools": {"right": [f"r{s}"], "wrong": [f"w{s}"], "none": []}, "arms": {f"{m} {r}": {c: {"gain": n(v, 16)} for c in V.DOUBT} for m, z in B.items() for r, v in z.items()}}, open(d / f"doubting_{s}.json", "w"))
    for s in V.CREDIT_SEEDS:
        for a, v in {"full7": (0.1, 0.1), "noclue7": (0.70, 0.71), "myopic7": (0.71, 0.71), "shuffled7": (1.3, 1.3), "noclue": (1.15, 1.15)}.items():
            t = {k: {"loss": q, "per_problem": n(q, 600)} for k, q in (("learned", v[0]), ("explorer", v[1]), ("myopic_exact", 0.7), ("fixed_peek", 0.7))}
            json.dump({"made_by": "v1", "arm": a, "seed": s, "train": {"rounds": 250}, "trained": t}, open(d / f"twins_{a}_{s}.json", "w"))
    fam = {"scratch": (-1.0, -1.0, -1.0, -1.1, -1.2, -1.4, -1.8), "average": (-1.4, -1.4, -1.4, -1.45, -1.5, -1.6, -1.8), "mixture": (-1.4, -1.55, -1.6, -1.65, -1.7, -1.75, -1.85), "one of each kind": (-1.2, -1.3, -1.35, -1.4, -1.5, -1.6, -1.8),
           "false lives": (-1.0, -1.1, -1.1, -1.2, -1.25, -1.4, -1.8), "usual kernels": (-1.3, -1.7, -1.8, -1.9, -2.0, -2.0, -2.0), "chosen kernel": (-1.7, -1.8, -1.85, -1.9), "alone": (-1.6,), "true": (-2.2,)}
    for s in V.FAM_SEEDS:
        for k in V.GUESS_DOMAINS:
            e = 0.05 * r.normal()
            json.dump({"made_by": "v1", "seed": s, "kind": k, "each": 48, "lives": 12, "seen": [0, 1, 2, 4, 8, 16, 64], "names": [f"{o} {i}" for o in (*V.GUESS_DOMAINS, "smooth") if o != k for i in range(12)],
                       "life": {"true": f"t{k}{s}", "false": f"f{k}{s}", "one of each": f"o{k}{s}"},
                       "exam": {a: {t: {n: np.round(fam[a][i] + e + 0.03 * r.normal() + 0.3 * r.normal(size=48), 4).tolist() for n in ("24", "48", "96")} for i, t in enumerate(T)} for a, T in V.FAM_ARMS.items()}}, open(d / f"families_{k}_{s}.json", "w"))
    much = np.concatenate([np.random.default_rng(17).uniform(0.2, 0.4, n) for n in V.TRY_AWAY.values()])
    for s in V.HEIR_SEEDS:
        level = {"random choice": (0.1, 0.1, 0.1), "frozen ancestor": (0.06, 0.06, 0.06), "descendant": (0.06, 0.04, 0.02), "equal ancestor": (0.06, 0.055, 0.05), "random experience": (0.06, 0.055, 0.05), "told": (0, 0, 0)}
        cut = np.cumsum([0, *V.TRY_AWAY.values()])
        json.dump({"made_by": "v1", "seed": s, "youth": f"y{s}", **V.HEIR_SET, "exam": {k: {"targets": n, "outcomes": k} for k, n in V.TRY_AWAY.items()},
                   "regret": {w: {str(g + 1): {k: np.round(much[cut[i]:cut[i + 1]] + v + 0.01 * r.normal(size=n) + 0.003 * r.normal(), 5).tolist() for i, (k, n) in enumerate(V.TRY_AWAY.items())} for g, v in enumerate(L)}
                              for w, L in level.items()}}, open(d / f"heirs_{s}.json", "w"))
    pairs = [(k, q) for k in V.SPEC_KINDS for q in (0, *V.SPEC_SALTS)]
    json.dump({**{f"{a[0]}.{a[1]} {b[0]}.{b[1]}": {"problems": 0, "sources": 3} for i, a in enumerate(pairs) for b in pairs[i + 1:]}, "within": {f"{k}.{q}": 0 for k, q in pairs},
               "content": {f"{k}.{q}": f"{k}{q}" for k, q in pairs}}, open(d / "spec_common.json", "w"))
    hard = {(k, q): np.random.default_rng([9, i, q]).normal(size=128) * 0.3 for i, k in enumerate(V.SPEC_KINDS) for q in V.SPEC_SALTS}
    near = lambda v, k, q: [round(float(x), 5) for x in v + hard[k, q] + 0.02 * r.normal(size=128)]
    unit = [f"source{i % 8}|{i % 3}" for i in range(128)]
    for who, seeds in (("flat", V.SPEC_SEEDS), ("blindflat", V.SPEC_BLIND)):
        for s in seeds:
            json.dump({"made_by": "v0", "seed": s, "steps": V.SPEC_STEPS, "planned": V.SPEC_STEPS, "init": None, "wrong": False, "cfg": {"core": "flat", "blind": who == "blindflat"}}, open(d / f"train_main.{who}.{s}.json", "w"))
            json.dump({"job": f"main.{who}.{s}", "seconds": 1700.0}, open(d / f"done_main.{who}.{s}.json", "w"))
            with open(d / "attempts.jsonl", "a") as log:
                log.write(json.dumps({"job": f"main.{who}.{s}", "at": "2026-12-28T02:00:00Z"}) + "\n" + "".join(json.dumps({"job": f"spec.main.{who}.{s}.{q}", "at": "2026-12-28T02:28:21Z"}) + "\n" for q in V.SPEC_SALTS))
            for q in V.SPEC_SALTS:
                v = 1.0 if who == "flat" else 1.05
                json.dump({"made_by": "v1", **{k: {"unit": unit, "content": f"{k}{q}", **{rows: {**{m: near(v - (0.1 if rows == "32" else 0) + e, k, q) for m, e in (("own_0", 0.02), ("own_4", 0), ("own_8", 0), ("own_16", 0.01))}, "own_4_cpu_s": 0.2}
                                                                                         for rows in ("8", "32")}} for k in V.SPEC_KINDS}}, open(d / f"spec_main.{who}.{s}_{q}.json", "w"))
    for o in ("mech", "tables"):
        for rows in ("8", "32"):
            json.dump({"members": [["forest", {}, 1.0]]}, open(d / f"crowd_{o}_{rows}.json", "w"))
    for k in V.SPEC_KINDS:
        for rows in ("8", "32"):
            for q in V.SPEC_SALTS:
                v = 1.0 if rows == "8" else 0.85
                json.dump({"made_by": "v1", "content": f"{k}{q}", **{c: near(v + 0.04, k, q) for c in V.SPEC_CONV}}, open(d / f"cmp_{k}_{rows}_{q}.json", "w"))
                json.dump({"made_by": "v1", "content": f"{k}{q}", "crowd": near(v, k, q), "chosen": mixture_digest([["forest", {}, 1.0]]), "cpu": 25.0}, open(d / f"cmp_crowd_{k}_{rows}_{q}.json", "w"))
    for s in V.BOUND_SEEDS:
        for a, v in {"bound7": 0.05, "full7": 0.7, "summed7": 0.71, "myopicbound7": 0.71, "shuffledbound7": 1.3, "nocluebound7": 0.705}.items():
            t = {k: {"loss": q, "per_problem": n(q, 600)} for k, q in (("learned", v), ("explorer", v), ("myopic_exact", 0.7), ("fixed_peek", 0.7))}
            json.dump({"made_by": "v1", "arm": a, "seed": s, "weights": f"{a}{s}", "params": 197796 if a == "full7" else 263000, "train": {"rounds": 250}, "trained": t}, open(d / f"twins_{a}_{s}.json", "w"))
    for s in V.FORMS_SEEDS:
        lv, e = lambda *v: dict(zip(V.FORMS_LEVELS, v)), lambda c: {f"{k} {z}": n(v, 24) for k, v in c.items() for z in (24, 48)}
        new = lambda v: {"new 2": v, "new 3": v}
        X = {a: e(lv(*v) | new(w)) for a, (*v, w) in {"build": (-2.9, -2.8, -2.7, -1.5), "fresh": (-2.8, -2.4, -1.9, -1.2), "parts": (-1.6, -1.6, -1.1, -0.7), "keep": (-2.8, 0.1, 0.1, 0.1), "foreign": (-2.5, 0.2, 0.2, 0.3), "surface": (-1.6, 0.1, 0.1, 0.1),
                                                      "conventional": (-1.3, 0.0, 0.0, 0.0), "network": (-0.3, 0.0, 0.0, 0.0), "flat": (-2.5, -0.4, 0.2, 0.0), "true": (-2.9, -2.9, -2.9, -2.9)}.items()}
        X |= {"day 0": e(lv(-2.8, 0.1, 0.1)), "day 1": e(lv(-2.9, -2.7, 0.0)), "day 2": e(lv(-2.9, -2.8, -2.7)), "day 3": e(lv(-2.9, -2.8, -2.7))}
        far = {f"{w}, level {g}, {z} tasks": {"gain": n(v[g - 1], 24)} for w, v in {"nothing": (-2.5, 0.1, 0.1), "day 0": (-2.5, -1.4, 0.1), "day 1": (-2.5, -1.8, -1.5), "last": (-2.5, -2.0, -1.8), "foreign": (-2.4, 0.1, 0.2)}.items()
               for g in (1, 2, 3) for z in (8, 16)}
        far["last, level 3, 16 tasks"]["cpu_s"], far["again, level 3, 16 tasks"] = 50.0, {"gain": n(-1.85, 24), "cpu_s": 700.0}
        life = {"build": [{"explained_by_kind": {"-2": 0, "-1": 0, "0": 0}, "programs": 4 + q} for q in range(4)], "keep": [{"programs": 4}] * 4}
        head = lambda flat, X: {"made_by": "v1", "seed": s, "flat": flat, "count": 36, "tasks": 140, "lives": life, "exam": X, "memories": {a: f"{'build' if a == 'day 3' else a}{s}{flat}" for a in X if a not in ("true", "surface", "conventional", "network", "flat", "parts")}}
        json.dump(head(False, X) | {"further": far}, open(d / f"forming_pool_{s}.json", "w"))
        json.dump(head(True, {a: e(lv(-2.6, 0.0, 0.0)) for a in ("build", "keep", "true", *[f"day {q}" for q in range(4)])}), open(d / f"forming_pool_flat_{s}.json", "w"))
    for s in V.BUY_SEEDS:
        for a, v in {"full": -0.055, "myopic": -0.035, "shuffled": -0.03}.items():
            e = {p: {w: {"per_problem": [round(q + 0.03 * r.normal(), 5) for _ in range(192)]} for w, q in (("learned", v), ("best_plan", -0.06), ("buy3_blind", -0.035), ("looker", -0.025))} for p in V.BUY_PARTS}
            json.dump({"made_by": "v1", "arm": a, "seed": s, "weights": f"{a}{s}", "train": {"rounds": 200, "branches": 9000}, "exam_salt": 1, "rounds": 200, "plan": [6, 1, 1, 0.0], "plans": {"(6, 1, 1, 0.0)": -0.07} | {f"({q}, 0, 0)": -0.01 for q in range(67)}, "eval": e, "inputs": {p: "d" + p for p in ("train", *V.BUY_PARTS)}, "sources": {p: [f"t{i % 12}" for i in range(192)] for p in V.BUY_PARTS}}, open(d / f"buy_{a}_confirm_{s}.json", "w"))
    for s in V.GUESS_SEEDS:
        for i, dom in enumerate((*V.GUESS_DOMAINS, "smooth")):
            e = lambda v: {z: [round(q + 0.05 * r.normal(), 4) for _ in range(48)] for z, q in (("24", v + 0.5), ("48", v), ("96", v - 0.5))}
            arms = {"given": -1.2, "alone": -1.7, "chosen": -1.6, "learned 8": -1.4, "learned 32": -1.7, "learned 128": -2.0, "both": -2.2, "other": -1.1, "broad": -1.4, "exchanged": -1.2, "true": -2.4} if dom != "smooth" else {
                "given": -1.7, "alone": -1.6, "chosen": -1.72, "learned 8": -1.7, "learned 32": -1.7, "learned 128": -1.71, "both": -1.7, "other": -1.3, "broad": -1.6, "exchanged": -1.7, "true": -1.8}
            deep = {"generation 1": -1.5, "generation 2": -1.7, "generation 3": -1.71, "generation 4": -1.71, "longer": -1.5, "half": -1.6, "stranger": -1.55, "told": -1.72}
            for tag, A, z in (("", arms, (128, 48)), *([("thin_", deep, (512, 16))] if dom != "smooth" else [])):
                json.dump({"made_by": "v1", "seed": s, "domain": dom, "each": 48, "amount": z[0], "rows": z[1], "exam": {a: e(v) for a, v in A.items()}, "guesses": {a: f"{a}{s}{dom}" for a in A}}, open(d / f"priors_{tag}{dom}_{s}.json", "w"))
    for s in V.GROW_SEEDS:
        for dom in V.GUESS_DOMAINS:
            have = {"given": (2, -0.4), "second": (7, -1.6), "chosen": (5, -1.2), "other": (1, -0.3), "exchanged": (2, -0.4)}
            json.dump({"made_by": "v1", "seed": s, "domain": dom, "rows": 32, "youth": 256, "days": 5, "exam_true": [s, dom], "arms": {a: {
                "evenings": [{"found": np.array([0.95] * (n + int(r.integers(2))) + [0.3] * 12)[:12].reshape(3, 4).tolist()}], "guess": "given" if a == "given" else f"{a}{s}{dom}",
                "exam": {c: [round(v + 0.05 * r.normal(), 4) for _ in range(24)] for c in V.GROW_EXAM}} for a, (n, v) in have.items()}}, open(d / f"growing_{dom}_{s}.json", "w"))
    for s in V.TRY_SEEDS:
        level = {"own": 0.15, "own small": 0.25, "random": 0.3, "frozen": 0.2, "exchanged": 0.7, "own, adapting": 0.1, "elimination": 0.14, "everything": 0.08} | {a: 0.5 + 0.1 * i for i, a in enumerate(V.TRY_NONE)}
        json.dump({"made_by": "v1", "seed": s, "youth": f"y{s}", "exam_seed": 2000, "exam": {k: {"targets": m, "outcomes": k} for k, m in V.TRY_AWAY.items()}, "trainings": V.TRY_ARMS,
                   "plans": {a: [i, s] for i, a in enumerate(level) if a not in ("own, adapting", V.TRY_NONE[0], V.TRY_NONE[2])},
                   "arms": {a: {k: {q: [round(abs(v + 0.02 * r.normal()), 4) for _ in range(m)] for q in V.TRY_MARKS} for k, m in V.TRY_AWAY.items()} for a, v in level.items()}}, open(d / f"tryouts_{s}.json", "w"))
    for x in [q.stem for q in d.iterdir() if q.name.startswith(("buy_", "forming_pool_"))]:
        sign(d, x)
    for s in V.JUDGE_SEEDS:
        e = lambda v: {c: {"gain": n(v, 48)} for c in V.FEW}
        for a, v in {"all": -0.8, "wrong": -0.4, "summary": -0.7}.items():
            json.dump({"made_by": "v1", "arm": a, "seed": s, "key": 1000 + s, "steps": 1000, "exam": e(v)}, open(d / f"building_second_{a}_{s}.json", "w"))
        json.dump({"made_by": "v1", "key": 1000 + s, "arms": {a: {"exam": e(v)} for a, v in {"two-step loo": -0.5, "best of 32": -1.5}.items()}}, open(d / f"building_strong_{1000 + s}.json", "w"))
    for s in V.MEM_SEEDS:
        W = {"learned": -2.2, "learned ahead": -2.5, "none": -0.1, "direct": -0.8, "direct ahead": -2.45, "random": -0.1, "random ahead": -0.2, "unrelated": -0.1, "unrelated ahead": -0.2, "nearest": -1.0, "together": -1.2, "network": -0.3}
        k = lambda v, m=24: [round(v + 0.2 * r.normal(), 4) for _ in range(m)]
        cell = lambda a, v: {"gain": k(v, 16 if a == "direct ahead" else 24), "truth": [[0, 1]] * (16 if a == "direct ahead" else 24), "candidates": 14e6 * 16 if a == "direct ahead" else 3e5 * 24}
        json.dump({"made_by": "v1", "seed": s, "mechanisms": [f"m{s}"], "experience": {"candidates": 7e5}, "arms": {a: {t: cell(a, v) for t in (*V.SUMS, *V.FEWROWS, *V.NEST)} for a, v in W.items()},
                   "without": {f"{q} sum2": {"needs": k(1.5, 9), "needs_not": k(0.0, 15)} for q in range(3)},
                   "curve": {c: {"support": u, **{t: k(v) for t in ("sum2 48", "nest2 48")}} for c, u, v in (("4", 1, -0.8), ("32", 2, -2.4))}}, open(d / f"remembering_{s}.json", "w"))


@pytest.fixture
def runs(tmp_path):
    if os.environ.get("AGENTRS_REAL_RECORDS"):
        for f in os.listdir(V.RUNS):
            if f.startswith(("recursion_", "researcher_", "inventor_", "remembering_", "building_", "twins_", "climbing_", "doubting_", "outcomes_")):
                shutil.copy(os.path.join(V.RUNS, f), tmp_path / f)
    else:
        invent(tmp_path)
    return tmp_path


def sign(runs, name, **kw):
    """An honest replay of this record, unless ``kw`` says otherwise."""
    d = json.load(open(runs / f"{name}.json"))
    json.dump({"record": V.digest_of(str(runs), name), "agree": True, "arms": {a: {} for a in d.get("memories", ())}} | kw, open(runs / f"replay_{name}.json", "w"))


def change(runs, f, name="recursion_2"):
    d = json.load(open(runs / f"{name}.json"))
    f(d)
    json.dump(d, open(runs / f"{name}.json", "w"))
    if (runs / f"replay_{name}.json").exists():
        sign(runs, name)
    return V.status(str(runs))


def test_untouched_records_are_valid(runs):
    s = V.status(str(runs))
    assert all(v["execution"] == "VALID" for k, v in s.items() if not k.startswith("own edits: ")), s      # their records are made in a test of their own
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        assert s[REC]["result"] == "SUPPORTED" and s["research loop: separate trials pay for themselves"]["result"] == "UNSUPPORTED"


def test_deleting_autonomous_results_while_keeping_controls(runs):
    s = change(runs, lambda d: [g.pop("live") for g in d["gens"]])
    assert s[REC]["execution"] == "NOT_TESTED" and s[REC]["result"] is None


def test_memory_alone_earns_the_editor_nothing(tmp_path):
    invent(tmp_path, better=("live", "frozen0_mem"))
    s = V.status(str(tmp_path))
    assert s[REC]["result"] == "SUPPORTED" and s[EDITOR]["execution"] == "VALID" and s[EDITOR]["result"] != "SUPPORTED"


def test_editor_credit_needs_an_effect_on_the_recipients(runs):
    """R000006/F17 (replaces the comparison of logged actions of F15): a masked edit is a valid null and earns nothing."""
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        assert V.status(str(runs))[EDITOR]["result"] == "SUPPORTED"

    def masked(d):                                                                           # other logged actions, the same recipients come out
        for row in d["gens"][1:]:
            for a, b in (("live_nomem", "frozen0"), ("live", "frozen0_mem")):
                for k in ("developed", "rules", "models", "rules_each", "models_each"):
                    row[a][k] = copy.deepcopy(row[b][k])
    for l in V.LINEAGES:
        s = change(runs, masked, f"recursion_{l}")
    assert s[EDITOR]["execution"] == "VALID" and s[EDITOR]["result"] == "UNSUPPORTED" and s[EDITOR]["numbers"]["mean"] == 0 and s[EDITOR]["numbers"]["without_effect"]


def test_averages_cannot_differ_from_their_recipients(runs):
    """The reviewer's fixture: every recipient at the same loss, only the stored averages of the live editor improved."""
    def lift(d):
        for row in d["gens"][1:]:
            for a in ("live", "live_nomem"):
                for k, q in (("rules", "unseen"), ("models", "tables"), ("models", "mech")):
                    row[a][k][q] = [round(0.98 * x, 5) for x in row[a][k][q]]
    s = change(runs, lift)
    assert s[EDITOR]["execution"] == s[REC]["execution"] == "CONTAMINATED"


def test_swapped_or_unidentified_recipients_are_rejected(runs):
    def swap(d):
        w = d["gens"][1]["live"]["who"]["rules"]
        w[0], w[1] = w[1], w[0]
    assert change(runs, swap)[REC]["execution"] == "CONTAMINATED"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        invent(runs)
    assert change(runs, lambda d: d["gens"][1]["live"].pop("developed"))[EDITOR]["execution"] == "NOT_TESTED"


def test_inventor_comparison_is_exactly_the_registered_one(runs):
    """R000006/F18: one evaluation more than the inventor, a copied problem bank, shortened rows; complete pairs reproduce the direct mean."""
    k = "invention: beats random programs at equal evaluations"
    S = V.status(str(runs))[k]
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        f = lambda a, s: json.load(open(runs / f"inventor_{a}_{s}.json"))["trained"]
        d = [np.mean([np.mean(f("random", s)[q]["log_ratio"][-1]) - np.mean(f("full", s)[q]["log_ratio"][-1]) for q in ("newpairs", "deeper")]) for s in V.INV_SEEDS]
        assert abs(S["numbers"]["mean"] - np.mean(d)) < 1e-4

    def again(name, f):
        old = open(runs / f"{name}.json").read()
        r = change(runs, f, name)[k]["execution"]
        open(runs / f"{name}.json", "w").write(old)
        return r
    n = json.load(open(runs / "inventor_full_2.json"))["trained"]["deeper"]["counts"]["evaluated"]
    assert again("inventor_random_2", lambda d: d["trained"]["deeper"]["counts"].update(evaluated=n + 1)) == "CONTAMINATED"
    assert again("inventor_random_2", lambda d: d["trained"]["deeper"]["counts"].update(evaluated=int(0.94 * n))) == "CONTAMINATED"
    assert again("inventor_random_2", lambda d: d["trained"]["deeper"]["log_ratio"].__setitem__(-1, d["trained"]["deeper"]["log_ratio"][-1][:60])) == "CONTAMINATED"
    assert again("inventor_random_2", lambda d: d["trained"]["deeper"].update(budget=16)) == "CONTAMINATED"
    bank = json.load(open(runs / "inventor_full_1.json"))["trained"]["deeper"]["problems"]
    for a in ("full", "random"):
        s = change(runs, lambda d: d["trained"]["deeper"].update(problems=bank), f"inventor_{a}_2")
    assert s[k]["execution"] == "CONTAMINATED"


def test_a_changed_model_score_of_the_renamed_editor(runs):
    s = change(runs, lambda d: d["gens"][1]["renamed0"]["models"]["mech"].__setitem__(0, 0.123))
    assert s[REC]["execution"] == s[EDITOR]["execution"] == "CONTAMINATED"


def test_deleting_the_frozen_ancestor(runs):
    assert change(runs, lambda d: d["gens"][2].pop("frozen0"))[REC]["execution"] == "NOT_TESTED"


def test_invention_claims_can_be_broken(runs):
    k, t = "invention: failure information is needed", "invention: seeing where the program fails helps"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        s = V.status(str(runs))
        assert s[k]["result"] == "SUPPORTED" and s[t]["result"] == "UNSUPPORTED"
    assert change(runs, lambda d: [x["counts"].update(evaluated=30 * x["counts"]["evaluated"]) for x in d["trained"].values()], "inventor_full_2")[k]["execution"] == "CONTAMINATED"        # a larger search budget
    assert change(runs, lambda d: d["trained"]["deeper"].update(problems="other"), "inventor_nofailure_3")[k]["execution"] == "CONTAMINATED"
    assert change(runs, lambda d: d["trained"].pop("deeper"), "inventor_full_1")[k]["execution"] == "NOT_TESTED"
    os.remove(runs / "inventor_nofailure_1.json")
    assert V.status(str(runs))[k]["execution"] == "NOT_TESTED"


def test_deleting_a_whole_lineage_or_generation(runs):
    assert change(runs, lambda d: d["gens"].pop())[REC]["execution"] == "NOT_TESTED"
    os.remove(runs / "recursion_4.json")
    assert V.status(str(runs))[REC]["execution"] == "NOT_TESTED"


def test_another_evaluator(runs):
    assert change(runs, lambda d: d.update(evaluator="other:" + d["evaluator"].split(":")[1]))[REC]["execution"] == "CONTAMINATED"
    assert change(runs, lambda d: d.update(evaluator="e1:0" if d["lineage"] else "e1:1"))[REC]["execution"] == "CONTAMINATED"      # judged on the targets of another lineage
    assert change(runs, lambda d: d.update(evaluator="other:1"), "researcher_full_1")[FULL]["execution"] == "CONTAMINATED"


def test_researcher_seeds_must_have_targets_of_their_own_and_all_opponents(runs):
    s = change(runs, lambda d: d["scores"].pop("tuned_per_problem"), "researcher_opponents_3")
    assert s[FULL]["execution"] == "NOT_TESTED"
    for a in ("full", "blind"):
        s = change(runs, lambda d: d.update(evaluator=json.load(open(runs / "researcher_full_2.json"))["evaluator"]), f"researcher_{a}_1")
    assert s["research loop: observation is needed"]["execution"] == "CONTAMINATED"


def test_unchanged_parent_in_place_of_the_artifact(runs):
    def f(d):
        c = d["gens"][1]["live"]
        c["digest"] = c["recipient"]
    assert change(runs, f)[REC]["execution"] == "CONTAMINATED"


def test_removed_target_results(runs):
    assert change(runs, lambda d: d["gens"][1]["live"].pop("models"))[REC]["execution"] == "NOT_TESTED"
    assert change(runs, lambda d: d["curve"].clear(), "researcher_full_1")[FULL]["execution"] == "NOT_TESTED"


def test_recipient_swapped_budget_changed_or_name_matters(runs):
    keep = open(runs / "recursion_2.json").read()
    for f in (lambda d: d["gens"][1]["frozen0"].update(recipient="x"), lambda d: d["gens"][1]["live"]["edit"].update(steps=960), lambda d: d["gens"][1]["renamed0"].update(digest="x"),
              lambda d: d.update(lineage=3)):
        assert change(runs, f)[REC]["execution"] == "CONTAMINATED"
        open(runs / "recursion_2.json", "w").write(keep)


def test_valid_null_passes_execution_and_is_not_supported(tmp_path):
    invent(tmp_path, gain=0.0)
    s = V.status(str(tmp_path))[REC]
    assert s["execution"] == "VALID" and s["result"] in ("UNSUPPORTED", "INCONCLUSIVE")


def test_controls_alone_support_nothing(tmp_path):
    invent(tmp_path)
    for l in V.LINEAGES:
        change(tmp_path, lambda d: [[g.pop(a) for a in ("live", "live_nomem")] for g in d["gens"]], f"recursion_{l}")
    s = V.status(str(tmp_path))
    assert s[REC]["result"] is None and s["recursion: descendants improve over generations"]["result"] is None


def test_memory_claims_reject_other_problems_missing_arms_and_memories_that_do_nothing(runs):
    k, one, c = "memory: nested, better than every search without memory", f"remembering_{V.MEM_SEEDS[3]}", "memory: nested, as good as the exhaustive pair search with fewer computations"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        S = V.status(str(runs))
        assert S[k]["result"] == "UNSUPPORTED" and S[c]["result"] == "SUPPORTED" and S["memory: sums of mechanisms from few rows"]["result"] == "SUPPORTED"      # equal quality is not better quality
    assert change(runs, lambda d: d["arms"]["direct"]["nest2 48"].update(truth=[[2, 3]] * 24), one)[k]["execution"] == "CONTAMINATED"
    invent(runs)
    assert change(runs, lambda d: d["arms"]["direct"]["nest2 48"].pop("truth"), one)[k]["execution"] == "CONTAMINATED"          # not saying is not agreeing
    invent(runs)
    assert change(runs, lambda d: d.update(made_by="v0"), one)[k]["execution"] == "CONTAMINATED"                 # an obsolete development record under a registered name
    invent(runs)
    S = change(runs, lambda d: d.update(mechanisms=[f"m{V.MEM_SEEDS[0]}"]), one)                                 # one world under two numbers
    assert {S[n]["execution"] for n in S if n.startswith("memory: ")} == {"CONTAMINATED"}
    invent(runs)
    S = change(runs, lambda d: d.update(seed=7), one)
    assert {S[n]["execution"] for n in S if n.startswith("memory: ")} == {"CONTAMINATED"}
    invent(runs)
    assert change(runs, lambda d: d["arms"].pop("direct"), one)[k]["execution"] == "NOT_TESTED"
    invent(runs)
    assert change(runs, lambda d: d["arms"]["learned ahead"]["nest2 48"]["gain"].pop(), one)[k]["execution"] != "VALID"
    invent(runs)
    for s in V.MEM_SEEDS:                                                                    # a memory that is never used: the same results as without it; ONE stored computation is not needed; four times the candidates
        S = change(runs, lambda d: (d["arms"].update({"learned ahead": d["arms"]["none"], "learned": d["arms"]["none"]}), d["without"]["0 sum2"].update(needs=d["without"]["0 sum2"]["needs_not"][:9]), d["curve"]["32"].update({t: d["curve"]["4"][t] for t in ("sum2 48", "nest2 48")})), f"remembering_{s}")
    assert S["memory: each stored computation is needed"]["result"] == S["memory: experience accumulates"]["result"] == S["memory: sums need selection and combination"]["result"] == S[c]["result"] == "UNSUPPORTED"
    invent(runs)
    for s in V.MEM_SEEDS:
        S = change(runs, lambda d: d["experience"].update(candidates=24 * 14e6), f"remembering_{s}")             # the cost of the experience counts
    assert S[c]["result"] == "UNSUPPORTED"


def test_judge_claims_reject_shared_examinations_other_budgets_and_a_judge_that_learned_nothing(runs):
    k = "judging computations: learned judge beats tuned greedy search"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        assert V.status(str(runs))[k]["result"] == "SUPPORTED"
    assert change(runs, lambda d: d.update(steps=3000), "building_second_wrong_2")["judging computations: needs true outcomes"]["execution"] == "CONTAMINATED"
    assert change(runs, lambda d: d.update(key=1001), "building_second_all_2")[k]["execution"] == "CONTAMINATED"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        invent(runs)
        for s in V.JUDGE_SEEDS:                                                              # the development examinations 0 to 5 under registered names
            change(runs, lambda d: d.update(key=s - 1), f"building_second_all_{s}")
            S = change(runs, lambda d: d.update(key=s - 1), f"building_second_wrong_{s}")
        assert S["judging computations: needs true outcomes"]["execution"] == "CONTAMINATED"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        invent(runs)
    for s in V.JUDGE_SEEDS:
        c = json.load(open(runs / f"building_strong_{1000 + s}.json"))["arms"]["two-step loo"]["exam"]
        S = change(runs, lambda d: d.update(exam=c, key=1000 + s), f"building_second_all_{s}")
    assert S[k]["result"] == "UNSUPPORTED"


def test_delayed_value_claims_refuse_a_gambler_a_short_run_and_a_mixed_record(runs):
    k = "delayed value: "
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        S = V.status(str(runs))
        assert all(S[n]["result"] == "SUPPORTED" for n in S if n.startswith(k))
    S = change(runs, lambda d: d["train"].update(rounds=120), f"twins_full{V.RULE}_2")
    assert S[k + "learned plan beats the best one-step plan"]["execution"] == "CONTAMINATED"
    invent(runs)
    assert change(runs, lambda d: d.update(arm="full5"), f"twins_full{V.RULE}_2")[k + "needs complete returns"]["execution"] == "CONTAMINATED"
    invent(runs)
    copy = json.load(open(runs / f"twins_full{V.RULE}_1.json"))["trained"]
    assert change(runs, lambda d: d.update(trained=copy), f"twins_full{V.RULE}_2")[k + "needs complete returns"]["execution"] == "CONTAMINATED"      # R000007: one run counted twice
    invent(runs)
    for s in V.CREDIT_SEEDS:                                                                 # a learner that bets
        bet = json.load(open(runs / f"twins_noclue_{s}.json"))["trained"]["learned"]
        S = change(runs, lambda d: d["trained"].update(learned=bet), f"twins_noclue{V.RULE}_{s}")
    assert S[k + "does not gamble when the sign is missing"]["result"] == "UNSUPPORTED" and S[k + "one head for exploring and deciding gambles"]["result"] == "UNSUPPORTED"


@pytest.mark.skipif(bool(os.environ.get("AGENTRS_REAL_RECORDS")), reason="invented records")
def test_claims_on_own_operations_catch_learners_that_only_seem_to_build(runs):
    k = "own operations: "
    S = V.status(str(runs))
    assert all(S[n]["result"] == "SUPPORTED" for n in S if n.startswith(k)), {n: S[n] for n in S if n.startswith(k)}
    text = {n: open(runs / n).read() for n in os.listdir(runs) if n.startswith(("forming_", "replay_forming_"))}
    names = [n for n in V.MANIFEST if n.startswith(k)]

    def after(f, flat=False, worlds=V.FORMS_SEEDS):
        """Verdicts after the same damage to the given worlds; the records are put back."""
        for s in worlds:
            p = runs / f"forming_pool_{'flat_' if flat else ''}{s}.json"
            d = json.load(open(p))
            f(d)
            json.dump(d, open(p, "w"))
            sign(runs, p.stem)
        out = {}
        for n in names:
            try:
                out[n[len(k):]] = V.MANIFEST[n](str(runs))[0]
            except (V.Missing, V.Contaminated) as e:
                out[n[len(k):]] = type(e).__name__
        for n, t in text.items():
            open(runs / n, "w").write(t)
        return out
    alike = lambda e: {c: [round(v + 1e-3, 4) for v in g] for c, g in e.items()}
    far = lambda d, a, b: d["further"].update({q.replace(b, a, 1): d["further"][q.replace(b, a, 1)] | {"gain": [round(v + 1e-3, 4) for v in g["gain"]]} for q, g in list(d["further"].items()) if q.startswith(b + ",")})
    lvl, day, learn, last = "later levels need them", "solves more every day", "each day opens functions the learner of the day before cannot learn", "later experience still improves how new functions are learned"
    r = after(lambda d: d["exam"].update(build=d["exam"]["keep"]), worlds=(1002,))           # one learner under two names
    assert r[lvl] == "Contaminated"
    r = after(lambda d: d["memories"].update(keep=d["memories"]["build"]), worlds=(1002,))   # one memory under two names, other results
    assert r[lvl] == "Contaminated"
    def idle(d):                                                                             # nothing to build with: the builder lives the life of ``keep``
        d["exam"].update(build=d["exam"]["keep"])
        d["lives"]["build"] = [{**x, "programs": 4} for x in d["lives"]["build"]]
        d["lives"]["keep"] = [{**x, "programs": 4} for x in d["lives"]["build"]]
    assert after(idle, flat=True, worlds=(1002,))["nothing to gain without reusable functions"] == "SUPPORTED"
    assert after(lambda d: (idle(d), d["lives"]["build"][-1].update(programs=5)), flat=True, worlds=(1002,))["nothing to gain without reusable functions"] == "Contaminated"
    r = after(lambda d: d["memories"].update({"day 3": "another"}), worlds=(1002,))          # the last evening must be the learner that was examined
    assert r[lvl] == "Contaminated"
    r = after(lambda d: d["exam"].update(build=alike(d["exam"]["keep"])))                    # keeps what it finds but never builds on it
    assert r[lvl] == r["serve combinations never practised"] == "UNSUPPORTED"
    r = after(lambda d: d["exam"].update({"day 2": alike(d["exam"]["day 1"])}))              # one improvement, then none: net gain is not repeated gain (R000010/F30)
    assert r[day] == "UNSUPPORTED" and r[lvl] == "SUPPORTED"

    def stops(d):                                                                            # a life that ends after its second day is judged, not excused
        d["lives"]["build"] = d["lives"]["build"][:2]
        [d["exam"].pop(q) for q in ("day 2", "day 3")]
    r = after(stops)
    assert r[day] == "UNSUPPORTED" and r[learn] == "SUPPORTED"
    r = after(lambda d: d["exam"].pop("day 1"), worlds=(1003,))
    assert r[day] == "Missing"
    r = after(lambda d: d["exam"].update(flat=alike(d["exam"]["build"])))                    # a rival that learns whole operations is as good
    assert r[lvl] == "UNSUPPORTED"
    r = after(lambda d: far(d, "last", "day 1"))                                             # the third day taught nothing about learning
    assert r[last] == "UNSUPPORTED" and r[learn] == "SUPPORTED"
    r = after(lambda d: d["exam"].update(parts=alike(d["exam"]["build"])))                   # a free surface on the stored quantities would do: features, not operations
    assert r["the operations matter, not only the stored quantities"] == "UNSUPPORTED"
    again = "learns on as well as by living through everything again, five times cheaper"
    r = after(lambda d: d["further"]["again, level 3, 16 tasks"].update(cpu_s=200.0))        # as good, but not cheaper
    assert r[again] == "UNSUPPORTED"
    r = after(lambda d: d["further"]["again, level 3, 16 tasks"].update(gain=[-2.5] * 24))   # cheaper, but worse
    assert r[again] == "UNSUPPORTED"
    r = after(lambda d: d["exam"].update(build={c: [v + 0.3 if "level 1" not in c else v for v in g] for c, g in d["exam"]["build"].items()}), flat=True)      # chance hits on tasks it cannot solve
    assert r["leaves tasks alone that it cannot solve"] == "UNSUPPORTED"
    r = after(lambda d: d["exam"].update({"day 0": {c: [v + 0.8 if "level 1" not in c else v for v in g] for c, g in d["exam"]["day 0"].items()},
                                          "day 1": {c: [v + 2.6 if "level 2" in c else v for v in g] for c, g in d["exam"]["day 1"].items()}}))      # the second day only repairs harm of the first
    assert r[day] == "UNSUPPORTED"
    r = after(lambda d: far(d, "day 1", "day 0"))                                            # knows more after the second day but does not learn better
    assert r[learn] == "UNSUPPORTED" and r[day] == "SUPPORTED"
    r = after(lambda d: d["exam"].update(keep={c: [v + 2 for v in g] for c, g in d["exam"]["keep"].items()}), flat=True)      # a gain where none is possible
    assert r["nothing to gain without reusable functions"] == "UNSUPPORTED"
    r = after(lambda d: d.update(flat=False), flat=True, worlds=(1001,))
    assert r["nothing to gain without reusable functions"] == "Contaminated"
    r = after(lambda d: d["further"].update({f"{w}, level 1, {z} tasks": {"gain": [0.0] * 24} for w in ("nothing", "last") for z in (8, 16)}))      # nobody learns anything: "no harm" is empty (V21)
    assert r["no harm where nothing earlier helps"] == "INCONCLUSIVE"
    r = after(lambda d: d["further"].update({f"{w}, level 1, 16 tasks": d["further"]["nothing, level 1, 16 tasks"] for w in ("day 0", "last")}))    # honest twins: a memory that neither helps nor hurts
    assert r["no harm where nothing earlier helps"] == "SUPPORTED"
    r = after(lambda d: d["lives"]["build"][-1].update(explained_by_kind={"-1": 8, "-2": 0, "0": 0}))      # explains every task that holds nothing; the exchanged ones must not hide it
    assert r["nothing is made of nothing"] == "UNSUPPORTED"
    for q in ("-2", "0"):                                                                    # also for exchanged answers and for functions that never come back
        r = after(lambda d: d["lives"]["build"][-1].update(explained_by_kind={"-1": 0, "-2": 0, "0": 0, q: 2}))
        assert r["nothing is made of nothing"] == "UNSUPPORTED"
    r = after(lambda d: (d["exam"].update(true=json.loads(text["forming_pool_1001.json"])["exam"]["true"])), worlds=(1002,))
    assert r[lvl] == "Contaminated"


@pytest.mark.skipif(bool(os.environ.get("AGENTRS_REAL_RECORDS")), reason="invented records")
def test_buying_claims_need_both_kinds_of_units_and_fresh_problems(runs):
    k = "buying information: "
    S = V.status(str(runs))
    first, plan = k + "later returns teach it to try first", k + "as good as the best fixed plan with trials"
    assert S[first]["result"] == S[k + "the outcomes must be true"]["result"] == S[k + "beats the two registered plans without trials"]["result"] == S[plan]["result"] == "SUPPORTED"
    assert S[k + "better than the best fixed plan with trials"]["result"] == "UNSUPPORTED"
    assert change(runs, lambda d: d.update(exam_salt=0), "buy_full_confirm_2")[first]["execution"] == "CONTAMINATED"
    invent(runs)
    assert change(runs, lambda d: d.update(rounds=600), "buy_myopic_confirm_2")[first]["execution"] == "CONTAMINATED"
    invent(runs)
    copy = json.load(open(runs / "buy_full_confirm_1.json"))["eval"]
    assert change(runs, lambda d: d.update(eval=copy), "buy_full_confirm_2")[plan]["execution"] == "CONTAMINATED"
    invent(runs)

    assert change(runs, lambda d: d.update(weights="full1"), "buy_full_confirm_2")[plan]["execution"] == "CONTAMINATED"
    assert change(runs, lambda d: d["plans"].update({"(3, 0, 0)": -0.09}), "buy_full_confirm_2")[plan]["execution"] == "CONTAMINATED"      # a weaker opponent than the search found (R000014/F42)
    invent(runs)
    assert change(runs, lambda d: d["train"].update(rounds=20), "buy_full_confirm_2")[plan]["execution"] == "CONTAMINATED"
    invent(runs)
    assert change(runs, lambda d: d["inputs"].update(train="changed"), "buy_full_confirm_2")[plan]["execution"] == "CONTAMINATED"
    invent(runs)

    def one(d):                                                                              # all of the lead comes from one of the 48 sources, the same in every seed
        for p in V.BUY_PARTS:
            x = d["eval"][p]["learned"]["per_problem"]
            d["eval"][p]["learned"]["per_problem"] = [round(-0.035 + 0.01 * v - (1.3 if i % 12 == 7 and p == "mech" else 0), 5) for i, v in enumerate(x)]
    for s in V.BUY_SEEDS:
        S = change(runs, one, f"buy_full_confirm_{s}")
    assert S[first]["result"] == "INCONCLUSIVE"
    invent(runs)
    for s in V.BUY_SEEDS:                                                                    # a policy clearly worse than the plan
        S = change(runs, lambda d: [d["eval"][p]["learned"].update(per_problem=[round(v + 0.03, 5) for v in d["eval"][p]["learned"]["per_problem"]]) for p in V.BUY_PARTS], f"buy_full_confirm_{s}")
    assert S[plan]["result"] == "UNSUPPORTED"


def test_improver_claims_refuse_cheap_ancestors_missing_stages_and_copied_generations(runs):
    k, one = "improvers: ", f"climbing_{V.LADDER_SEEDS[2]}"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        S = V.status(str(runs))
        assert [n for n in S if n.startswith(k) and S[n]["result"] != "SUPPORTED"] == []
    S = change(runs, lambda d: d["lineages"]["recursive"]["stages"].pop(), one)
    assert S[k + "descendants discover what the frozen ancestor cannot"]["execution"] == "CONTAMINATED"
    invent(runs)
    assert change(runs, lambda d: d["exam"].pop("exhaustive"), one)[k + "learners with the last tools beat all others on level 4"]["execution"] == "NOT_TESTED"
    invent(runs)
    S = change(runs, lambda d: d["lineages"]["recursive"]["stages"][3].update(found=4), one)                      # more discoveries stated than stored (R000008/F24)
    assert S[k + "descendants discover what the frozen ancestor cannot"]["execution"] == "CONTAMINATED"
    invent(runs)
    S = change(runs, lambda d: d["producers"]["I0 on level 2"].update(candidates=1), one)
    assert S[k + "every generation makes better tools from the same experience"]["execution"] == "CONTAMINATED"
    invent(runs)
    for s in V.LADDER_SEEDS:                                                                 # an ancestor that was given less to look at proves nothing
        S = change(runs, lambda d: [q.update(candidates=1e5) for q in d["lineages"]["ancestor"]["stages"]], f"climbing_{s}")
    assert S[k + "descendants discover what the frozen ancestor cannot"]["result"] == "UNSUPPORTED"
    invent(runs)
    for s in V.LADDER_SEEDS:                                                                 # generation 2 is a copy of generation 1; gains without reusable parts betray a leak
        S = change(runs, lambda d: (d["producers"].update({"I2 on level 3": d["producers"]["I1 on level 3"] | {"candidates": 7}}), d["flat"].update(recursive=d["lineages"]["recursive"])), f"climbing_{s}")
    assert S[k + "every generation makes better tools from the same experience"]["result"] == "UNSUPPORTED" and S[k + "nothing to gain without reusable parts"]["result"] == "UNSUPPORTED"


def test_replayed_improvers_must_be_those_of_the_record(runs):
    """The count of the improvers had been overwritten by that of the examination; the replay brings the right one (ledger V26)."""
    k, seed = "improvers: every generation makes better tools from the same experience", V.LADDER_SEEDS[2]
    old = json.load(open(runs / f"climbing_{seed}.json"))
    bad = json.loads(json.dumps(old))
    [q.update(candidates=100 + i) for i, q in enumerate(bad["producers"].values())]
    json.dump(bad, open(runs / f"climbing_{seed}.json", "w"))
    again = {"made_by": "v2", "seed": seed, "producers": {a: q | {"went on": 0, "gain": q.get("gain", [0.0])} for a, q in old["producers"].items()}}
    [q.update(gain=[0.0]) for q in bad["producers"].values()]
    json.dump(bad, open(runs / f"climbing_{seed}.json", "w"))
    p = runs / f"climbing_matched_{seed}.json"
    see = lambda f=lambda d: None: (d := json.loads(json.dumps(again)), f(d), json.dump(d, open(p, "w")), V.status(str(runs))[k])[-1]
    assert V.status(str(runs))[k]["execution"] == "CONTAMINATED"
    assert see()["result"] == "SUPPORTED"
    assert see(lambda d: d["producers"]["I0 on level 2"].update(store=old["producers"]["I3 on level 2"]["store"], found=4))["execution"] == "CONTAMINATED"      # other discoveries than in the record
    assert see(lambda d: d["producers"]["I0 on level 2"].update(candidates=1))["execution"] == "CONTAMINATED"      # still less computation than its successor
    assert see(lambda d: d["producers"].pop("I0 on level 2"))["execution"] == "CONTAMINATED"
    p.unlink()


def test_claims_on_own_edits_catch_false_memories_and_cheap_rivals(runs):
    k = "own edits: "
    from swm2.investigation import procedure as P
    m = {"I0": 0.0, "learned 1": -0.6, "learned 2": -1.0, "learned 3": -1.4, "recursive 3": -1.0, "fooled 3": -1.0, "frozen 3": -0.7, "drift 3": 0.1}
    r = np.random.default_rng(3)
    for s in V.OWN_SEEDS:
        def score(q, w, s=s):
            return float(np.abs(P.where(q) - 0.6).sum() + 0.01 * w % 1), 1000
        L = {a: P.generations(a, s, live=score, match=[7000] * 3 if a in ("frozen", "drift") else None) for a in ("recursive", "learned", "fooled", "frozen", "drift")}
        L = json.loads(json.dumps(L))
        at = lambda q, L=L: P.START if q == "I0" else L[q.split()[0]][int(q.split()[1])]["procedure"]
        json.dump({"made_by": "v1", "seed": s, "copies": 6, "lineages": L, "exam": {q: {"procedure": at(q)} | {c: {"gain": np.round(r.normal(v + 0.05 * r.normal(), 0.1, 48), 4).tolist()} for c in V.HOME} for q, v in m.items()}},
                  open(runs / f"outcomes_{s}.json", "w"))
    names = [q for q in V.MANIFEST if q.startswith(k)]
    S = V.status(str(runs))
    assert len(names) == 5 and all(S[q]["result"] == "SUPPORTED" for q in names), {q: S[q] for q in names}
    text = {s: open(runs / f"outcomes_{s}.json").read() for s in V.OWN_SEEDS}

    def after(f, seeds=V.OWN_SEEDS):
        for s in seeds:
            d = json.loads(text[s])
            f(d)
            json.dump(d, open(runs / f"outcomes_{s}.json", "w"))
        S = V.status(str(runs))
        for s in seeds:
            open(runs / f"outcomes_{s}.json", "w").write(text[s])
        return {q[len(k):]: S[q]["result"] or S[q]["execution"] for q in names}
    learn, true, gen, pick = "learning from their outcomes beats blind edits", "the outcomes must be true", "every generation improves on the one before", "choosing by results matters"
    near = lambda d, a, b: d["exam"][a].update({c: {"gain": [round(v + 1e-3, 4) for v in d["exam"][b][c]["gain"]]} for c in V.HOME})
    assert after(lambda d: near(d, "learned 3", "recursive 3"))[learn] == "UNSUPPORTED"
    assert after(lambda d: near(d, "fooled 3", "learned 3"))[true] == "UNSUPPORTED"          # false outcomes would do as well
    a = after(lambda d: near(d, "learned 2", "learned 1"))                                   # one large step does not make every step (R000010/F30)
    assert a[gen] == "UNSUPPORTED" and a[learn] == "SUPPORTED"
    assert after(lambda d: [q.update(candidates=100) for q in d["lineages"]["drift"][1:]])[pick] == "CONTAMINATED"      # a rival with less computation
    assert after(lambda d: [q.update(candidates=100) for q in d["lineages"]["recursive"][1:]])[learn] == "INCONCLUSIVE"
    assert after(lambda d: d["exam"]["learned 3"].update(procedure=P.START), V.OWN_SEEDS[:1])[learn] == "CONTAMINATED"
    assert after(lambda d: (d.clear(), d.update(json.loads(text[2002]) | {"seed": 2003})), (2003,))[learn] == "CONTAMINATED"      # one lineage twice


def test_transfer_claims_need_own_examinations_and_see_an_untrained_twin(runs):
    k, one = "transfer: ", f"crossing_run_{V.MOVE_SEEDS[1]}"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        S = V.status(str(runs))
        assert [x for x in S if x.startswith(k) and S[x]["result"] != "SUPPORTED"] == []
    S = change(runs, lambda d: d.update(key=2001), one)                                       # examined on the tables of another seed
    assert S[k + "the lessons must be true"]["execution"] == "CONTAMINATED"
    invent(runs)
    for s in V.MOVE_SEEDS:
        S = change(runs, lambda d: d["exam"].update({"others 150": d["exam"]["none 150"], "others 1500": d["exam"]["none 0"]}), f"crossing_run_{s}")
    assert S[k + "practice in other domains helps before short practice on tables"]["result"] == "UNSUPPORTED"
    assert S[k + "it is worth as much as equally long practice on tables"]["result"] == "UNSUPPORTED"
    invent(runs)
    for s in V.MOVE_SEEDS:                                                                   # first practice of any kind no longer matters: equality with it says nothing
        S = change(runs, lambda d: d["exam"].update({"none 1500": d["exam"]["tables 1500"]}), f"crossing_run_{s}")
    z = S[k + "it is worth as much as equally long practice on tables"]
    assert z["result"] == "INCONCLUSIVE" and "sensitivity" in z["numbers"]["why"]


def test_self_editing_claims_rebuild_the_chain_and_count_the_rivals_computation(runs):
    k, one = "self-editing: ", f"procedures_{V.LADDER_SEEDS[3]}"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        S = V.status(str(runs))
        assert [x for x in S if x.startswith(k) and S[x]["result"] != "SUPPORTED"] == []
    beats = k + "accumulating edits beats as many edits of the ancestor"
    S = change(runs, lambda d: d["lineages"]["recursive"][2]["procedure"].update(turns=9), one)                   # a survivor nobody chose
    assert S[beats]["execution"] == "CONTAMINATED"
    invent(runs)
    S = change(runs, lambda d: d["exam"]["recursive 3"].update(procedure=d["exam"]["recursive 1"]["procedure"]), one)      # another procedure was examined
    assert S[beats]["execution"] == "CONTAMINATED"
    invent(runs)

    def copied(d):                                                                           # the frozen rival is a lineage that edited its own descendants
        q = dict(d["lineages"]["frozen"][0]["procedure"])
        for g, k in enumerate(("turns", "tools", "excess", "worth")[:3]):
            q = {**q, k: q[k] + 1}
            d["lineages"]["frozen"][g + 1].update(procedure=dict(q), tried=[{}, {k: q[k]}])
        d["lineages"]["frozen"][3]["tried"] = [{}, {"excess": 1.05, "worth": 0.5}]
        d["lineages"]["frozen"][3]["procedure"] = {**q, "worth": 0.5}
        d["exam"]["frozen 3"]["procedure"] = {**q, "worth": 0.5}
    S = change(runs, copied, one)
    assert S[beats]["execution"] == "CONTAMINATED"
    invent(runs)

    def worse(d):                                                                            # a rival that keeps the worst copy
        a, b = d["lineages"]["frozen"][1:3]
        k = int(np.argmax(b["scores"]))
        b.update(chosen=k, procedure={**a["procedure"], **b["tried"][k]})
    S = change(runs, worse, one)
    assert S[beats]["execution"] == "CONTAMINATED"
    invent(runs)
    for s in V.LADDER_SEEDS:
        S = change(runs, lambda d: [q.update(candidates=q["candidates"] // 2) for q in d["lineages"]["frozen"]], f"procedures_{s}")
    assert S[beats]["result"] == "INCONCLUSIVE" and "computation" in S[beats]["numbers"]["why"] and max(S[beats]["numbers"]["computation_of_rival"]) < 0.8      # stops the claim, does not refute it
    invent(runs)
    for s in V.LADDER_SEEDS:                                                                 # no better AND not matched: refuted all the same, the shortage was the rival's
        S = change(runs, lambda d: [q.update(candidates=q["candidates"] // 2) for q in d["lineages"]["frozen"]] + [d["exam"]["frozen 3"].update({c: d["exam"]["recursive 3"][c] for c in V.HOME})], f"procedures_{s}")
    assert S[beats]["result"] == "UNSUPPORTED"
    invent(runs)
    r = np.random.default_rng(0)
    for s in V.LADDER_SEEDS:                                                                 # earlier outcomes that belong to other edits predict nothing
        S = change(runs, lambda d: [q.update(scores=[q["scores"][0], *r.permutation(q["scores"][1:]).tolist()]) for L in d["earlier"] for q in L[1:]], f"procedures_{s}")
    assert S[k + "outcomes of earlier lives predict which edits help in a new world"]["result"] in ("UNSUPPORTED", "INCONCLUSIVE")
    invent(runs)
    for s in V.LADDER_SEEDS:                                                                 # better at home, worse abroad
        S = change(runs, lambda d: d["exam"]["carried 3"].update(tables={"gain": [2.0] * 48}), f"procedures_{s}")
    assert S[k + "it does no harm on any unfamiliar target"]["result"] == "UNSUPPORTED"
    invent(runs)
    S = change(runs, lambda d: d.update(earlier=json.load(open(runs / f"procedures_{V.LADDER_SEEDS[0]}.json"))["earlier"]), one)      # the same earlier lives behind two lineages (R000008/F25)
    assert S[k + "outcomes of edits in earlier lives help from the first generation"]["execution"] == "CONTAMINATED"


def test_belief_claims_refuse_one_memory_twice_and_see_a_learner_that_never_rejects(runs):
    k, one = "beliefs: ", f"doubting_{V.LADDER_SEEDS[1]}"
    if not os.environ.get("AGENTRS_REAL_RECORDS"):
        S = V.status(str(runs))
        assert [x for x in S if x.startswith(k) and S[x]["result"] != "SUPPORTED"] == []
    S = change(runs, lambda d: d["tools"].update(wrong=d["tools"]["right"]), one)
    assert S[k + "scrambled search rejects that memory without experience"]["execution"] == "CONTAMINATED"
    invent(runs)
    for s in V.LADDER_SEEDS:                                                                 # the scrambled search believes the wrong memory
        S = change(runs, lambda d: d["arms"].update({"wrong null 0": d["arms"]["wrong fixed 0"]}), f"doubting_{s}")
    assert S[k + "scrambled search rejects that memory without experience"]["result"] == "UNSUPPORTED"
    invent(runs)
    for s in V.LADDER_SEEDS:                                                                 # rejecting everything is not a solution either
        S = change(runs, lambda d: d["arms"].update({"right null 0": d["arms"]["none null 0"], "right trust broad": d["arms"]["none null 0"]}), f"doubting_{s}")
    assert S[k + "scrambled search still uses the right memory"]["result"] == "UNSUPPORTED" and S[k + "learned trust beats thresholds tuned on the same rehearsals"]["result"] == "UNSUPPORTED"


@pytest.mark.skipif(bool(os.environ.get("AGENTRS_REAL_RECORDS")), reason="invented records")
@pytest.mark.parametrize("claim, one, two", [("buying information: later returns teach it to try first", "buy_full_confirm_1", "buy_myopic_confirm_1"),
                                             ("own operations: later levels need them", "forming_pool_1001", None)])
def test_results_must_come_from_the_stored_learner(runs, claim, one, two):
    """Results exchanged between two arms look like honest data; only a replay from the stored weights tells (R000016/F48)."""
    assert claim in V.MANIFEST, [k for k in V.MANIFEST if k.startswith(claim.split(":")[0])]
    look = lambda: V.status(str(runs))[claim]["execution"]
    a = json.load(open(runs / f"{one}.json"))
    if two:
        b = json.load(open(runs / f"{two}.json"))
        a["eval"], b["eval"] = b["eval"], a["eval"]
        json.dump(b, open(runs / f"{two}.json", "w"))
        sign(runs, two)
    else:
        a["exam"]["build"], a["exam"]["keep"] = a["exam"]["keep"], a["exam"]["build"]
    json.dump(a, open(runs / f"{one}.json", "w"))
    assert look() == "CONTAMINATED"                                                          # the old replay belongs to the untouched record
    sign(runs, one, agree=False)
    assert look() == "CONTAMINATED"                                                          # an honest replay of the exchanged record
    invent(runs)
    assert look() == "VALID"
    if not two:
        sign(runs, one, arms={"build": {}})
        assert look() == "CONTAMINATED"
    (runs / f"replay_{one}.json").unlink()
    assert look() == "NOT_TESTED"


@pytest.mark.skipif(bool(os.environ.get("AGENTRS_REAL_RECORDS")), reason="invented records")
def test_claims_on_learned_expectations(runs):
    k = "expectations: "
    names = [n for n in V.MANIFEST if n.startswith(k)]
    text = {n: open(runs / n).read() for n in os.listdir(runs) if n.startswith("priors_")}

    def after(f=lambda d: None, thin=False, domains=V.GUESS_DOMAINS, seeds=V.GUESS_SEEDS):
        for s in seeds:
            for q in domains:
                p = runs / f"priors_{'thin_' if thin else ''}{q}_{s}.json"
                d = json.load(open(p))
                f(d)
                json.dump(d, open(p, "w"))
        out = {}
        for n in names:
            try:
                out[n[len(k):]] = V.MANIFEST[n](str(runs))[0]
            except (V.Missing, V.Contaminated) as e:
                out[n[len(k):]] = type(e).__name__
        for n, t in text.items():
            open(runs / n, "w").write(t)
        return out
    like = lambda e: {c: [round(v + 1e-3, 4) for v in g] for c, g in e.items()}
    learns, more, own, true, best, alone, harm, reads, once, half = [n[len(k):] for n in names if any(q in n for q in ("never return", "more experience", "this domain", "must be true", "best of 31", "picked for each", "no harm", "learns more", "once more", "twice the"))]
    r = after()
    assert {n for n, v in r.items() if v != "SUPPORTED"} == {once}, r
    assert after(lambda d: d["exam"].update({"learned 128": like(d["exam"]["given"])}))[learns] == "UNSUPPORTED"
    r = after(lambda d: d["exam"].update(other=like(d["exam"]["learned 128"]), exchanged=like(d["exam"]["learned 128"])))      # any experience, true or not, would do: smoothing, not knowledge
    assert r[own] == r[true] == "UNSUPPORTED" and r[learns] == "SUPPORTED"
    assert after(lambda d: d["exam"].update({"learned 32": like(d["exam"]["learned 128"])}))[more] == "UNSUPPORTED"
    r = after(lambda d: d["exam"].update({"learned 128": {c: [v + 0.6 for v in g] for c, g in d["exam"]["given"].items()}}), domains=("smooth",))
    assert r[harm] == "UNSUPPORTED"
    r = after(lambda d: d["exam"].update(other=like(d["exam"]["given"])), domains=("smooth",))                               # harm could not have been seen (V21)
    assert r[harm] == "INCONCLUSIVE"
    r = after(lambda d: d["exam"].update(longer=like(d["exam"]["generation 2"])), thin=True)                                 # more estimation does it, not better reading
    assert r[reads] == "UNSUPPORTED"
    assert after(lambda d: d["exam"].update(half=like(d["exam"]["generation 1"])), thin=True)[half] == "UNSUPPORTED"
    assert after(lambda d: d["exam"].update(alone=like(d["exam"]["learned 128"])))[alone] == "UNSUPPORTED"      # a usual learner without experience is as good
    r = after(lambda d: d["guesses"].update({"generation 2": d["guesses"]["generation 1"]}), thin=True, seeds=(1002,))
    assert r[reads] == "Contaminated"
    assert after(lambda d: d.update(domain="waves"), domains=("rings",), seeds=(1001,))[learns] == "Contaminated"
    copy = json.loads(text["priors_waves_1001.json"])["exam"]
    assert after(lambda d: d.update(exam=copy), domains=("waves",), seeds=(1002,))[learns] == "Contaminated"
    assert after(lambda d: d["exam"].pop("chosen"), domains=("rings",), seeds=(1001,))[best] == "Missing"


@pytest.mark.skipif(bool(os.environ.get("AGENTRS_REAL_RECORDS")), reason="invented records")
def test_claims_on_discoveries_by_learned_expectations(runs):
    k = "discovery: "
    names = [n for n in V.MANIFEST if n.startswith(k)]
    text = {n: open(runs / n).read() for n in os.listdir(runs) if n.startswith("growing_")}

    def after(f=lambda d: None, seeds=V.GROW_SEEDS, domains=V.GUESS_DOMAINS):
        for s in seeds:
            for q in domains:
                d = json.load(open(runs / f"growing_{q}_{s}.json"))
                f(d)
                json.dump(d, open(runs / f"growing_{q}_{s}.json", "w"))
        out = {}
        for n in names:
            try:
                out[n[len(k):]] = V.MANIFEST[n](str(runs))[0]
            except (V.Missing, V.Contaminated) as e:
                out[n[len(k):]] = type(e).__name__
        for n, t in text.items():
            open(runs / n, "w").write(t)
        return out
    find, solve, own, true, kernel = [n[len(k):] for n in names]
    assert set(after().values()) == {"SUPPORTED"} and len(names) == 5
    copy = lambda a, b: lambda d: d["arms"][a].update(evenings=d["arms"][b]["evenings"], exam={c: [v + 1e-3 for v in g] for c, g in d["arms"][b]["exam"].items()})
    r = after(copy("second", "given"))                                                       # experience changes nothing
    assert r[find] == r[solve] == "UNSUPPORTED"
    r = after(copy("exchanged", "second"))                                                   # false experience would do: not knowledge
    assert r[true] == "UNSUPPORTED" and r[find] == "SUPPORTED"
    assert after(copy("chosen", "second"))[kernel] == "UNSUPPORTED"
    r = after(lambda d: d["arms"]["second"]["evenings"].append({"found": [[0.89] * 4] * 3}))  # near misses do not count as found
    assert r[find] == "UNSUPPORTED"
    assert after(lambda d: d["arms"]["second"].update(guess=d["arms"]["chosen"]["guess"]), seeds=(1001,), domains=("rings",))[find] == "Contaminated"
    assert after(lambda d: d.update(rows=128), seeds=(1001,), domains=("rings",))[find] == "Contaminated"
    assert after(lambda d: d["arms"].pop("other"), seeds=(1001,), domains=("rings",))[find] == "Missing"


def test_claims_on_investigations_of_real_training(runs):
    k = "real training: "
    names = [n for n in V.MANIFEST if n.startswith(k)]
    text = {n: open(runs / n).read() for n in os.listdir(runs) if n.startswith("tryouts_")}

    def after(f=lambda d: None, seeds=V.TRY_SEEDS):
        for s in seeds:
            d = json.load(open(runs / f"tryouts_{s}.json"))
            f(d)
            json.dump(d, open(runs / f"tryouts_{s}.json", "w"))
        out = []
        for n in names:
            try:
                out.append(V.MANIFEST[n](str(runs))[0])
            except (V.Missing, V.Contaminated) as e:
                out.append(type(e).__name__)
        for n, t in text.items():
            open(runs / n, "w").write(t)
        return out
    assert after() == ["SUPPORTED"] * 7
    same = lambda a, b: lambda d: d["arms"].update({a: d["arms"][b]})
    assert after(same("own", V.TRY_NONE[0]))[0] == "UNSUPPORTED"                             # experience is worth nothing
    assert after(same("random", "own"))[1] == "UNSUPPORTED" and after(same("exchanged", "own"))[2] == "UNSUPPORTED" and after(same("frozen", "own"))[4] == "UNSUPPORTED"
    assert after(same("own", "exchanged"))[5] == "UNSUPPORTED" and after(same("own, adapting", "own"))[6] == "UNSUPPORTED"

    def lucky(d):                                                                            # good on one kind of network only: 40 of the 88 targets, a third of the claim
        d["arms"]["random"] = {q: v if q == "table" else d["arms"]["own"][q] for q, v in d["arms"]["random"].items()}
        d["arms"]["random"]["table"] = {m: [x - 0.02 for x in v] for m, v in d["arms"]["random"]["table"].items()}
    assert after(lucky)[1] == "UNSUPPORTED"
    assert set(after(lambda d: d["plans"].update(random=d["plans"]["own"]), seeds=(1001,))) == {"Contaminated"}
    assert set(after(lambda d: d.update(youth="y1002"), seeds=(1001,))) == {"Contaminated"}
    assert set(after(lambda d: d.update(trainings=V.TRY_ARMS | {"own": 36864}), seeds=(1003,))) == {"Contaminated"}
    assert set(after(lambda d: d["exam"]["digits"].update(outcomes="easier"), seeds=(1002,))) == {"Contaminated"}
    assert set(after(lambda d: d["arms"].pop("elimination"), seeds=(1002,))) == {"Missing"}


def test_repaired_delayed_value_claims_catch_luck_size_and_gamblers(runs):
    k = "delayed value, repaired: "
    names = [n for n in V.MANIFEST if n.startswith(k)]
    text = {q: open(runs / q).read() for q in os.listdir(runs) if q.startswith("twins_")}

    def after(arm, f, seeds=V.BOUND_SEEDS):
        for s in seeds:
            d = json.load(open(runs / f"twins_{arm}_{s}.json"))
            f(d, s)
            json.dump(d, open(runs / f"twins_{arm}_{s}.json", "w"))
        out = {}
        for n in names:
            try:
                out[n[len(k):]] = V.MANIFEST[n](str(runs))[0]
            except (V.Missing, V.Contaminated) as e:
                out[n[len(k):]] = type(e).__name__
        for q, t in text.items():
            open(runs / q, "w").write(t)
        return out
    plan, sums, size, horizon, true, careful = [n[len(k):] for n in names]
    assert set(after("bound7", lambda d, s: None).values()) == {"SUPPORTED"} and len(names) == 6
    learned = lambda v: lambda d, s: d["trained"]["learned"].update(per_problem=[round(v + 0.3 * x, 4) for x in np.random.default_rng([s, 1]).normal(size=600)])
    assert after("bound7", learned(0.7))[plan] == "UNSUPPORTED"                              # never finds the plan
    r = after("bound7", learned(0.7), V.BOUND_SEEDS[:4])                                     # finds it in half of the trainings: luck, as before the repair
    assert r[plan] != "UNSUPPORTED" and after("bound7", learned(0.7), V.BOUND_SEEDS[:6])[plan] != "SUPPORTED"
    assert after("summed7", learned(0.05))[size] == "UNSUPPORTED"                            # it was the number of weights
    assert after("full7", learned(0.05))[sums] == "UNSUPPORTED" and after("nocluebound7", learned(1.15))[careful] == "UNSUPPORTED"
    assert after("summed7", lambda d, s: d.update(params=197796))[size] == "Contaminated"
    assert after("bound7", lambda d, s: d.update(weights="same"), V.BOUND_SEEDS[:2])[plan] == "Contaminated"
    assert after("bound7", lambda d, s: d["train"].update(rounds=1000), (11,))[plan] == "Contaminated"


def test_claims_on_written_networks_catch_weak_opponents_and_other_exams(runs):
    names = {n.split(": ")[1]: n for n in V.MANIFEST if n.startswith("written networks: ")}
    equal, better, later, reads, cheap = ("at 8 rows as good as the strongest conventional learner", "at 8 rows better than the strongest conventional learner", "at 32 rows as good as the strongest conventional learner",
                                          "reading the evidence matters", "a new problem costs 20 times less computation")
    text = {q: open(runs / q).read() for q in os.listdir(runs) if q.startswith(("spec_", "cmp_", "crowd_", "train_main"))}

    def after(change=lambda q, x: None):
        for q, t in text.items():
            x = json.loads(t)
            change(q, x)
            json.dump(x, open(runs / q, "w"))
        out = {}
        for k, n in names.items():
            try:
                out[k] = V.MANIFEST[n](str(runs))[0]
            except (V.Missing, V.Contaminated) as e:
                out[k] = type(e).__name__
        return out
    assert after() == {equal: "SUPPORTED", better: "UNSUPPORTED", later: "UNSUPPORTED", reads: "SUPPORTED", cheap: "SUPPORTED"}

    def shift(start, by, field):
        def f(q, x):
            if q.startswith(start):
                for k in ([x] if field in x else [v[n] for v in x.values() if isinstance(v, dict) for n in ("8", "32") if n in v]):
                    k[field] = [v + by for v in k[field]]
        return f
    assert after(shift("cmp_crowd", 0.1, "crowd"))[better] == "SUPPORTED"                    # without the mixture the lead comes back: the strongest opponent decides
    assert after(shift("spec_main.flat", 0.03, "own_4"))[equal] == "UNSUPPORTED"
    r = after(lambda q, x: [v[n].update(own_4=[y - 0.05 for y in v[n]["own_4"]]) for v in x.values() if isinstance(v, dict) for n in ("8", "32") if n in v] if q.startswith("spec_main.blindflat") else None)
    assert r[reads] == "UNSUPPORTED"                                                         # a writer that never reads is as good
    assert after(lambda q, x: x.update(cpu=2.0) if q.startswith("cmp_crowd") else None)[cheap] == "UNSUPPORTED"
    for bill in (0.0, -1.0, float("nan"), None):                                             # R000028/F75: no bill, no verdict on costs
        try:
            assert after(lambda q, x: x.update(cpu=bill) if q.startswith("cmp_crowd") else None)[cheap] not in ("SUPPORTED", "UNSUPPORTED")
        except TypeError:
            assert bill is None
    bad = {"another exam": lambda q, x: x.update(content="z") if q == "cmp_crowd_mech_8_1002.json" else None,
           "a mixture chosen elsewhere": lambda q, x: x.update(chosen="z") if q.startswith("cmp_crowd_tables_8") else None,
           "a start from stored weights": lambda q, x: x.update(init="main.flatlong.0") if q == "train_main.flat.3.json" else None,
           "longer training": lambda q, x: x.update(steps=12000, planned=12000) if q == "train_main.flat.2.json" else None,
           "one problem in two exams": lambda q, x: x["tables.0 tables.1001"].update(problems=1) if q == "spec_common.json" else None}
    for what, f in bad.items():
        assert after(f)[equal] == "Contaminated", what
    log = open(runs / "attempts.jsonl").read()                                               # an examination of an unfinished network, whose training ended later (R000027/F72)
    open(runs / "attempts.jsonl", "a").write(json.dumps({"job": "main.flat.2", "at": "2026-12-28T02:10:00Z"}) + "\n")
    assert after()[equal] == "Contaminated"
    open(runs / "attempts.jsonl", "w").write("".join(q + "\n" for q in log.splitlines() if '"spec.main.flat.3.1002"' not in q))
    assert after()[equal] == "Contaminated"
    open(runs / "attempts.jsonl", "w").write(log)
    one = json.loads(text["spec_main.flat.1_1001.json"])
    assert after(lambda q, x: (x.clear(), x.update(json.loads(text[q.replace("flat.2", "flat.1")]))) if q.startswith("spec_main.flat.2_") else None)[equal] == "Contaminated" and one
    after()


def test_no_name_of_the_claim_code_is_defined_twice():
    """A second function of the same name once replaced the rule of another claim (2026-12-28)."""
    import ast
    names = [n for x in ast.parse(open(V.__file__).read()).body for n in ([x.name] if hasattr(x, "name") else [y.id for t in getattr(x, "targets", []) for y in ast.walk(t) if isinstance(y, ast.Name)])]
    assert len(names) == len(set(names)), {n for n in names if names.count(n) > 1}


def test_claims_on_generations_of_research_catch_mere_experience_and_a_lucky_first_step(runs):
    names = [n for n in V.MANIFEST if n.startswith("research generations: ")]
    text = {s: open(runs / f"heirs_{s}.json").read() for s in V.HEIR_SEEDS}

    def after(f=lambda x: None, seeds=V.HEIR_SEEDS):
        for s in V.HEIR_SEEDS:
            x = json.loads(text[s])
            f(x) if s in seeds else None
            json.dump(x, open(runs / f"heirs_{s}.json", "w"))
        out = []
        for n in names:
            try:
                out.append(V.MANIFEST[n](str(runs))[0])
            except (V.Missing, V.Contaminated) as e:
                out.append(type(e).__name__)
        return out

    def like(a, b, i="3", j="3", by=0.0):
        def f(x):
            r = np.random.default_rng(x["seed"])
            x["regret"][a][i] = {k: np.round(np.array(v) + by + 0.002 * r.normal(size=len(v)), 5).tolist() for k, v in x["regret"][b][j].items()}
        return f
    assert after() == ["SUPPORTED"] * 6
    assert after(like("equal ancestor", "descendant"))[2] == "UNSUPPORTED"                   # more trainings, not better research
    assert after(like("random experience", "descendant"))[3] == "UNSUPPORTED"
    assert after(like("frozen ancestor", "descendant"))[1] == "UNSUPPORTED"
    assert after(like("descendant", "descendant", "3", "2"))[4] == "UNSUPPORTED"             # one lucky step is no chain of generations
    assert after(like("told", "descendant"))[5] == "UNSUPPORTED"
    assert after(lambda x: x["regret"]["descendant"].update({"3": {k: ([v[0] - 0.19] + [y + 0.04 for y in v[1:]]) for k, v in x["regret"]["descendant"]["3"].items()}}))[1] != "SUPPORTED"      # one target per kind
    assert set(after(lambda x: x.update(orders=16))) == {"Contaminated"} and set(after(lambda x: x.update(youth="y1101"), (1102,))) == {"Contaminated"}
    assert set(after(lambda x: x["regret"].pop("told"), (1105,))) == {"Missing"}
    assert set(after(lambda x: x["regret"].update({"equal ancestor": x["regret"]["descendant"]}))) == {"Contaminated"}
    after()


def test_claims_on_new_domains_catch_known_kinds_false_lives_and_a_person_s_list(runs):
    names = [n for n in V.MANIFEST if n.startswith("new domains: ")]
    text = {(k, s): open(runs / f"families_{k}_{s}.json").read() for k in V.GUESS_DOMAINS for s in V.FAM_SEEDS}

    def after(f=lambda x: None, which=lambda k, s: True):
        for (k, s), t in text.items():
            x = json.loads(t)
            f(x) if which(k, s) else None
            json.dump(x, open(runs / f"families_{k}_{s}.json", "w"))
        out = []
        for n in names:
            try:
                out.append(V.MANIFEST[n](str(runs))[0])
            except (V.Missing, V.Contaminated) as e:
                out.append(type(e).__name__)
        return out

    def like(a, b, by=0.001):
        return lambda x: x["exam"].update({a: {t: {n: [q + by for q in v] for n, v in x["exam"][b][t].items()} for t in V.FAM_ARMS[a]}})
    base = ["SUPPORTED"] * 6 + ["UNSUPPORTED"]
    assert after() == base
    assert after(like("average", "mixture"))[2] == "UNSUPPORTED"                             # nothing is found, the average does it
    assert after(like("false lives", "mixture"))[3] == "UNSUPPORTED"                         # the form of the experience does it, not its content
    assert after(like("one of each kind", "mixture"))[4] == "UNSUPPORTED"
    assert after(like("scratch", "mixture"))[:2] == ["UNSUPPORTED"] * 2
    assert after(lambda x: x["exam"]["mixture"]["64"].update({n: [q + 0.3 for q in v] for n, v in x["exam"]["mixture"]["64"].items()}))[5] == "UNSUPPORTED"
    weak = lambda x: [like(a, "mixture", 0.02)(x) if a != "alone" else x["exam"].update(alone={"any": x["exam"]["scratch"]["0"]}) for a in ("usual kernels", "chosen kernel", "alone")]
    assert after(weak)[6] == "SUPPORTED"
    for f in (lambda x: x["names"].__setitem__(0, "waves 0"), lambda x: x["life"].update(false=x["life"]["true"]), lambda x: x.update(each=16), lambda x: x.update(made_by="v2"), lambda x: x.update(lives=3)):
        assert set(after(f, lambda k, s: (k, s) == ("waves", 1003))) == {"Contaminated"}
    assert set(after(lambda x: x["life"].update(true="twaves1001"), lambda k, s: (k, s) == ("waves", 1002))) == {"Contaminated"}
    after()


def test_every_claim_is_shown_in_the_claims_file():
    import importlib.util
    import os
    f = importlib.util.spec_from_file_location("claims", os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "handoff", "claims.py"))
    C = importlib.util.module_from_spec(f)
    f.loader.exec_module(C)
    assert C.ungrouped(V.MANIFEST) == [] and C.ungrouped(["a new family: works"]) == ["a new family: works"]
