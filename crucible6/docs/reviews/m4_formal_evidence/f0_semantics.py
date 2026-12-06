"""R2 review (M4 formal): independent semantic audit of F0 and its 21-theorem corpus.

Independent of crucible6.formal.logic (own tokeniser/parser, own evaluator). Checks:
  1. grammar: every axiom / corpus statement has exactly ONE parse (parse counting, not first-parse);
  2. soundness of every F0 axiom as a *local* rule (all hypotheses true -> conclusion true, per assignment) in
     every model: two-valued wffs; term domain D with |D| in {1,2}: ALL interpretations of 0, f, g; |D| = 3, 4:
     a fixed pseudo-random sample of interpretations;
  3. every corpus theorem (6 unconditional + 15 conditional) is locally valid in the same models (E8 T1(d) only
     checks the 6 unconditional ones, in 6 affine models);
  4. non-derivability witnesses: counter-models for |- ph, |- x = y and a few other non-theorems;
  5. the corpus is ACCEPTed by the kernel and by both external tools (one .mm per theorem, registry prefix).
Writes a JSON report to --out.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random

from crucible6.formal import f0, mmdiff

WVARS = ("ph", "ps", "ch", "th", "ta", "et", "ze", "si")
TVARS = ("x", "y", "z", "w", "v", "u", "r", "q")


def parses(toks, nt, i, j, memo):
    """All parse trees of toks[i:j] as nonterminal nt ('wff' | 'term'), F0 grammar, counted exhaustively."""
    key = (nt, i, j)
    if key in memo:
        return memo[key]
    out = []
    if nt == "term":
        if j == i + 1 and toks[i] in TVARS:
            out.append(("v", toks[i]))
        if j == i + 1 and toks[i] == "0":
            out.append(("0",))
        if j - i >= 4 and toks[i] == "(" and toks[j - 1] == ")" and toks[i + 1] == "f":
            out += [("f", a) for a in parses(toks, "term", i + 2, j - 1, memo)]
        if j - i >= 5 and toks[i] == "(" and toks[j - 1] == ")" and toks[i + 1] == "g":
            for k in range(i + 3, j - 1):
                for a in parses(toks, "term", i + 2, k, memo):
                    for b in parses(toks, "term", k, j - 1, memo):
                        out.append(("g", a, b))
    else:
        if j == i + 1 and toks[i] in WVARS:
            out.append(("w", toks[i]))
        if j - i >= 5 and toks[i] == "(" and toks[j - 1] == ")":
            for k in range(i + 2, j - 2):
                if toks[k] == "->":
                    for a in parses(toks, "wff", i + 1, k, memo):
                        for b in parses(toks, "wff", k + 1, j - 1, memo):
                            out.append(("->", a, b))
        for k in range(i + 1, j - 1):
            if toks[k] == "=":
                for a in parses(toks, "term", i, k, memo):
                    for b in parses(toks, "term", k + 1, j, memo):
                        out.append(("=", a, b))
    memo[key] = out
    return out


def parse_all(stmt):
    toks = tuple(stmt[1:])
    return parses(toks, "wff", 0, len(toks), {})


def ev_t(t, env, M):
    zero, f, g = M
    if t[0] == "v":
        return env[t[1]]
    if t[0] == "0":
        return zero
    if t[0] == "f":
        return f[ev_t(t[1], env, M)]
    return g[(ev_t(t[1], env, M), ev_t(t[2], env, M))]


def ev_w(t, env, M):
    if t[0] == "w":
        return env[t[1]]
    if t[0] == "->":
        return (not ev_w(t[1], env, M)) or ev_w(t[2], env, M)
    return ev_t(t[1], env, M) == ev_t(t[2], env, M)


def tree_vars(t, ws, ts):
    if t[0] == "w":
        ws.add(t[1])
    elif t[0] == "v":
        ts.add(t[1])
    else:
        for c in t[1:]:
            if isinstance(c, tuple):
                tree_vars(c, ws, ts)


def models(seed=20261206, n_random=300):
    out = []
    for n in (1, 2):
        D = range(n)
        for zero in D:
            for fv in itertools.product(D, repeat=n):
                for gv in itertools.product(D, repeat=n * n):
                    out.append((n, (zero, dict(enumerate(fv)),
                                    {(a, b): gv[a * n + b] for a in D for b in D})))
    rng = random.Random(seed)
    for n in (3, 4):
        for _ in range(n_random):
            D = range(n)
            out.append((n, (rng.randrange(n), {a: rng.randrange(n) for a in D},
                            {(a, b): rng.randrange(n) for a in D for b in D})))
    return out


def locally_valid(hyps, concl, MS):
    """All hyps true -> concl true, for every assignment in every model. Returns (ok, counterexample)."""
    trees = [parse_all(h)[0] for h in hyps] + [parse_all(concl)[0]]
    ws, ts = set(), set()
    for t in trees:
        tree_vars(t, ws, ts)
    ws, ts = sorted(ws), sorted(ts)
    for n, M in MS:
        for wv in itertools.product((False, True), repeat=len(ws)):
            for tv in itertools.product(range(n), repeat=len(ts)):
                env = dict(zip(ws, wv))
                env.update(zip(ts, tv))
                if all(ev_w(t, env, M) for t in trees[:-1]) and not ev_w(trees[-1], env, M):
                    return False, {"n": n, "env": {k: (int(v) if not isinstance(v, bool) else v)
                                                   for k, v in env.items()}}
    return True, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fd = f0.load_f0()
    MS = models()
    rep = {"f0_sha256": fd.hash, "n_labels": len(fd.floats) + len(fd.axioms) +
           sum(len(ax.ehyps) for ax in fd.axioms), "n_models": len(MS),
           "model_sizes": sorted({n for n, _ in MS})}
    # 1+2: axioms
    ax_rows = []
    for ax in fd.axioms:
        if ax.stmt[0] != "|-":
            continue
        hyps = [e for (_l, e) in ax.ehyps]
        amb = {"stmt": len(parse_all(ax.stmt)), "hyps": [len(parse_all(h)) for h in hyps]}
        ok, cex = locally_valid(hyps, ax.stmt, MS)
        ax_rows.append({"label": ax.label, "stmt": " ".join(ax.stmt), "parses": amb, "locally_valid": ok,
                        "counterexample": cex})
    rep["axioms"] = ax_rows
    # 3: corpus
    items, reg = f0.corpus()
    rows = []
    for i, (name, thm, v) in enumerate(items):
        ok, cex = locally_valid(list(thm.ehyps), thm.stmt, MS)
        ent = reg.prefix(i).entries
        tools = mmdiff.run_tools(mmdiff.to_mm(fd, ent, thm))
        rows.append({"name": name, "stmt": " ".join(thm.stmt), "ehyps": [" ".join(h) for h in thm.ehyps],
                     "conditional": bool(thm.ehyps), "kernel": v.status, "steps": v.steps,
                     "deps": list(v.deps), "cites": sorted({lab for lab in thm.proof if lab.startswith("thm.")}),
                     "parses": [len(parse_all(s)) for s in list(thm.ehyps) + [thm.stmt]],
                     "locally_valid": ok, "counterexample": cex,
                     "mmverify": tools.get("mmverify", (None,))[0], "knife": tools.get("knife", (None,))[0]})
    rep["corpus"] = rows
    rep["corpus_summary"] = {"n": len(rows), "unconditional": sum(not r["conditional"] for r in rows),
                             "all_kernel_accept": all(r["kernel"] == "ACCEPT" for r in rows),
                             "all_locally_valid": all(r["locally_valid"] for r in rows),
                             "all_unambiguous": all(set(r["parses"]) == {1} for r in rows),
                             "all_tools_accept": all(r["mmverify"] and r["knife"] for r in rows)}
    # 4: non-theorems have counter-models
    non = ["|- ph", "|- x = y", "|- ( f x ) = x", "|- ( g x y ) = ( g y x )", "|- ( ( ph -> ps ) -> ps )",
           "|- ( f x ) = 0", "|- ( ( x = y -> ph ) -> ph )"]
    rep["non_theorems"] = []
    for s in non:
        ok, cex = locally_valid([], tuple(s.split()), MS)
        rep["non_theorems"].append({"stmt": s, "valid": ok, "counterexample": cex})
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1, sort_keys=True)
    print(json.dumps({k: rep[k] for k in ("f0_sha256", "n_labels", "n_models", "corpus_summary")}, indent=1))
    print("axioms:", [(r["label"], r["locally_valid"], r["parses"]) for r in ax_rows])
    print("non-theorems:", [(r["stmt"], r["valid"]) for r in rep["non_theorems"]])


if __name__ == "__main__":
    main()
