"""R2 review (M4 formal): independent audit of generated foundations FG (gen.foundation) on review seeds.

Independent of formal.logic / gen.model_holds: own prefix-term parser (from the foundation's syntax axioms) and
own evaluator over gen's drawn model M (carriers and operator tables). Per foundation:
  1. every `|-` axiom - equations, $d-restricted equations, Horn rules, equality rules, congruence rules - is
     LOCALLY valid in M (hypotheses true -> conclusion true for every assignment of all its variables);
  2. every sort's carrier has >= 2 elements (so `x = y` is false in M);
  3. the term grammar is unambiguous on every axiom (parse counting);
  4. soundness oracle: an independent string-level forward prover (weird_diff.forward) produces theorems; every
     one the kernel ACCEPTs (unconditional |-) must be true in M. Also H's reference theorems.
Seeds: review range (default 9,960,000 + i), never the registered E8 seeds.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weird_diff  # noqa: E402

from crucible6.formal import gen, kernel, provers  # noqa: E402
from crucible6.formal.kernel import Theorem  # noqa: E402
from crucible6.formal.registry import RegistryView  # noqa: E402


class FGSem:
    def __init__(self, G):
        self.fd, self.M = G.foundation, G.model
        self.ops = {}                                       # symbol -> arity
        for ax in self.fd.axioms:
            if ax.stmt[0].startswith("s") and not ax.ehyps:
                body = ax.stmt[1:]
                if body[0] == "(":
                    self.ops[body[1]] = len(body) - 3
        self.sort = {v: tc for (_l, tc, v) in self.fd.floats}

    def parses(self, toks, i, j, memo):
        """All parse trees of toks[i:j] as a term (counting)."""
        key = (i, j)
        if key in memo:
            return memo[key]
        out = []
        if j == i + 1 and (toks[i] in self.sort or toks[i] in self.M.consts):
            out.append(toks[i])
        if j - i >= 4 and toks[i] == "(" and toks[j - 1] == ")" and toks[i + 1] in self.ops:
            n = self.ops[toks[i + 1]]

            def rec(p, k, acc):
                if k == n:
                    if p == j - 1:
                        out.append((toks[i + 1],) + tuple(acc))
                    return
                for e in range(p + 1, j):
                    for t in self.parses(toks, p, e, memo):
                        rec(e, k + 1, acc + [t])
            rec(i + 2, 0, [])
        memo[key] = out
        return out

    def eq_parses(self, stmt):
        toks = stmt[1:]
        memo, out = {}, []
        for k, s in enumerate(toks):
            if s == "=":
                for a in self.parses(toks, 0, k, memo):
                    for b in self.parses(toks, k + 1, len(toks), memo):
                        out.append((a, b))
        return out

    def ev(self, t, env):
        if isinstance(t, str):
            return env[t] if t in env else self.M.consts[t][1]
        args, _s, table = self.M.ops[t[0]]
        return table[tuple(self.ev(c, env) for c in t[1:])]

    def tvars(self, t, out):
        if isinstance(t, str):
            if t in self.sort and t not in out:
                out.append(t)
        else:
            for c in t[1:]:
                self.tvars(c, out)
        return out

    def carrier(self, v):
        return range(self.M.carriers[int(self.sort[v][1:])])

    def locally_valid(self, hyps, concl):
        trees = []
        for s in list(hyps) + [concl]:
            p = self.eq_parses(s)
            if len(p) != 1:
                return None, f"parses={len(p)} {' '.join(s)}"
            trees.append(p[0])
        vs = []
        for a, b in trees:
            self.tvars(a, vs)
            self.tvars(b, vs)
        for vals in itertools.product(*[self.carrier(v) for v in vs]):
            env = dict(zip(vs, vals))
            if all(self.ev(a, env) == self.ev(b, env) for a, b in trees[:-1]) and \
                    self.ev(trees[-1][0], env) != self.ev(trees[-1][1], env):
                return False, {"env": env}
        return True, None


def audit(args):
    seed, n_iter, n_runs = args
    t0 = time.time()
    G = gen.foundation(seed)
    fd, S = G.foundation, FGSem(G)
    bad_axioms, ambiguous = [], 0
    for ax in fd.axioms:
        if ax.stmt[0] != "|-":
            continue
        ok, why = S.locally_valid([e for _l, e in ax.ehyps], ax.stmt)
        if ok is None:
            ambiguous += 1
        if not ok:
            bad_axioms.append((ax.label, why))
    carriers_ok = all(c >= 2 for c in G.model.carriers)
    # soundness oracle: independent forward prover, kernel verdicts, truth in M
    rng = random.Random(seed)
    E = RegistryView(fd.hash, ())
    n_acc, n_false, false_examples, n_checked = 0, 0, [], 0
    seen = set()
    for _r in range(n_runs):
        made = weird_diff.forward(fd, (), (), rng, n_iter, max_len=40, max_proof=3000)
        for res, proof in made:
            if res[0] != "|-" or res in seen:
                continue
            seen.add(res)
            thm = Theorem(fd.hash, tuple(res), (), weird_diff.sorted_dv(fd, _dv_needed(fd, proof)), tuple(proof))
            v = kernel.verify(fd, E, thm)
            if v.accepted:
                n_acc += 1
                ok, why = S.locally_valid([], res)
                n_checked += 1
                if not ok:
                    n_false += 1
                    false_examples.append((" ".join(res), why))
    refs = provers.reference_theorems(fd, seed, 4, 200)
    refs_ok = all(S.locally_valid([], t.stmt)[0] for t, _s in refs)
    return {"seed": seed, "seed_used": G.seed_used, "foundation": fd.hash, "carriers": list(G.model.carriers),
            "n_axioms": len(fd.axioms), "n_horn": G.meta["n_horn"], "n_dv_axioms": G.meta["n_dv_axioms"],
            "bad_axioms": bad_axioms, "ambiguous_axioms": ambiguous, "carriers_ge_2": carriers_ok,
            "oracle_accepted": n_acc, "oracle_checked": n_checked, "oracle_false_in_M": n_false,
            "false_examples": false_examples[:5], "refs": len(refs), "refs_true_in_M": refs_ok,
            "seconds": round(time.time() - t0, 1)}


def _dv_needed(fd, proof):
    rec = weird_diff.Rec()
    st = kernel.resolve(fd, RegistryView(fd.hash, ()), Theorem(fd.hash, ("|-",), (), (), tuple(proof)))
    stack, steps = [], 0
    if not isinstance(st, kernel.Verdict):
        for pos, x in enumerate(st):
            r = kernel.step(fd, x, stack, rec, kernel.Budget(), steps, pos)
            if isinstance(r, kernel.Verdict):
                break
            steps = r
    return rec.seen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, default=9_960_000)
    ap.add_argument("--n-found", type=int, default=64)
    ap.add_argument("--n-iter", type=int, default=400)
    ap.add_argument("--n-runs", type=int, default=6)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(a.seed_base + i, a.n_iter, a.n_runs) for i in range(a.n_found)]
    with mp.Pool(a.procs) as pool:
        res = list(pool.imap(audit, jobs))
    summ = {"n_foundations": len(res),
            "foundations_with_invalid_axiom": sum(bool(r["bad_axioms"]) for r in res),
            "foundations_with_ambiguous_axiom": sum(r["ambiguous_axioms"] > 0 for r in res),
            "all_carriers_ge_2": all(r["carriers_ge_2"] for r in res),
            "oracle_accepted_total": sum(r["oracle_accepted"] for r in res),
            "oracle_false_in_M_total": sum(r["oracle_false_in_M"] for r in res),
            "refs_total": sum(r["refs"] for r in res), "refs_all_true": all(r["refs_true_in_M"] for r in res),
            "with_horn": sum(r["n_horn"] > 0 for r in res), "with_dv_axiom": sum(r["n_dv_axioms"] > 0 for r in res)}
    with open(a.out, "w") as fh:
        json.dump({"summary": summ, "per_foundation": res}, fh, indent=1, sort_keys=True)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
