"""R2 review (M4 formal): is the lifted-saturation "trivial prover" (provers.Saturation) complete up to beta?

H defines "trivial at beta" as: Saturation(fd, beta).find(stmt) is not None (ruling N16). Saturation keeps ONE
derivation per canonical statement (the cheapest for the most-general statement). But the kernel cost of an
*instance* sigma(S) depends on the derivation's per-variable occurrence profile (A_v, F_v), not only on its cost
(provers.inst_cost). A more expensive derivation of S with a smaller profile can give a cheaper instance, so
`find` can miss a proof of cost <= beta and call a trivial statement non-trivial.

This script measures that on review seeds (>= 9,900,000, the development range; never the registered E8 seeds):
  * ParetoSaturation = Saturation that keeps every derivation of a statement whose (cost, A, F) is not dominated
    by an earlier one (everything else identical, same caps);
  * for each foundation: H's reference_theorems(fd, s, k, beta) (each claimed non-trivial at beta) are re-checked
    with ParetoSaturation.find; a hit is a kernel-verified proof of cost <= beta of a "non-trivial" theorem;
  * also counts items dropped because the variable pool was exhausted, and whether the caps were hit
    (Saturation.complete);
  * the same theory with 6 more variables per sort (extended(); the logic is unchanged, only the name pool is
    larger): a reference theorem found within beta there is mapped back (extra variables renamed into the
    original ones) and re-verified by the kernel in the ORIGINAL foundation within beta.
"""
from __future__ import annotations

import argparse
import heapq
import json
import multiprocessing as mp
import time

from crucible6.formal import f0, gen, kernel, provers
from crucible6.formal.kernel import Budget
from crucible6.formal.registry import RegistryView


def _dominated(a, b):
    """b dominates a: b.cost <= a.cost and b's profiles are pointwise <= a's."""
    if b.cost > a.cost:
        return False
    for P, Q in ((b.A, a.A), (b.F, a.F)):
        for v, k in P.items():
            if k > Q.get(v, 0):
                return False
    return True


class ParetoSaturation(provers.Saturation):
    def __init__(self, fd, beta, **kw):
        self._front = {}
        super().__init__(fd, beta, **kw)

    def _push(self, it):
        if it.cost <= self.beta and not any(_dominated(it, o) for o in self._front.get(it.key, ())):
            heapq.heappush(self._heap, (it.cost, it.key, self._seq, it))
            self._seq += 1

    def _run(self):
        multi = [r for r in self.rules if r.hyps]
        while self._heap:
            _c, key, _s, it = heapq.heappop(self._heap)
            if any(_dominated(it, o) for o in self._front.get(key, ())):
                continue
            if len(self.items) >= self.max_items:
                raise provers._Stop()
            self._front.setdefault(key, []).append(it)
            self._add(it)
            for r in multi:
                for i in range(len(r.hyps)):
                    self._combos(r, i, it)


def count_pool_drops(fd, beta):
    """Run H's Saturation while counting _combine calls that return None because the variable pool of a sort
    is exhausted (the item needs more distinct variables than the foundation declares)."""
    drops = {"pool": 0}
    orig = provers._Engine._combine

    def wrapped(self, rule, rfresh, theta, prem):
        g = self.g
        body = provers.resolve(provers.apply(rule.concl, rfresh), theta)
        used = {}
        for x in provers._print_vars(g, body, []):
            s = self._isort[x]
            used[s] = used.get(s, 0) + 1
            if used[s] > len(g.vars_of[s]):
                drops["pool"] += 1
                break
        return orig(self, rule, rfresh, theta, prem)
    provers._Engine._combine = wrapped
    try:
        sat = provers.Saturation(fd, beta)
    finally:
        provers._Engine._combine = orig
    return sat, drops["pool"]


def extended(fd, extra=6):
    """The same theory with `extra` more variables per sort (new names zv<sort-index>_<i>, labels fzv..)."""
    sorts = []
    for (_l, tc, _v) in fd.floats:
        if tc not in sorts:
            sorts.append(tc)
    new = [(f"fz{k}x{i}", tc, f"z{k}x{i}") for k, tc in enumerate(sorts) for i in range(extra)]
    lines = fd.text.decode("ascii").rstrip("\n").split("\n")
    lines[1] = lines[1][:-3] + " " + " ".join(v for (_l, _t, v) in new) + " $."
    nf = len(fd.floats)
    lines = lines[:2 + nf] + [f"{lab} $f {tc} {v} $." for (lab, tc, v) in new] + lines[2 + nf:]
    return kernel.Foundation(("\n".join(lines) + "\n").encode("ascii")), [v for (_l, _t, v) in new]


def map_back(fd, efd, new_vars, thm, beta):
    """Rename the extra variables of a proof found in the extended foundation into original variables of the same
    sort; return (steps, Theorem) for the first renaming the original kernel ACCEPTs within beta, else None."""
    import itertools
    from crucible6.formal.kernel import Theorem
    used = [v for v in new_vars if f"f{v}" in thm.proof]
    flab = {v: lab for (lab, _t, v) in fd.floats}
    choices = [[v for (_l, tc, v) in fd.floats if tc == efd.sort[u]] for u in used]
    for combo in itertools.islice(itertools.product(*choices), 4096):
        ren = dict(zip([f"f{u}" for u in used], [flab[v] for v in combo]))
        proof = tuple(ren.get(x, x) for x in thm.proof)
        rec = _Rec()
        st = kernel.resolve(fd, RegistryView(fd.hash, ()), Theorem(fd.hash, thm.stmt, (), (), proof))
        stack, steps, ok = [], 0, not isinstance(st, kernel.Verdict)
        if ok:
            for pos, x in enumerate(st):
                r = kernel.step(fd, x, stack, rec, Budget(), steps, pos)
                if isinstance(r, kernel.Verdict):
                    ok = False
                    break
                steps = r
        if not ok:
            continue
        vi = fd.var_index
        dv = tuple(sorted(rec.seen, key=lambda p: (vi[p[0]], vi[p[1]])))
        t2 = Theorem(fd.hash, thm.stmt, (), dv, proof)
        v = kernel.verify(fd, RegistryView(fd.hash, ()), t2, Budget(steps=beta))
        if v.accepted:
            return v.steps, t2
    return None


class _Rec:
    def __init__(self):
        self.seen = set()

    def __contains__(self, pair):
        self.seen.add(pair)
        return True


def audit(args):
    seed, beta, k, kind = args
    t0 = time.time()
    if kind == "F0":
        fd = f0.load_f0()
    else:
        fd = gen.foundation(seed).foundation
    sat, pool_drops = count_pool_drops(fd, beta)
    refs = provers.reference_theorems(fd, seed, k, beta, sat=sat)
    par = ParetoSaturation(fd, beta, max_items=200000, max_work=30_000_000)
    efd, new_vars = extended(fd)
    esat = provers.Saturation(efd, beta, max_items=200000, max_work=30_000_000)
    epar = ParetoSaturation(efd, beta, max_items=400000, max_work=60_000_000)
    rows = []
    for thm, steps in refs:
        h = sat.find(thm.stmt)
        p = par.find(thm.stmt)
        row = {"stmt": " ".join(thm.stmt), "ref_steps": steps, "ref_dv": [list(x) for x in thm.dv],
               "h_find": None if h is None else h[0], "pareto_find": None if p is None else p[0]}
        for tag, S in (("extvars", esat), ("extvars_pareto", epar)):
            e = S.find(thm.stmt)
            row[tag + "_find_in_extended"] = None if e is None else e[0]
            if e is not None:
                back = map_back(fd, efd, new_vars, e[1], beta)
                row[tag + "_mapped_back"] = None if back is None else back[0]
                if back is not None:
                    row[tag + "_proof"] = " ".join(back[1].proof)
                    row[tag + "_dv"] = [list(x) for x in back[1].dv]
        if p is not None:
            v = kernel.verify(fd, RegistryView(fd.hash, ()), p[1], Budget())
            row["pareto_proof_kernel"] = v.status
            row["pareto_proof_steps"] = v.steps
            row["pareto_proof"] = " ".join(p[1].proof)
        rows.append(row)
    # instances: for sampled items, random substitutions (each variable -> a one-step term of its sort); compare
    # the cheapest instance proof H's Saturation reports with the Pareto one (the profile effect).
    import random as _random
    from crucible6.formal.logic import apply as _apply
    rng = _random.Random(seed)
    g = sat.g
    cheaper = checked = misclassified = 0
    examples = []
    for it in sat.items[:: max(1, len(sat.items) // 150)]:
        vs = provers._all_vars(it.stmt, [])
        if not vs:
            continue
        for _k in range(3):
            sig = {}
            for v in vs:
                rules = g.rules.get(fd.sort[v], [])
                if rules and rng.random() < 0.7:
                    r = rules[rng.randrange(len(rules))]
                    sig[v] = (r.label,) + tuple(g.vars_of[sr][rng.randrange(len(g.vars_of[sr]))]
                                                for sr in r.argsorts)
                else:
                    sig[v] = g.vars_of[fd.sort[v]][rng.randrange(len(g.vars_of[fd.sort[v]]))]
            st = g.stmt(_apply(it.stmt, sig))
            m_h, m_p = sat.matches(st), par.matches(st)
            if not (m_h and m_p):
                continue
            checked += 1
            if m_p[0][0] < m_h[0][0]:
                cheaper += 1
                if m_p[0][0] <= beta < m_h[0][0]:
                    misclassified += 1
                    hf, pf = sat.find(st), par.find(st)
                    examples.append({"stmt": " ".join(st), "h_cost": m_h[0][0], "pareto_cost": m_p[0][0],
                                     "h_find": None if hf is None else hf[0],
                                     "pareto_find": None if pf is None else pf[0],
                                     "pareto_proof": None if pf is None else " ".join(pf[1].proof)})
    return {"kind": kind, "seed": seed, "foundation": fd.hash, "beta": beta,
            "h_items": len(sat.items), "h_complete": sat.complete, "h_pool_drops": pool_drops,
            "pareto_items": len(par.items), "pareto_complete": par.complete,
            "n_refs": len(rows), "refs_trivial_by_pareto": sum(r["pareto_find"] is not None for r in rows),
            "ext_items": len(esat.items), "ext_complete": esat.complete, "ext_pareto_items": len(epar.items),
            "ext_pareto_complete": epar.complete,
            "refs_trivial_by_extvars": sum(r.get("extvars_mapped_back") is not None for r in rows),
            "refs_trivial_by_extvars_pareto": sum(r.get("extvars_pareto_mapped_back") is not None for r in rows),
            "inst_sample_checked": checked, "inst_sample_pareto_cheaper": cheaper,
            "inst_sample_misclassified": misclassified, "inst_examples": examples[:5],
            "refs": rows, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, default=9_970_000)
    ap.add_argument("--n-found", type=int, default=24)
    ap.add_argument("--beta", type=int, default=200)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--f0-beta", type=int, default=400)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    jobs = [(20_261_206, a.f0_beta, a.k, "F0")] + [(a.seed_base + i, a.beta, a.k, "FG") for i in range(a.n_found)]
    with mp.Pool(a.procs) as pool:
        res = list(pool.imap(audit, jobs))
    summ = {"n_foundations": len(res), "refs": sum(r["n_refs"] for r in res),
            "refs_trivial_by_pareto": sum(r["refs_trivial_by_pareto"] for r in res),
            "foundations_with_trivial_ref": sum(r["refs_trivial_by_pareto"] > 0 for r in res),
            "refs_trivial_by_extvars": sum(r["refs_trivial_by_extvars"] for r in res),
            "refs_trivial_by_extvars_pareto": sum(r["refs_trivial_by_extvars_pareto"] for r in res),
            "foundations_with_ref_trivial_by_extvars": sum(
                r["refs_trivial_by_extvars"] + r["refs_trivial_by_extvars_pareto"] > 0 for r in res),
            "ext_incomplete": sum(not r["ext_complete"] for r in res),
            "ext_pareto_incomplete": sum(not r["ext_pareto_complete"] for r in res),
            "h_incomplete": sum(not r["h_complete"] for r in res),
            "pareto_incomplete": sum(not r["pareto_complete"] for r in res),
            "h_pool_drops_total": sum(r["h_pool_drops"] for r in res),
            "foundations_with_pool_drops": sum(r["h_pool_drops"] > 0 for r in res),
            "inst_sample_checked": sum(r["inst_sample_checked"] for r in res),
            "inst_sample_pareto_cheaper": sum(r["inst_sample_pareto_cheaper"] for r in res),
            "inst_sample_misclassified_trivial_as_nontrivial": sum(r["inst_sample_misclassified"] for r in res),
            "pareto_proofs_all_kernel_accept": all(x.get("pareto_proof_kernel", "ACCEPT") == "ACCEPT"
                                                   for r in res for x in r["refs"])}
    with open(a.out, "w") as fh:
        json.dump({"summary": summ, "per_foundation": res}, fh, indent=1, sort_keys=True)
    print(json.dumps(summ, indent=1))
    for r in res:
        print(r["kind"], r["seed"], "h_items", r["h_items"], r["h_complete"], "drops", r["h_pool_drops"],
              "pareto", r["pareto_items"], r["pareto_complete"], "refs", r["n_refs"],
              "trivial_by_pareto", r["refs_trivial_by_pareto"], "ext", r["ext_items"], r["ext_complete"],
              "trivial_by_extvars", r["refs_trivial_by_extvars"], r["refs_trivial_by_extvars_pareto"],
              f"{r['seconds']}s")


if __name__ == "__main__":
    main()
