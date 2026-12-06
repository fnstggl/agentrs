# Vendored verbatim (below this header) from crucible6/docs/reviews/m4_formal_evidence/weird_diff.py, the independent
# reviewer's adversarial-foundation generator (workstream R2, docs/reviews/M4_FORMAL_REVIEW.md section 2.2; file
# sha256 64f4c51d924cb4d8c9414e448a1a5852956ff09a9c31b05362395334e8087488 at feat a776fd03a). Vendored by WS-H on the
# lead's instruction so that E8/v2 T9's case source is versioned source under the accept dirty-check; the E8 gate also
# pins this file's sha256 (formal.e8cases.ADVERSARIAL_SHA256). Do not edit: any change is a new E8 procedure version.
# Its code was written by the reviewer, not by the kernel's author; only this comment header was added.
"""R2 review (M4 formal): differential fuzzing of crucible6.formal.kernel on *adversarial* foundations.

The H harness (scripts/formal_difftest.py) only uses gen.foundation databases (one grammar shape: prefix terms,
equality, congruence). This script draws canonical foundations that stress the parts of Metamath semantics the
FG/F0 databases never reach:
  * string-level (non-grammatical) axiom bodies, repeated variables, axioms without variables;
  * a variable whose typecode is `|-` (typecode confusion: provable statements substitute it);
  * `$e` hypotheses whose variables do not occur in the conclusion, several `$e` per axiom, `$e` with a non-`|-`
    typecode;
  * `$d` pairs on axioms with `$e`, dummy variables in proofs, submissions with `$d` on dummies;
  * registry citations of conditional theorems that carry `$d` pairs.
Cases come from a kernel-guided random walk (the walk uses kernel.step with a permissive, recording `$d` set,
like FormalEnv) plus mutations (drop/add `$d`, change statement, swap/delete/duplicate labels, permute `$e`)
and plain random label sequences. Every case is verified by the kernel and, as a full .mm file
(formal.mmdiff.to_mm), by mmverify.py and metamath-knife (formal.mmdiff.run_tools).

    cd crucible6 && CUDA_VISIBLE_DEVICES= PYTHONPATH=src taskset -c 48-55 python \
        docs/reviews/m4_formal_evidence/weird_diff.py --seed-base 7700000 --n-found 300 --per-found 40 \
        --procs 8 --out /workspace/crucible6-work/formal-review/weird_diff

Classification of a case: agree (all three equal); KERNEL_ACCEPT_TOOL_REJECT (serious); KERNEL_REJECT_TOOLS_ACCEPT
(must be explained by H.json's strictness list); TOOLS_SPLIT (the two references disagree).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import random
import sys
import time

from crucible6.formal import kernel, mmdiff
from crucible6.formal.kernel import Axiom, Budget, Foundation, Theorem, format_foundation
from crucible6.formal.registry import Registry, RegistryView


class Rec:
    """Permissive $d set that records the pairs the kernel asks about (as FormalEnv._DvRecorder)."""

    def __init__(self, seen=None):
        self.seen = set(seen or ())

    def __contains__(self, pair):
        self.seen.add(pair)
        return True


def draw_foundation(rng: random.Random):
    """A random canonical foundation: with probability 0.7 a small predicate-calculus-like core (implication,
    a binder with `$d`-restricted axioms, modus ponens, generalisation) so that walks get deep, plus random
    string-level axioms in every case."""
    structured = rng.random() < 0.7
    n_tc = rng.randint(2 if structured else 1, 3)
    tcs = [f"T{i}" for i in range(n_tc)]
    ks = [f"k{i}" for i in range(rng.randint(3, 5))]
    consts = ["|-"] + tcs + ["(", ")"] + ks
    vtc = {}
    if structured:
        for i in range(rng.randint(2, 4)):
            vtc[f"w{i}"] = "T0"                  # "wff" variables
        for i in range(rng.randint(2, 4)):
            vtc[f"x{i}"] = "T1"                  # "setvar" variables
    for i in range(rng.randint(1 if structured else 3, 5)):
        vtc[f"v{i}"] = rng.choice(tcs)
    if rng.random() < 0.3:
        vtc["vt"] = "|-"                         # typecode confusion: a variable of typecode |-
    vars_ = list(vtc)
    floats = [(f"f{v}", vtc[v], v) for v in vars_]
    vi = {v: i for i, v in enumerate(vars_)}
    body_syms = ks + ["(", ")"] + vars_

    def body(lo, hi):
        return [rng.choice(body_syms) for _ in range(rng.randint(lo, hi))]

    def dvs(pairs):
        return tuple(sorted({(a, b) if vi[a] < vi[b] else (b, a) for a, b in pairs},
                            key=lambda p: (vi[p[0]], vi[p[1]])))
    axioms = []
    if structured:
        w = [v for v in vars_ if vtc[v] == "T0"]
        x = [v for v in vars_ if vtc[v] == "T1"]
        axioms += [Axiom("wi", (), (), ("T0", "(", w[0], "k0", w[1], ")")),
                   Axiom("wal", (), (), ("T0", "(", "k1", x[0], w[0], ")")),
                   Axiom("wel", (), (), ("T0", "(", x[0], "k2", x[1], ")")),
                   Axiom("ax1", (), (), ("|-", "(", w[0], "k0", "(", w[1], "k0", w[0], ")", ")")),
                   Axiom("mp", (("mp.1", ("|-", w[0])), ("mp.2", ("|-", "(", w[0], "k0", w[1], ")"))), (),
                         ("|-", w[1])),
                   Axiom("gen", (("gen.1", ("|-", w[0])),), (), ("|-", "(", "k1", x[0], w[0], ")")),
                   Axiom("ax5", (), dvs([(x[0], w[0])]),
                         ("|-", "(", w[0], "k0", "(", "k1", x[0], w[0], ")", ")"))]
        if rng.random() < 0.7:
            axioms.append(Axiom("axd", (), dvs([(x[0], x[1])]),
                                ("|-", "(", "k1", x[0], "(", x[0], "k2", x[1], ")", ")")))
        if rng.random() < 0.5:                   # $d on an axiom with a hypothesis
            axioms.append(Axiom("axe", (("axe.1", ("|-", "(", x[0], "k2", x[1], ")")),), dvs([(x[0], x[1])]),
                                ("|-", "(", x[1], "k2", x[0], ")")))
    for i in range(rng.randint(1, 3)):            # random string-level "syntax" axioms
        tc = rng.choice(tcs)
        axioms.append(Axiom(f"s{i}", (), (), tuple([tc] + body(1, 4))))
    tcodes = set(tcs) | {"|-"}
    for i in range(rng.randint(1 if structured else 2, 5)):     # random string-level "logical" axioms
        stmt = tuple(["|-"] + body(1, 5))
        ehyps = []
        for j in range(rng.choice([0, 0, 1, 1, 2, 3])):
            tc = "|-" if rng.random() < 0.8 else rng.choice(sorted(tcodes))
            ehyps.append((f"a{i}.e{j}", tuple([tc] + body(1, 4))))
        mand = sorted({s for e in [e for _l, e in ehyps] + [stmt] for s in e if s in vi}, key=vi.__getitem__)
        dv = ()
        if len(mand) >= 2 and rng.random() < 0.5:
            pairs = [(a, b) for k, a in enumerate(mand) for b in mand[k + 1:]]
            dv = dvs(rng.sample(pairs, rng.randint(1, min(3, len(pairs)))))
        axioms.append(Axiom(f"a{i}", tuple(ehyps), dv, stmt))
    text = format_foundation(consts, vars_, floats, axioms)
    return Foundation(text)


def walk(fd, entries, ehyps, rng, length):
    """Kernel-guided random proof. Returns (proof, stack, recorded dv pairs) cut at the latest point where the
    stack held exactly one entry (so most walks are complete proofs of that entry)."""
    reg = RegistryView(fd.hash, tuple(entries))
    pushes = [lab for (lab, _tc, _v) in fd.floats] + [f"h.{i}" for i in range(len(ehyps))]
    asserts = [ax.label for ax in fd.axioms] + [f"thm.{e.index}" for e in entries]
    resolved = {}
    for lab in pushes + asserts:
        st = kernel.resolve(fd, reg, Theorem(fd.hash, ("|-",), tuple(ehyps), (), (lab,)))
        if not isinstance(st, kernel.Verdict):
            resolved[lab] = st[0]
    eff = {lab: (1 if st[0] == "h" else 1 - len(st[1].floats) - len(st[1].ehyps)) for lab, st in resolved.items()}
    stack, proof, rec, steps = [], [], Rec(), 0
    cuts = []

    def try_label(lab):
        nonlocal steps
        if lab not in resolved:
            return False
        s2, r2 = list(stack), Rec(rec.seen)
        r = kernel.step(fd, resolved[lab], s2, r2, Budget(), steps, len(proof))
        if isinstance(r, kernel.Verdict):
            return False
        stack[:], rec.seen, steps = s2, r2.seen, r
        proof.append(lab)
        if len(stack) == 1:
            cuts.append((len(proof), tuple(stack[0]), frozenset(rec.seen)))
        return True
    for _t in range(length):
        if rng.random() < 0.4 or not stack:
            try_label(rng.choice(pushes))
            continue
        order = [lab for lab in asserts if lab in resolved]
        rng.shuffle(order)
        order.sort(key=lambda lab: eff[lab] > 0 and rng.random() < 0.8)
        for lab in order:
            if try_label(lab):
                break
        else:
            try_label(rng.choice(pushes))
    def depth(c):
        return sum(1 for lab in proof[:c[0]] if eff.get(lab, 1) <= 0)
    if cuts and rng.random() < 0.9:
        n, top, seen = max(cuts, key=lambda c: (depth(c), c[0]))
        return proof[:n], [top], seen
    return proof, stack, rec.seen


def _match(pat, tgt, i, j, sub, pool, vtc, fd=None, memo=None):
    """String-level Metamath matching of pattern tokens against target tokens; every variable binding must be
    an expression derivable with the variable's typecode (in the pool, or by a syntax derivation, which is then
    added to the pool)."""
    if i == len(pat):
        return sub if j == len(tgt) else None
    s = pat[i]
    if s not in vtc:
        return _match(pat, tgt, i + 1, j + 1, sub, pool, vtc, fd, memo) if j < len(tgt) and tgt[j] == s else None
    if s in sub:
        n = len(sub[s])
        return _match(pat, tgt, i + 1, j + n, sub, pool, vtc, fd, memo) if tuple(tgt[j:j + n]) == sub[s] else None
    for e in range(j + 1, len(tgt) - (len(pat) - i - 1) + 1):
        cand = tuple(tgt[j:e])
        d = pool.setdefault(vtc[s], {})
        if cand not in d and fd is not None and vtc[s] != "|-":
            pr = syn_derive(fd, vtc[s], cand, memo)
            if pr is not None:
                d[cand] = pr
        if cand in d:
            got = _match(pat, tgt, i + 1, e, dict(sub, **{s: cand}), pool, vtc, fd, memo)
            if got is not None:
                return got
    return None


def syn_derive(fd, tc, toks, memo, depth=0):
    """A syntax proof of `tc toks` from the $f and hypothesis-free non-|- axioms (string-level search), or None."""
    key = (tc, toks)
    if key in memo:
        return memo[key]
    memo[key] = None
    res = None
    if len(toks) == 1 and toks[0] in fd.var_index and fd.sort[toks[0]] == tc:
        res = [fd.float_label[toks[0]]] if hasattr(fd, "float_label") else \
            [lab for (lab, t, v) in fd.floats if v == toks[0]]
    elif depth < 12:
        for ax in fd.axioms:
            if ax.ehyps or ax.stmt[0] != tc or ax.stmt[0] == "|-":
                continue
            fr = fd.labels[ax.label][1]
            got = _match_rec(fd, ax.stmt[1:], toks, 0, 0, {}, memo, depth)
            if got is not None:
                res = [x for (_t, v) in fr.floats for x in got[1][v]] + [ax.label]
                break
    memo[key] = res
    return res


def _match_rec(fd, pat, tgt, i, j, sub, memo, depth):
    if i == len(pat):
        return (sub, {v: p for v, (_e, p) in sub.items()}) if j == len(tgt) else None
    s = pat[i]
    if s not in fd.var_index:
        return _match_rec(fd, pat, tgt, i + 1, j + 1, sub, memo, depth) if j < len(tgt) and tgt[j] == s else None
    if s in sub:
        n = len(sub[s][0])
        return _match_rec(fd, pat, tgt, i + 1, j + n, sub, memo, depth) if tuple(tgt[j:j + n]) == sub[s][0] \
            else None
    for e in range(j + 1, len(tgt) - (len(pat) - i - 1) + 1):
        cand = tuple(tgt[j:e])
        if fd.sort[s] == "|-":
            continue
        pr = syn_derive(fd, fd.sort[s], cand, memo, depth + 1)
        if pr is not None:
            got = _match_rec(fd, pat, tgt, i + 1, e, dict(sub, **{s: (cand, pr)}), memo, depth)
            if got is not None:
                return got
    return None


def forward(fd, entries, ehyps, rng, n_iter, max_len=64, max_proof=1500):
    """Forward random derivation at the string level (independent of the kernel): a pool tc -> {body: proof}
    seeded with the $f and the submission's own hypotheses, closed under random rule applications whose
    hypotheses are matched against pool entries. Typecode-|- variables are bound to provable bodies. Each new
    provable body that also has a syntax derivation is added to the syntax pool (so modus-ponens-like rules
    fire and proofs get deep)."""
    vtc = {v: tc for (_l, tc, v) in fd.floats}
    pool, memo, hot = {}, {}, {}
    for (lab, tc, v) in fd.floats:
        pool.setdefault(tc, {})[(v,)] = [lab]
    for i, e in enumerate(ehyps):
        pool.setdefault(e[0], {}).setdefault(tuple(e[1:]), [f"h.{i}"])
    rules = [(ax.label, fd.labels[ax.label][1]) for ax in fd.axioms]
    rules += [(f"thm.{e.index}", kernel._frame(fd.var_index, fd.floats, f"thm.{e.index}", tuple(e.ehyps),
                                               tuple(e.dv), tuple(e.stmt))) for e in entries]
    syn_tcs = sorted({tc for (_l, tc, _v) in fd.floats if tc != "|-"})
    made = []
    for _it in range(n_iter):
        lab, fr = rules[rng.randrange(len(rules))]
        sub = {}
        ok = True
        order = list(range(len(fr.ehyps)))
        rng.shuffle(order)
        for j in order:
            h = fr.ehyps[j]
            cands = list(pool.get(h[0], {}))
            rng.shuffle(cands)
            got = None
            for c in cands[:60]:
                got = _match(h[1:], c, 0, 0, sub, pool, vtc, fd, memo)
                if got is not None:
                    break
            if got is None:
                ok = False
                break
            sub = got
        if not ok:
            continue
        for (tc, v) in fr.floats:
            if v not in sub:
                c = list(hot.get(tc, {})) if rng.random() < 0.5 and hot.get(tc) else list(pool.get(tc, {}))
                if not c:
                    ok = False
                    break
                sub[v] = c[rng.randrange(len(c))]
        if not ok:
            continue
        res = kernel._subst(fr.stmt, sub)
        if len(res) > max_len:
            continue
        proof = []
        for (tc, v) in fr.floats:
            proof += pool[tc][sub[v]]
        for h in fr.ehyps:
            inst = kernel._subst(h, sub)
            proof += pool[inst[0]][tuple(inst[1:])]
        proof.append(lab)
        if len(proof) > max_proof:
            continue
        d = pool.setdefault(res[0], {})
        body = tuple(res[1:])
        if body not in d or len(d[body]) > len(proof):
            d[body] = proof
            made.append((res, proof))
            if res[0] == "|-":
                for tc in syn_tcs:
                    pr = syn_derive(fd, tc, body, memo)
                    if pr is not None and body not in pool.setdefault(tc, {}):
                        pool[tc][body] = pr
                        hot.setdefault(tc, {})[body] = pr
    return made


def forward_theorem(fd, entries, rng):
    """(Theorem, 1) from forward(): a |- result (preferring long proofs), $d = the pairs the kernel checks."""
    ehyps = rand_ehyps(fd, rng)
    made = forward(fd, entries, ehyps, rng, rng.randint(20, 160))
    prov = [m for m in made if m[0][0] == "|-"] or made
    if not prov:
        return None
    prov.sort(key=lambda m: len(m[1]))
    res, proof = prov[-1 - rng.randrange(min(4, len(prov)))]
    rec = Rec()
    st = kernel.resolve(fd, RegistryView(fd.hash, tuple(entries)), Theorem(fd.hash, ("|-",), ehyps, (), tuple(proof)))
    stack, steps = [], 0
    if not isinstance(st, kernel.Verdict):
        for pos, x in enumerate(st):
            r = kernel.step(fd, x, stack, rec, Budget(), steps, pos)
            if isinstance(r, kernel.Verdict):
                break
            steps = r
    return Theorem(fd.hash, tuple(res), ehyps, sorted_dv(fd, rec.seen), tuple(proof)), 1


def sorted_dv(fd, pairs):
    vi = fd.var_index
    return tuple(sorted(set(pairs), key=lambda p: (vi[p[0]], vi[p[1]])))


def rand_ehyps(fd, rng):
    syms = [c for c in fd.consts if c not in fd.typecodes] + list(fd.vars)
    out = []
    for _ in range(rng.choice([0, 0, 1, 1, 2])):
        tc = "|-" if rng.random() < 0.7 else rng.choice(sorted(fd.typecodes))
        out.append(tuple([tc] + [rng.choice(syms) for _ in range(rng.randint(1, 4))]))
    return tuple(out)


def make_theorem(fd, entries, rng, length=None):
    if rng.random() < 0.7:
        got = forward_theorem(fd, entries, rng)
        if got is not None:
            return got
    ehyps = rand_ehyps(fd, rng)
    proof, stack, seen = walk(fd, entries, ehyps, rng, length or rng.randint(2, 40))
    stmt = stack[-1] if stack else ("|-",) + (fd.vars[0],)
    return Theorem(fd.hash, tuple(stmt), ehyps, sorted_dv(fd, seen), tuple(proof)), len(stack)


def cases_for(seed, per_found):
    rng = random.Random(seed)
    for _try in range(50):
        try:
            fd = draw_foundation(rng)
            break
        except kernel.FormalError:
            continue
    else:
        return None, []
    reg = Registry(fd, "r2-weird")
    for _ in range(4):
        t, n = make_theorem(fd, reg.entries, rng)
        if n == 1:
            reg.submit(t)
    entries = reg.entries
    vi = fd.var_index
    cases = []
    while len(cases) < per_found:
        t, n = make_theorem(fd, entries, rng)
        cases.append(("walk", t))
        p = list(t.proof)
        if t.dv:
            i = rng.randrange(len(t.dv))
            cases.append(("dv_drop", Theorem(t.foundation, t.stmt, t.ehyps, t.dv[:i] + t.dv[i + 1:], t.proof)))
        allpairs = [(a, b) for a in fd.vars for b in fd.vars if vi[a] < vi[b]]
        extra = sorted_dv(fd, list(t.dv) + rng.sample(allpairs, min(2, len(allpairs))))
        cases.append(("dv_extra", Theorem(t.foundation, t.stmt, t.ehyps, extra, t.proof)))
        if len(t.stmt) > 1:
            st = list(t.stmt)
            i = rng.randrange(1, len(st))
            st[i] = rng.choice([s for s in list(fd.consts) + list(fd.vars) if s != st[i] and s not in fd.typecodes])
            cases.append(("stmt_mut", Theorem(t.foundation, tuple(st), t.ehyps, t.dv, t.proof)))
        if len(p) >= 2:
            q = list(p)
            i, j = rng.randrange(len(q)), rng.randrange(len(q))
            q[i], q[j] = q[j], q[i]
            cases.append(("swap", Theorem(t.foundation, t.stmt, t.ehyps, t.dv, tuple(q))))
            q = list(p)
            del q[rng.randrange(len(q))]
            cases.append(("delete", Theorem(t.foundation, t.stmt, t.ehyps, t.dv, tuple(q))))
            q = list(p)
            i = rng.randrange(len(q))
            q.insert(i, q[i])
            cases.append(("duplicate", Theorem(t.foundation, t.stmt, t.ehyps, t.dv, tuple(q))))
        if len(t.ehyps) >= 2:
            cases.append(("ehyp_perm", Theorem(t.foundation, t.stmt, tuple(reversed(t.ehyps)), t.dv, t.proof)))
        labs = [lab for (lab, _tc, _v) in fd.floats] + [ax.label for ax in fd.axioms] + \
            [f"h.{i}" for i in range(len(t.ehyps))] + [f"thm.{e.index}" for e in entries]
        rp = tuple(rng.choice(labs) for _ in range(rng.randint(1, 12)))
        cases.append(("random", Theorem(t.foundation, t.stmt, t.ehyps, t.dv, rp)))
    return fd, [(k, entries, t) for k, t in cases[:per_found * 3]]


def classify(kv, mmv, knf):
    if kv == "UNKNOWN":
        return "unknown"
    ka = kv == "ACCEPT"
    if mmv != knf:
        return "TOOLS_SPLIT"
    if ka == mmv:
        return "agree"
    return "KERNEL_ACCEPT_TOOL_REJECT" if ka else "KERNEL_REJECT_TOOLS_ACCEPT"


def work(args):
    seed, per_found, outdir = args
    fd, cases = cases_for(seed, per_found)
    rows = []
    if fd is None:
        return rows
    for ci, (kind, entries, t) in enumerate(cases):
        v = kernel.verify(fd, RegistryView(fd.hash, tuple(entries)), t)
        mm = mmdiff.to_mm(fd, entries, t)
        res = mmdiff.run_tools(mm) if v.status != "UNKNOWN" else {}
        mmv = res.get("mmverify", (None, ""))[0]
        knf = res.get("knife", (None, ""))[0]
        c = classify(v.status, mmv, knf)
        row = {"seed": seed, "case": ci, "kind": kind, "foundation": fd.hash, "n_registry": len(entries),
               "cites": any(lab.startswith(kernel.THM) for lab in t.proof),
               "hyps_used": any(lab.startswith(kernel.HYP) for lab in t.proof),
               "turnstile_var": any(tc == "|-" for (_l, tc, _v) in fd.floats),
               "n_dv": len(t.dv), "n_ehyps": len(t.ehyps), "proof_len": len(t.proof),
               "kernel": v.status, "reason": v.reason, "detail": v.detail, "steps": v.steps,
               "mmverify": mmv, "knife": knf, "class": c, "mm_sha256": hashlib.sha256(mm.encode()).hexdigest()}
        if c not in ("agree", "unknown"):
            os.makedirs(os.path.join(outdir, "disagreements"), exist_ok=True)
            with open(os.path.join(outdir, "disagreements", f"{seed}-{ci}.mm"), "w") as fh:
                fh.write(mm)
            row["tool_tail"] = {k: r[1][-240:] for k, r in res.items()}
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-base", type=int, default=7_700_000)
    ap.add_argument("--n-found", type=int, default=300)
    ap.add_argument("--per-found", type=int, default=40)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--out", default="/workspace/crucible6-work/formal-review/weird_diff")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    jobs = [(a.seed_base + i, a.per_found, a.out) for i in range(a.n_found)]
    with mp.Pool(a.procs) as pool:
        allrows = [r for rows in pool.imap(work, jobs) for r in rows]
    with open(os.path.join(a.out, "cases.jsonl"), "w") as fh:
        for r in allrows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    cnt = collections.Counter(r["class"] for r in allrows)
    by = collections.Counter(f"{r['kind']} | {r['kernel']} | {r['reason']} | {r['class']}" for r in allrows)
    summary = {"seed_base": a.seed_base, "n_found": a.n_found, "n_cases": len(allrows),
               "classes": dict(cnt), "kernel_accept": sum(r["kernel"] == "ACCEPT" for r in allrows),
               "accept_with_dv": sum(r["kernel"] == "ACCEPT" and r["n_dv"] > 0 for r in allrows),
               "accept_citing": sum(r["kernel"] == "ACCEPT" and r["cites"] for r in allrows),
               "accept_using_hyps": sum(r["kernel"] == "ACCEPT" and r["hyps_used"] for r in allrows),
               "accept_turnstile_var_foundation": sum(r["kernel"] == "ACCEPT" and r["turnstile_var"]
                                                      for r in allrows),
               "accept_proof_len_ge_5": sum(r["kernel"] == "ACCEPT" and r["proof_len"] >= 5 for r in allrows),
               "by_kind_status_reason_class": dict(sorted(by.items())),
               "wall_seconds": round(time.time() - t0, 1), "python": sys.version.split()[0]}
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, sort_keys=True)
    print(json.dumps(summary, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
