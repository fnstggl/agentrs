"""Matched evaluation of one trained investigator on nested exams: generated specialists against controls that break one part each."""
import json
import os
import time

import numpy as np
import torch

from swm2.investigation import exam as X
from swm2.investigation import meta as M
from swm2.investigation import rule as R

KINDS = ("known", "tables", "mech", "newmech")


def _mean(g):
    return {"loss": round(float(g[0].mean()), 5), "acc": round(float(g[1].mean()), 4)}


def specialists(name, sizes=(8, 16, 32, 64, 128), steps=(0, 4, 8, 16), B=128, salt=0, kinds=KINDS):
    """Per problem losses for: generated weights after 0.. updates of the generated rule; an ordinary rule on the generated weights; children of another problem;
    ordinary weights under the generated rule."""
    m, out = M.load(name), {}
    adam = R.inverse(lr=3e-3, wd=1e-3)
    for kind in kinds:
        ex = X.Exam(kind, B, salt)
        out[kind] = {"ids": ex.ids, "unit": ex.unit, "content": ex.content}
        for n in sizes:
            pub = ex.public(n)
            t = time.process_time()
            with torch.no_grad():
                par = m(pub)
            sec = time.process_time() - t
            g = M.grades(ex, n, M.adapt(m, pub, steps, parent=par))
            r = {f"own_{k}": v[0].round(5).tolist() for k, v in g.items()}
            r["acc_0"] = g[0][1].round(4).tolist()
            r["swapped_0"] = M.grades(ex, n, M.adapt(m, pub, (0,), parent=par, swap=True))[0][0].round(5).tolist()
            for k, v in M.grades(ex, n, M.adapt(m, pub, steps[1:], parent=par, rule=adam)).items():
                r[f"adam_{k}"] = v[0].round(5).tolist()
            r["parent_cpu_s"] = round(sec, 3)
            t = time.process_time()
            M.adapt(m, pub, (4,))
            r["own_4_cpu_s"] = round(time.process_time() - t, 3)
            out[kind][n] = r
        print(name, kind, {n: round(float(np.mean(out[kind][n]["own_0"])), 4) for n in sizes}, {n: round(float(np.mean(out[kind][n]["own_8"])), 4) for n in sizes if "own_8" in out[kind][n]}, flush=True)
    M.save(f"spec_{name}_{salt}", out)


def common(salts=(0, 1001, 1002, 1003), kinds=KINDS[1:], B=128):
    """Problems that occur in two examinations (R000023/F67): counted by content, for every pair of salts; sources in common apart from that."""
    E, out = {(k, s): X.Exam(k, B, s) for k in kinds for s in salts}, {}
    for (k, s), a in E.items():
        for (q, r), b in E.items():
            if (k, s) < (q, r):
                out[f"{k}.{s} {q}.{r}"] = {"problems": len(set(a.each) & set(b.each)), "sources": len(set(a.unit) & set(b.unit))}
    out["within"] = {f"{k}.{s}": len(a.each) - len(set(a.each)) for (k, s), a in E.items()}
    out["content"] = {f"{k}.{s}": a.content for (k, s), a in E.items()}
    M.save("spec_common", out)
    print("problems in common:", sum(v["problems"] for k, v in out.items() if " " in k), "pairs:", sum(" " in k for k in out), "repeated within one:", sum(out["within"].values()), flush=True)


def thinking(name, depths=(1, 2, 3, 4, 6, 8, 16), sizes=(16, 64), B=128, salt=0, kinds=("tables", "mech")):
    """More passes, and passes whose work is undone: state kept from the pass before (identity), states swapped between problems, noise of the same size."""
    m, out = M.load(name), {}
    roll = lambda x: torch.roll(x, 1, 0)

    def keep_after(j):
        mem = {}

        def f(i, x):
            if i < j:
                mem["z"] = x
                return x
            return mem["z"]
        return f
    for kind in kinds:
        ex = X.Exam(kind, B, salt)
        for n in sizes:
            pub, r = ex.public(n), {}
            one = lambda **k: _mean(M.grades(ex, n, M.adapt(m, pub, (0,), **k))[0])
            r["depth"] = {d: one(depth=d) for d in depths}
            r["identity_after_1_of_4"] = one(depth=4, tamper=keep_after(1))
            r["swapped_state_before_last_of_4"] = one(depth=4, tamper=lambda i, x: roll(x) if i == 2 else x)
            r["noise_before_last_of_4"] = one(depth=4, tamper=lambda i, x: torch.randn(x.shape, generator=torch.Generator().manual_seed(0)).to(x.dtype) * x.std() if i == 2 else x)
            out[f"{kind}.{n}"] = r
        print(name, kind, {d: v["loss"] for d, v in r["depth"].items()}, r["identity_after_1_of_4"]["loss"], r["swapped_state_before_last_of_4"]["loss"], flush=True)
    M.save(f"think_{name}_{salt}", out)


def table(names, salt=0, sizes=(8, 16, 32, 64, 128)):
    """Paired comparison with the conventional learners; intervals resample tables / mechanisms, not problems."""
    rng, out = np.random.default_rng(0), {}
    for kind in KINDS:
        for n in sizes:
            p = os.path.join(M.RUNS, f"cmp_{kind}_{n}_{salt}.json")
            c = json.load(open(p)) if os.path.exists(p) else {}
            row = {k: float(np.mean(v)) for k, v in c.items() if k in ("logistic", "forest", "boosting", "neighbours", "process", "shares", "network")}
            conv = [k for k in row if k != "shares"]
            best = min(conv, key=row.get) if conv else None
            for nm in names:
                s = json.load(open(os.path.join(M.RUNS, f"spec_{nm}_{salt}.json")))[kind]
                assert not c or s["ids"] == c["ids"]
                for k in ("own_0", "own_8", "swapped_0"):
                    row[f"{nm}:{k}"] = float(np.mean(s[str(n)][k]))
                if best:
                    d, u = np.array(s[str(n)]["own_0"]) - np.array(c[best]), np.array([x.split("|")[0] for x in s["unit"]])
                    U = np.unique(u)
                    by = [d[u == x] for x in U]
                    bs = [np.concatenate([by[j] for j in rng.integers(0, len(U), len(U))]).mean() for _ in range(2000)]
                    row[f"{nm}:minus_best({best})"] = [round(float(d.mean()), 4), round(float(np.quantile(bs, .025)), 4), round(float(np.quantile(bs, .975)), 4)]
            out[f"{kind}.{n}"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
    M.save("main_table", out)
    return out
