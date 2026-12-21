"""Search validation of ng_meta.py's held-out synthetic episodes: the same episodes (same seeds), each query searched at
budget B with the innate grammar adapted by each read rule (Dirichlet posterior around innate; support programs as
evidence), plus innate at the same budget. Correct = all test outputs (scoring only).

    python ng_meta_search.py --budget 5000 --workers 3
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE))

from swm2.ng import prior as PR  # noqa: E402
from swm2.ng.synth import SynthConfig, make_families, search_outcome  # noqa: E402
from swm2.ws.program import Grammar, Registry  # noqa: E402
import ng_meta as NM  # noqa: E402
import ng_surrogate as SG  # noqa: E402

NG = Path("/home/user/carc/ng/meta")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"
_J = None


def one(i):
    ep, fam_tasks, rules, B = _J["eps"][i], _J["tasks"], _J["rules"], _J["B"]
    qi, qk = ep["q"]
    st = fam_tasks[qi][qk]
    out = {"i": i}
    Fq = np.array(_J["fams"][qi]["tasks"][qk]["f"])
    Fs = np.array([_J["fams"][a]["tasks"][k]["f"] for a, k in ep["sup"]])
    Cs = np.array([_J["fams"][a]["tasks"][k]["c"] for a, k in ep["sup"]])
    rel = np.array([a == qi for a, _ in ep["sup"]], dtype=float)
    for name, r in rules.items():
        if name == "none":
            P = PR.innate()
        else:
            if name == "uniform":
                w = np.ones(len(Fs))
            elif name == "oracle":
                w = rel
            else:
                d = (Fs - Fq) * np.array(r["scale"])
                w = np.exp(-(d * d).sum(1) / (r["tau"] * d.shape[1]))
            ev = {PR.VOC[j]: float(v) for j, v in enumerate((w[:, None] * Cs).sum(0)) if v > 0}
            P = PR.posterior(ev, PR.innate(), r["a"])
        res = search_outcome(st.query_task(), st.test_out, Grammar(Registry(), PR.logw(P)), B)
        out[name] = bool(res.get("correct"))
    return out


def main():
    global _J
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-test", type=int, default=30)
    a = ap.parse_args()
    tr_f = json.loads((NG / f"fams_s21_n{a.n_train}.json").read_text())
    te_f = json.loads((NG / f"fams_s22_n{a.n_test}.json").read_text())
    rng = np.random.default_rng(0)
    NM.episodes(tr_f, rng)                                   # advance the generator exactly as ng_meta.py did
    eps = NM.episodes(te_f, rng)
    fams = make_families(kinds=("template", "compose"), n=a.n_test, cfg=SynthConfig(seed=22, check="none"),
                         workers=a.workers)
    fams = [f for f in fams if f is not None]
    assert [f.fid for f in fams] == [f["fid"] for f in te_f], "regenerated families differ"
    Ftr = np.array([t["f"] for f in tr_f for t in f["tasks"]])
    scale0 = 1.0 / (Ftr.std(0) + 1e-3)
    th = json.loads((NG / "theta_synth.json").read_text())
    rules = {"none": {}, "uniform": {"a": 2.0}, "oracle": {"a": 2.0},
             "fixed": {"scale": list(scale0), "tau": 0.25, "a": 2.0},
             "meta": {"scale": th["metric"], "tau": th["tau"], "a": th["a"]}}
    _J = {"eps": eps, "tasks": [f.tasks for f in fams], "fams": te_f, "rules": rules, "B": a.budget}
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers) as p:
        res = list(p.imap(one, range(len(eps)), chunksize=4))
    summ = {"n_episodes": len(res), "budget": a.budget, "wall": time.time() - t0}
    for k in rules:
        summ[k] = sum(r[k] for r in res)
    kinds = [te_f[e["q"][0]]["kind"] for e in eps]
    for kind in ("template", "compose"):
        summ[kind] = {k: sum(r[k] for r, kk in zip(res, kinds) if kk == kind) for k in rules}
        summ[kind]["n"] = kinds.count(kind)
    (RES / f"ng_meta_search_B{a.budget}.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
