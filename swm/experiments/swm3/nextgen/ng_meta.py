"""Milestone 3 test: meta-learning WHICH experience should transfer (unknown context boundaries), on procedurally
generated families, with held-out families and synthetic-to-real transfer. Surrogate metric: description length
(bits) of the query's true program under the adapted grammar (the enumerator's cost is proportional to it).

Episode: the target family f plus 3 distractor families; support = 2 tasks of each (8 items, order shuffled, no
family labels); query = one of f's query tasks. Fast-state reads compared (all around the same slow base):
  none        slow base only
  uniform     Dirichlet posterior with all 8 support programs (no relevance)
  oracle      only f's 2 support programs (known boundary: the upper bound of relevance)
  fixed       feature kernel, scale = 1/sd over training-family features, tau 0.25, a 2 (hand-set default)
  meta        kernel scale/tau/a meta-trained on TRAINING families' episodes (outer objective: query bits)
  meta_shuf   the same, trained with query programs shuffled across episodes (control)
  real        the read rule learned from real experience (ng_surrogate protocol_v2, E0, prefix 512)
Then: meta-training curve (10% / 30% / 100% of training episodes) and the synthetic-trained rule applied to the real
later-task queries (ng_surrogate data, E0 base, all memory). Family kinds/ids are used only to BUILD episodes.

    python ng_meta.py --n-train 60 --n-test 30 --workers 3
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(HERE))

from swm2.ng import prior as PR  # noqa: E402
from swm2.ng.synth import SynthConfig, make_families  # noqa: E402
from swm2.ws.features import task_features  # noqa: E402
from swm2.ws.program import parse  # noqa: E402
import ng_surrogate as SG  # noqa: E402

NG = Path("/home/user/carc/ng/meta")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"
THETA = Path("/home/user/carc/ng/theta")


def load_families(seed, n, workers):
    p = NG / f"fams_s{seed}_n{n}.json"
    if p.exists():
        return json.loads(p.read_text())
    fams = make_families(kinds=("template", "compose"), n=n, cfg=SynthConfig(seed=seed, check="none"), workers=workers)
    out = []
    for f in fams:
        if f is None:
            continue
        tasks = []
        for st in f.tasks:
            t = st.task
            tasks.append({"f": [float(x) for x in task_features(t.demo_in, t.demo_out)],
                          "c": [float(x) for x in SG.cvec(parse(st.program))]})
        out.append({"fid": f.fid, "kind": f.kind, "n_support": f.info["n_support"], "tasks": tasks})
    NG.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out))
    return out


def episodes(fams, rng, per_family=5):
    eps = []
    for i, f in enumerate(fams):
        others = [j for j in range(len(fams)) if j != i]
        for q in range(f["n_support"], min(len(f["tasks"]), f["n_support"] + per_family)):
            ds = rng.choice(others, 3, replace=False)
            sup = [(i, k) for k in rng.choice(f["n_support"], 2, replace=False)]
            for d in ds:
                sup += [(int(d), int(k)) for k in rng.choice(fams[d]["n_support"], 2, replace=False)]
            rng.shuffle(sup)
            eps.append({"q": (i, q), "sup": sup})
    return eps


class EpData:
    """Arrays for fast evaluation: per episode the query counts/features and the 8 support features/counts."""

    def __init__(self, fams, eps):
        self.Fq = np.array([fams[e["q"][0]]["tasks"][e["q"][1]]["f"] for e in eps])
        self.Cq = np.array([fams[e["q"][0]]["tasks"][e["q"][1]]["c"] for e in eps])
        self.Fs = np.array([[fams[i]["tasks"][k]["f"] for i, k in e["sup"]] for e in eps])
        self.Cs = np.array([[fams[i]["tasks"][k]["c"] for i, k in e["sup"]] for e in eps])
        self.rel = np.array([[i == e["q"][0] for i, _ in e["sup"]] for e in eps], dtype=float)
        self.base = SG.pvec(PR.innate())


def ep_bits(D: EpData, mode, scale=None, tau=0.25, a=2.0, C=None):
    C = D.Cq if C is None else C
    out = np.empty(len(D.Fq))
    for i in range(len(D.Fq)):
        if mode == "none":
            ev = np.zeros(SG.V)
        else:
            if mode == "uniform":
                w = np.ones(len(D.Fs[i]))
            elif mode == "oracle":
                w = D.rel[i]
            else:
                d = (D.Fs[i] - D.Fq[i]) * scale
                w = np.exp(-(d * d).sum(1) / (tau * d.shape[1]))
            ev = (w[:, None] * D.Cs[i]).sum(0)
        out[i] = SG.post_bits(C[i], D.base, ev, a)
    return out


def fit(D: EpData, scale0, C=None):
    best = None
    for tau in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 8.0):
        for a in (0.5, 1, 2, 4, 8):
            m = ep_bits(D, "kernel", scale0, tau, a, C).mean()
            if best is None or m < best[0]:
                best = (m, tau, a)
    cur, tau, a = best
    scale = scale0.copy()
    for _ in range(2):
        for j in range(len(scale)):
            for mult in (0.0, 0.5, 2.0):
                s2 = scale.copy()
                s2[j] *= mult
                m = ep_bits(D, "kernel", s2, tau, a, C).mean()
                if m < cur - 1e-6:
                    cur, scale = m, s2
    return {"scale": scale, "tau": tau, "a": a, "train_bits": float(cur)}


def summ(b, b0):
    return {"bits": float(b.mean()), "saved_vs_none": float((b0 - b).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=60)
    ap.add_argument("--n-test", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    tr_f = load_families(21, a.n_train, a.workers)
    te_f = load_families(22, a.n_test, a.workers)
    rng = np.random.default_rng(0)
    Dtr = EpData(tr_f, episodes(tr_f, rng))
    Dte = EpData(te_f, episodes(te_f, rng))
    Ftr = np.array([t["f"] for f in tr_f for t in f["tasks"]])
    scale0 = 1.0 / (Ftr.std(0) + 1e-3)
    out = {"n_train_families": len(tr_f), "n_test_families": len(te_f), "n_train_episodes": len(Dtr.Fq),
           "n_test_episodes": len(Dte.Fq)}
    b0 = ep_bits(Dte, "none")
    res = {"none": summ(b0, b0), "uniform": summ(ep_bits(Dte, "uniform"), b0),
           "oracle": summ(ep_bits(Dte, "oracle"), b0),
           "fixed": summ(ep_bits(Dte, "kernel", scale0, 0.25, 2.0), b0)}
    th = fit(Dtr, scale0)
    res["meta"] = summ(ep_bits(Dte, "kernel", th["scale"], th["tau"], th["a"]), b0)
    res["meta"]["theta"] = {"tau": th["tau"], "a": th["a"], "features_zeroed": int((th["scale"] == 0).sum())}
    Csh = Dtr.Cq[np.random.default_rng(1).permutation(len(Dtr.Cq))]
    ths = fit(Dtr, scale0, C=Csh)
    res["meta_shuf"] = summ(ep_bits(Dte, "kernel", ths["scale"], ths["tau"], ths["a"]), b0)
    pr = THETA / "L1_main__E0__theta_prefix512.json"
    if pr.exists():
        tr_ = json.loads(pr.read_text())
        res["real"] = summ(ep_bits(Dte, "kernel", np.array(tr_["metric"]), tr_["tau"], tr_["a"]), b0)
    curve = {}
    for frac in (0.1, 0.3, 1.0):
        n = max(10, int(frac * len(Dtr.Fq)))
        idx = np.random.default_rng(2).permutation(len(Dtr.Fq))[:n]
        sub = EpData.__new__(EpData)
        for k in ("Fq", "Cq", "Fs", "Cs", "rel"):
            setattr(sub, k, getattr(Dtr, k)[idx])
        sub.base = Dtr.base
        t2 = fit(sub, scale0)
        curve[f"{frac}"] = {"n_episodes": int(n), **summ(ep_bits(Dte, "kernel", t2["scale"], t2["tau"], t2["a"]), b0)}
    res["meta_curve"] = curve
    out["synthetic_test"] = res
    # synthetic-trained rule on REAL later experience tasks (E0 base, all memory)
    from swm2.ws.data import TaskStore
    S = TaskStore(alt=False)
    Dr = SG.Data("L1_main", S)
    test = np.where(Dr.pos > 512)[0]
    base = SG.slow_bases(None, Dr)
    allmem = lambda p: 0                                   # noqa: E731
    real = {}
    sdF = Dr.F.std(0) + 1e-6
    real["fixed_real_default"] = SG.summarise(SG.eval_variant(Dr, base, test, allmem, 1.0 / sdF, 0.25, 2.0), Dr, test)
    real["synthetic_meta"] = SG.summarise(SG.eval_variant(Dr, base, test, allmem, th["scale"], th["tau"], th["a"]),
                                          Dr, test)
    real["synthetic_meta_shuf"] = SG.summarise(SG.eval_variant(Dr, base, test, allmem, ths["scale"], ths["tau"],
                                                               ths["a"]), Dr, test)
    if pr.exists():
        real["real_meta"] = SG.summarise(SG.eval_variant(Dr, base, test, allmem, np.array(tr_["metric"]), tr_["tau"],
                                                         tr_["a"]), Dr, test)
    out["real_transfer"] = {k: {"bits_fast": v["bits_fast"], "saved": v["saved"]} for k, v in real.items()}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "ng_meta.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    np.save(NG / "theta_synth_scale.npy", th["scale"])
    (NG / "theta_synth.json").write_text(json.dumps({"tau": th["tau"], "a": th["a"],
                                                     "metric": [float(x) for x in th["scale"]]}))


if __name__ == "__main__":
    main()
