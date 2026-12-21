"""Fast research loop: description length (bits) of later verified programs under slow + fast learners (no search).

Chronological protocol on one L1 experience order:
  queries   verified programs at stream positions > Q0 (default 512): the same queries for every checkpoint
  slow      the L1 checkpoint at E (E <= Q0): its recognition-conditioned distribution (innate prior at E0)
  memory    verified programs at positions < the query's position, restricted to a window [lo, pos):
              recent   lo = Q0       (experience the slow learner at E has not consolidated)
              all      lo = 0
  fast      Dirichlet posterior around the slow distribution, evidence = kernel-weighted counts of memory programs
Bits under the slow learner alone vs slow + fast, per variant; stratified by whether an earlier verified program of
the same generator family exists (analysis metadata only). Learned variants fit their parameters ONLY on queries
before Q0 with memory before them (prefix), at the same checkpoint. Everything is CPU, seconds to minutes.

    python ng_surrogate.py --run L1_main --ckpts 0,128,512
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))

from swm2.ng import prior as PR  # noqa: E402
from swm2.ws.data import TaskStore  # noqa: E402
from swm2.ws.features import task_features  # noqa: E402
from swm2.ws.learner import WakeSleepLearner  # noqa: E402
from swm2.ws.program import parse  # noqa: E402

WS = Path("/home/user/carc/ws")
RES = HERE.parents[2] / "results" / "swm3" / "nextgen"
THETA = Path("/home/user/carc/ng/theta")
V = len(PR.VOC)
IDX = {n: i for i, n in enumerate(PR.VOC)}
GROUPS = [np.array([IDX[n] for n in ns]) for ns in PR.BYT.values()]


def cvec(expr) -> np.ndarray:
    c = np.zeros(V)
    for n, k in PR.counts(expr).items():
        c[IDX[n]] += k
    return c


def pvec(P: dict) -> np.ndarray:
    return np.array([P[n] for n in PR.VOC])


def post_bits(cq, base, ev, a):
    """bits of counts cq under the per-type Dirichlet posterior (ev + a*base) / (N + a)."""
    P = np.empty(V)
    for g in GROUPS:
        N = ev[g].sum()
        P[g] = (ev[g] + a * base[g]) / (N + a)
    return float(-(cq * np.log2(np.maximum(P, 1e-300))).sum())


class Data:
    def __init__(self, run, S):
        rows = [json.loads(l) for l in (WS / run / "stream.jsonl").open()]
        self.items = []
        for r in rows:
            if not r.get("corpus"):
                continue
            t = S.task(r["tid"])
            m = S.meta(r["tid"])
            self.items.append({"pos": r["pos"], "tid": r["tid"], "c": cvec(parse(r["corpus"])),
                               "f": task_features(t.demo_in, t.demo_out),
                               "fam": "/".join(str(m.get(x)) for x in ("concept", "layout", "selector", "action")),
                               "con": m["concept"]})
        self.F = np.array([it["f"] for it in self.items])
        self.C = np.array([it["c"] for it in self.items])
        self.pos = np.array([it["pos"] for it in self.items])


def slow_bases(L, D: Data) -> np.ndarray:
    """Slow distribution per item (rows): conditioned if a recognizer exists, else the (innate/learned) prior."""
    out = np.empty((len(D.items), V))
    for i, it in enumerate(D.items):
        if L is not None and L.has_recognizer():
            P = PR.from_logw(L.recog.task_logw(it["f"], L.base_logp(), L.cfg.eps_mix))
        elif L is not None:
            P = PR.from_logw(L.rec_prior_logw())
        else:
            P = PR.innate()
        out[i] = pvec(P)
    return out


def kernel_w(fq, Fm, scale, tau):
    d = (Fm - fq) * scale
    return np.exp(-(d * d).sum(1) / (tau * Fm.shape[1]))


def eval_variant(D, base, qidx, lo_of, scale, tau, a, kind="feat", rng=None, perm=None):
    out = []
    for qi in qidx:
        pos = D.pos[qi]
        mem = np.where((D.pos < pos) & (D.pos >= lo_of(pos)))[0]
        b0 = post_bits(D.C[qi], base[qi], np.zeros(V), 1.0)
        if len(mem) == 0 or kind == "none":
            out.append((b0, b0, len(mem)))
            continue
        if kind == "uniform":
            w = np.ones(len(mem))
        elif kind == "shuffled":
            Fm = D.F[perm[mem]]                      # memory programs paired with OTHER tasks' features
            w = kernel_w(D.F[qi], Fm, scale, tau)
        else:
            w = kernel_w(D.F[qi], D.F[mem], scale, tau)
        ev = (w[:, None] * D.C[mem]).sum(0)
        out.append((b0, post_bits(D.C[qi], base[qi], ev, a), len(mem)))
    return out


def summarise(res, D, qidx):
    b0 = np.array([r[0] for r in res])
    b1 = np.array([r[1] for r in res])
    fam_prev = []
    for qi in qidx:
        fam_prev.append(any(D.items[j]["fam"] == D.items[qi]["fam"] for j in np.where(D.pos < D.pos[qi])[0]))
    fam_prev = np.array(fam_prev)
    s = {"n": len(res), "bits_slow": float(b0.mean()), "bits_fast": float(b1.mean()),
         "saved": float((b0 - b1).mean()), "frac_better_1bit": float(((b0 - b1) > 1).mean()),
         "frac_worse_1bit": float(((b1 - b0) > 1).mean())}
    for nm, m in (("with_family_prev", fam_prev), ("no_family_prev", ~fam_prev)):
        if m.any():
            s[nm] = {"n": int(m.sum()), "saved": float((b0[m] - b1[m]).mean())}
    return s


def fit(D, base, tr_idx, lo_of, scale0, kinds=("feat",)):
    """Grid search over (tau, a) and a per-feature scale refinement, minimising mean bits on PREFIX queries."""
    best = None
    for tau in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 8.0):
        for a in (0.5, 1, 2, 4, 8, 16):
            r = eval_variant(D, base, tr_idx, lo_of, scale0, tau, a)
            m = float(np.mean([x[1] for x in r]))
            if best is None or m < best[0]:
                best = (m, tau, a)
    _, tau, a = best
    scale = scale0.copy()
    cur = best[0]
    for _ in range(2):                                  # coordinate descent on feature relevance
        for j in range(len(scale)):
            for mult in (0.0, 0.5, 2.0):
                s2 = scale.copy()
                s2[j] *= mult
                r = eval_variant(D, base, tr_idx, lo_of, s2, tau, a)
                m = float(np.mean([x[1] for x in r]))
                if m < cur - 1e-6:
                    cur, scale = m, s2
    return {"tau": tau, "a": a, "scale": scale, "train_bits": cur, "train_bits_grid": best[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="L1_main")
    ap.add_argument("--ckpts", default="0,128,512")
    ap.add_argument("--q0", type=int, default=512)
    ap.add_argument("--learn", type=int, default=1)
    a = ap.parse_args()
    S = TaskStore(alt=False)
    D = Data(a.run, S)
    q_idx = np.where(D.pos > a.q0)[0]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(D.items))
    sdF = D.F.std(0) + 1e-6
    out = {"run": a.run, "q0": a.q0, "n_queries": int(len(q_idx)), "n_verified": len(D.items), "ckpts": {}}
    for ck in (int(c) for c in a.ckpts.split(",")):
        L = None if ck == 0 else WakeSleepLearner.load(WS / a.run / f"ckpt_E{ck}.pkl.gz")
        base = slow_bases(L, D)
        scale0 = (1.0 / L.recog.sd) if (L is not None and L.recog is not None) else 1.0 / sdF
        res = {}
        for win, lo_of in (("recent", lambda p, q0=a.q0: q0), ("all", lambda p: 0)):
            for kind, tau, aa in (("uniform", 1.0, 2.0), ("uniform", 1.0, 8.0), ("feat", 0.25, 2.0),
                                  ("feat", 1.0, 2.0), ("shuffled", 0.25, 2.0)):
                r = eval_variant(D, base, q_idx, lo_of, scale0, tau, aa, kind=kind, perm=perm)
                res[f"{win}|{kind}|tau{tau}|a{aa}"] = summarise(r, D, q_idx)
            if a.learn:
                tr = np.where((D.pos <= a.q0) & (D.pos > max(ck, 32)))[0] if win == "recent" else \
                    np.where((D.pos <= a.q0) & (D.pos > 32))[0]
                lo_tr = (lambda p, c=ck: c) if win == "recent" else lo_of
                if len(tr) >= 20:
                    th = fit(D, base, tr, lo_tr, scale0)
                    r = eval_variant(D, base, q_idx, lo_of, th["scale"], th["tau"], th["a"])
                    res[f"{win}|learned"] = {**summarise(r, D, q_idx), "theta": {"tau": th["tau"], "a": th["a"],
                                             "n_train": int(len(tr)), "train_bits": th["train_bits"],
                                             "features_zeroed": int((th["scale"] == 0).sum())}}
        out["ckpts"][f"E{ck}"] = res
        for k, v in res.items():
            print(f"E{ck}", k, round(v["bits_slow"], 2), round(v["bits_fast"], 2), "saved", round(v["saved"], 2),
                  "fam_prev", v.get("with_family_prev", {}).get("saved"), "no_fam", v.get("no_family_prev", {}).get("saved"),
                  flush=True)
    RES.mkdir(parents=True, exist_ok=True)
    (RES / f"ng_surrogate_{a.run}.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()


def protocol_v2(run="L1_main", q0=512):
    """Chronologically valid learned updates. theta for a slow learner at E is fitted on queries that the slow learner
    used to build the training bases had NOT consolidated: (E_tr, hi] with base = checkpoint E_tr. Controls: theta fitted
    on shuffled query programs; theta fitted on a shorter prefix (more experience -> better update rule?)."""
    S = TaskStore(alt=False)
    D = Data(run, S)
    test = np.where(D.pos > q0)[0]
    sdF = D.F.std(0) + 1e-6
    Ls = {0: None, 128: WakeSleepLearner.load(WS / run / "ckpt_E128.pkl.gz"),
          512: WakeSleepLearner.load(WS / run / "ckpt_E512.pkl.gz")}
    bases = {c: slow_bases(L, D) for c, L in Ls.items()}
    scale0 = {c: ((1.0 / L.recog.sd) if (L is not None and L.recog is not None) else 1.0 / sdF) for c, L in Ls.items()}
    allmem = lambda p: 0                                    # noqa: E731
    out = {}
    plan = [  # (name, E_test, E_train_base, train window (lo, hi), shuffle_labels)
        ("E0|theta_prefix512", 0, 0, (32, 512), False),
        ("E0|theta_prefix128", 0, 0, (32, 128), False),
        ("E0|theta_shuffled", 0, 0, (32, 512), True),
        ("E128|theta_from_E128_(128,512]", 128, 128, (128, 512), False),
        ("E128|theta_shuffled", 128, 128, (128, 512), True),
        ("E512|theta_from_E128_(128,512]", 512, 128, (128, 512), False),
        ("E512|theta_from_E0_(32,512]", 512, 0, (32, 512), False),
        ("E512|theta_shuffled", 512, 128, (128, 512), True),
    ]
    for name, Et, Etr, (lo, hi), shuf in plan:
        tr = np.where((D.pos > lo) & (D.pos <= hi))[0]
        Dtr = D
        if shuf:                                           # programs permuted among training queries only
            import copy
            Dtr = copy.copy(D)
            Dtr.C = D.C.copy()
            rng = np.random.default_rng(1)
            Dtr.C[tr] = D.C[rng.permutation(tr)]
        th = fit(Dtr, bases[Etr], tr, allmem, scale0[Etr])
        sc = th["scale"] * (scale0[Et] / scale0[Etr])        # same relative feature relevance under the test scaling
        THETA.mkdir(parents=True, exist_ok=True)
        (THETA / f"{run}__{name.replace('|', '__').replace('(', '').replace(']', '').replace(',', '-')}.json").write_text(
            json.dumps({"tau": th["tau"], "a": th["a"], "metric": [float(x) for x in sc], "E_test": Et,
                        "E_train_base": Etr, "window": [lo, hi], "shuffled": shuf}))
        r = eval_variant(D, bases[Et], test, allmem, sc, th["tau"], th["a"])
        fixed = eval_variant(D, bases[Et], test, allmem, scale0[Et], 0.25, 2.0)
        out[name] = {"learned": summarise(r, D, test), "fixed_default": summarise(fixed, D, test),
                     "theta": {"tau": th["tau"], "a": th["a"], "n_train": int(len(tr)),
                               "features_zeroed": int((th["scale"] == 0).sum())}}
        print(name, "slow", round(out[name]["learned"]["bits_slow"], 2), "learned_saved",
              round(out[name]["learned"]["saved"], 2), "fixed_saved", round(out[name]["fixed_default"]["saved"], 2),
              out[name]["theta"], flush=True)
    (RES / f"ng_surrogate_v2_{run}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def gate_feats(D, base, qi, mem, scale, tau):
    w = kernel_w(D.F[qi], D.F[mem], scale, tau) if len(mem) else np.zeros(0)
    ev = (w[:, None] * D.C[mem]).sum(0) if len(mem) else np.zeros(V)
    mass = float(w.sum())
    neff = float(w.sum() ** 2 / max((w * w).sum(), 1e-12)) if len(mem) else 0.0
    g = GROUPS[list(PR.BYT).index("G")]
    pb = base[qi][g] / base[qi][g].sum()
    h_slow = float(-(pb * np.log(pb + 1e-12)).sum())
    phi = np.array([1.0, math.log1p(mass), math.log1p(neff), h_slow, float(w.max()) if len(w) else 0.0])
    return ev, phi


def gate_bits(D, base, idx, lo_of, scale, tau, theta, cache=None):
    out = []
    for qi in idx:
        key = qi
        if cache is not None and key in cache:
            ev, phi = cache[key]
        else:
            pos = D.pos[qi]
            mem = np.where((D.pos < pos) & (D.pos >= lo_of(pos)))[0]
            ev, phi = gate_feats(D, base, qi, mem, scale, tau)
            if cache is not None:
                cache[key] = (ev, phi)
        a = math.exp(float(np.clip(theta @ phi, -6, 8)))
        b0 = post_bits(D.C[qi], base[qi], np.zeros(V), 1.0)
        out.append((b0, post_bits(D.C[qi], base[qi], ev, a), 0))
    return out


def fit_gate(D, base, tr, lo_of, scale, tau, a0):
    theta = np.array([math.log(a0), 0, 0, 0, 0], dtype=float)
    cache = {}
    cur = float(np.mean([x[1] for x in gate_bits(D, base, tr, lo_of, scale, tau, theta, cache)]))
    for step in (1.0, 0.5, 0.25, 0.1):
        improved = True
        while improved:
            improved = False
            for j in range(len(theta)):
                for d in (-step, step):
                    t2 = theta.copy()
                    t2[j] += d
                    m = float(np.mean([x[1] for x in gate_bits(D, base, tr, lo_of, scale, tau, t2, cache)]))
                    if m < cur - 1e-6:
                        cur, theta, improved = m, t2, True
    return theta, cur


def protocol_gate(run="L1_main", q0=512):
    """Learned per-query gate a_q = exp(theta . phi_q) on top of the learned kernel (protocol_v2 thetas)."""
    import copy
    S = TaskStore(alt=False)
    D = Data(run, S)
    test = np.where(D.pos > q0)[0]
    Ls = {0: None, 128: WakeSleepLearner.load(WS / run / "ckpt_E128.pkl.gz"),
          512: WakeSleepLearner.load(WS / run / "ckpt_E512.pkl.gz")}
    bases = {c: slow_bases(L, D) for c, L in Ls.items()}
    allmem = lambda p: 0                                    # noqa: E731
    plan = [("E0", 0, 0, (32, 512), "E0__theta_prefix512"),
            ("E128", 128, 128, (128, 512), "E128__theta_from_E128_128-512"),
            ("E512", 512, 128, (128, 512), "E512__theta_from_E128_128-512")]
    out = {}
    for name, Et, Etr, (lo, hi), thname in plan:
        th = json.loads((THETA / f"{run}__{thname}.json").read_text())
        sc_test = np.array(th["metric"])
        # the kernel scale saved is expressed for the test checkpoint; rebuild the training-base scale
        sdF = D.F.std(0) + 1e-6
        s_tr = (1.0 / Ls[Etr].recog.sd) if (Ls[Etr] is not None and Ls[Etr].recog is not None) else 1.0 / sdF
        s_te = (1.0 / Ls[Et].recog.sd) if (Ls[Et] is not None and Ls[Et].recog is not None) else 1.0 / sdF
        sc_tr = sc_test * s_tr / s_te
        tr = np.where((D.pos > lo) & (D.pos <= hi))[0]
        theta, trb = fit_gate(D, bases[Etr], tr, allmem, sc_tr, th["tau"], th["a"])
        rg = gate_bits(D, bases[Et], test, allmem, sc_test, th["tau"], theta)
        rk = eval_variant(D, bases[Et], test, allmem, sc_test, th["tau"], th["a"])
        Dsh = copy.copy(D)
        Dsh.C = D.C.copy()
        Dsh.C[tr] = D.C[np.random.default_rng(2).permutation(tr)]
        theta_sh, _ = fit_gate(Dsh, bases[Etr], tr, allmem, sc_tr, th["tau"], th["a"])
        rs = gate_bits(D, bases[Et], test, allmem, sc_test, th["tau"], theta_sh)
        out[name] = {"learned_kernel_global_a": summarise(rk, D, test), "learned_gate": summarise(rg, D, test),
                     "gate_shuffled": summarise(rs, D, test), "theta": [round(x, 3) for x in theta],
                     "theta_shuffled": [round(x, 3) for x in theta_sh]}
        print(name, "kernel+a", round(out[name]["learned_kernel_global_a"]["saved"], 2), "gate",
              round(out[name]["learned_gate"]["saved"], 2), "gate_shuf", round(out[name]["gate_shuffled"]["saved"], 2),
              "theta", out[name]["theta"], flush=True)
    (RES / f"ng_surrogate_gate_{run}.json").write_text(json.dumps(out, indent=1, default=float))
