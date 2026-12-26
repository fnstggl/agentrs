"""E2a: does experience teach the learner to choose better experiments? Frozen protocol: results/swm3/efficiency/PROTOCOL.md.

Choosers only collect query sequences; learners are replayed on exactly those sequences. Commands, in order:
    python e2_active.py seq --set training --choosers random diverse32 diverse512 disagreement disagreement+ probe
    python e2_active.py replay --set training --sources random --kinds tree dnf junta vote fringe
    python e2_active.py replay --set training --sources diverse32 diverse512 disagreement disagreement+ probe --kinds REF
    python e2_active.py select                         # reference learner, diverse c and strongest fixed chooser (training families only)
    python e2_active.py train                          # learned choosers and update rules on nested prefixes of training families, three orders
    python e2_active.py seq --set exploratory --choosers random diverseC disagreement disagreement+ probe learned
    python e2_active.py replay --set exploratory ...   # full list: "Reproduce" in results/swm3/efficiency/RESULTS.md
    python e2_active.py durable                        # training families only
    python e2_active.py report --set exploratory
Data: /home/user/carc/eff/e2/data.pkl from e2_data.py. Raw sequences and rows stay under /home/user/carc/eff/e2.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import effcommon as C                                                                     # noqa: F401  (one thread per process, before numpy)

import numpy as np

from e2_data import score_mask, score_vectors
from effcommon import RAW, RES, boot, key_of, run_jobs
from swm2.al.boolean import INFER, Feats, NetOracle, TableOracle, fit, scores
from swm2.al.query import BUDGETS, State, cand_features, choose, replay

OUT, CENSOR, ORDER_SEED, ORDERS = RAW / "e2", 4096, 20261226, 3
PREFIXES = (1, 4, 8, 16)
_G: dict = {}


def sets():
    if "sets" not in _G:
        with (OUT / "data.pkl").open("rb") as h:
            _G["sets"] = pickle.load(h)
    return _G["sets"]


def tasks(s: str) -> list:
    return [(s, nm, i) for nm, e in sorted(sets()[s].items()) for i in range(len(e["outputs"]))]


def oracle(s: str, nm: str, i: int):
    e = sets()[s][nm]
    o = e["outputs"][i]
    if e["kind"] == "table":
        return TableOracle(e["n"], o["on"], o["care"], score_mask(nm, e["n"]))
    key = ("eval", s, nm)
    if key not in _G:                                                                     # all outputs of the circuit on its scoring vectors, once
        from swm2.al.boolean import bits_of, int_of
        from swm2.sl.bools import simulate
        X = score_vectors(nm, e["n"])
        sims = simulate(e["net"], [int_of(X[:, t]) for t in range(e["n"])], (1 << len(X)) - 1)
        _G[key] = (X, {j: bits_of(v, len(X)).astype(np.uint8) for j, v in enumerate(sims)})
    X, ys = _G[key]
    return NetOracle(e["net"], o["out"], e["n"], X, ys[o["out"]])


def family(s, nm):
    return sets()[s][nm]["family"]


def sparse(s, nm, i):
    o = sets()[s][nm]["outputs"][i]
    return min(o["score_pos"], o["score_neg"]) < 8


def task_seed(s, nm, i):
    return [sum(map(ord, s)), sum(map(ord, nm)) * 7 + len(nm), i, 2026]


def families_order(o: int) -> list:
    fam = sorted({e["family"] for e in sets()["training"].values()})
    return [fam[j] for j in np.random.default_rng([ORDER_SEED, o]).permutation(len(fam))]


def amend():
    p = RES / "e2_selection.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ------------------------------------------------------------------------------------------------ sequences


def variant(v: str):
    """'random', 'diverse32', 'disagreement', 'probe', 'learned:k:order' -> (chooser, c, k, order)."""
    if v.startswith("diverse"):
        return "diverse", int(v[7:] or 512), None, None
    if v.startswith("learned"):
        _, k, o = (v.split(":") + ["0", "0"])[:3]
        return "learned", 512, int(k), int(o)
    return v, 512, None, None


def scorer_of(k: int, o: int):
    if k == 0:
        return None
    key = ("scorer", k, o)
    if key not in _G:
        with (OUT / "learned.pkl").open("rb") as h:
            _G[key] = pickle.load(h)["chooser"][f"{k}:{o}"]
    w = _G[key]
    return lambda F: _poly(F, w["mu"], w["sd"]) @ w["w"]


def seq_path(s, nm, i, v):
    return OUT / "seq" / s / f"{key_of({'n': nm, 'i': i, 'v': v})}.npz"


def _seq(j):
    s, nm, i, v = j["set"], j["name"], j["out"], j["variant"]
    o = oracle(s, nm, i)
    base, _, seed = v.partition("@")                                                       # "probe@1": another seed for the chooser's own choices
    ch, c, k, od = variant(base)
    t0 = time.process_time()
    st = choose(o, ch, task_seed(s, nm, i), task_seed(s, nm, i) + [sum(map(ord, base))] + ([int(seed)] if seed else []),
                scorer=scorer_of(k, od) if ch == "learned" else None, c=c)
    cpu = time.process_time() - t0
    p = seq_path(s, nm, i, v)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, X=pack_seq(st.X, o.n), n=o.n, Y=np.array(st.Y, np.int8))
    return {"asked": st.count, "dc": int(sum(y < 0 for y in st.Y)), "cpu": round(cpu, 3), "picked": getattr(st, "picked", 0), "picked_nb": getattr(st, "picked_nb", 0)}


def pack_seq(X: list, n: int) -> np.ndarray:
    """Queries as packed bits, one row each. An output whose pool is empty (every vector of a 4-input circuit is a scoring vector)
    has no rows: every chooser then asks nothing and every learner gives the fallback."""
    return np.packbits(np.array(X, dtype=np.uint8).reshape(-1, n), axis=1)


def unpack_seq(P: np.ndarray, n: int) -> np.ndarray:
    return np.unpackbits(P, axis=1)[:, :n]


def load_seq(s, nm, i, v):
    z = np.load(seq_path(s, nm, i, v))
    return unpack_seq(z["X"], int(z["n"])), z["Y"].astype(int)


def seqs(a):
    jobs = [{"set": a.set, "name": nm, "out": i, "variant": v} for _, nm, i in tasks(a.set) for v in expand(a.choosers)]
    jobs.sort(key=lambda j: -sets()[a.set][j["name"]]["n"])
    run_jobs(OUT / f"seq_{a.set}.jsonl", jobs, _seq, a.workers)


def expand(vs: list) -> list:
    out = []
    for v in vs:
        if v == "learned":
            out += ["learned:0:0"] + [f"learned:{k}:{o}" for k in PREFIXES for o in range(ORDERS)] + [f"learned:{len(families_order(0))}:0"]
        elif v == "diverseC":
            out.append(f"diverse{amend().get('diverse c', 512)}")
        else:
            out.append(v)
    return out


# ------------------------------------------------------------------------------------------------ replay


def combos_of(names: list) -> dict:
    out = {}
    for nm in names:
        if nm == "combo:0":
            out[nm] = np.r_[np.ones(len(INFER)), 0.0]
        else:
            if "learned_all" not in _G:
                with (OUT / "learned.pkl").open("rb") as h:
                    _G["learned_all"] = pickle.load(h)
            out[nm] = _G["learned_all"]["update"][nm.split(":", 1)[1]]
    return out


def _replay(j):
    s, nm, i, v = j["set"], j["name"], j["out"], j["variant"]
    o = oracle(s, nm, i)
    X, Y = load_seq(s, nm, i, v)
    kinds = [k for k in j["kinds"] if not k.startswith("combo")]
    combos = combos_of([k for k in j["kinds"] if k.startswith("combo")])
    if combos:
        kinds = list(INFER) + [k for k in kinds if k not in INFER]
    t0 = time.process_time()
    r = replay(o, X, Y, kinds, task_seed(s, nm, i) + [5], combos=combos, combo_kinds=INFER if combos else None)
    return {"curves": r, "cpu": round(time.process_time() - t0, 3)}


def replays(a):
    kinds = [amend()["reference learner"] if k == "REF" else k for k in a.kinds]
    jobs = [{"set": a.set, "name": nm, "out": i, "variant": v, "kinds": kinds} for _, nm, i in tasks(a.set) for v in expand(a.sources)]
    jobs.sort(key=lambda j: -sets()[a.set][j["name"]]["n"])
    run_jobs(OUT / f"replay_{a.set}.jsonl", jobs, _replay, a.workers)


# ------------------------------------------------------------------------------------------------ measures


def area(curve: list) -> float:
    return float(np.mean([c["berr"] for c in curve]))


def q_at(curve: list, thr: float) -> int:
    for b, c in zip(BUDGETS, curve):
        if c["berr"] <= thr:
            return b
    return CENSOR


def table(s: str) -> dict:
    """{(variant, learner): {(name, out): curve}} from every replay of set s."""
    if ("table", s) not in _G:
        T = {}
        for line in (OUT / f"replay_{s}.jsonl").open():
            r = json.loads(line)
            for kd, cv in r["curves"].items():
                T.setdefault((r["variant"], kd), {})[(r["name"], r["out"])] = cv
        _G[("table", s)] = T
    return _G[("table", s)]


def fam_values(s, vals: dict, keep_sparse=False) -> tuple:
    v = {k: x for k, x in vals.items() if keep_sparse == sparse(s, *k) and k not in _G.get("drop", ())}
    return v, {k: family(s, k[0]) for k in v}


def fam_boot(s, vals: dict, keep_sparse=False) -> list:
    """Family-averaged mean: outputs averaged within a family, then families averaged; bootstrap over families."""
    v, cl = fam_values(s, vals, keep_sparse)
    fm = {}
    for k, x in v.items():
        fm.setdefault(cl[k], []).append(x)
    fv = {f: float(np.mean(x)) for f, x in fm.items()}
    return boot(fv, {f: f for f in fv})


def fam_mean(s, vals: dict, keep_sparse=False) -> float:
    """Family-averaged mean without a bootstrap."""
    v, cl = fam_values(s, vals, keep_sparse)
    fm = {}
    for k, x in v.items():
        fm.setdefault(cl[k], []).append(x)
    return float(np.mean([np.mean(x) for x in fm.values()]))


def contrast(s, a_key, b_key, f=area, keep_sparse=False):
    T = table(s)
    A, B = T.get(a_key, {}), T.get(b_key, {})
    return fam_boot(s, {k: f(A[k]) - f(B[k]) for k in A if k in B}, keep_sparse)


def contrasts(s, T, ref, best, full, nfam, dv) -> dict:
    """The registered contrasts (area; negative = better)."""
    c = {}
    c["S1 disagreement - random"] = contrast(s, ("disagreement", ref), ("random", ref))
    c["S1b disagreement+ - random"] = contrast(s, ("disagreement+", ref), ("random", ref))
    c["S2 probe - random"] = contrast(s, ("probe", ref), ("random", ref))
    c["S3 diverse - random"] = contrast(s, (dv, ref), ("random", ref))
    c["S4 learned chooser (all training families) - strongest fixed"] = contrast(s, (full, ref), (best, ref))
    c["S4b learned chooser untrained (k=0) - strongest fixed"] = contrast(s, ("learned:0:0", ref), (best, ref))
    for k in PREFIXES:
        vs = [f"learned:{k}:{o}" for o in range(ORDERS) if (f"learned:{k}:{o}", ref) in T]
        if vs:
            mean_k = {kk: float(np.mean([area(T[(v, ref)][kk]) for v in vs])) - area(T[(full, ref)][kk]) for kk in T[(full, ref)] if all(kk in T[(v, ref)] for v in vs)}
            c[f"S5 learned k=all - k={k} (mean of {len(vs)} orders)"] = fam_boot(s, {kk: -x for kk, x in mean_k.items()})
            c[f"S5 order spread at k={k}: area per order"] = [fam_boot(s, {kk: area(cv) for kk, cv in T[(v, ref)].items()})[0] for v in vs]
    c["S5 learned k=all - k=0"] = contrast(s, (full, ref), ("learned:0:0", ref))
    for src in ("random", best):
        if (src, f"combo:{nfam}:0") in T:
            c[f"X1 learned update rule (k=all) - equal weights, {src} sequences"] = contrast(s, (src, f"combo:{nfam}:0"), (src, "combo:0"))
            for k in PREFIXES:
                if (src, f"combo:{k}:0") in T:
                    c[f"X1 update rule k={k} (order 0) - equal weights, {src} sequences"] = contrast(s, (src, f"combo:{k}:0"), (src, "combo:0"))
    bestx = min([kd for kd in INFER if ("random", kd) in T], key=lambda kd: fam_boot(s, {k: area(cv) for k, cv in T[("random", kd)].items()})[0])
    c[f"X2 best fixed inference ({bestx}) - tree, random sequences"] = contrast(s, ("random", bestx), ("random", "tree"))
    if ("probe", "junta") in T and ("random", "junta") in T:
        A, B, Cc, D = T[("probe", "junta")], T[("probe", "tree")], T[("random", "junta")], T[("random", "tree")]
        c["X3 (junta - tree) on probe minus on random sequences"] = fam_boot(s, {k: (area(A[k]) - area(B[k])) - (area(Cc[k]) - area(D[k])) for k in A if k in B and k in Cc and k in D})
    for src in ("random", best, full):
        if (src, "fringe") in T and (src, "tree") in T:
            c[f"R1 fringe (invents features) - tree, {src} sequences"] = contrast(s, (src, "fringe"), (src, "tree"))
    if (best, "fringe") in T and (full, "fringe") in T:
        c["R2 2x2: learned chooser with fringe - strongest fixed with tree"] = contrast(s, (full, "fringe"), (best, "tree"))
        c["R2 2x2: learned - strongest fixed, both with fringe"] = contrast(s, (full, "fringe"), (best, "fringe"))
    if ("random", "mlp") in T:
        c["N1 network - reference learner, random sequences"] = contrast(s, ("random", "mlp"), ("random", ref))
        if (best, "mlp") in T:
            c["N1 network - reference learner, strongest fixed sequences"] = contrast(s, (best, "mlp"), (best, ref))
            c["N1 whole system: network with strongest fixed queries - network with random queries"] = contrast(s, (best, "mlp"), ("random", "mlp"))
    return c


# ------------------------------------------------------------------------------------------------ selection on training families


def select(a):
    s = "training"
    T = table(s)
    res = {"rule": "lowest family-averaged primary area on training families (PROTOCOL.md)"}
    kinds = {kd: fam_boot(s, {k: area(c) for k, c in T[("random", kd)].items()}) for kd in INFER if ("random", kd) in T}
    ref = min(kinds, key=lambda kd: kinds[kd][0])
    res["inference under random queries"] = kinds
    res["reference learner"] = ref
    fixed = [v for v in ("random", "diverse32", "diverse512", "disagreement", "disagreement+", "probe") if (v, ref) in T]
    ch = {v: fam_boot(s, {k: area(c) for k, c in T[(v, ref)].items()}) for v in fixed}
    res["choosers with the reference learner"] = ch
    res["diverse c"] = 32 if ch.get("diverse32", [9])[0] <= ch.get("diverse512", [9])[0] else 512
    best = min([v for v in ch if not v.startswith("diverse") or v == f"diverse{res['diverse c']}"], key=lambda v: ch[v][0])
    res["strongest fixed chooser"] = best
    print(json.dumps(res, indent=1))
    (RES / "e2_selection.json").write_text(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------ training learned components


def _poly(F, mu=None, sd=None):
    F = np.asarray(F, float)
    i, j = np.triu_indices(F.shape[1])
    P = np.concatenate([F, F[:, i] * F[:, j]], 1)
    return (P - mu) / sd if mu is not None else P


def _state(j):
    """Branch 64 random and 64 one-input candidates from a state on a training output; measure the change of the reference learner's balanced
    error on that circuit's scoring vectors (a training-only probe set). Also: the five learners' predictions for fitting update rules."""
    s, nm, i = "training", j["name"], j["out"]
    o = oracle(s, nm, i)
    ref = j["ref"]
    X, Y = load_seq(s, nm, i, j["via"])
    b = min(j["budget"], len(Y))
    rng = np.random.default_rng([j["rep"], i, len(nm), 77])
    st = State(o, rng)
    st.X, st.Y, st.known = [x for x in X[:b]], [int(y) for y in Y[:b]], {x.tobytes() for x in X[:b]}
    Xl, Yl = st.labelled()
    if len(Yl) < 2 or Yl.min() == Yl.max():
        return {"skip": 1}
    t0 = time.process_time()
    Fe = o.eval_X
    base = scores(fit(ref, Xl, Yl, Feats(o.n), np.random.default_rng(1)).predict(Fe), o.eval_y)["berr"]
    cand, flip = st.candidates(64, True)
    from swm2.al.boolean import fit_vote
    p = fit_vote(Xl.astype(bool), Yl, rng).frac(cand.astype(bool))
    Fc = cand_features(st, cand, flip, p)
    lab = o.ask(cand)
    gain = []
    for x, v in zip(cand, lab):
        if v < 0:
            gain.append(0.0)
            continue
        h = fit(ref, np.vstack([Xl, x]), np.r_[Yl, v].astype(np.uint8), Feats(o.n), np.random.default_rng(1))
        gain.append(base - scores(h.predict(Fe), o.eval_y)["berr"])                       # positive = error falls
    pos, neg = np.flatnonzero(o.eval_y == 1), np.flatnonzero(o.eval_y == 0)
    sel = np.r_[rng.choice(pos, min(128, len(pos)), replace=False), rng.choice(neg, min(128, len(neg)), replace=False)]
    preds = [fit(kd, Xl, Yl, Feats(o.n), np.random.default_rng(1)).predict(Fe[sel]).tolist() for kd in INFER]
    return {"F": Fc.round(5).tolist(), "gain": np.round(gain, 6).tolist(), "preds": preds, "truth": o.eval_y[sel].tolist(),
            "branches": int(len(cand)), "labels": int(b + len(cand)), "cpu": round(time.process_time() - t0, 2)}


def train(a):
    ref = amend()["reference learner"]
    jobs = []
    for _, nm, i in tasks("training"):
        for rep in range(1):                                                               # one state per training output (fringe refits are slow)
            r = np.random.default_rng([ORDER_SEED, i, rep, len(nm)])
            jobs.append({"name": nm, "out": i, "rep": rep, "ref": ref, "via": ["random", "disagreement", "probe"][int(r.integers(3))],
                         "budget": int(2 ** r.integers(4, 11))})
    rows = [r for r in run_jobs(OUT / "train_states.jsonl", jobs, _state, a.workers) if "skip" not in r and len(r["F"])]
    fam_of = lambda r: family("training", r["name"])
    out, info = {"chooser": {}, "update": {}}, {"reference learner": ref, "states": len(rows)}
    nfam = len(families_order(0))
    for k in PREFIXES + (nfam,):
        for od in range(ORDERS if k < nfam else 1):
            use = set(families_order(od)[:k])
            R = [r for r in rows if fam_of(r) in use]
            F = np.concatenate([np.array(r["F"]) for r in R])
            g = np.concatenate([np.array(r["gain"]) for r in R])
            P = _poly(F)
            mu, sd = P.mean(0), P.std(0) + 1e-9
            Z = (P - mu) / sd
            w = np.linalg.solve(Z.T @ Z + 10.0 * len(Z) / 1000 * np.eye(Z.shape[1]), Z.T @ (g - g.mean()))
            Xc = np.concatenate([np.stack([2.0 * np.array(p) - 1 for p in r["preds"]] + [np.ones(len(r["truth"]))], 1) for r in R])
            y = np.concatenate([np.array(r["truth"]) for r in R])
            cw = np.zeros(Xc.shape[1])
            for _ in range(50):
                pr = 1 / (1 + np.exp(-Xc @ cw))
                H = Xc.T @ (Xc * (pr * (1 - pr))[:, None]) + 1e-2 * np.eye(len(cw))
                cw -= np.linalg.solve(H, Xc.T @ (pr - y) + 1e-2 * cw)
            key = f"{k}:{od}"
            out["chooser"][key] = {"w": w, "mu": mu, "sd": sd}
            out["update"][key] = cw
            info[key] = {"families": sorted(use), "states": len(R), "branches": int(sum(r["branches"] for r in R)), "labels": int(sum(r["labels"] for r in R)),
                         "cpu seconds": round(sum(r["cpu"] for r in R), 1), "scorer fit correlation": round(float(np.corrcoef(Z @ w, g)[0, 1]), 3),
                         "update weights (tree, dnf, junta, vote, fringe, bias)": np.round(cw, 2).tolist()}
            print(key, {x: y for x, y in info[key].items() if x != "families"}, flush=True)
    with (OUT / "learned.pkl").open("wb") as h:
        pickle.dump(out, h)
    (RES / "e2_learned_components.json").write_text(json.dumps(info, indent=1))


# ------------------------------------------------------------------------------------------------ durable learning (training families only)


class NN:
    """Raw observations kept as memory, read by nearest neighbour (ties: first stored)."""

    def __init__(self, X, Y):
        self.X, self.Y = X.astype(np.float32), Y

    def predict(self, Q):
        q = Q.astype(np.float32)
        d = q.shape[1] - (q @ self.X.T + (1 - q) @ (1 - self.X.T))
        return self.Y[np.argmin(d, 1)].astype(np.uint8)


def rule_bits(h, n_feat: int) -> int:
    T = h.model
    if hasattr(T, "feat"):
        inner = sum(1 for f in T.feat if f >= 0)
        return int(inner * (np.ceil(np.log2(max(2, n_feat))) + 1) + (len(T.feat) - inner))
    return 64


def _durable(j):
    """A training circuit in file order. After output t, fork: keep its rule (a feature), keep its raw observations at matched memory, or discard;
    replay the next four outputs on the strongest fixed chooser's sequences. Also the zero-label error of the kept rule on the next output."""
    s, nm, ref, ch = "training", j["name"], j["ref"], j["chooser"]
    e = sets()[s][nm]
    res = []
    for t in range(len(e["outputs"]) - 1):
        o = oracle(s, nm, t)
        X, Y = load_seq(s, nm, t, ch)
        m = Y >= 0
        h = fit(ref, X[m], Y[m].astype(np.uint8), Feats(o.n), np.random.default_rng(1))
        bits = rule_bits(h, o.n)
        keep = max(1, bits // (o.n + 1))
        nn = NN(X[m][-keep:], Y[m][-keep:].astype(np.uint8))
        for u in range(t + 1, min(t + 5, len(e["outputs"]))):
            o2 = oracle(s, nm, u)
            X2, Y2 = load_seq(s, nm, u, ch)
            row = {"t": t, "u": u, "rule bits": bits, "observations kept": keep,
                   "zero-label berr of the kept rule": scores(h.predict(o2.eval_X), o2.eval_y)["berr"],
                   "zero-label berr of the kept observations": scores(nn.predict(o2.eval_X), o2.eval_y)["berr"]}
            for lab, extra in (("rule", [("model", h)]), ("observations", [("model", nn)]), ("discard", [])):
                r = replay(o2, X2, Y2, [ref], task_seed(s, nm, u) + [5], feats=Feats(o2.n, extra))
                row[lab] = area(r[ref])
            res.append(row)
    return {"rows": res}


def durable(a):
    sel = amend()
    jobs = [{"name": nm, "ref": sel["reference learner"], "chooser": sel["strongest fixed chooser"]} for nm, e in sorted(sets()["training"].items())
            if len(e["outputs"]) > 1]
    R = run_jobs(OUT / "durable.jsonl", jobs, _durable, a.workers)
    vals = {lab: {} for lab in ("rule - discard", "observations - discard", "rule - observations", "zero-label: rule", "zero-label: observations")}
    for r in R:
        for x in r["rows"]:
            k = (r["name"], x["t"], x["u"])
            vals["rule - discard"][k] = x["rule"] - x["discard"]
            vals["observations - discard"][k] = x["observations"] - x["discard"]
            vals["rule - observations"][k] = x["rule"] - x["observations"]
            vals["zero-label: rule"][k] = x["zero-label berr of the kept rule"]
            vals["zero-label: observations"][k] = x["zero-label berr of the kept observations"]
    out = {lab: boot(v, {k: family("training", k[0]) for k in v}) for lab, v in vals.items()}
    out["pairs"] = len(vals["rule - discard"])
    print(json.dumps(out, indent=1))
    (RES / "e2_durable.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------ report


def report(a):
    s, T, sel = a.set, table(a.set), amend()
    ref, best = sel["reference learner"], sel["strongest fixed chooser"]
    nfam = len(families_order(0))
    res = {"set": s, "reference learner": ref, "strongest fixed chooser": best, "outputs": len(tasks(s)),
           "sparse outputs": sum(sparse(s, nm, i) for _, nm, i in tasks(s)), "families": len({family(s, nm) for _, nm, _ in tasks(s)})}
    lv = sorted({v for v, _ in T})
    res["primary area (family-averaged), non-sparse"] = {f"{v} / {kd}": fam_boot(s, {k: area(c) for k, c in T[(v, kd)].items()})
                                                         for v, kd in sorted(T)}
    res["non-sparse outputs per entry (entries with fewer outputs are not comparable in the table; contrasts are always paired)"] = {
        f"{v} / {kd}": sum(not sparse(s, *k) for k in T[(v, kd)]) for v, kd in sorted(T)}
    res["primary area, sparse outputs"] = {f"{v} / {kd}": fam_boot(s, {k: area(c) for k, c in T[(v, kd)].items()}, True) for v, kd in sorted(T)}
    for thr in (0.05, 0.01):
        res[f"share reaching balanced error <= {thr} by budget, %"] = {
            f"{v} / {kd}": [round(100 * float(np.mean([c[i]["berr"] <= thr for k, c in T[(v, kd)].items() if not sparse(s, *k)])), 1) for i in range(len(BUDGETS))]
            for v, kd in sorted(T) if kd == ref or v == "random"}
    res["at 2048 queries (non-sparse): raw accuracy, exact %, worst-class recall"] = {
        f"{v} / {kd}": [round(float(np.mean([c[-1]["acc"] for k, c in T[(v, kd)].items() if not sparse(s, *k)])), 4),
                        round(100 * float(np.mean([c[-1]["exact"] for k, c in T[(v, kd)].items() if not sparse(s, *k)])), 1),
                        round(float(np.mean([c[-1]["worst"] for k, c in T[(v, kd)].items() if not sparse(s, *k)])), 4)] for v, kd in sorted(T)}
    res["acquisition curves: family-averaged balanced error at each budget (non-sparse)"] = {
        "budgets": list(BUDGETS), **{f"{v} / {kd}": [round(fam_mean(s, {k: cv[i]["berr"] for k, cv in T[(v, kd)].items()}), 4) for i in range(len(BUDGETS))]
                                     for v, kd in sorted(T) if "@" not in v}}
    dv = f"diverse{amend().get('diverse c', 512)}"
    full = f"learned:{nfam}:0"
    res["contrasts (area; negative = better)"] = c = contrasts(s, T, ref, best, full, nfam, dv)
    emp = {(r["name"], r["out"]) for r in map(json.loads, (OUT / f"seq_{s}.jsonl").open()) if r["variant"] == "random" and r["asked"] == 0}
    if emp:                                                                               # 4-input circuits: every vector is a scoring vector
        res["outputs whose pool is empty: every chooser asks nothing, every learner gives the fallback"] = {
            "outputs": len(emp), "non-sparse": sum(not sparse(s, *k) for k in emp), "circuits": sorted({k[0] for k in emp}),
            "families with no other circuit": sorted({family(s, k[0]) for k in emp} - {family(s, nm) for _, nm, i in tasks(s) if (nm, i) not in emp})}
        _G["drop"] = emp
        res["sensitivity (not registered): contrasts without empty-pool outputs"] = contrasts(s, T, ref, best, full, nfam, dv)
        _G.pop("drop")
    res["Z zero-label balanced error"] = "0.5 for every variant: with no label, every learner falls back to a constant, and no input-dependent prior transfers across circuits"
    q = {}
    for v in ("random", best, full):
        if (v, ref) in T:
            q[v] = {kk: q_at(cv, 0.05) for kk, cv in T[(v, ref)].items() if not sparse(s, *kk)}
    if full in q and best in q:
        r = {kk: np.log2(q[best][kk] / q[full][kk]) for kk in q[full] if kk in q[best]}
        b_ = fam_boot(s, r)
        res["queries to balanced error <= 0.05: ratio strongest fixed / learned (geometric, family-averaged)"] = [round(2 ** x, 3) for x in b_]
    if "random" in q and best in q:
        r = {kk: np.log2(q["random"][kk] / q[best][kk]) for kk in q[best] if kk in q["random"]}
        res["queries to balanced error <= 0.05: ratio random / strongest fixed"] = [round(2 ** x, 3) for x in fam_boot(s, r)]
    S = [json.loads(l) for l in (OUT / f"seq_{s}.jsonl").open()]
    res["chooser CPU seconds per task (mean)"] = {v: round(float(np.mean([r["cpu"] for r in S if r["variant"] == v])), 3) for v in sorted({r["variant"] for r in S})}
    res["share of chosen queries that change one input of an asked vector, %"] = {
        v: round(100 * sum(r["picked_nb"] for r in S if r["variant"] == v) / max(1, sum(r["picked"] for r in S if r["variant"] == v)), 1)
        for v in sorted({r["variant"] for r in S}) if v.startswith("learned") or v == "disagreement+"}
    res["costs"] = costs(s, T, ref, best, full, q)
    sd = {}
    for v in sorted({v for v, kd in T if "@" in v and kd == ref}):                        # seed sensitivity: the chooser's own random choices
        b = v.split("@")[0]
        sd.setdefault(b, [fam_boot(s, {k: area(c) for k, c in T[(b, ref)].items()})[0]] if (b, ref) in T else [])
        sd[b].append(fam_boot(s, {k: area(c) for k, c in T[(v, ref)].items()})[0])
    if sd:
        res["seed sensitivity: family-averaged area per chooser seed"] = sd
        tags = sorted({v.split("@")[1] for v, kd in T if "@" in v})
        res["seed sensitivity: S4 per seed"] = [contrast(s, (f"{full}@{t}", ref), (f"{best}@{t}", ref)) for t in tags
                                                if (f"{full}@{t}", ref) in T and (f"{best}@{t}", ref) in T]
    per = {}
    for v, kd in ((v, kd) for v, kd in sorted(T) if kd == ref):
        fm = {}
        for k, cv in T[(v, kd)].items():
            if not sparse(s, *k):
                fm.setdefault(family(s, k[0]), []).append(area(cv))
        per[v] = {f: round(float(np.mean(x)), 4) for f, x in sorted(fm.items())}
    res["per family area with the reference learner"] = per
    print(json.dumps({k: v for k, v in res.items() if not k.startswith("per family")}, indent=1))
    (RES / f"e2_{s}.json").write_text(json.dumps(res, indent=1))


def costs(s, T, ref, best, full, q) -> dict:
    """Cold-start and per-task costs in labels and CPU; cumulative cost over new tasks and the break-even workload, if any."""
    out = {}
    f = OUT / "train_states.jsonl"
    if f.exists():
        R = [json.loads(l) for l in f.open()]
        R = [r for r in R if "skip" not in r and len(r["F"])]
        out["chooser training (all training families): states, branches, labels, CPU seconds"] = [len(R), int(sum(r["branches"] for r in R)),
                                                                                                int(sum(r["labels"] for r in R)), round(sum(r["cpu"] for r in R), 1)]
        train_labels = int(sum(r["labels"] for r in R))
    else:
        train_labels = 0
    S = [json.loads(l) for l in (OUT / f"seq_{s}.jsonl").open()]
    cpu = {v: float(np.mean([r["cpu"] for r in S if r["variant"] == v])) for v in (best, full) if any(r["variant"] == v for r in S)}
    out["chooser CPU seconds per task"] = {v: round(x, 3) for v, x in cpu.items()}
    if best in q and full in q:
        ks = [k for k in q[full] if k in q[best]]
        qb, qf = float(np.mean([q[best][k] for k in ks])), float(np.mean([q[full][k] for k in ks]))
        out["mean queries to balanced error <= 0.05 (censored at 4096)"] = {best: round(qb, 1), full: round(qf, 1)}
        saved = qb - qf
        out["labels saved per new task by the learned chooser"] = round(saved, 1)
        out["break-even workload (new tasks) counting the chooser's training labels"] = round(train_labels / saved, 1) if saved > 0 else "none: no saving"
        out["cumulative labels after N new tasks (strongest fixed, learned incl. training)"] = {
            N: [round(N * qb), round(train_labels + N * qf)] for N in (1, 10, 100, 1000, 10000)}
    return out


def families(a):
    """Paired per-family table for the held-out sets: area with the reference learner on each family's non-sparse outputs."""
    sel = amend()
    ref, best, full = sel["reference learner"], sel["strongest fixed chooser"], f"learned:{len(families_order(0))}:0"
    cols = [("random", ref), (best, ref), ("probe", ref), ("learned:0:0", ref), (full, ref), ("random", "tree")]
    lines = ["# E2a per-family results (paired; area under the balanced-error curve, lower is better)", "",
             f"Reference learner {ref}; non-sparse outputs only; every column covers the same outputs of a family. Generated by "
             "`python e2_active.py families`.", ""]
    for s in ("exploratory", "confirmation"):
        T = table(s)
        fam = {}
        for k in T[cols[0]]:
            if not sparse(s, *k) and all(k in T[c] for c in cols):
                fam.setdefault(family(s, k[0]), []).append(k)
        lines += [f"## {s} ({len(fam)} families with non-sparse outputs)", "",
                  f"| family | outputs | random | {best} | probe | learned k = 0 | learned k = all | random, tree | {best} − random | learned k = all − {best} |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for f in sorted(fam):
            m = [float(np.mean([area(T[c][k]) for k in fam[f]])) for c in cols]
            lines.append(f"| {f} | {len(fam[f])} | " + " | ".join(f"{x:.3f}" for x in m) + f" | {m[1] - m[0]:+.3f} | {m[4] - m[1]:+.3f} |")
        lines.append("")
    (RES / "e2_per_family.md").write_text("\n".join(lines))
    print("\n".join(lines[:12]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("seq", "replay", "select", "train", "durable", "report", "families"))
    ap.add_argument("--set", default="training")
    ap.add_argument("--choosers", nargs="*", default=["random", "diverse32", "diverse512", "disagreement", "disagreement+", "probe"])
    ap.add_argument("--sources", nargs="*", default=["random"])
    ap.add_argument("--kinds", nargs="*", default=["REF"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    {"seq": seqs, "replay": replays, "select": select, "train": train, "durable": durable, "report": report, "families": families}[a.cmd](a)
