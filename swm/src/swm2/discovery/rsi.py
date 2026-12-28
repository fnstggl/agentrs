"""Recursive improvement of neural learners, with the bench outside the reach of anything that is edited.

* A *learner program* describes network, training and use of a learner. A child inherits its parent's trained weights (new parts start fresh) and gets a fixed number of steps.
* An *improver program* describes how children are made: how symptoms are turned into edits (a table it learns from its own results), how many children, how the training steps
  are divided between them, when an edit is accepted, whether edits are combined. It edits learners, and it edits itself.
* The *bench* (trusted): draws fresh worlds, trains, measures, counts steps. Every comparison is against the unedited parent trained for the same total number of steps as all
  children of the round together had, so spending more is never an improvement.
All edit operators were written by Claude (engineering). What the system itself finds is which of them to use when, how to spend steps, and how to change its own habits.
"""
from __future__ import annotations

import copy
import pickle
import os

import numpy as np
import torch

from . import detect as D
from . import neural as N
from . import worlds as W
from .core import digest

LEARNER = {"kind": "solve", "B": 16, "mem": 8, "width": 48, "lr": 1e-3, "K": [4, 8], "units": 0.0, "frame": 0.0, "focus": 0.0, "horizon": 0, "weight": 1.0, "rel": 0.0, "logs": False, "fine": 0}
SYMPTOMS = ("bias", "early_error", "late_error", "hidden_state_gap", "worst_family_gap", "units_gap", "frame_gap", "worsens_late", "unfit", "long_error")
HIDDEN = ("trail", "store", "valve", "release")


def _set(p, **kw):
    return {**copy.deepcopy(p), **kw}


OPS = {
    "more_memory": lambda p, r: _set(p, mem=min(p["mem"] + 4, 24), B=min(p["B"] + 4, 40)),
    "less_memory": lambda p, r: _set(p, mem=max(p["mem"] - 4, 0), B=max(p["B"] - 4, 8)),
    "more_features": lambda p, r: _set(p, B=min(p["B"] + 6, 40)),
    "wider": lambda p, r: _set(p, width=min(int(p["width"] * 1.5), 160)),
    "remember_evidence": lambda p, r: _set(p, kind="recall"),
    "practise_futures": lambda p, r: _set(p, horizon=min(p["horizon"] + 12, 24)),
    "weigh_futures": lambda p, r: _set(p, weight=min(p["weight"] * 2, 8.0)),
    "one_step_only": lambda p, r: _set(p, horizon=0),
    "relative_errors": lambda p, r: _set(p, rel=min(p["rel"] + 0.5, 1.5)),
    "revise_evidence": lambda p, r: _set(p, kind="revise"),
    "tie_relations": lambda p, r: _set(p, kind="tied"),
    "learned_correction": lambda p, r: _set(p, kind="refine"),
    "closed_form": lambda p, r: _set(p, kind="solve"),
    "learned_form": lambda p, r: _set(p, kind="law"),
    "revise_with_form": lambda p, r: _set(p, kind="whole"),
    "read_along_path": lambda p, r: _set(p, fine=2),
    "read_at_start": lambda p, r: _set(p, fine=0),
    "vary_units": lambda p, r: _set(p, units=min(p["units"] + 0.4, 0.8)),
    "vary_frame": lambda p, r: _set(p, frame=min(p["frame"] + 0.5, 1.0)),
    "practise_weak_laws": lambda p, r: _set(p, focus=min(p["focus"] + 1.0, 3.0)),
    "longer_histories": lambda p, r: _set(p, K=[min(p["K"][0] + 2, 8), 10]),
    "shorter_histories": lambda p, r: _set(p, K=[2, max(p["K"][1] - 2, 4)]),
    "faster": lambda p, r: _set(p, lr=min(p["lr"] * 2, 8e-3)),
    "slower": lambda p, r: _set(p, lr=max(p["lr"] / 2, 1e-4)),
}
NAMES = tuple(OPS)


def seed_improver(kind="learner"):
    """Starting strategies. ``uniform`` never learns which edits work (control strategy), ``learner`` does, ``racer`` spreads steps over many children first, ``told`` is the positive control."""
    if kind == "told":
        return told_improver()
    if kind == "apprentice":
        from . import records as R
        return pickle.load(open(os.path.join(R.ART, "RSI_apprentice.pkl"), "rb"))
    I = {"name": kind, "table": np.zeros((len(NAMES), len(SYMPTOMS))).tolist(), "n": 3, "temp": 0.5, "rate": 1.0, "rungs": [0.5, 0.5], "combine": 0.0, "margin": 0.0, "self_table": [0.0] * len(SELF_OPS), "generation": 0}
    if kind == "uniform":
        I.update(rate=0.0, temp=9.0)
    if kind == "racer":
        I.update(n=5, rungs=[0.3, 0.3, 0.4])
    return I


SELF_OPS = {
    "more_children": lambda I, r: dict(I, n=min(I["n"] + 2, 8)),
    "fewer_children": lambda I, r: dict(I, n=max(I["n"] - 1, 2)),
    "bolder": lambda I, r: dict(I, temp=min(I["temp"] * 2, 4.0)),
    "greedier": lambda I, r: dict(I, temp=max(I["temp"] / 2, 0.05)),
    "race": lambda I, r: dict(I, rungs=[0.3, 0.3, 0.4]),
    "commit_early": lambda I, r: dict(I, rungs=[0.3, 0.7]),
    "combine_edits": lambda I, r: dict(I, combine=min(I["combine"] + 0.5, 1.0)),
    "single_edits": lambda I, r: dict(I, combine=0.0),
    "learn_faster": lambda I, r: dict(I, rate=min(I["rate"] * 2 + 0.25, 4.0)),
    "stricter": lambda I, r: dict(I, margin=min(I["margin"] + 0.01, 0.05)),
}


def valid(p):
    return (p["kind"] in ("solve", "tied", "refine", "recall", "revise", "law", "whole") and p["fine"] in (0, 2) and 0 <= p["horizon"] <= 24 and 0.25 <= p["weight"] <= 8 and 0 <= p["rel"] <= 1.5 and 8 <= p["B"] <= 40 and 0 <= p["mem"] <= p["B"] - 4 and 16 <= p["width"] <= 160 and 1e-4 <= p["lr"] <= 1e-2
            and 1 <= p["K"][0] <= p["K"][1] <= 10 and 0 <= p["units"] <= 1 and 0 <= p["frame"] <= 1 and 0 <= p["focus"] <= 4)


def cost(p):
    """CPU time of one training step relative to the reference program (kind solve, B 24, width 48, histories 4-8, horizon 24). Fitted on 2026-12-26 to timings of 8 to 16 steps of 13
    programs on this machine (every measured ratio is met within 15%; for the small learners of ``T.small`` 15 further programs within 22%); a fixed table, so that budgets do not depend on how busy the machine is."""
    k = {"solve": 1.0, "tied": 1.29, "refine": 1.84, "recall": 3.0, "revise": 2.07, "law": 1.0, "whole": 2.5}[p["kind"]] + (1.5 if p["fine"] else 0.0)
    more = 0.26 if p["kind"] == "law" else 0.0                                               # inferring the hidden numbers costs the same however small the network is (1.25 at B 24, 1.63 at B 12)
    return more + (k * (0.5 + 0.5 * (p["B"] / 24) ** 2.5) * (0.86 + 0.14 * p["mem"] / 8) * (1 + 0.35 * (p["width"] - 48) / 60) * (0.4 + 0.05 * (p["K"][0] + p["K"][1])) * (0.73 + 0.27 * (p["horizon"] / 24) ** 1.5))


# ---- inheriting weights -----------------------------------------------------------------------------------------------------------------------------
def transplant(rec, p, seed):
    """New network for program ``p`` that keeps everything the parent had learned. Old activations keep their meaning, added ones start with little weight."""
    m = N.Learner(p["kind"], B=p["B"], mem=p["mem"], width=p["width"], D=48, seed=seed, logs=p.get("logs", False), fine=p.get("fine", 0))
    old, new = rec["state"], m.state_dict()
    b0, m0 = rec["cfg"]["B"], rec["cfg"]["mem"]
    s0, s1 = b0 - m0, p["B"] - p["mem"]
    keep = [(i, i) for i in range(min(s0, s1))]
    mem = [(j, j) for j in range(min(m0, p["mem"]))]
    allb = keep + [(s0 + a, s1 + b) for a, b in mem]
    fmap = lambda pairs: (torch.tensor([a for a, _ in pairs], dtype=torch.long), torch.tensor([b for _, b in pairs], dtype=torch.long))
    for k, v in new.items():
        if k not in old:
            continue
        o = torch.tensor(old[k])
        if tuple(o.shape) == tuple(v.shape) and b0 == p["B"] and m0 == p["mem"]:
            v.copy_(o)
            continue
        out = {"slow.gate": keep, "slow.lin": keep, "slow.add": keep, "slow.expo": keep, "slow.inw": mem, "slow.fg": mem}.get(k.rsplit(".", 1)[0])
        if out is not None or k in ("slow.l1.weight", "slow.l1.bias", "slow.l2.weight", "slow.l2.bias", "slow.enc.weight"):
            a, b = fmap(out) if out is not None else (torch.arange(min(o.shape[0], v.shape[0])),) * 2
            if o.dim() == 1:
                v[b] = o[a]
                continue
            w0, w1 = rec["cfg"]["width"], p["width"]
            c = min(w0, w1)
            if k.startswith(("slow.gate", "slow.add", "slow.l2")):
                v[:, w0:] *= 0.1
                v[b.unsqueeze(1), torch.arange(c)] = o[a.unsqueeze(1), torch.arange(c)]
            elif k.startswith(("slow.lin", "slow.l1", "slow.expo", "slow.enc")):
                v[b] = o[a]
            elif k.startswith("slow.inw"):                                                 # inputs: width + raw
                v[b.unsqueeze(1), torch.arange(c)] = o[a.unsqueeze(1), torch.arange(c)]
                v[b.unsqueeze(1), w1 + torch.arange(N.F_IN)] = o[a.unsqueeze(1), w0 + torch.arange(N.F_IN)]
            else:                                                                            # gate of the memory: width + memory
                v[b.unsqueeze(1), torch.arange(c)] = o[a.unsqueeze(1), torch.arange(c)]
                if len(mem):
                    v[b.unsqueeze(1), w1 + b] = o[a.unsqueeze(1), w0 + a]
        elif k in ("fast.V", "fast.P") and o.dim() == 3:                                         # decoder of the learned form: [type, activation, input]
            a, b = fmap(allb)
            v *= 0.1
            v[:, b] = o[:, a]
        elif k in ("fast.lam", "fast.prior", "fast.D"):
            a, b = fmap(allb)
            if k == "fast.lam":
                v += 1.0
            v[..., b] = o[..., a]
        elif tuple(o.shape) == tuple(v.shape):
            v.copy_(o)
    m.load_state_dict(new)
    return m


# ---- the bench (trusted) --------------------------------------------------------------------------------------------------------------------------
def _train(args):
    """One training slice in its own process. Returns the checkpoint and its per-world scores on the round's fresh validation worlds."""
    rec, prog, steps, seed, tag, valid_sets, weights, total = args
    from .neural_eval import data
    torch.set_num_threads(1)
    G = data(tag)
    m = transplant(rec, prog, seed)
    sub = None
    if weights:                                                                              # practise some laws more often, by drawing world numbers with repetition
        r = np.random.default_rng([seed, 3])
        sub = {}
        for k, g in G.items():
            w = np.array([weights.get(f, 1.0) for f in g["family"]])
            sub[k] = r.choice(len(w), len(w), p=w / w.sum())
    if steps:
        N.train(m, G, steps, lr=prog["lr"], K=tuple(prog["K"]), seed=seed, warmup=20, worlds=sub, units=prog["units"], frame=prog["frame"], horizon=prog["horizon"], weight=prog["weight"], rel=prog["rel"])
    out = {}
    for name, t in valid_sets.items():
        V = data(t)
        f, c = N.curves(m, V)
        out[name] = {"family": f.tolist(), "curve": c.tolist(), "futures": N.futures(m, V)[1].tolist()}
    return N.save(m), out


def per_world(meas, judge=False):
    """The objective, over the sets with equal weight: half the mean log unexplained share of the next rate, half the mean log error of whole predicted futures (1, 3, 6, 10 runs).
    Returns one number per world and the cluster label. ``judge``: the worlds nobody selected on. (Futures were added on 2026-12-26 before the first recorded lineage.)"""
    s, c = [], []
    for name, v in meas.items():
        if name.startswith("judge_") != judge:
            continue
        x = np.log(np.asarray(v["curve"])[:, 1:] + 0.01).mean(1)
        s.append(0.5 * x + 0.5 * np.log(np.asarray(v["futures"]) + 0.01).mean(1) if "futures" in v else x)
        c += [f"{name}:{f}" for f in v["family"]]
    return np.concatenate(s), np.array(c)


class Bench:
    """Owns data, step counting and measurement. Programs are values passed in; nothing in them can reach the bench."""

    def __init__(self, train="train", steps=600, seed=0, nproc=4, unit=1.0):
        """``unit``: cost of one budgeted step (``cost`` of the program a lineage started with). A program whose steps are dearer gets fewer of them."""
        self.train_tag, self.steps, self.seed, self.nproc, self.unit = train, steps, seed, nproc, unit
        self.used, self.calls = 0.0, 0

    def affords(self, budget, prog):
        return int(round(budget * self.unit / cost(prog)))

    def fresh(self, name, n=55):
        """Two disjoint groups: worlds the improver may select on, and ``judge_`` worlds that only the acceptance rule sees."""
        return {**self._fresh(name, n), **{"judge_" + k: v for k, v in self._fresh(name + "_judge", n).items()}}

    def _fresh(self, name, n):
        """Validation worlds nobody has used before, plus the same laws in other units and another frame (generalisation is part of the objective)."""
        import os
        import pickle
        from . import novel as NV
        from . import records as R
        tags = {"familiar": f"rsi_{name}", "units": f"rsi_{name}_u", "frame": f"rsi_{name}_f"}
        if not os.path.exists(os.path.join(R.ART, f"ep_{tags['familiar']}.pkl")):
            G = NV._gen(f"rsi_{name}", W.TRAIN_FAMILIES, n, salt="rsi")
            for t, g in zip(tags.values(), (G, NV._units(G), NV._frame(G))):
                pickle.dump(g, open(os.path.join(R.ART, f"ep_{t}.pkl"), "wb"), protocol=5)
        return tags

    def run(self, jobs, sets):
        return self.run_mixed([(j, sets) for j in jobs]) if jobs else []

    def run_mixed(self, jobs):
        """jobs: ((checkpoint, program, steps, family weights), sets to measure on). Parallel, one process each."""
        from . import pool
        a = []
        for (rec, prog, steps, w), sets in jobs:
            if not valid(prog):
                raise ValueError(prog)
            self.used += steps * cost(prog) / self.unit
            self.calls += 1
            a.append(((rec, prog, int(steps), self.seed * 1000 + self.calls, self.train_tag, sets, w, None),))
        res = pool.pmap(_train, a, chunk=1, nproc=self.nproc)
        if not all(r[0] for r in res):
            raise RuntimeError([r[1] for r in res if not r[0]][0])
        return [r[1] for r in res]


def symptoms(meas):
    g = lambda c: float(np.log(np.asarray(c) + 0.01).mean())
    v = meas["familiar"]
    c, f = np.asarray(v["curve"]), np.array(v["family"])
    fam = {k: g(c[f == k][:, 1:]) for k in np.unique(f)}
    h = [fam[k] for k in fam if k in HIDDEN]
    o = [fam[k] for k in fam if k not in HIDDEN]
    a = g(c[:, 1:])
    s = [1.0, g(c[:, 1:3]) + 1.5, g(c[:, 8:]) + 2.0, np.mean(h) - np.mean(o), max(fam.values()) - a, g(np.asarray(meas["units"]["curve"])[:, 1:]) - a, g(np.asarray(meas["frame"]["curve"])[:, 1:]) - a,
         10 * (g(c[:, 10:]) - g(c[:, 7:8])), a + 2.0, g(v["futures"]) + 1.0 if "futures" in v else 0.0]
    return np.clip(np.array(s), -2, 3), {k: float(x - a) for k, x in fam.items()}


# ---- the improver (editable, runs through the bench only) ----------------------------------------------------------------------------------------------
def propose(I, s, r, tried=()):
    T = np.asarray(I["table"])
    v = T @ s / np.sqrt(len(s))
    out = []
    for _ in range(I["n"]):
        p = np.exp((v - v.max()) / I["temp"])
        for t in [q[0] for q in out if len(q) == 1] + list(tried):
            p[NAMES.index(t)] *= 0.05
        k = [NAMES[int(r.choice(len(NAMES), p=p / p.sum()))]]
        if r.random() < I["combine"]:
            p[NAMES.index(k[0])] = 0
            k.append(NAMES[int(r.choice(len(NAMES), p=p / p.sum()))])
        out.append(tuple(k))
    return out


def improve(I, parent, bench, sets, r, control=None):
    """parent: (checkpoint, program). The improver spends exactly ``bench.steps`` budgeted training steps (``cost``): a first look at all children (one of them unedited), then ever fewer of them,
    and the rest on the best one. The control is the unedited parent with all ``bench.steps`` steps, so search has to pay for itself."""
    rec, prog = parent
    if control is None:
        control = {}
    first = bench.run([(rec, prog, 0, None)], {k: v for k, v in sets.items() if not k.startswith("judge_")})[0][1] if "before" not in control else control["before"]
    control["before"] = first
    s, excess = symptoms(first)
    w = lambda p: None if p["focus"] <= 0 else {k: float(np.exp(p["focus"] * np.clip(x, -1, 1))) for k, x in excess.items()}
    kids = [{"edit": (), "program": prog, "ckpt": rec, "steps": 0}]
    for e in propose(I, s, r):
        p = prog
        for q in e:
            p = OPS[q](p, r)
        kids.append({"edit": e, "program": p, "ckpt": rec, "steps": 0})
    share = np.array(I["rungs"], float) / sum(I["rungs"])
    alive, ctl = list(range(len(kids))), None
    for q, z in enumerate(share):
        n = int(bench.steps * z / len(alive))
        steps = {i: bench.affords(n, kids[i]["program"]) for i in alive}
        jobs = [(kids[i]["ckpt"], kids[i]["program"], steps[i], w(kids[i]["program"])) for i in alive]
        extra = [(rec, prog, bench.affords(bench.steps, prog), None)] if (ctl is None and "control" not in control) else []
        see = sets if q + 1 == len(share) else {k: v for k, v in sets.items() if not k.startswith("judge_")}
        res = bench.run_mixed([(e, sets) for e in extra] + [(j, see) for j in jobs])
        if extra:
            ctl, res = res[0], res[1:]
        for i, (c, m) in zip(alive, res):
            kids[i].update(ckpt=c, meas=m, steps=kids[i]["steps"] + steps[i], budget=kids[i].get("budget", 0) + n)
        if q == 0:
            zero = per_world(kids[0]["meas"])[0]
            for k in kids:
                k["gain"] = float((zero - per_world(k["meas"])[0]).mean())                    # worth of the edit after the same few steps
        if q + 1 < len(share):
            left = max(1, len(alive) // 2) if q + 2 < len(share) else 1
            alive = sorted(alive, key=lambda i: per_world(kids[i]["meas"])[0].mean())[:left]
    ctl = control.setdefault("control", ctl)
    best = min(alive, key=lambda i: per_world(kids[i]["meas"])[0].mean())
    base, lab = per_world(ctl[1], True)
    x = per_world(kids[best]["meas"], True)[0]
    return {"symptoms": s.tolist(), "children": [{q: v for q, v in k.items() if q not in ("ckpt", "meas")} for k in kids], "chosen": best, "edit": list(kids[best]["edit"]),
            "gain_at_equal_compute": (base - x).tolist(), "cluster": lab.tolist(), "parent_before": float(per_world(first)[0].mean()), "child": float(x.mean()), "control": float(base.mean()),
            "steps": bench.steps}, {"child": (kids[best]["ckpt"], kids[best]["program"]), "control": (ctl[0], prog)}


def accept(I, rec):
    """The bench's rule; the margin is the only part an improver may tighten."""
    g = D.boot(rec["gain_at_equal_compute"], by=rec["cluster"])
    return g[1] > max(0.0, I["margin"]), g


def learn(I, rec):
    """Credit assignment: which edit helped under which symptoms."""
    T, s = np.array(I["table"]), np.array(rec["symptoms"])
    for k in rec["children"]:
        for q in k["edit"]:
            i = NAMES.index(q)
            e = 10 * k["gain"] / len(k["edit"]) - T[i] @ s / np.sqrt(len(s))
            T[i] += I["rate"] * 0.5 * e * s / (np.sqrt(len(s)) * (0.5 + (s @ s) / len(s)))
    return dict(I, table=np.clip(T, -5, 5).tolist())


def lineage(strategy, start, seed=0, rounds=3, steps=600, self_edit=True, nproc=2, name=None, program=None):
    """``rounds`` generations. Every round: the improver edits the learner; learns from its results; then proposes a change of itself, which is kept only if the changed improver
    makes a better child than the unchanged one from the same archived parent, on the same fresh worlds, with the same steps."""
    from .neural_eval import ckpt
    rec = ckpt(start)["model"]
    prog = dict(LEARNER, **{k: rec["cfg"][k] for k in ("B", "mem", "width")}, kind=rec["cfg"]["kind"], logs=rec["cfg"].get("logs", False), fine=rec["cfg"].get("fine", 0), **(program or {}))
    bench = Bench(steps=steps, seed=seed + 1, nproc=nproc, unit=cost(prog))
    I, me, archive, log = seed_improver(strategy), (rec, prog), [(rec, prog)], []
    r = np.random.default_rng([seed, 91])
    name = name or f"{strategy}{seed}"
    for g in range(rounds):
        sets = bench.fresh(f"{name}_{g}")
        res, out = improve(I, me, bench, sets, r)
        ok, ci = accept(I, res)
        me = out["child"] if ok else out["control"]                                          # a rejected child costs nothing but time: the equally trained parent goes on
        entry = {"round": g, "learner": dict(res, accepted=bool(ok), interval=ci), "program": me[1], "improver_before": I}
        J = learn(I, res)
        if self_edit:
            t = np.array(J["self_table"])
            p = np.exp((t - t.max()) / 0.5)
            q = int(r.choice(len(SELF_OPS), p=p / p.sum()))
            K = dict(SELF_OPS[list(SELF_OPS)[q]](J, r), generation=J["generation"] + 1)
            target, s2, shared = archive[int(r.integers(len(archive)))], bench.fresh(f"{name}_{g}_self"), {}
            z = int(r.integers(1, 2 ** 30))
            a, _ = improve(J, target, bench, s2, np.random.default_rng(z), shared)
            b, _ = improve(K, target, bench, s2, np.random.default_rng(z), shared)
            d = np.array(b["gain_at_equal_compute"]) - np.array(a["gain_at_equal_compute"])
            better = bool(d.mean() > 0)
            for x in (a, b):
                J, K = learn(J, x), learn(K, x)
            t[q] += 5 * float(np.clip(d.mean(), -0.1, 0.1))
            I = dict(K if better else J, self_table=t.tolist())
            entry["improver"] = {"edit": list(SELF_OPS)[q], "accepted": better, "difference": D.boot(d, by=a["cluster"]), "unchanged": a["child"], "changed": b["child"], "control": a["control"]}
        else:
            I = J
        archive.append(me)
        entry["improver_after"] = I
        log.append(entry)
    return {"name": name, "strategy": strategy, "start": start, "seed": seed, "log": log, "steps_used": bench.used}, {"learner": me, "improver": I}


def compare_improvers(improvers, targets, bench, name, seed=0):
    """Matched comparison: every improver gets the same parents, fresh worlds, random numbers and steps. Returns per target and improver the gain of its child over the equally
    trained parent (per world)."""
    out = []
    for t, (label, parent) in enumerate(targets):
        sets, shared, row = bench.fresh(f"{name}_{t}"), {}, {}
        bench.unit = cost(parent[1])
        for k, I in improvers.items():
            res, _ = improve(I, parent, bench, sets, np.random.default_rng([seed, t, 92]), shared)
            row[k] = {"gain": res["gain_at_equal_compute"], "cluster": res["cluster"], "edit": res["edit"], "children": res["children"]}
        out.append({"target": label, "improvers": row})
    return out


def lineage_job(strategy, start, seed=0, rounds=3, steps=600, program=None, self_edit=True):
    """One recorded lineage, and its only fair summary: the learner at the end against the untouched ancestor program that got the same number of steps in one piece, on worlds that
    neither the edits nor their acceptance ever saw. Steps spent on changing the improver itself are extra and are reported."""
    from . import records as R
    from .neural_eval import ckpt
    name = f"{strategy}{seed}_{start}"
    log, end = lineage(strategy, start, seed, rounds, steps, self_edit, 1, name, program)
    rec = ckpt(start)["model"]
    first = dict(LEARNER, **{k: rec["cfg"][k] for k in ("B", "mem", "width")}, kind=rec["cfg"]["kind"], logs=rec["cfg"].get("logs", False), fine=rec["cfg"].get("fine", 0), **(program or {}))
    bench = Bench(steps=rounds * steps, seed=seed + 5000, nproc=1, unit=cost(first))
    sets = {k: v for k, v in bench.fresh(f"{name}_final").items() if k.startswith("judge_")}
    (anc, m0), = bench.run([(rec, first, rounds * steps, None)], sets)
    (_, m1), = bench.run([(end["learner"][0], end["learner"][1], 0, None)], sets)
    (_, m2), = bench.run([(rec, first, 0, None)], sets)
    (a, lab), (b, _), (c, _) = per_world(m0, True), per_world(m1, True), per_world(m2, True)
    pickle.dump(dict(end, ancestor=(anc, first)), open(os.path.join(R.ART, f"RSI_{name}.pkl"), "wb"))
    return dict(log, file=f"RSI_{name}.pkl", difference=(a - b).tolist(), cluster=lab.tolist(), dataset=f"rsi_{name}_final", start_score=c.tolist(), ancestor_score=a.tolist(), end_score=b.tolist(),
                changed={k: [first[k], v] for k, v in end["learner"][1].items() if first[k] != v}, adequate=False)


def twin_job(start, seed, steps, program):
    """Negative control for lineages: the same ancestor trained twice for the same steps with other random numbers. Stored like a lineage whose "end" is the second training."""
    from . import records as R
    from .neural_eval import ckpt
    rec = ckpt(start)["model"]
    first = dict(LEARNER, **{k: rec["cfg"][k] for k in ("B", "mem", "width")}, kind=rec["cfg"]["kind"], logs=rec["cfg"].get("logs", False), fine=rec["cfg"].get("fine", 0), **program)
    out = [Bench(steps=steps, seed=seed + s, nproc=1, unit=cost(first)).run([(rec, first, steps, None)], {})[0][0] for s in (5000, 7000)]
    pickle.dump({"learner": (out[1], first), "improver": None, "ancestor": (out[0], first)}, open(os.path.join(R.ART, f"RSI_twin{seed}_{start}.pkl"), "wb"))
    return {"file": f"RSI_twin{seed}_{start}.pkl", "steps": steps}


def told_improver(edits=("learned_form",)):
    """Positive control for ``ancestor_job``: a strategy that is told which edit is good (by Claude, from J.law against J.solve). If the comparison cannot see that this one is better, it can see nothing."""
    I = seed_improver("learner")
    for e in edits:
        I["table"][NAMES.index(e)][0] = 5.0
    return dict(I, temp=0.05, n=2)


def program_of(rec, program=None):
    return dict(LEARNER, **{k: rec["cfg"][k] for k in ("B", "mem", "width")}, kind=rec["cfg"]["kind"], logs=rec["cfg"].get("logs", False), fine=rec["cfg"].get("fine", 0), **(program or {}))


def sweep(start, seed, first, n, steps=250, program=None):
    """Practice for an improver: a short look at ``n`` single edits of one ancestor, and at the ancestor without an edit. What it learned from this is in ``apprentice``."""
    from .neural_eval import ckpt
    rec = ckpt(start)["model"]
    prog, r = program_of(rec, program), np.random.default_rng([seed, 93])
    bench = Bench(steps=steps, seed=seed + 300, nproc=1, unit=cost(prog))
    sets = {k: v for k, v in bench.fresh(f"sweep_{start}").items() if not k.startswith("judge_")}
    s, _ = symptoms(bench.run([(rec, prog, 0, None)], sets)[0][1])
    edits = [()] + [(e,) for e in NAMES[first:first + n]]
    progs = [prog if not e else OPS[e[0]](prog, r) for e in edits]
    m = [per_world(x[1])[0] for x in bench.run([(rec, p, bench.affords(steps, p), None) for p in progs], sets)]
    return {"start": start, "symptoms": s.tolist(), "steps": steps, "used": bench.used, "unchanged": float(m[0].mean()), "gain": {e[0]: float((m[0] - x).mean()) for e, x in zip(edits[1:], m[1:])}}


def _study(rows, passes=60):
    """The improver's own learning rule, applied to recorded trials until it no longer changes its mind."""
    I = seed_improver("learner")
    for _ in range(passes):
        for s, e, g in rows:
            I = learn(I, {"symptoms": s, "children": [{"edit": (e,), "gain": g}]})
    return I


def apprentice(prefix, temps=(0.5, 0.2, 0.1, 0.05, 0.02)):
    """An improver that has practised on other ancestors. How strictly it follows its experience (``temp``) is chosen by what that experience is worth on an ancestor it was not learned from."""
    from . import records as R
    rows = {}
    for v in R.load(prefix).values():
        v = v["result"]
        rows.setdefault(v["start"], []).extend((v["symptoms"], e, g) for e, g in v["gain"].items())
    worth = {t: [] for t in temps}
    for out in rows:
        I = _study([q for k, z in rows.items() if k != out for q in z])
        s, g = np.array(rows[out][0][0]), {e: x for _, e, x in rows[out]}
        v = np.array(I["table"]) @ s / np.sqrt(len(s))
        for t in temps:
            p = np.exp((v - v.max()) / t)
            worth[t].append(float(sum(a * g.get(e, 0.0) for a, e in zip(p / p.sum(), NAMES))))
    best = max(temps, key=lambda t: np.mean(worth[t]))
    I = dict(_study([q for z in rows.values() for q in z]), temp=best, name="apprentice")
    pickle.dump(I, open(os.path.join(R.ART, "RSI_apprentice.pkl"), "wb"))
    s = np.mean([z[0][0] for z in rows.values()], 0)
    v = np.array(I["table"]) @ s / np.sqrt(len(s))
    return {"temp": best, "worth_on_the_other_ancestor": {str(k): x for k, x in worth.items()}, "trials": {k: {e: g for _, e, g in z} for k, z in rows.items()}, "expects": {e: round(float(x), 3) for e, x in sorted(zip(NAMES, v), key=lambda q: -q[1])}}


def experience_job(seed, targets, steps=1000, dataset=None):
    """The improver with experience against the same improver without: who makes the better child from the same parents at equal compute? The compute of the practice is reported in ``sweep``."""
    from .neural_eval import ckpt
    par = [(t, (rec, program_of(rec, prog))) for t, prog in targets for rec in (ckpt(t)["model"],)]
    name = dataset or f"rsi_experience{seed}"
    out = compare_improvers({"apprentice": seed_improver("apprentice"), "blank": seed_improver("learner"), "uniform": seed_improver("uniform"), "told": told_improver()}, par, Bench(steps=steps, seed=seed + 9500, nproc=1), name, seed)
    d = [np.array(o["improvers"]["apprentice"]["gain"]) - np.array(o["improvers"]["blank"]["gain"]) for o in out]
    return {"targets": out, "difference": np.concatenate(d).tolist(), "cluster": [o["target"] + ":" + str(c) for o in out for c in o["improvers"]["blank"]["cluster"]], "dataset": name, "adequate": False}


def ancestor_job(strategy, start, seed, targets, steps=600, dataset=None):
    """The improver at the end of a lineage against the improver it started as, and against uniform guessing: who makes the better child from the same parents at equal compute?"""
    from . import records as R
    from .neural_eval import ckpt
    end = pickle.load(open(os.path.join(R.ART, f"RSI_{strategy}{seed}_{start}.pkl"), "rb"))
    par = []
    for t, prog in targets:
        rec = ckpt(t)["model"]
        par.append((t, (rec, dict(LEARNER, **{k: rec["cfg"][k] for k in ("B", "mem", "width")}, kind=rec["cfg"]["kind"], logs=rec["cfg"].get("logs", False), fine=rec["cfg"].get("fine", 0), **prog))))
    out = compare_improvers({"improved": end["improver"], "ancestor": seed_improver(strategy), "uniform": seed_improver("uniform"), "told": told_improver()}, par, Bench(steps=steps, seed=seed + 9000, nproc=1), f"anc_{strategy}{seed}_{start}", seed)
    d = [np.array(o["improvers"]["improved"]["gain"]) - np.array(o["improvers"]["ancestor"]["gain"]) for o in out]
    return {"targets": out, "difference": np.concatenate(d).tolist(), "cluster": [o["target"] for o, x in zip(out, d) for _ in x], "dataset": dataset or f"rsi_anc_{strategy}{seed}_{start}", "adequate": False}


def program_digest(p):
    return digest(p)
