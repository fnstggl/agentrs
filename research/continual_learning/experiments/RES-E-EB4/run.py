"""RES-E-EB4 — hidden recurring mechanisms (E-B4, clr.bench.eb04_hidden_mech): can a label-free learner discover the
K hidden mechanisms, re-use them across tasks AND slots, and distinguish them, from (x, y) alone?

Learners (same public event stream, in order, no task ids / boundaries / end_task):
  mech-typed    clr.mech.MechLearner with ONE library shared by the p output slots. Told only the PUBLIC typed layout
                of the observation (public_info.x_layout: "x_1..x_p (d_s each), cue_1..cue_p (d_c each)"): slot j's
                inputs are x_j and its context block is cue_j. Mechanism identities, counts, assignments: never.
  mech-generic  MechLearner without the typed layout: one library per output over all x columns; the cue blocks are
                offered as candidate context chunks and the learner must discover which one (if any) predicts its
                inferred versions. No cross-slot sharing is possible.
  cum-ridge, mlp-replay   BENCH calibration learners (tuned on seed 100 by BENCH: lam 10 / lr 3e-3, 4 steps).
  x3            ARCH-X3 VFML end-to-end (all 21 inputs as state, dense parents, per-output latent causes).
  oracle-assign PRIVILEGED diagnostic (level-1 analogue): one model per TRUE mechanism, keyed by the evaluator's
                true slot assignment in training and test. Never pooled with end-to-end results.
Scoring: R^2 (clr.core.score) on each capability's sealed split at regular evaluation points (forgetting) and at the
end (trained assignments, novel compositions, novel slots), vs the private Bayes predictor; module count vs K;
assignment purity / ARI / incorrect reuse / duplicates; per-slot routing accuracy (MAP version -> majority mechanism)
vs the Bayes single-cue routing accuracy.
Usage: python experiments/RES-E-EB4/run.py <seed> [config ...]   (resumable)
"""
import os
import re
import sys
import time
import traceback

import numpy as np

from clr.bench import eb04_hidden_mech as F
from clr.core import score
from clr.mech import MechLearner
from clr.mech.baselines import X3Learner, build_replay, build_ridge
from clr.mech.harness import assignment_metrics, atomic_json, mech_counts
from clr.mech.labelled import LabelledMechLearner

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "RES-E", "EB4")
CONFIGS = {"calib": {}, "hard_cue": dict(cue_noise=0.35), "no_cue": dict(cue_mode="none"),
           "full": dict(n_slots=4, n_mech=10, n_pool_assignments=30, n_tasks=200)}
LEARNERS = ["mech-typed", "mech-generic", "cum-ridge", "mlp-replay", "x3", "oracle-assign"]


def parse_layout(ep):
    """From PUBLIC information only: public_info['x_layout'] = '[x_1..x_p (ds each), cue_1..cue_p (dc each)]'."""
    s = ep.public_info["x_layout"]
    m = re.match(r"\[x_1\.\.x_(\d+) \((\d+) each\), cue_1\.\.cue_\d+ \((\d+) each\)\]", s)
    p, ds, dc = int(m.group(1)), int(m.group(2)), int(m.group(3))
    xb = [list(range(j * ds, (j + 1) * ds)) for j in range(p)]
    cb = [list(range(p * ds + j * dc, p * ds + (j + 1) * dc)) for j in range(p)] if dc else []
    return p, ds, dc, xb, cb


def make_learner(name, ep, seed):
    p, ds, dc, xb, cb = parse_layout(ep)
    d, k = ep.in_dim, ep.out_dim
    if name == "mech-typed":
        lay = {"shared": xb}
        if cb:
            lay.update({"ctx_chunks": cb, "ctx_map": list(range(p))})
        return MechLearner(d, k, layout=lay, seed=seed)
    if name == "mech-generic":
        lay = {"inputs": list(range(p * ds))}
        if cb:
            lay["ctx_chunks"] = cb
        return MechLearner(d, k, layout=lay, seed=seed)
    if name == "cum-ridge":
        return build_ridge(d, k, lam=10.0, seed=seed)
    if name == "mlp-replay":
        return build_replay(d, k, lr=3e-3, steps=4, budget=1000, seed=seed)
    if name == "x3":
        return X3Learner(d, k, parent_mode="full")
    if name == "oracle-assign":
        return LabelledMechLearner(d, k, parents=[tuple(range(ds))] * p, shared=xb, seed=seed, name="oracle-assign")
    raise KeyError(name)


def run_cell(seed, cfgname, lname):
    ep = F.make(CONFIGS[cfgname], seed=seed)
    L = make_learner(lname, ep, seed)
    pool, seq = ep.private["pool"], ep.private["task_sequence"]
    K = ep.private["n_mech_true"]
    events = ep.train_events
    B = len(events[0]["x"])
    ev_per_task = (ep.boundaries[0]) if ep.boundaries else len(events)
    task_of_event = np.minimum(np.arange(len(events)) // ev_per_task, len(seq) - 1)
    caps = ep.capabilities
    trained = [c for c in caps if c.learned_at is not None]
    eval_pts = set(ep.eval_points)
    R = {c.capability_id: [] for c in trained}
    orc = lname == "oracle-assign"
    t0 = time.time()
    for e, ev in enumerate(events):
        if orc:
            a = pool[seq[task_of_event[e]]]
            L.set_keys(np.repeat(np.array(a)[None], len(ev["x"]), 0))
        L.observe(ev["x"], ev["y"])
        if e in eval_pts:
            for c in trained:
                if c.learned_at <= e:
                    xs, ys = c.split("sealed")
                    if orc:
                        L.set_keys(np.repeat(np.array(c.private["assignment"])[None], len(xs), 0))
                    R[c.capability_id].append(float(score("regression", np.asarray(L.predict(xs)), ys)))
    wall = time.time() - t0
    final, bayes, oracle_ref = {}, {}, {}
    for c in caps:
        xs, ys = c.split("sealed")
        if orc:
            L.set_keys(np.repeat(np.array(c.private["assignment"])[None], len(xs), 0))
        final[c.capability_id] = float(score("regression", np.asarray(L.predict(xs)), ys))
        bayes[c.capability_id] = float(score("regression", c.private["bayes"]["sealed"], ys))
        oracle_ref[c.capability_id] = float(score("regression", c.private["oracle"]["sealed"], ys))
    forg = {cid: (max(v) - v[-1]) if v else None for cid, v in R.items()}
    groups = {"trained": [c.capability_id for c in trained],
              "novel": [c.capability_id for c in caps if c.capability_id.startswith("novel_")],
              "novelslot": [c.capability_id for c in caps if c.capability_id.startswith("novelslot_")]}
    summ = {}
    for g, ids in groups.items():
        summ[g] = {"score": float(np.mean([final[i] for i in ids])), "bayes": float(np.mean([bayes[i] for i in ids])),
                   "oracle": float(np.mean([oracle_ref[i] for i in ids]))}
    fv = [v for v in forg.values() if v is not None]
    out = {"seed": seed, "config": cfgname, "learner": lname, "privileged": orc, "wall_s": wall, "K": K,
           "summary": summ, "final": final, "bayes": bayes, "forgetting_mean": float(np.mean(fv)),
           "forgetting_max": float(np.max(fv)), "R": R, "counts": mech_counts(L),
           "resources": L.resources() if hasattr(L, "resources") else {},
           "bayes_routing_acc": ep.private["bayes_routing_acc"]}
    if isinstance(L, MechLearner):
        typed = L.layout.get("shared") is not None

        def truth(rows, j):
            t = task_of_event[rows // B]
            return np.array([pool[seq[q]][j] for q in t]) if typed else \
                np.array([pool[seq[q]][j] for q in t])
        am = assignment_metrics(L, truth)
        out["assignment"] = am
        # routing accuracy: MAP version per (row, slot) mapped to its majority true mechanism
        maj = {}
        for pl in am["per_lib"]:
            for vid, cont in pl["contingency"].items():
                maj[(pl["lib"], int(vid))] = max(cont, key=cont.get)
        acc, n = 0, 0
        for c in trained:
            xs, _ = c.split("sealed")
            Rt = L.route_outputs(xs)
            for j in range(ep.out_dim):
                lib = L.out[j].lib
                pred = [maj.get((lib, int(v)), None) for v in Rt[:, j]]
                acc += sum(1 for q in pred if q is not None and int(q) == c.private["assignment"][j])
                n += len(pred)
        out["routing_acc_trained"] = acc / max(n, 1)
        out["events_n"] = len(L.events)
        out["library"] = [{"lib": l["lib"], "versions": [{k: v[k] for k in ("vid", "status", "P", "n", "root",
                                                                           "n_act")} for v in l["versions"]]}
                          for l in L.library_summary()]
        out["ctx_chunk"] = [st.ctx_chunk for st in L.out]
    return out


def main():
    seed = int(sys.argv[1])
    cfgs = sys.argv[2:] or list(CONFIGS)
    for c in cfgs:
        for ln in LEARNERS:
            path = os.path.join(OUT, f"{c}__{ln}__s{seed}.json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            try:
                out = run_cell(seed, c, ln)
                atomic_json(path, out)
                s = out["summary"]
                print(f"done {c} {ln} s{seed} {time.time() - t0:.1f}s trained={s['trained']['score']:.3f} "
                      f"novel={s['novel']['score']:.3f} slot={s['novelslot']['score']:.3f}", flush=True)
            except Exception:
                atomic_json(path.replace(".json", ".FAILED.json"), {"traceback": traceback.format_exc()})
                print(f"FAILED {c} {ln} s{seed}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
