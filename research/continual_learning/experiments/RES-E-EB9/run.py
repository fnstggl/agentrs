"""RES-E-EB9 — novel causal compositions (E-B9, clr.bench.eb09_novel_causal): does accumulated mechanism knowledge
make unseen combinations of known mechanisms easier — zero-shot and with few-shot adaptation — than for a fresh
learner, and how does a label-free mechanism learner compare with monolithic learners?

Configs: calib (noisy per-variable mechanism codes), codes (exact codes), no_context (nothing tells which variant is
active; novel worlds are only learnable from the few-shot adaptation events).
Learners: mech (MechLearner; inputs s, a; the ctx block split into n_state chunks — which chunk belongs to which
output is learned), cum-ridge, mlp-replay (BENCH calibration settings), x3 (VFML end-to-end, state s, action a,
ignores the context), oracle-factored (PRIVILEGED: true parents + true mechanism id per variable; level-1 analogue).
Scored: zero-shot R^2 on novel_dev / novel_sealed (sealed evaluation worlds) / novelslot; trained variants;
few-shot: a COPY of the final learner and a FRESH learner each receive the capability's public adaptation events
(k_shot = 2 events) and are scored on the sealed split before and after each event (forward transfer / sample
efficiency); forgetting over the eval points.
Usage: python experiments/RES-E-EB9/run.py <seed> [config ...]   (resumable)
"""
import copy
import os
import re
import sys
import time
import traceback

import numpy as np

from clr.bench import eb09_novel_causal as F
from clr.core import score
from clr.mech import MechLearner
from clr.mech.baselines import X3Learner, build_replay, build_ridge
from clr.mech.harness import assignment_metrics, atomic_json, mech_counts
from clr.mech.labelled import LabelledMechLearner

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "RES-E", "EB9")
CONFIGS = {"calib": {}, "codes": dict(context="codes"), "no_context": dict(context="none")}
LEARNERS = ["mech", "cum-ridge", "mlp-replay", "x3", "oracle-factored"]


def parse(ep):
    m = re.match(r"\[s\((\d+)\), a\((\d+)\), ctx\((\d+)\)\]", ep.public_info["x_layout"])
    n, mm, c = (int(g) for g in m.groups())
    s, a, ctx = list(range(n)), list(range(n, n + mm)), list(range(n + mm, n + mm + c))
    chunks = [ctx[i * (c // n):(i + 1) * (c // n)] for i in range(n)] if c and c % n == 0 else ([ctx] if c else [])
    return n, mm, s, a, chunks


def make_learner(name, ep, seed):
    n, mm, s, a, chunks = parse(ep)
    d, k = ep.in_dim, ep.out_dim
    if name == "mech":
        lay = {"inputs": s + a}
        if chunks:
            lay["ctx_chunks"] = chunks
        return MechLearner(d, k, layout=lay, seed=seed)
    if name == "cum-ridge":
        return build_ridge(d, k, lam=10.0, seed=seed)
    if name == "mlp-replay":
        return build_replay(d, k, lr=3e-3, steps=4, budget=1000, seed=seed)
    if name == "x3":
        return X3Learner(d, k, state_cols=s, action_cols=a, parent_mode="sparse2")
    if name == "oracle-factored":
        gt = ep.private["ground_truth"]["parents_x"]
        return LabelledMechLearner(d, k, parents=[tuple(p) for p in gt], inputs=s + a, seed=seed,
                                   name="oracle-factored")
    raise KeyError(name)


def run_cell(seed, cfgname, lname):
    ep = F.make(CONFIGS[cfgname], seed=seed)
    L = make_learner(lname, ep, seed)
    orc = lname == "oracle-factored"
    variants, seq = ep.private["train_variants"], ep.private["task_sequence"]
    events = ep.train_events
    B = len(events[0]["x"])
    ev_per_task = ep.boundaries[0]
    task_of_event = np.minimum(np.arange(len(events)) // ev_per_task, len(seq) - 1)
    caps = ep.capabilities
    trained = [c for c in caps if c.learned_at is not None]
    eval_pts = set(ep.eval_points)
    R = {c.capability_id: [] for c in trained}

    def keys_for(c, nrows):
        return np.repeat(np.array(c.private["mech_ids"])[None], nrows, 0)
    t0 = time.time()
    for e, ev in enumerate(events):
        if orc:
            L.set_keys(np.repeat(np.array(variants[seq[task_of_event[e]]])[None], len(ev["x"]), 0))
        L.observe(ev["x"], ev["y"])
        if e in eval_pts:
            for c in trained:
                if c.learned_at <= e:
                    xs, ys = c.split("sealed")
                    if orc:
                        L.set_keys(keys_for(c, len(xs)))
                    R[c.capability_id].append(float(score("regression", np.asarray(L.predict(xs)), ys)))
    wall = time.time() - t0
    final = {}
    for c in caps:
        xs, ys = c.split("sealed")
        if orc:
            L.set_keys(keys_for(c, len(xs)))
        final[c.capability_id] = float(score("regression", np.asarray(L.predict(xs)), ys))
    groups = {"trained": [c.capability_id for c in trained]}
    for pref in ("novel_dev", "novel_sealed", "novelslot"):
        groups[pref] = [c.capability_id for c in caps if c.capability_id.startswith(pref + "_")]
    summ = {g: float(np.mean([final[i] for i in ids])) for g, ids in groups.items() if ids}
    # few-shot adaptation: copy of the trained learner vs a fresh learner on the same public adaptation events
    fewshot = {}
    t1 = time.time()
    for cid, evs in ep.adaptation.items():
        c = ep.capability(cid)
        xs, ys = c.split("sealed")
        curves = {}
        for which in ("cumulative", "fresh"):
            M = copy.deepcopy(L) if which == "cumulative" else make_learner(lname, ep, seed)
            cur = []
            if orc:
                M.set_keys(keys_for(c, len(xs)))
            cur.append(float(score("regression", np.asarray(M.predict(xs)), ys)))
            for ev in evs:
                if orc:
                    M.set_keys(keys_for(c, len(ev["x"])))
                M.observe(ev["x"], ev["y"])
                if orc:
                    M.set_keys(keys_for(c, len(xs)))
                cur.append(float(score("regression", np.asarray(M.predict(xs)), ys)))
            curves[which] = cur
        fewshot[cid] = curves
    fv = [max(v) - v[-1] for v in R.values() if v]
    out = {"seed": seed, "config": cfgname, "learner": lname, "privileged": orc, "wall_s": wall,
           "fewshot_wall_s": time.time() - t1, "summary": summ, "final": final, "R": R,
           "forgetting_mean": float(np.mean(fv)), "forgetting_max": float(np.max(fv)), "fewshot": fewshot,
           "counts": mech_counts(L), "resources": L.resources() if hasattr(L, "resources") else {}}
    for g in ("novel_dev", "novel_sealed", "novelslot"):
        ids = groups.get(g, [])
        if ids:
            out.setdefault("fewshot_summary", {})[g] = {
                w: np.mean([fewshot[i][w] for i in ids], 0).tolist() for w in ("cumulative", "fresh")}
    if isinstance(L, MechLearner):
        def truth(rows, j):
            t = task_of_event[rows // B]
            return np.array([variants[seq[q]][j] for q in t])
        out["assignment"] = assignment_metrics(L, truth)
        out["ctx_chunk"] = [st.ctx_chunk for st in L.out]
        out["true_var_mech_pairs"] = len(ep.private["pairs_trained"])
    return out


def main():
    seed = int(sys.argv[1])
    cfgs = sys.argv[2:] or list(CONFIGS)
    for cname in cfgs:
        for ln in LEARNERS:
            path = os.path.join(OUT, f"{cname}__{ln}__s{seed}.json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            try:
                out = run_cell(seed, cname, ln)
                atomic_json(path, out)
                s = out["summary"]
                print(f"done {cname} {ln} s{seed} {time.time() - t0:.1f}s " +
                      " ".join(f"{k}={v:.3f}" for k, v in s.items()), flush=True)
            except Exception:
                atomic_json(path.replace(".json", ".FAILED.json"), {"traceback": traceback.format_exc()})
                print(f"FAILED {cname} {ln} s{seed}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
