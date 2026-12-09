"""RES-E-EB10 (offline transition proxy) — benchmark levels 1-5 of DIRECTIVE Part 5 §15 on E-B10
(clr.bench.eb10_continual_rl), each level reported separately.

Each level removes a privilege (generator docstring): 1 declared parents + one-hot mechanism ids (PRIVILEGED, the
labelled upper bound); 2 declared parents, no context, history 1; 3 unknown parents, exact per-variable codes;
4 unknown parents, noisy codes, hidden confounders, observation noise, history 1; 5 delay 1, more noise, hidden
confounders, no context, history 2, sparse silent mechanism shifts.
Learner configuration uses PUBLIC information only: public_info.x_layout (column blocks o / a / ctx / history) and,
where the level declares it, public_info.declared_structure_adjacency. Context chunks = ctx block split into n_state
equal chunks (chunk size derived from public dims); which chunk (if any) belongs to which output is LEARNED (except
labelled-L1, which reads the declared one-hot ids: the level-1 privilege).
Learners: mech (clr.mech.MechLearner), labelled-L1 (level 1 only), cum-ridge, mlp-replay (BENCH calibration settings
per level), x3 (VFML end-to-end, state = o, action = a).
Scored: final R^2 per trained variant on the sealed split; forgetting over the family's eval points; learned module
count vs true distinct (variable, mechanism) pairs; assignment purity / ARI / incorrect reuse / duplicates; parent
recovery and causal-vs-predictive labels (clr.mech.identify) against the true parents.
Usage: python experiments/RES-E-EB10/run_proxy.py <seed> [level ...]   (resumable)
"""
import os
import re
import sys
import time
import traceback

import numpy as np

from clr.bench import eb10_continual_rl as F
from clr.core import score
from clr.mech import MechLearner
from clr.mech.baselines import X3Learner, build_replay, build_ridge
from clr.mech.harness import assignment_metrics, atomic_json, mech_counts
from clr.mech.identify import edge_scores, identification_report
from clr.mech.labelled import LabelledMechLearner

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "RES-E", "EB10proxy")
LEARNERS = ["mech", "labelled-L1", "cum-ridge", "mlp-replay", "x3"]
RIDGE_LAM = {1: 0.1, 2: 10.0, 3: 0.1, 4: 10.0, 5: 10.0}


def parse(ep):
    s = ep.public_info["x_layout"]
    m = re.match(r"\[o\((\d+)\), a\((\d+)\), ctx\((\d+)\), history\((\d+) x \[o, a\]\)\]", s)
    n, mm, c, H = (int(g) for g in m.groups())
    o = list(range(n))
    a = list(range(n, n + mm))
    ctx = list(range(n + mm, n + mm + c))
    lags = []
    base = n + mm + c
    for l in range(H):
        lags.append({"o": list(range(base + l * (n + mm), base + l * (n + mm) + n)),
                     "a": list(range(base + l * (n + mm) + n, base + (l + 1) * (n + mm)))})
    chunks = [ctx[i * (c // n):(i + 1) * (c // n)] for i in range(n)] if c and c % n == 0 else ([ctx] if c else [])
    return n, mm, o, a, ctx, lags, chunks


def make_learner(name, ep, seed):
    lv = ep.config["level"]
    n, mm, o, a, ctx, lags, chunks = parse(ep)
    d, k = ep.in_dim, ep.out_dim
    hist_cols = [c for g in lags for c in g["o"] + g["a"]]
    adj = ep.public_info.get("declared_structure_adjacency")
    if name == "mech":
        lay = {"inputs": o + a + hist_cols}
        if chunks:
            lay["ctx_chunks"] = chunks
        if lags:
            lay["hist"] = {"o": o, "a": a, "lags": lags}
        if adj is not None:
            A = np.asarray(adj, bool)
            lay["parents"] = [[i for i in range(n + mm) if A[i, j]] for j in range(n)]
        return MechLearner(d, k, layout=lay, seed=seed)
    if name == "labelled-L1":
        A = np.asarray(adj, bool)
        return LabelledMechLearner(d, k, parents=[tuple(i for i in range(n + mm) if A[i, j]) for j in range(n)],
                                   inputs=o + a, id_chunks=chunks, seed=seed)
    if name == "cum-ridge":
        return build_ridge(d, k, lam=RIDGE_LAM[lv], seed=seed)
    if name == "mlp-replay":
        return build_replay(d, k, lr=3e-3, steps=4, budget=1000, seed=seed)
    if name == "x3":
        return X3Learner(d, k, state_cols=o, action_cols=a, parent_mode="sparse2")
    raise KeyError(name)


def true_parent_cols(ep):
    """True parents of delta o_j as x columns (hidden parents dropped; a delayed action = lag-1 action column)."""
    n, mm, o, a, ctx, lags, chunks = parse(ep)
    gt = ep.private["ground_truth"]
    nh = ep.private["spec"]["n_hidden"]
    delay = ep.private["spec"]["delay"]
    out = []
    for j, ps in enumerate(gt["parents_z"]):
        s = {j}
        for p in ps:
            if p < n:
                s.add(int(p))
            elif p >= n + nh:
                ai = int(p - n - nh)
                s.add(a[ai] if delay == 0 else lags[0]["a"][ai])
        out.append(sorted(s))
    return out


def run_cell(seed, level, lname):
    ep = F.make({"level": level}, seed=seed)
    if lname == "labelled-L1" and level != 1:
        return None
    L = make_learner(lname, ep, seed)
    pool, seq = ep.private["pool"], ep.private["task_sequence"]
    events = ep.train_events
    B = len(events[0]["x"])
    ev_per_task = ep.boundaries[0]
    task_of_event = np.minimum(np.arange(len(events)) // ev_per_task, len(seq) - 1)
    caps = ep.capabilities
    eval_pts = set(ep.eval_points)
    R = {c.capability_id: [] for c in caps}
    t0 = time.time()
    for e, ev in enumerate(events):
        L.observe(ev["x"], ev["y"])
        if e in eval_pts:
            for c in caps:
                if c.learned_at <= e:
                    xs, ys = c.split("sealed")
                    R[c.capability_id].append(float(score("regression", np.asarray(L.predict(xs)), ys)))
    wall = time.time() - t0
    final, orc = {}, {}
    for c in caps:
        xs, ys = c.split("sealed")
        final[c.capability_id] = float(score("regression", np.asarray(L.predict(xs)), ys))
        orc[c.capability_id] = float(score("regression", c.private["oracle"]["sealed"], ys))
    fv = [max(v) - v[-1] for v in R.values() if v]
    true_pairs = sum(len({pool[i][j] for i in set(seq)}) for j in range(ep.out_dim))
    out = {"seed": seed, "level": level, "learner": lname, "privileged": lname == "labelled-L1", "wall_s": wall,
           "final_mean": float(np.mean(list(final.values()))), "final_min": float(np.min(list(final.values()))),
           "oracle_mean": float(np.mean(list(orc.values()))), "final": final, "R": R,
           "forgetting_mean": float(np.mean(fv)), "forgetting_max": float(np.max(fv)),
           "true_var_mech_pairs": int(true_pairs), "n_variants": len(pool), "counts": mech_counts(L),
           "resources": L.resources() if hasattr(L, "resources") else {}}
    if isinstance(L, MechLearner):
        def truth(rows, j):
            t = task_of_event[rows // B]
            return np.array([pool[seq[q]][j] for q in t])
        out["assignment"] = assignment_metrics(L, truth)
        n, mm, o, a, ctx, lags, chunks = parse(ep)
        hist_cols = [c for g in lags for c in g["o"] + g["a"]]
        rep = identification_report(L, o, a, hist_cols)
        tp = true_parent_cols(ep)
        out["true_parents"] = tp
        out["identification"] = rep
        out["edges_all"] = edge_scores(rep, tp, causal_only=False)
        out["edges_causal_labelled"] = edge_scores(rep, tp, causal_only=True)
        out["ctx_chunk"] = [st.ctx_chunk for st in L.out]
        out["library"] = [{"lib": l["lib"], "versions": [{k: v[k] for k in ("vid", "status", "P", "n", "root",
                                                                           "n_act")} for v in l["versions"]]}
                          for l in L.library_summary()]
        out["events_n"] = len(L.events)
    return out


def main():
    seed = int(sys.argv[1])
    levels = [int(x) for x in sys.argv[2:]] or [1, 2, 3, 4, 5]
    for lv in levels:
        for ln in LEARNERS:
            if ln == "labelled-L1" and lv != 1:
                continue
            path = os.path.join(OUT, f"L{lv}__{ln}__s{seed}.json")
            if os.path.exists(path):
                continue
            t0 = time.time()
            try:
                out = run_cell(seed, lv, ln)
                atomic_json(path, out)
                print(f"done L{lv} {ln} s{seed} {time.time() - t0:.1f}s final={out['final_mean']:.3f} "
                      f"forg={out['forgetting_mean']:.3f} ver={out['counts'].get('confirmed')}", flush=True)
            except Exception:
                atomic_json(path.replace(".json", ".FAILED.json"), {"traceback": traceback.format_exc()})
                print(f"FAILED L{lv} {ln} s{seed}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
