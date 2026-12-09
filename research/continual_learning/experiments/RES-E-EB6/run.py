"""RES-E-EB6 — mechanism revision and recurrence A -> B -> C -> A -> B (E-B6, clr.bench.eb06_revision) with label-free
versioning vs cumulative ridge, discounted ridge, MLP + replay, X3's VFML run end-to-end, and a PRIVILEGED
oracle-segmented ridge (diagnostic upper bound, labelled).

Protocol (E-B6 requires prequential evaluation): each event is predicted BEFORE it is observed; learners get only
(x, y) in order — no task ids, no boundaries, no end_task. Scoring reads private phase ranges only here.
Configs: calib (ABCAB, full shift), sparse (sparse shift, 3 outputs), long (ABCABCABCABC, 640 rows/phase),
calib_t (calib + evaluator-added Student-t(2.5) noise, sd 0.1, on the TRAINING targets: heavy-tailed stream),
cued (calib with an observable noisy regime cue; the mechanism learner is told only the public column split
[x | cue] and must learn the cue's association itself).
Usage: python experiments/RES-E-EB6/run.py <seed> [config ...]   (resumable)
"""
import os
import sys
import time
import traceback

import numpy as np

from clr.bench import eb06_revision as F
from clr.core import score
from clr.mech import MechLearner
from clr.mech.baselines import OracleSegmentRidge, X3Learner, build_replay, build_ridge
from clr.mech.harness import assignment_metrics, atomic_json, detection_delays, mech_counts

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "results", "RES-E", "EB6")
CONFIGS = {"calib": {}, "sparse": dict(shift="sparse", out_dim=3), "long": dict(schedule="ABCABCABCABC", phase_len=640),
           "calib_t": {}, "cued": dict(cue="noisy")}
LEARNERS = ["mech", "x3", "cum-ridge", "ridge-disc.995", "ridge-disc.98", "mlp-replay", "oracle-seg-ridge"]


def make_learner(name, ep, seed):
    d, k = ep.in_dim, ep.out_dim
    if name == "mech":
        layout = None
        if ep.public_info.get("cue", "none") != "none":
            dx = ep.config["d_x"]
            layout = {"inputs": list(range(dx)), "ctx_chunks": [list(range(dx, d))]}
        return MechLearner(d, k, layout=layout, seed=seed)
    if name == "x3":
        return X3Learner(d, k, state_cols=list(range(ep.config["d_x"])), parent_mode="full")
    if name == "cum-ridge":
        return build_ridge(d, k, lam=10.0, seed=seed)
    if name.startswith("ridge-disc"):
        return build_ridge(d, k, lam=10.0, seed=seed, gamma=float("0" + name.split("disc")[1]))
    if name == "mlp-replay":
        return build_replay(d, k, lr=3e-3, steps=4, budget=1000, seed=seed)
    if name == "oracle-seg-ridge":
        return OracleSegmentRidge(d, k, lam=10.0, seed=seed)
    raise KeyError(name)


def run_cell(seed, cfgname, lname):
    ep = F.make(CONFIGS[cfgname], seed=seed)
    events = [dict(e) for e in ep.train_events]
    if cfgname == "calib_t":
        rng = np.random.default_rng(np.random.SeedSequence([seed, 777]))
        for e in events:
            e["y"] = e["y"] + rng.standard_t(2.5, e["y"].shape) * 0.1 / np.sqrt(5.0)
    B = len(events[0]["x"])
    pr = ep.private["phase_ranges"]
    sched = ep.config["schedule"]
    letters = sorted(set(sched))
    changed = ep.private["changed_channels"]
    L = make_learner(lname, ep, seed)
    caps = ep.capabilities
    se = []
    t0 = time.time()
    end_scores = {}
    retained = {}
    phase_of_event = np.zeros(len(events), int)
    for p, (a, b) in enumerate(pr):
        phase_of_event[a:b] = p
    for e, ev in enumerate(events):
        if lname == "oracle-seg-ridge":
            L.set_regime(sched[phase_of_event[e]])
        x, y = ev["x"], ev["y"]
        pred = np.asarray(L.predict(x), float).reshape(y.shape)
        se.append(((pred - y) ** 2).mean(1))
        L.observe(x, y)
        p = phase_of_event[e]
        if e == pr[p][1] - 1:          # end of phase p: current-regime score on the phase's sealed split
            xs, ys = caps[p].split("sealed")
            end_scores[p] = float(score("regression", np.asarray(L.predict(xs)), ys))
    se = np.concatenate(se)
    rows_of = lambda a, b: slice(a * B, b * B)
    W = ep.config["reuse_window"]
    per_phase = []
    for p, (a, b) in enumerate(pr):
        per_phase.append({"phase": p, "regime": sched[p], "recurrence": caps[p].private["recurrence"],
                          "preq_mse": float(se[rows_of(a, b)].mean()),
                          "preq_mse_first_window": float(se[rows_of(a, a + W)].mean()),
                          "end_score_sealed": end_scores.get(p)})
    savings = []
    for p, ph in enumerate(per_phase):
        if ph["recurrence"]:
            f = caps[p].private["first_phase_of_regime"]
            savings.append({"phase": p, "regime": ph["regime"],
                            "savings": 1.0 - ph["preq_mse_first_window"] / per_phase[f]["preq_mse_first_window"]})
    out = {"seed": seed, "config": cfgname, "learner": lname, "wall_s": time.time() - t0,
           "privileged": lname == "oracle-seg-ridge", "per_phase": per_phase, "savings": savings,
           "preq_mse": float(se.mean()), "counts": mech_counts(L),
           "resources": L.resources() if hasattr(L, "resources") else {}}
    # final: knowledge of every regime, scored on the LAST phase of each regime (sealed split)
    last = {}
    for p in range(len(pr)):
        last[sched[p]] = p
    final_routed = {}
    for Lr, p in last.items():
        xs, ys = caps[p].split("sealed")
        final_routed[Lr] = float(score("regression", np.asarray(L.predict(xs)), ys)) if lname != "oracle-seg-ridge" \
            else None
        if lname == "mech":
            # DIAGNOSTIC (oracle-selected): best stored version per output for this regime = is the knowledge still
            # in the library, independent of routing?
            best = []
            for j in range(ep.out_dim):
                st = L.out[j]
                lib = L.libs[st.lib]
                vals = []
                for v in lib.versions.values():
                    if v.status == "merged":
                        continue
                    pj = v.stats.mean(L._phi(j, xs, v.P))
                    vals.append(1 - np.mean((pj - ys[:, j]) ** 2) / max(np.var(ys[:, j]), 1e-12))
                best.append(max(vals))
            retained[Lr] = float(np.mean(best))
        if lname == "oracle-seg-ridge":
            L.set_regime(Lr)
            retained[Lr] = float(score("regression", np.asarray(L.predict(xs)), ys))
    out["final_score_current_routing"] = final_routed
    out["final_retained_oracle_selected"] = retained
    if lname == "mech":
        def truth(rows, j):
            ev_idx = rows // B
            ph = phase_of_event[ev_idx]
            full = ep.config["shift"] == "full"
            return np.array([sched[q] if (full or j in changed[sched[q]]) else letters[0] for q in ph])
        out["assignment"] = assignment_metrics(L, truth)
        chg = []
        for p in range(1, len(pr)):
            for j in range(ep.out_dim):
                if truth(np.array([pr[p][0] * B]), j)[0] != truth(np.array([pr[p][0] * B - 1]), j)[0]:
                    chg.append((pr[p][0] * B, j))
        out["delays"] = detection_delays(L, chg)
        out["events"] = [{k: v for k, v in e.items() if k != "scores"} for e in L.events]
        out["library"] = L.library_summary()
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
                print(f"done {c} {ln} s{seed} {time.time() - t0:.1f}s preq={out['preq_mse']:.4f}", flush=True)
            except Exception:
                atomic_json(path.replace(".json", ".FAILED.json"), {"traceback": traceback.format_exc()})
                print(f"FAILED {c} {ln} s{seed}\n{traceback.format_exc()}", flush=True)


if __name__ == "__main__":
    main()
