"""Team D runner: one arm x seeds on T2-TAPE -> JSON + (optionally) one LOG.jsonl record with the seed-mean scorecard.

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src:. \
  taskset -c 54 /workspace/venvs/clr/bin/python -m dni.teams.D.run_t2 --arm egl --seeds 0 1 2 3 4 --record \
      --hyp H-C1a --decision iterate --reason "..."

Arms: egl, egl_r2 (radius-2 modules), egl_nodefer (forced growth), egl_nomacro, and every controls.build arm
(knn_r*, rf_r*, rf_global, conv_fresh, conv_joint, conv_joint_ftall, conv_replay, conv_ft, mlp_joint, oracle_nmn).
EGL diagnostics use the generator's PRIVATE tables after the run (never during learning).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np
import torch

from dni.lab.scorecard import scorecard
from dni.teams.D.learner.egl import EGL, onehot
from dni.teams.D.learner.geometry import GeometryWrapper
from dni.teams.D.learner.egl1 import EGL1
from dni.teams.D.learner.perception import EGLP
from dni.teams.D.tier2 import t2tape as T2
from dni.teams.D.tier2.controls import build as build_control
from dni.teams.D.tier2.harness import GROUPS_HELDOUT, GROUPS_TRAINED, run

HERE = os.path.dirname(os.path.abspath(__file__))


def make_episode(preset, seed):
    """T2 presets, plus the critic's `newfirst` structure (K-D t2_newfirst, imported read-only; run with
    PYTHONDONTWRITEBYTECODE=1 so nothing is written into the critic's folder): 'newfirst', 'newfirst_mnist'."""
    if preset.startswith("newfirst"):
        from dni.teams.K.D.t2_newfirst import make as make_nf
        return make_nf(dict(T2.PRESETS["mnist"]) if preset == "newfirst_mnist" else {}, seed)
    return T2.make(T2.PRESETS[preset], seed)


def build(arm, ep, seed):
    V, L = ep.cfg["V"], ep.cfg["L"]
    if arm == "egl":
        return EGL(V, L, seed=seed), 1
    if arm == "egl_r2":
        return EGL(V, L, radius=2, seed=seed), 1
    if arm == "egl_nodefer":
        return EGL(V, L, defer=False, seed=seed), 1
    if arm == "egl_nomacro":
        return EGL(V, L, use_macros=False, seed=seed), 1
    if arm == "egl_mem3k":      # deferral store 3,072 tapes instead of 512 (shuffled-order diagnosis)
        return EGL(V, L, mem_cap=3072, seed=seed), 1
    if arm == "egl_t05":        # one change: absolute acceptance thresholds 0.9 -> 0.5 (noise / low-data diagnosis)
        return EGL(V, L, tau_explain=0.5, tau_grow=0.5, seed=seed), 1
    if arm == "egl1":           # v1: MDL decisions + error model + pooled evidence + cumulative count modules
        return EGL1(V, L, seed=seed), 1
    if arm == "egl1_inv":       # v1.1: + exact-preimage hypotheses for NEW before a known suffix (critic's objection 3)
        return EGL1(V, L, invert=True, seed=seed), 1
    if arm == "egl1_inv2":      # v1.2: inversion through suffixes of 1 or 2 known modules
        return EGL1(V, L, invert=2, seed=seed), 1
    if arm == "egl1_nopool":
        return EGL1(V, L, pooled=False, seed=seed), 1
    if arm == "egl1_norefine":
        return EGL1(V, L, refine=False, seed=seed), 1
    if arm.startswith("eglp_"):  # H-C3: perception discovered as the first module, then EGL v1
        kind = arm.split("_")[1]
        em = not arm.endswith("_noem")
        clip = _clip() if kind == "clip" else None
        r1 = "_r1" in arm                   # single EM restart (wave-2 runs before the MDL-selected restarts)
        nc = "_nc" in arm                   # SYMBOLIC perception head (nearest class mean), no network, no gradient
        inv = arm.endswith("_inv")          # inner EGL v1.1 (inversion hypotheses)
        base = arm.replace("_r1", "").replace("_nc", "").replace("_inv", "")
        return EGLP(V, L, feat=kind, em=em, seed=seed, clip=clip,
                    refine_perc=base.endswith("_refine") or base.endswith("_selftrain"),
                    refine_mode="self" if base.endswith("_selftrain") else "program",
                    em_restarts=1 if r1 else 6, head="nc" if nc else "net",
                    inner=EGL1(V, L, invert=True, seed=seed) if inv else None), 1
    if arm == "egl1_oracleperc":  # ORACLE perception (true digit labels looked up) + EGL v1: ceiling for H-C3
        return OraclePerc(V, L, seed), 1
    if arm.startswith("clip_"):   # frozen CLIP ViT-B/32 end-to-end killer baselines (per-context, perfect memory)
        from dni.teams.D.tier2.controls import KNNWindow, RFRidgeWindow
        clip = _clip()
        n = len(ep.stream)
        if arm == "clip_knn_r1":
            return KNNWindow(V, r=1, seed=seed, feat=clip), n
        if arm == "clip_ridge_r1":
            return RFRidgeWindow(V, r=1, D=0, seed=seed, feat=clip), n
        if arm == "clip_rf_r1":
            return RFRidgeWindow(V, r=1, D=2048, seed=seed, feat=clip), n
    if arm == "eglg":           # EGL + geometry discovery (for the scrambled preset; harmless on calib)
        return GeometryWrapper(EGL(V, L, seed=seed), V), 1
    return build_control(arm, ep, seed)


_CLIP = {}


def _clip():
    if "c" not in _CLIP:
        from dni.teams.D.tier2.clip_cache import ClipLookup
        _CLIP["c"] = ClipLookup()
    return _CLIP["c"]


class OraclePerc:
    """ORACLE: true digit class of each image (looked up from the MNIST pool labels) -> EGL v1."""

    def __init__(self, V, L, seed):
        from dni.lab.data import load
        d = load("mnist")
        self.lab = {}
        for xs, ys in ((d["x_train"], d["y_train"]), (d["x_val"], d["y_val"])):
            for xi, yi in zip(xs, ys):
                if yi < V:
                    self.lab[bytes(xi)] = int(yi)
        self.inner = EGL1(V, L, seed=seed)
        self.L = L

    def _tok(self, X):
        flat = np.asarray(X).reshape(-1, 784)
        return np.fromiter((self.lab[bytes(r)] for r in flat), np.int64, len(flat)).reshape(len(X), self.L)

    def __deepcopy__(self, memo):
        import copy as _c
        new = OraclePerc.__new__(OraclePerc)
        new.lab, new.L, new.inner = self.lab, self.L, _c.deepcopy(self.inner, memo)
        return new

    def learn(self, ctx, x, y):
        self.inner.learn(ctx, self._tok(x), y)

    def adapt(self, ctx, x, y):
        self.inner.adapt(ctx, self._tok(x), y)

    def predict(self, ctx, x):
        return self.inner.predict(ctx, self._tok(x))

    def program(self, ctx):
        return self.inner.program(ctx)

    def stats(self):
        return {**self.inner.stats(), "condition": "ORACLE-PERCEPTION"}


def perception_accuracy(learner, ep):
    """private diagnostic: accuracy of the (aligned) perception on every held-out TEST image."""
    if not isinstance(learner, EGLP) or learner.sigma is None:
        return None
    acc = [float((learner.sigma[learner.perceive(c.test["x"])] == c.test["tok"]).mean()) for c in ep.heldout()]
    return float(np.mean(acc))


@torch.no_grad()
def alignment(learner, ep, n=1000):
    """module j vs true primitive k: token accuracy on random tapes (exact interface). Private diagnostics."""
    frame = np.arange(ep.cfg["L"])
    if isinstance(learner, (EGLP, OraclePerc)):
        if getattr(learner, "sigma", 0) is None:
            return None
        learner = learner.inner
    if isinstance(learner, GeometryWrapper):
        if learner.order is None:
            return None
        frame = ep.private["scramble_perm"][learner.order]     # the learner's frame in original coordinates
        learner = learner.inner
    if isinstance(learner, EGL1):        # table modules: accuracy over all V^3 windows (uniform measure)
        V = ep.cfg["V"]
        W = np.array(list(itertools.product(range(V), repeat=3)))
        codes = (W[:, 0] * V + W[:, 1]) * V + W[:, 2]
        tabs = ep.private["tables"]
        M = np.array([[float((F[codes] == T[W[:, 0], W[:, 1], W[:, 2]]).mean()) for T in tabs] for F in learner.F]) \
            if learner.F else np.zeros((0, len(tabs)))
        return _align_summary(M, learner, ep, thr=0.97)
    if not isinstance(learner, EGL):
        return None
    rng = np.random.default_rng(999)
    X = rng.integers(0, ep.cfg["V"], (n, ep.cfg["L"]))
    tabs = ep.private["tables"]
    M = np.zeros((len(learner.mods), len(tabs)))
    for j, m in enumerate(learner.mods):
        pj = m(onehot(X[:, frame], ep.cfg["V"])).argmax(1).numpy()
        for k, T in enumerate(tabs):
            M[j, k] = (pj == T2.apply_rule(T, X)[:, frame]).mean()
    return _align_summary(M, learner, ep, thr=0.99)


def _align_summary(M, learner, ep, thr):
    if len(M) == 0:
        return {"n_modules": 0, "n_true_used": len({p for _, prog in ep.private["sequence"] for p in prog}),
                "matched_distinct": 0, "recall": 0.0, "growth_precision": 0.0, "n_grow_events": 0,
                "best_match": [], "best_match_prim": [], "align_thr": thr}
    matched = {int(M[j].argmax()) for j in range(len(M)) if M[j].max() >= thr}
    grows = [e for e in learner.events if str(e[0]).startswith("grow")]   # (learner = the EGL core here)
    # growth precision: a growth event whose module matches a true primitive not matched by any EARLIER module
    good, seen = 0, set()
    for j in range(len(M)):
        k = int(M[j].argmax())
        if M[j].max() >= thr and k not in seen:
            good += 1
        if M[j].max() >= thr:
            seen.add(k)
    used = sorted({p for _, prog in ep.private["sequence"] for p in prog})
    return {"n_modules": len(M), "n_true_used": len(used), "matched_distinct": len(matched),
            "recall": len(matched & set(used)) / len(used), "growth_precision": good / max(1, len(M)),
            "n_grow_events": len(grows), "best_match": [round(float(v), 3) for v in M.max(1)],
            "best_match_prim": [int(v) for v in M.argmax(1)], "align_thr": thr}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--preset", default="calib")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--hyp", default="H-C1")
    ap.add_argument("--decision", default="iterate")
    ap.add_argument("--reason", default="calibration")
    ap.add_argument("--tag", default="")
    ap.add_argument("--curve", action="store_true", help="held-out groups at every phase end (capability vs library)")
    a = ap.parse_args()
    t_all = time.process_time()
    per_seed, As = {}, []
    for s in a.seeds:
        ep = make_episode(a.preset, s)
        learner, ev = build(a.arm, ep, s)
        seq = ep.private["sequence"]
        phase_ends = [i for i in range(len(seq) - 1) if seq[i][0] != seq[i + 1][0]] if a.curve else None
        r = run(ep, learner, eval_every=ev, heldout_at=phase_ends)
        curve = None
        if a.curve:
            curve = {}
            for i, hs in r["heldout_curve"].items():
                st = hs.get("_stats", r["stats"])
                gm = {}
                for c in ep.heldout():
                    gm.setdefault(c.group, []).append(hs[c.name])
                curve[int(i)] = {"phase": seq[int(i)][0], "n_modules": st.get("n_modules"),
                                 "n_macros": st.get("n_macros"),
                                 **{g: float(np.mean(v)) for g, v in gm.items()}}
        diag = alignment(learner, ep)
        pacc = perception_accuracy(learner, ep)
        if pacc is not None:
            r["group_means"]["perception_acc"] = pacc
        if diag is not None:      # held-out program recovery, module ids mapped to their best-matching primitive
            mp = {j: (k if v >= diag["align_thr"] else -1) for j, (k, v) in enumerate(zip(diag["best_match_prim"],
                                                                             diag["best_match"]))}
            ok = [float(tuple(mp.get(j, -1) for j in r["heldout"][c.name + ":prog"]) == tuple(c.program))
                  for c in ep.heldout() if c.name + ":prog" in r["heldout"]]
            if ok:
                r["group_means"]["heldout_program_recovery"] = float(np.mean(ok))
        per_seed[s] = {"group_means": r["group_means"], "stats": r["stats"], "cpu_s": r["cpu_s"], "align": diag,
                       "events": [list(map(str, e)) for e in getattr(learner, "events", [])][:200],
                       "retention": r["card"]["retention"], "learning": r["card"]["learning"], "curve": curve}
        As.append((r["A"], r["learned_row"], r["caps"], ep))
        gm = r["group_means"]
        print(f"{a.arm:14s} {a.preset} seed {s}: " + " ".join(f"{k}={v:.3f}" for k, v in gm.items()) +
              f" | cpu {r['cpu_s']:.0f}s" + (f" | align {diag['matched_distinct']}/{diag['n_true_used']} "
                                            f"mods {diag['n_modules']}" if diag else ""), flush=True)
    # seed-mean scorecard (identical episode shapes across seeds of one preset; rows may differ for eval_every > 1)
    shapes = {A.shape for A, _, _, _ in As}
    card = None
    if len(shapes) == 1:
        A = np.nanmean(np.stack([x[0] for x in As]), 0) if len(As) > 1 else As[0][0]
        lr = As[0][1]
        ep0 = As[0][3]
        held = [j for j, c in enumerate(ep0.caps) if c.learned_at < 0]
        stats = per_seed[a.seeds[0]]["stats"]
        card = scorecard(A, lr, heldout=held, **{k: v for k, v in stats.items() if not isinstance(v, (list, dict))})
    groups = {}
    for g in GROUPS_TRAINED + GROUPS_HELDOUT + ("heldout_program_recovery", "perception_acc"):
        v = [per_seed[s]["group_means"].get(g) for s in a.seeds if per_seed[s]["group_means"].get(g) is not None]
        if v:
            groups[g] = {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v))}
    if card is not None:
        card["intelligence"]["heldout_by_group_seedmean"] = {g: groups[g]["mean"] for g in GROUPS_HELDOUT
                                                            if g in groups}
        card["retention"]["final_by_group_seedmean"] = {g: groups[g]["mean"] for g in GROUPS_TRAINED if g in groups}
        al = [per_seed[s]["align"] for s in a.seeds if per_seed[s]["align"]]
        if al:
            card["architecture"]["modules_mean"] = float(np.mean([x["n_modules"] for x in al]))
            card["architecture"]["primitive_recall_mean"] = float(np.mean([x["recall"] for x in al]))
            card["architecture"]["growth_precision_mean"] = float(np.mean([x["growth_precision"] for x in al]))
    cpu = time.process_time() - t_all
    out = os.path.join(HERE, "runs", f"t2_{a.arm}_{a.preset}{a.tag}.json")
    with open(out, "w") as f:
        json.dump({"arm": a.arm, "preset": a.preset, "seeds": a.seeds, "groups": groups, "per_seed": per_seed,
                   "card": card, "cpu_s": cpu}, f, indent=1, default=float)
    print("groups:", json.dumps({g: round(v["mean"], 3) for g, v in groups.items()}), f"cpu_total {cpu:.0f}s")
    if a.record:
        from dni.lab.record import record
        oracle = a.arm.startswith("oracle")
        retrieval = a.arm.startswith("knn")
        rid = record(team="D", hypothesis=a.hyp, name=f"T2-TAPE {a.preset} {a.arm}{a.tag}",
                     config={"arm": a.arm, "preset": a.preset, "condition": "ORACLE-LAYOUT" if oracle else "no-layout",
                             "retrieval": retrieval, "benchmark": f"{T2.FAMILY} v{T2.VERSION}"},
                     card=card or {}, decision=a.decision, reason=a.reason, split="dev", seeds=a.seeds, cpu_s=cpu,
                     artifacts=[os.path.relpath(out, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))],
                     notes="held-out groups = never-trained programs, k-shot adapt on a copy; scores chance-normalised")
        print("recorded", rid)


if __name__ == "__main__":
    main()
