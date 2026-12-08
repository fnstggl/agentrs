#!/usr/bin/env python3
"""CAM-REHAB-B3: persistent analytic learning across warm starts (Stage B).

A stationary world (families drawn uniformly per episode) is learned over a lineage of R warm-started runs with
CAM's full schedule (the online network keeps changing). Six readouts of the verified real-valued outcome receive
exactly the same matured records:
  cam_fast            CAM's FastBeliefState (forgetting 0.999, CUSUM h 12) on the ONLINE phi; reset at warm start
  cam_fast_persist    the same, carried across warm starts
  suffstat_online     forgetting 1.0 sufficient statistics on the ONLINE (drifting) phi, carried (the forbidden thing:
                      accumulating across incompatible feature bases)
  analytic_v0_reset   VersionedAnalyticHead on the frozen snapshot phi_v0 (taken at lineage start), reset at warm start
  analytic_v0         the same, persisted across warm starts (forgetting 1.0)
  analytic_reversion  re-versioned at every warm start (snapshot of the current online feature path) with exact
                      backfill over the carried raw-input archive; old blocks archived, never merged
Metrics (evaluator): MSE of the predicted mean against the true noise-free outcome on a held-out panel (all
candidates), predictive NLL of panel outcomes drawn once with the world's noise; measured at the end of every run and
right after every warm start (before any new data). NLL is Gaussian with the predictive variance (epistemic +
noise, as FastBeliefState.predict reports it). Exactness: analytic_v0 vs an independent joint QR posterior and
vs a permuted-order re-accumulation.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rehab_b.analytic_head import FeatureSnapshot, VersionedAnalyticHead, joint_nig_posterior  # noqa: E402
from rehab_b.camsim import (CamConfig, CamLearner, RehabWorld, WorldConfig, cam_modules, panel_batch,  # noqa: E402
                            to_batch)
from rehab_b.runutil import RESULTS, run_cell  # noqa: E402
from rehab_b.sim import Sim  # noqa: E402

EXP = "CAM-REHAB-B3"
HEADS = ("cam_fast", "cam_fast_persist", "suffstat_online", "analytic_v0_reset", "analytic_v0", "analytic_reversion")


@torch.no_grad()
def online_phi(model, batch) -> torch.Tensor:
    was = model.training
    model.eval()
    phi = model.encode(batch)["phi"]
    model.train(was)
    return phi.double()


def run_lineage(seed: int, runs: int, block: int):
    cm = cam_modules()
    FBS = cm["FastBeliefState"]
    wc, cc = WorldConfig(), CamConfig()
    W = RehabWorld(wc, seed)
    fam_rng = np.random.default_rng(90_000 + seed)
    panel = W.panel(seed, 24, range(wc.n_families))
    pb = panel_batch(panel)
    truth = panel["real_true"]                                       # [P, N]
    y_noisy = truth + wc.real_noise * np.random.default_rng(91_000 + seed).standard_normal(truth.shape)
    L = CamLearner(wc, cc, seed=seed)
    prior = L.model.base.fast_prior.prior("real")
    snap0 = FeatureSnapshot(L.model, "v0")
    heads = {"cam_fast_persist": FBS(L.model.base.fast_prior, forgetting=cc.fast_forgetting, change_h=cc.fast_change_h),
             "suffstat_online": FBS(L.model.base.fast_prior, forgetting=1.0, change_h=0.0),
             "analytic_v0_reset": VersionedAnalyticHead(snap0, prior),
             "analytic_v0": VersionedAnalyticHead(snap0, prior),
             "analytic_reversion": VersionedAnalyticHead(FeatureSnapshot(L.model, "r0"), prior)}
    archive = []                                                     # raw matured records carried across runs
    seen = set()
    log = {h: [] for h in HEADS}
    all_phi0, all_y = [], []

    def evaluate(tag, run):
        phi_on = online_phi(L.model, pb).numpy()
        res = {}
        for h in HEADS:
            if h == "cam_fast":
                m, e, n = [x.double().numpy() for x in L.fast.predict(torch.tensor(phi_on), "real")]
            elif h in ("cam_fast_persist", "suffstat_online"):
                m, e, n = [x.double().numpy() for x in heads[h].predict(torch.tensor(phi_on), "real")]
            else:
                m, e, n = heads[h].predict(pb)
            mse = float(((m - truth) ** 2).mean())
            nll = float(np.mean(0.5 * np.log(2 * np.pi * (e + n)) + 0.5 * (y_noisy - m) ** 2 / (e + n)))
            res[h] = {"mse": mse, "nll": nll}
            log[h].append({"run": run, "when": tag, "mse": mse, "nll": nll})
        return res

    def absorb(S):
        new = [j for j in range(len(L.store)) if L.store[j].get("matured") and (S.run_id, j) not in seen]
        if not new:
            return
        for j in new:
            seen.add((S.run_id, j))
        b = to_batch([L.store[j] for j in new])
        idx = np.arange(len(new))
        ch = b["chosen"].numpy()
        y = b["y_real"].numpy()
        phi_on = online_phi(L.model, b)[idx, ch]
        heads["cam_fast_persist"].update(phi_on, torch.tensor(y), "real")
        heads["suffstat_online"].update(phi_on, torch.tensor(y), "real")
        for h in ("analytic_v0_reset", "analytic_v0", "analytic_reversion"):
            heads[h].update_batch(b, b["chosen"], y)
        all_phi0.append(heads["analytic_v0"].features(b)[idx, ch])
        all_y.append(y)
        archive.append((b, y))

    for r in range(runs):
        S = Sim(L, W, seed * 100 + r, mode="raw")
        S.run_id = r
        if r > 0:
            evaluate("after_warm_start", r)
        sched = [int(fam_rng.integers(wc.n_families)) for _ in range(block // wc.episode_len)]
        for fam in sched:
            for _ in range(wc.episode_len):
                S.decision(fam)
                absorb(S)
        evaluate("end_of_run", r)
        # ---- warm start into run r+1: CAM semantics for the learner (weights + moments; fast state reset)
        if r < runs - 1:
            ck = L.checkpoint()
            L2 = CamLearner(wc, cc, seed=seed + 1000 * (r + 1))
            L2.warm_start(ck, reset_fast=True)
            L2.store = []                                            # CAM: the new run's store is fresh
            L = L2
            heads["analytic_v0_reset"] = VersionedAnalyticHead(snap0, prior)
            new_snap = FeatureSnapshot(L.model, f"r{r + 1}")
            heads["analytic_reversion"].reversion(new_snap, [a[0] for a in archive], [a[1] for a in archive])
    phi0, y = np.concatenate(all_phi0), np.concatenate(all_y)
    ref = joint_nig_posterior(phi0, y, heads["analytic_v0"].prior)
    perm = np.random.default_rng(1).permutation(len(y))
    hp = VersionedAnalyticHead(snap0, prior)
    for i in range(0, len(y), 13):
        hp.update(phi0[perm[i:i + 13]], y[perm[i:i + 13]], hp.current)
    exact = {"n_records": int(len(y)),
             "max_abs_mu_vs_joint_qr": float(np.abs(heads["analytic_v0"].post["mu"] - ref["mu"]).max()),
             "max_abs_mu_vs_permuted_order": float(np.abs(heads["analytic_v0"].post["mu"] - hp.post["mu"]).max()),
             "bitwise_equal_permuted": bool(np.array_equal(heads["analytic_v0"].post["mu"], hp.post["mu"])),
             "versions_reversion_head": heads["analytic_reversion"].archived + [heads["analytic_reversion"].current]}
    return {"log": log, "exactness": exact, "runs": runs, "block": block, "seed": seed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--block", type=int, default=64)
    args = ap.parse_args()
    torch.set_num_threads(1)
    for seed in args.seeds:
        m = run_cell(os.path.join(RESULTS, EXP, f"seed{seed}"), lambda seed=seed: run_lineage(seed, args.runs, args.block))
        if m is not None:
            last = {h: m["log"][h][-1]["mse"] for h in HEADS}
            print(f"[{EXP}] seed{seed} final mse: " + " ".join(f"{h}={v:.4f}" for h, v in last.items()), flush=True)


if __name__ == "__main__":
    main()
