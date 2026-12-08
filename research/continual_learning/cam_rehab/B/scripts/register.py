#!/usr/bin/env python3
"""Write experiments/CAM-REHAB-B<n>/{manifest.json, MANIFEST.md, registry_events.jsonl} (PROTOCOL §4, DIRECTIVE Part 5
§32). The registry lines are PROPOSED lines for experiments/REGISTRY.jsonl (REHAB-B may not write that file; the
coordinator appends them). Usage: register.py [--event registered|started|completed|deviation] [--note ...] EXP..."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PY = "/workspace/venvs/clr/bin/python"
ENVP = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103"

COMMON = {
    "version": 1, "team": "REHAB-B", "registered": "2026-12-08",
    "architecture": "research copy of CAM Live's learning stack (cam_rehab/B/rehab_b/camsim.py): CamBaseline of "
                    "audit/scripts/cam_baseline_probe.py (CAM's ExperientialCore d_model 64 / 2 layers / 4 heads / d_ff 64 / "
                    "4 slots, DecisionTrunk, FeatureMap F=32, CandidateAttention, GoalValueHead 3 members, FastPrior + "
                    "FastBeliefState) + CAM's OutcomeHead world / consequence / policy heads + KindNormaliser; CAM's "
                    "optimiser recipe (AdamW 1e-4 / 3e-4, wd 0.01 on >= 2-D, per-group clip 1.0, 8-step warm-up, "
                    "max_share 0.9); CAM's schedule (3 per-decision LCL steps without retention; frequent update on >= 4 "
                    "matured outcomes with world, lcl, fast_prior, retention providers; consequence head-only refresh "
                    "with its own AdamW lr 1e-3 x 4 steps; meta-learner functional write of policy head + trunk; fast "
                    "state forgetting 0.999 / CUSUM 12; anchors at family ends).",
    "environment": "RehabWorld (cam_rehab/B/rehab_b/camsim.py): obs 10-d context of 8 items, 5 candidate actions (6-d), "
                   "goal 4-d, 4 families with family-specific mechanisms; verified binary success (logit s^T M_f a + "
                   "c_f.a - 1), verified real outcome (u_f.a + 0.5 s^T R_f a + N(0, 0.3^2)), sparse objective reward "
                   "(success x Bernoulli(q_obj)); outcomes mature 3 decisions later; behaviour uniform over candidates "
                   "(live alpha = 0). Ground truth stays in the world object; the learner receives public records only.",
    "dependencies": "python 3.12, torch 2.14.1+cpu, numpy 2.5.4, scipy 1.18.1 (/workspace/venvs/clr); CAM Live modules "
                    "imported read-only from the research worktree cam_live/src (byte-identical to c8db8c48a: "
                    "git diff c8db8c48a -- cam_live/src is empty)",
    "resources": "CPU 103 only, 1 process, 1 BLAS / torch thread (coordinator lane, 2026-12-08 ~21:50 UTC)",
    "seed_policy": "development seeds (no sealed seeds: this workstream's controlled world is not an evalx benchmark "
                   "yet); per-seed values + 95% t-intervals across seeds",
    "deviations_from_protocol": [
        "PROTOCOL §2 process separation: except CAM-REHAB-B5, learner and world run in one process; the learner "
        "code path never receives the world object (structural separation only).",
        "Seeds are development seeds; no sealed evaluation seeds. Results are [EMP-ours] at development level and "
        "need an independent rerun before they count as findings.",
    ],
    "status": "registered",
}

EXPS = {
    "CAM-REHAB-B1": {
        "question": "Can one transactional operator govern EVERY parameter-writing pathway of CAM Live's learning "
                    "schedule (learner AdamW incl. weight decay, per-decision steps, consequence head-only AdamW, "
                    "meta-learner functional write, EMA, normalisation running statistics, fast Bayesian state, "
                    "anchors, warm start, rollback) without changing the learning semantics, detect every write outside "
                    "it, and roll back the full state bitwise?",
        "hypothesis": "[HYP] (a) with only CAM's logged learner path governed, the seal check detects writes from "
                      "every other pathway (consequence refresh, meta write, EMA, fast state, anchors, validation "
                      "side effects); (b) fully governed: 0 bypass detections, final state bitwise equal to the raw "
                      "schedule, intact hash chain; (c) every rejected transaction restores parameters, buffers, "
                      "optimiser moments / step counts, auxiliary state and RNGs bitwise; (d) the non-persistent "
                      "center_belief running mean is caught as an undeclared write.",
        "refutation": "Any rejected transaction whose post-rollback full digest differs from its pre-transaction "
                      "digest; any governed run with a bypass detection or with a final state that is not bitwise "
                      "equal to the raw run; any CAM write pathway that the census does not detect.",
        "config": {"seeds": [0, 1, 2], "families": [0, 1, 2, 3], "block": 32, "ema": True, "validate_every": 8,
                   "stress_p_reject": 0.3},
        "train_command": f"{ENVP} {PY} cam_rehab/B/scripts/exp_b1_operator.py --seeds 0 1 2 --block 32",
        "eval_command": "(in the same script)",
        "outputs": "results/cam_rehab/B/CAM-REHAB-B1/{census,governed,stress,center_belief}/seed*/{metrics,env,DONE}.json",
        "budget": "< 10 CPU-min",
    },
    "CAM-REHAB-B2": {
        "question": "Which training targets of CAM's schedule carry verified information, and does each update "
                    "improve held-out verified predictions? Do gating, weighting or step-size strategies based on a "
                    "defined information measure beat CAM's ungated AdamW, and is discarding small-gradient updates "
                    "a sound proxy?",
        "hypothesis": "[HYP] H2a: in the live-like sparse regime most per-decision LCL updates are bootstrapped or "
                      "near-zero-information yet carry a large share of the experiential step length (AdamW scale "
                      "invariance), and their mean held-out effect is not better than verified updates. H2b: "
                      "evidence-aware strategies (gate_info, scale_lr_info) reach a held-out KL no worse than cam. "
                      "H2c: budget-matched small-gradient gating discards a different set of updates than information "
                      "gating and is not better than it. H2d: in the dense-objective regime gating bootstrapped steps "
                      "is not beneficial (small gradients are not uninformative per se).",
        "refutation": "H2a refuted if bootstrapped + near-zero updates take < 30% of experiential step length in the "
                      "sparse regime, or their per-update mean d_kl is more negative (better) than verified updates' "
                      "with a 95% CI excluding 0 across seeds. H2b refuted for a strategy if its final KL exceeds cam's "
                      "with a paired 95% CI (5 seeds) excluding 0. H2c refuted if gate_gradnorm's final KL is lower "
                      "than gate_info's with a paired 95% CI excluding 0. H2d refuted if gate_info beats cam in the "
                      "dense regime with a paired 95% CI excluding 0.",
        "config": {"seeds": [0, 1, 2, 3, 4], "regimes": {"sparse": 0.02, "dense": 0.3},
                   "strategies_sparse": ["cam", "gate_info", "gate_gradnorm", "scale_lr_info", "weight_targets",
                                         "sgd", "verified_only"],
                   "strategies_dense": ["cam", "gate_info", "scale_lr_info", "sgd"],
                   "tau_nats": 1e-3, "families": [0, 1, 2, 3], "block": 64, "panel_per_family": 12,
                   "information_reference_features": "frozen FeatureSnapshot of the initial network (version-hashed)",
                   "sgd_lr": "pre-registered pilot on seed 99 (sparse, 2 families x 48 decisions) over {0.01, 0.03, "
                             "0.1, 0.3}, lowest final KL",
                   "gate_gradnorm_threshold": "running quantile of the update gradient norms equal to gate_info's skip "
                                              "fraction on the same seed (budget-matched)"},
        "train_command": f"{ENVP} {PY} cam_rehab/B/scripts/exp_b2_evidence.py --regime sparse; "
                         f"{ENVP} {PY} cam_rehab/B/scripts/exp_b2_evidence.py --regime dense --strategies cam gate_info scale_lr_info sgd",
        "eval_command": f"{ENVP} {PY} cam_rehab/B/scripts/analyze.py B2",
        "outputs": "results/cam_rehab/B/CAM-REHAB-B2/<regime>/<strategy>/seed<k>/{updates.jsonl,metrics.json,env.json,DONE.json}; SUMMARY.md",
        "budget": "< 2 CPU-h",
    },
    "CAM-REHAB-B3": {
        "question": "Does a float64 sufficient-statistic head over a frozen, version-hashed feature snapshot "
                    "(forgetting 1.0) keep and accumulate verified knowledge across warm starts where CAM's "
                    "FastBeliefState (forgetting 0.999, reset at warm start, drifting features) loses it, and does "
                    "accumulating statistics over drifting online features cost accuracy?",
        "hypothesis": "[HYP] H3a: cam_fast returns to prior-level error after every warm start, analytic_v0 does not "
                      "(after-warm-start MSE equals end-of-previous-run MSE bitwise, frozen features). H3b: analytic_v0's "
                      "posterior equals the joint QR posterior on all lineage data to <= 1e-10. H3c: suffstat_online "
                      "(accumulating across drifting bases) is not better than analytic_reversion at lineage end. "
                      "H3d: analytic_reversion (re-versioned with exact backfill) is at least as accurate as "
                      "analytic_v0 at lineage end.",
        "refutation": "H3a refuted if analytic_v0's after-warm-start MSE differs from the previous end-of-run MSE, or "
                      "cam_fast's after-warm-start MSE is not higher than its previous end-of-run MSE on >= 3 of 5 "
                      "seeds. H3b refuted if max |mu - mu_joint| > 1e-10 on any seed. H3c/H3d refuted by a paired 95% "
                      "CI across seeds excluding 0 in the opposite direction.",
        "config": {"seeds": [0, 1, 2, 3, 4], "runs": 5, "block": 64, "families": "uniform per episode (stationary)",
                   "panel_per_family": 24, "heads": ["cam_fast", "cam_fast_persist", "suffstat_online",
                                                     "analytic_v0_reset", "analytic_v0", "analytic_reversion"]},
        "train_command": f"{ENVP} {PY} cam_rehab/B/scripts/exp_b3_analytic.py --seeds 0 1 2 3 4 --runs 5 --block 64",
        "eval_command": f"{ENVP} {PY} cam_rehab/B/scripts/analyze.py B3",
        "outputs": "results/cam_rehab/B/CAM-REHAB-B3/seed<k>/{metrics,env,DONE}.json; SUMMARY.md",
        "budget": "< 20 CPU-min",
    },
    "CAM-REHAB-B4": {
        "question": "Does a persistent lineage registry of historical capability bests (heads, encoders, routing, "
                    "policy) with a promotion gate catch the cross-warm-start degradation CAM Live's per-run gate "
                    "promoted, without blocking non-degraded checkpoints?",
        "hypothesis": "[HYP] H4a: on the published live attempts the CAM replica reproduces every live decision and the "
                      "lineage gate blocks run 20 #1 and run 22 #1. H4b: on synthetic lineages the CAM gate promotes "
                      "checkpoints that are degraded by evaluator ground truth; the noise-aware lineage gate blocks "
                      "them (destructive control: all post-destruction attempts blocked) and blocks no attempt in "
                      "the frozen control.",
        "refutation": "H4a refuted if the replica disagrees with any live decision or the lineage gate admits run 20 #1 "
                      "or run 22 #1. H4b refuted if the noise-aware lineage gate blocks any frozen-control attempt, "
                      "admits any destructive-control attempt after the destruction, or admits more ground-truth-"
                      "degraded attempts than the CAM gate.",
        "config": {"replay": "audit/CAM_LIVE_AUDIT.md §9 table (9 attempts, 5 families, n = 24)",
                   "seeds": [0, 1, 2], "runs": 5, "block": 48, "conditions": ["cam", "frozen", "destructive"],
                   "tolerances": {"head(-KL)": 0.02, "routing": 0.1, "policy": 0.1, "encoder(R2)": 0.05},
                   "cam_gate": "max_retention_drop 0.1, max_validation_drop 0.5, per-run baseline (agent.py:328-331, 1355-1366)",
                   "truth_panel": "128 decisions per family"},
        "train_command": f"{ENVP} {PY} cam_rehab/B/scripts/exp_b4_lineage.py --seeds 0 1 2",
        "eval_command": f"{ENVP} {PY} cam_rehab/B/scripts/analyze.py B4",
        "outputs": "results/cam_rehab/B/CAM-REHAB-B4/{replay,synthetic/<cond>/seed<k>}/{metrics,env,DONE}.json; SUMMARY.md",
        "budget": "< 20 CPU-min",
    },
    "CAM-REHAB-B5": {
        "question": "Which experience-derived improvements survive a kill and a fresh process with retrieval "
                    "disabled, i.e. live in persistent learned state, and is the restored state bitwise identical?",
        "hypothesis": "[HYP] H5a: every prediction of the fresh process equals process 1's bitwise and the full governed "
                      "state digest matches. H5b: the held-out improvement of the world head over its initial "
                      "parameters persists; the analytic head's improvement persists; CAM's warm-start semantics "
                      "(fast state reset) discards the fast layer's improvement.",
        "refutation": "H5a refuted by any non-bitwise prediction or digest mismatch on any seed. H5b: reported per seed "
                      "with the ablation table; refuted for a component if its ablation does not change held-out "
                      "error in the expected direction on >= 2 of 3 seeds.",
        "config": {"seeds": [0, 1, 2], "families": [0, 1, 2, 3], "block": 48, "kill": "SIGKILL after save",
                   "eval_process": "fresh interpreter, different initial values, empty experience store"},
        "train_command": f"{ENVP} {PY} cam_rehab/B/scripts/exp_b5_fresh.py --seeds 0 1 2",
        "eval_command": "(fresh process spawned by the same script)",
        "outputs": "results/cam_rehab/B/CAM-REHAB-B5/seed<k>/{state.npz(+.sha256),pred_process1.npz,train.json,eval.json,metrics.json,DONE.json}",
        "budget": "< 15 CPU-min",
    },
    "CAM-REHAB-B6": {
        "question": "Does REHAB-A's research copy (cam_rehab/common/camrehab, INTERFACE v1: 'every parameter write goes "
                    "through CamLearner.apply_step') write learned state outside its learner's entry points, and can "
                    "REHAB-B's operator govern it without changing its behaviour?",
        "hypothesis": "[HYP] (a) the census finds writes of learned state outside the learner's entry points (agent-side "
                      "anchor additions in end_episode, LCL betting-test state updates that set decision authority, "
                      "agent / store RNG); (b) governed at agent-event granularity: 0 bypass detections and a final "
                      "state bitwise equal to the ungoverned run.",
        "refutation": "(a) is refuted if the census finds no write outside the learner's entry points; (b) by any "
                      "bypass detection in governed mode or any state digest difference to the raw run.",
        "config": {"seeds": [0, 1], "agent": "camrehab cam_live", "runs": 2, "episodes_per_run": 10,
                   "evaluator": "camrehab.envs.Evaluator(EnvConfig(), n_families=2, sealed_seed=12345+seed), in-process handle"},
        "train_command": f"{ENVP} {PY} cam_rehab/B/scripts/exp_b6_a_census.py --seeds 0 1",
        "eval_command": "(in the same script)",
        "outputs": "results/cam_rehab/B/CAM-REHAB-B6/seed<k>/{metrics,env,DONE}.json",
        "budget": "< 15 CPU-min",
        "architecture": "REHAB-A's research copy (camrehab.model.CamResearchModel + camrehab.learner.CamLearner + "
                        "camrehab.agents.CamAgent 'cam_live'), imported read-only from cam_rehab/common (not modified)",
        "environment": "REHAB-A's goal-reaching environment and evaluator (camrehab.envs, EnvConfig() defaults), "
                       "in-process handle (the census needs the agent object in this process)",
    },
}


def git_head() -> str:
    return subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip()


def md(exp: str, m: dict) -> str:
    rows = [f"# {exp} (REHAB-B)", "", "| field | value |", "|---|---|"]
    for k in ("version", "status", "registered", "team", "git_commit", "resources", "budget", "dependencies"):
        rows.append(f"| {k} | {m[k]} |")
    rows += ["", "## Question", "", m["question"], "", "## Hypothesis", "", m["hypothesis"], "", "## Refutation criterion",
             "", m["refutation"], "", "## Architecture", "", m["architecture"], "", "## Environment", "", m["environment"],
             "", "## Configuration", "", "```json", json.dumps(m["config"], indent=1), "```", "", "## Commands", "",
             f"- train: `{m['train_command']}`", f"- evaluate / analyse: `{m['eval_command']}`", "",
             "## Expected outputs", "", m["outputs"], "", "## Seeds", "", m["seed_policy"], "",
             "## Deviations from protocol", ""] + [f"- {d}" for d in m["deviations_from_protocol"]] + [""]
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("exps", nargs="*", default=list(EXPS))
    ap.add_argument("--event", default="registered")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    head = git_head()
    for exp in a.exps:
        d = os.path.join(ROOT, "experiments", exp)
        os.makedirs(d, exist_ok=True)
        mpath = os.path.join(d, "manifest.json")
        if a.event == "registered":
            m = dict(COMMON, **EXPS[exp], exp_id=exp, git_commit=head + " (+ uncommitted REHAB-B files)")
            with open(mpath, "w") as f:
                json.dump(m, f, indent=1, sort_keys=True)
            with open(os.path.join(d, "MANIFEST.md"), "w") as f:
                f.write(md(exp, m))
        sha = hashlib.sha256(open(mpath, "rb").read()).hexdigest()
        ev = {"exp_id": exp, "version": 1, "event": a.event, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "git_commit": head, "manifest_sha256": sha, "manifest": f"experiments/{exp}/manifest.json",
              "team": "REHAB-B", "cpus": "103"}
        if a.note:
            ev["note"] = a.note
        with open(os.path.join(d, "registry_events.jsonl"), "a") as f:
            f.write(json.dumps(ev, sort_keys=True) + "\n")
        print(exp, a.event, sha[:12])


if __name__ == "__main__":
    sys.exit(main())
