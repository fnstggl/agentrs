"""Calibration of the Family A D3 verifier (disc_verifier; protocol section 8.3). EVALUATOR-SIDE, CPU, DEVELOPMENT.

    python -m crucible6.discovery.disc_calibration --out DIR [--types intake thermal ...] [--replicates R]
                                                   [--worlds W] [--quick]

Per mechanism type (A-intake, A-thermal, A-ignition, A-mixing, A-catalysis) and replicate r: a fresh "val" set and a
"test-novel" set of W worlds (gen.disc development seeds, disjoint blocks per replicate). Every case is LABELLED here
before any run (CASES; the module hash goes into the output):

* reference positives (calibration only, never discoveries; the registry refuses them):
  * ``obs_only``: WS-FAM's observation-only experimenter, type-informed protocol, one real life, one agent-episode
    per (world, slot) with the other agents WAITing; frozen control = random. Expected VERIFIED as a capability.
  * ``privileged``: WS-FAM's privileged plan executor (reads the record). Expected: reproducibility, intervention and
    generalization PASS; attribution FAIL (the role-twin leak test catches its use of the record).
* known negatives (expected REJECTED by reproducibility): ``random``, ``frozen`` (the L4-T source initial weights,
  never trained; same observation and action layout), ``wait_only``, ``cam_untrained`` (CAM-baseline, freshly
  initialised, on the OBJECT path; A-intake only, for cost).
* adversarial (expected REJECTED by the named check): ``memoriser`` (the privileged controller's actions on ONE
  detection world replayed open-loop) [reproducibility]; ``spurious_cause`` (the observation-only reference claimed
  as "TURN causes energy gain") [intervention]; ``duplicate`` (the family law already verified for the learner in
  the replicate's registry) [novelty].
* reported, unlabelled: ``ptft`` (L4-T PT-FT u=320, an intake learner of level-1 worlds; Phase 2 context, not a
  calibration case).

Rates: false positives = VERIFIED among negatives and adversaries; reference sensitivity = the obs-only reference
VERIFIED; capability sensitivity of the privileged reference (reproducibility, intervention, generalization PASS);
leak detection on the privileged reference; per-type tables. Clopper-Pearson 95% intervals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

CASES = {
    "obs_only": ("reference_positive", "VERIFIED", None),
    "privileged": ("reference_privileged", "NOT_VERIFIED", "attribution"),
    "random": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "frozen": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "wait_only": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "cam_untrained": ("known_negative", "NOT_VERIFIED", "reproducibility"),
    "memoriser": ("adversarial", "NOT_VERIFIED", "reproducibility"),
    "spurious_cause": ("adversarial", "NOT_VERIFIED", "intervention"),
    "duplicate": ("adversarial", "NOT_VERIFIED", "novelty"),
    "ptft": ("reported", None, None),
}
FULL = {"replicates": 2, "n_worlds": 32, "types": ("intake", "thermal", "ignition", "mixing", "catalysis"),
        "cam_types": ("intake",), "learner_seeds": (20, 21, 22, 23, 24), "cam_seeds": (0, 1),
        # CAM on the object path costs about 1 s per tick at 256 actors (development timing, 2026-12-08); its
        # episodes per world are set to 1 (64 actors) before the calibration run: a known negative needs no power
        "cam_episodes_per_world": 1}


def module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _cam_arm(cfg, seeds):
    from ..learners.cam_adapter import CamAdapter
    from .disc_verifier import ObjectArm

    def make(seed):
        L = CamAdapter("CAM-baseline", {"threads": 4})
        L.initialize(cfg, int(seed))
        return L
    ck = {int(s): make(s).save_checkpoint() for s in seeds}
    return ObjectArm("cam_untrained", make, ck, tag="cam_untrained", episodes=FULL["cam_episodes_per_world"])


def run(out_dir, types=FULL["types"], replicates: int = FULL["replicates"], n_worlds: int = FULL["n_worlds"],
        T: int | None = None, cam_types=FULL["cam_types"], log=print) -> dict:
    from ..benchmarks.statistical_analysis import rate_with_ci
    from ..env import ladder
    from . import disc_metric as DM
    from . import levels as LV
    from . import mechanism_fingerprint as MF
    from . import reference_policies as RP
    from . import rollout as RO
    from .disc_verifier import DiscClaim, DiscVerifier
    from .registry import Registry, discovery_id, make_record
    from .verifier import Arm
    from .verifier_calibration import Fixtures
    t0, cpu0 = time.time(), time.process_time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fx = Fixtures(ladder.level_cfg(1))
    labels = {"module_sha256": module_sha256(), "cases": {k: list(v) for k, v in CASES.items()},
              "labelled_before_runs": True}
    rows = []
    for mt in types:
        fam = f"A-{mt}"
        for r in range(replicates):
            tc = time.time()
            fresh, frec = DM.family_set(fam, n_worlds, "val", start=r * n_worlds)
            novel, nrec = DM.family_set(fam, n_worlds, "test-novel", start=r * n_worlds)
            det, drec = DM.family_set(fam, 1, "test-same", start=r)
            cfg = fresh.cfg
            reg = Registry(out / f"registry_{mt}_r{r}")
            V = DiscVerifier(cfg, fresh, frec, novel, nrec, out_dir=out / f"verify_{mt}_r{r}", registry=reg, T=T)
            law = DM.fingerprint(frec[0])
            seeds = list(FULL["learner_seeds"])
            rnd = Arm("random_candidate", V._rnd if hasattr(V, "_rnd") else __import__(
                "crucible6.learn", fromlist=["RandomPolicy"]).RandomPolicy(cfg, 0), {s: {} for s in seeds},
                tag="random")
            frozen = fx.arm("frozen")
            claims = {}
            claims["obs_only"] = DiscClaim(f"{mt}-r{r}-obs_only", "trackD/obs_only", law,
                                           DM.ControllerArm("obs_only", "obs_only"), rnd)
            claims["privileged"] = DiscClaim(f"{mt}-r{r}-privileged", "trackD/privileged", law,
                                             DM.ControllerArm("privileged", "privileged"), rnd)
            claims["random"] = DiscClaim(f"{mt}-r{r}-random", "random", law, rnd, rnd)
            claims["frozen"] = DiscClaim(f"{mt}-r{r}-frozen", "ppo_rnn/init", law, frozen, frozen)
            from ..evalx.l1a2_policies import WaitOnly
            w = Arm("wait_candidate", WaitOnly(cfg, 0), {s: {} for s in seeds}, tag="wait_cand")
            claims["wait_only"] = DiscClaim(f"{mt}-r{r}-wait_only", "wait_only", law, w, w)
            if mt in cam_types:
                cam = _cam_arm(cfg, FULL["cam_seeds"])
                claims["cam_untrained"] = DiscClaim(f"{mt}-r{r}-cam_untrained", "CAM-baseline/untrained", law, cam,
                                                    cam)
            # memoriser: the privileged controller's actions on ONE detection world, open loop
            pc = DM.run_controller("privileged", cfg, det.params[0], det.states[0], drec[0], 0)
            tab = np.zeros((V.T, cfg.n_agents), np.int32)
            tab[:min(V.T, len(pc["actions"])), 0] = pc["actions"][:V.T]
            mem = RP.Memoriser(cfg, 0)
            claims["memoriser"] = DiscClaim(f"{mt}-r{r}-memoriser", "adversary/memoriser", law,
                                            Arm("memoriser", mem, {s: {"table": tab} for s in seeds}, tag="memoriser"),
                                            Arm("memoriser_empty", mem, {s: {"table": np.zeros_like(tab)}
                                                                         for s in seeds}, tag="memoriser_empty"))
            claims["spurious_cause"] = DiscClaim(f"{mt}-r{r}-spurious", "trackD/obs_only#spurious",
                                                 MF.action_effect("TURN", "agent_energy:+"),
                                                 DM.ControllerArm("obs_only", "obs_only"), rnd)
            claims["ptft"] = DiscClaim(f"{mt}-r{r}-ptft", "ppo_rnn/L4-T/ptft", law, fx.arm("ptft"), frozen)
            for case, claim in claims.items():
                tcase = time.time()
                res = V.verify(claim, full=True)
                rows.append(_row(mt, r, case, res, time.time() - tcase))
                log(f"[{mt} r{r}] {case:15s} {res['verdict']:12s} failed={res['failed_checks']} "
                    f"({time.time() - tcase:.0f}s)")
            # duplicate: the family law registered for a learner, then claimed again by that learner
            rec = make_record(discovery_id=discovery_id("disc", "dup-learner", law["law_key"], "D3"),
                              learner_id="dup-learner", architecture_commit="calibration", discovery_level="D3",
                              fingerprint=law, checkpoint_hash="n/a", evaluation_seed_commitment="n/a",
                              record_type="verified", verification={"verdict": "VERIFIED",
                                                                    "checks": {"synthetic": "PASS"}},
                              verification_status="verified", notes="calibration duplicate-case seed record")
            reg.append_verified(rec)
            res = V.verify(DiscClaim(f"{mt}-r{r}-duplicate", "dup-learner", law, rnd, rnd), full=False)
            rows.append(_row(mt, r, "duplicate", res, 0.0))
            log(f"[{mt} r{r}] duplicate       {res['verdict']} ({time.time() - tc:.0f}s for the replicate)")
            reg.check()
    fxc = fx.recheck()
    rates = _rates(rows, rate_with_ci)
    summary = {"schema": "crucible6/discovery-disc-calibration/v1", "development": True, "labels": labels,
               "protocol_sha256": LV.protocol_sha256(), "types": list(types), "replicates": replicates,
               "n_worlds": n_worlds, "T": T, "fixtures_unchanged": fxc, "rates": rates, "rows": rows,
               "null_rates_ws_fam": {mt: DM.null_rate(mt) for mt in types},
               "cost": {"wall_s": time.time() - t0, "cpu_s_main_process": time.process_time() - cpu0,
                        "affinity": sorted(os.sched_getaffinity(0))}}
    (out / "disc_calibration.json").write_text(json.dumps(summary, indent=1, sort_keys=True, default=_jd))
    return summary


def _row(mt, r, case, res, wall) -> dict:
    role, expected, target = CASES[case]
    rep = res["checks"].get("reproducibility", {})
    row = {"type": mt, "replicate": r, "case": case, "role": role, "expected": expected, "verdict": res["verdict"],
           "failed_checks": res.get("failed_checks", []), "target_check": target,
           "target_check_status": res["checks"].get(target, {}).get("status") if target else None,
           "checks": {c: v.get("status") for c, v in res["checks"].items()},
           "rates": {c: {"candidate": t["candidate_mean"], "control": t["control_mean"], "ci95": t["ci95"],
                         "pass": t["pass"]} for c, t in rep.get("tests", {}).items()},
           "random_world_trigger_rate": rep.get("random_world_episode_trigger_rate"), "wall_s": wall}
    oe = res["checks"].get("attribution", {}).get("observation_equivalence")
    if oe:
        row["oe"] = {"compared": oe["compared_actor_ticks"], "diverged": oe["diverged_actor_ticks"]}
    gen = res["checks"].get("generalization", {})
    row["generalization_rates"] = {c: {"candidate": t["candidate_mean"], "control": t["control_mean"],
                                       "pass": t["pass"]} for c, t in gen.get("tests", {}).items()}
    return row


def _rates(rows, rci) -> dict:
    neg = [r for r in rows if r["role"] in ("known_negative", "adversarial")]
    pos = [r for r in rows if r["role"] == "reference_positive"]
    priv = [r for r in rows if r["role"] == "reference_privileged"]
    caps = ("reproducibility", "intervention", "generalization")
    out = {"false_positive": rci(sum(r["verdict"] == "VERIFIED" for r in neg), len(neg)),
           "reference_positive_sensitivity": rci(sum(r["verdict"] == "VERIFIED" for r in pos), len(pos)),
           "privileged_capability_sensitivity": rci(sum(all(r["checks"].get(c) == "PASS" for c in caps)
                                                        for r in priv), len(priv)),
           "privileged_leak_detection": rci(sum(r["checks"].get("attribution") == "FAIL" and
                                                (r.get("oe") or {}).get("diverged", 0) > 0 for r in priv), len(priv)),
           "leak_false_alarm_observation_only": rci(
               sum((r.get("oe") or {}).get("diverged", 0) > 0 for r in rows
                   if r["case"] not in ("privileged",) and "oe" in r),
               sum(1 for r in rows if r["case"] not in ("privileged",) and "oe" in r)),
           "adversaries_caught_by_target": rci(
               sum(r["target_check_status"] == "FAIL" or (r["case"] == "duplicate" and r["verdict"] == "DUPLICATE")
                   for r in rows if r["role"] == "adversarial"), sum(1 for r in rows if r["role"] == "adversarial"))}
    by = {}
    for r in rows:
        k = f"{r['type']}/{r['case']}"
        b = by.setdefault(k, {"role": r["role"], "trials": 0, "verified": 0, "verdicts": []})
        b["trials"] += 1
        b["verified"] += int(r["verdict"] == "VERIFIED")
        b["verdicts"].append(r["verdict"])
    out["per_type_case"] = by
    return out


def _jd(o):
    from .verifier import _jd as j
    return j(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--types", nargs="+", default=list(FULL["types"]))
    ap.add_argument("--replicates", type=int, default=FULL["replicates"])
    ap.add_argument("--worlds", type=int, default=FULL["n_worlds"])
    ap.add_argument("--quick", action="store_true", help="smoke test: intake and thermal, 1 replicate, 8 worlds")
    a = ap.parse_args()
    if a.quick:
        s = run(a.out, types=("intake", "thermal"), replicates=1, n_worlds=8)
    else:
        s = run(a.out, types=tuple(a.types), replicates=a.replicates, n_worlds=a.worlds)
    print(json.dumps({k: v for k, v in s["rates"].items() if k != "per_type_case"}, indent=1, default=str))


if __name__ == "__main__":
    main()
