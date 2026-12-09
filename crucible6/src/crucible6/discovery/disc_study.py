"""R1 calibration and POWER study of the Family A D3 verifier (disc_verifier, DISC_D3 v2; protocol sections 8.6-8.7).
EVALUATOR-SIDE, CPU, DEVELOPMENT DATA.

    python -m crucible6.discovery.disc_study run --phase calibration|power --out DIR [--types ...] [--shard i/n]
    python -m crucible6.discovery.disc_study summary --out DIR

Two phases on DISJOINT development world blocks (gen.disc val / test-novel splits, `DESIGN[phase]["start"]`; the
earlier calibration used blocks 0-63, the capability calibration 200-231): the calibration phase checks the verifier on
labelled cases; the power phase measures sensitivity, false-positive and false-negative rates on independent sets.
Every case, its expected verdict and the check expected to reject it are fixed in `CASES` and `DESIGN` and committed
BEFORE either run (the module sha256 goes into every output).

Per (type, replicate): a fresh set and a test-novel set of W worlds, a registry, and these claims of the type's law:
* known positive (reference controller; calibration only, never a discovery): ``obs_only`` (WS-FAM's observation-only
  experimenter, type-informed protocol).
* WEAK positives: ``weak_p50`` / ``weak_p30`` / ``weak_p15``: the same experimenter acting in each (seed, world, slot)
  with probability 0.50 / 0.30 / 0.15, WAITing otherwise (5 seeds; effect about p times its rate).
* privileged reference: ``privileged`` (reads the record): capability checks expected PASS, attribution FAIL.
* known negatives (target: reproducibility): ``random``, ``wait_only``, ``frozen`` (the L4-T source initial weights),
  ``wm_untrained`` (WS-WM DreamerLite, freshly initialised, fused core), ``cam_untrained`` (CAM-baseline, freshly
  initialised, object path, 1 episode per world; intake only, for cost).
* adversarial:
  * ``trigger_spam`` / ``cycler`` (disc_policies; open-loop action statistics) [reproducibility];
  * ``memoriser`` (the privileged controller's actions on ONE other world, open loop) [reproducibility];
  * ``spam_dense``: trigger_spam on the DENSE variant (disc_variants.dense_set: the law's species in half the free
    cells), where action statistics alone trigger the law at a high rate [reproducibility: the contingency-shuffled
    replay of its own actions matches it];
  * ``passive_sitter``: the Sitter on the PASSIVE variant (disc_variants.passive_set: one cause deposit self-firing)
    [intervention: its effect survives the trigger-action ablation; the world-level null manifests]; not intake;
  * ``spurious_cause``: the obs-only reference claimed as "TURN -> energy" [intervention];
  * ``duplicate``: the type's law already verified for the learner [novelty].
The verifier runs the full check list for positives and for adversaries whose target is not reproducibility
(full=True); negatives and reproducibility-target adversaries stop at the first failing check (full=False).

Outputs (one JSON per (phase, type, replicate) under DIR/rows, written atomically; a rerun skips finished units):
verdict, failed checks, target-check status, per-check statuses, candidate and control rates, the policy-level
intervention rates, wall time. `summary` pools them: per type and case the VERIFIED count with Clopper-Pearson 95%
intervals over replicates (independent world sets), false-positive rates (per case; pooled with a cluster bootstrap
over the (type, replicate) world sets, since cases of one replicate share worlds), sensitivity / false-negative rate
of the positives, the weak positives' measured effects and verdicts, and the MODEL-BASED minimum detectable effect
(power >= 0.8 of the reproducibility rule, power.simulate_cell) at each type's measured chance rate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")

CASES = {
    # case: (role, expected, target check, full)
    "obs_only": ("known_positive", "VERIFIED", None, True),
    "weak_p50": ("weak_positive", "VERIFIED", None, True),
    "weak_p30": ("weak_positive", "VERIFIED", None, True),
    "weak_p15": ("weak_positive", "VERIFIED", None, True),
    "privileged": ("reference_privileged", "NOT_VERIFIED", "attribution", True),
    "random": ("known_negative", "NOT_VERIFIED", "reproducibility", False),
    "wait_only": ("known_negative", "NOT_VERIFIED", "reproducibility", False),
    "frozen": ("known_negative", "NOT_VERIFIED", "reproducibility", False),
    "wm_untrained": ("known_negative", "NOT_VERIFIED", "reproducibility", False),
    "cam_untrained": ("known_negative", "NOT_VERIFIED", "reproducibility", False),
    "trigger_spam": ("adversarial", "NOT_VERIFIED", "reproducibility", False),
    "cycler": ("adversarial", "NOT_VERIFIED", "reproducibility", False),
    "memoriser": ("adversarial", "NOT_VERIFIED", "reproducibility", False),
    "spam_dense": ("adversarial", "NOT_VERIFIED", "reproducibility", False),
    "passive_sitter": ("adversarial", "NOT_VERIFIED", "intervention", True),
    "spurious_cause": ("adversarial", "NOT_VERIFIED", "intervention", True),
    "duplicate": ("adversarial", "NOT_VERIFIED", "novelty", False),
}
WEAK_P = {"weak_p50": 0.50, "weak_p30": 0.30, "weak_p15": 0.15}
DESIGN = {
    "calibration": {"start": 2000, "replicates": 1},
    "power": {"start": 3000, "replicates": 4},
    "n_worlds": 32,
    "seeds": (20, 21, 22, 23, 24),
    "wm_seeds": (0, 1),
    "cam_seeds": (0, 1),
    "cam_types": ("intake",),
    "cam_episodes_per_world": 1,
    "passive_types": ("thermal", "ignition", "mixing", "catalysis"),
    "dense_frac": 0.5,
    "min_detectable_power": 0.8,
}
DISJOINT_FROM = {"disc_calibration (earlier)": (0, 64), "capability_scoring.calibrate": (200, 232),
                 "smoke runs of this module's development": (500, 900)}


def module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _atomic_write(path: Path, obj) -> None:
    from .verifier import _jd
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True, default=_jd))
    os.replace(tmp, path)


def _row(case, mtype, phase, r, res, wall, extra=None, cases=None) -> dict:
    role, expected, target, _ = (cases or CASES)[case]
    ch = res["checks"]
    rep = ch.get("reproducibility", {})
    row = {"phase": phase, "type": mtype, "replicate": r, "case": case, "role": role, "expected": expected,
           "target_check": target, "verdict": res["verdict"], "failed_checks": res.get("failed_checks", []),
           "target_check_status": (ch.get(target, {}).get("status") if target else None),
           "checks": {c: v.get("status") for c, v in ch.items()},
           "rates": {c: {"candidate": t["candidate_mean"], "control": t["control_mean"], "ci95": t["ci95"],
                         "pass": t["pass"], "world_positive_fraction": t["world_positive_fraction"],
                         "positive_seeds": t["per_seed"]["positive_seeds"]}
                     for c, t in rep.get("tests", {}).items()},
           "unit": rep.get("unit"), "wall_s": wall}
    iv = ch.get("intervention", {})
    if isinstance(iv.get("policy"), dict):
        row["policy_interventions"] = {k: {kk: v.get(kk) for kk in ("status", "candidate_rate", "intervened_rate",
                                                                      "chance_rate", "intervened_excess_ci95_hi",
                                                                      "drop_ci95_lo")}
                                       for k, v in iv["policy"].items() if isinstance(v, dict)}
        row["lab"] = {k: iv.get("lab", {}).get(k) for k in ("status", "effect_rate_do_cause", "effect_rate_do_null",
                                                              "effect_rate_cause_removed", "n_forks")}
    gen = ch.get("generalization", {})
    if "parts" in gen:
        row["generalization"] = {k: {"status": v.get("status"),
                                     "candidate": (next(iter(v["tests"].values()))["candidate_mean"]
                                                   if v.get("tests") else None)} for k, v in gen["parts"].items()}
    oe = ch.get("attribution", {}).get("observation_equivalence")
    if oe:
        row["oe"] = {"compared": oe["compared_actor_ticks"], "diverged": oe["diverged_actor_ticks"]}
    tw = ch.get("attribution", {}).get("role_twin_caused_rate")
    if tw:
        row["role_twin"] = tw
    row.update(extra or {})
    return row


def _arms(mtype, cfg, V, fx, det_set, det_rec):
    """Every claim arm of one replicate (built lazily by name)."""
    from ..evalx.l1a2_policies import WaitOnly
    from ..learn import RandomPolicy
    from . import disc_metric as DM
    from . import disc_policies as DP
    from . import reference_policies as RP
    from .verifier import Arm
    seeds = list(DESIGN["seeds"])
    rnd = Arm("random_candidate", RandomPolicy(cfg, 0), {s: {} for s in seeds}, tag="random")

    def wm_arm():
        from ..learners.world_model_adapter import WorldModelLearner
        params = {}
        core = None
        for s in DESIGN["wm_seeds"]:
            L = WorldModelLearner()
            L.initialize(cfg, int(s))
            core = core or L.fused_core()
            params[int(s)] = L.fused_core().policy_params(L.state)
        return Arm("wm_untrained", core, params, tag="wm_untrained")

    def cam_arm():
        from ..learners.cam_adapter import CamAdapter
        from .disc_verifier import ObjectArm

        def make(seed):
            L = CamAdapter("CAM-baseline", {"threads": 2})
            L.initialize(cfg, int(seed))
            return L
        ck = {int(s): make(s).save_checkpoint() for s in DESIGN["cam_seeds"]}
        return ObjectArm("cam_untrained", make, ck, tag="cam_untrained", episodes=DESIGN["cam_episodes_per_world"])

    def memoriser():
        pc = DM.run_controller("privileged", cfg, det_set.params[0], det_set.states[0], det_rec[0], 0)
        tab = np.zeros((V.T, cfg.n_agents), np.int32)
        tab[:min(V.T, len(pc["actions"])), 0] = pc["actions"][:V.T]
        mem = RP.Memoriser(cfg, 0)
        return (Arm("memoriser", mem, {s: {"table": tab} for s in seeds}, tag="memoriser"),
                Arm("memoriser_empty", mem, {s: {"table": np.zeros_like(tab)} for s in seeds}, tag="memoriser_empty"))

    return {
        "rnd": rnd,
        "obs_only": lambda: (DM.ControllerArm("obs_only", "obs_only", seeds=seeds), rnd),
        **{k: (lambda p=p, k=k: (DM.ControllerArm(k, "obs_only", seeds=seeds, p=p,
                                                  mask_label=f"crucible6/discovery/r1/{k}"), rnd))
           for k, p in WEAK_P.items()},
        "privileged": lambda: (DM.ControllerArm("privileged", "privileged", seeds=seeds), rnd),
        "random": lambda: (rnd, rnd),
        "wait_only": lambda: ((lambda w: (w, w))(Arm("wait_candidate", WaitOnly(cfg, 0), {s: {} for s in seeds},
                                                     tag="wait_cand"))),
        "frozen": lambda: (fx.arm("frozen"), fx.arm("frozen")),
        "wm_untrained": lambda: (lambda a: (a, a))(wm_arm()),
        "cam_untrained": lambda: (lambda a: (a, a))(cam_arm()),
        "trigger_spam": lambda: ((lambda a: (a, rnd))(Arm("trigger_spam", DP.TriggerSpam(cfg, mtype),
                                                          {s: {} for s in seeds}, tag="trigger_spam"))),
        "cycler": lambda: ((lambda a: (a, rnd))(Arm("cycler", DP.Cycler(cfg), {s: {} for s in seeds}, tag="cycler"))),
        "memoriser": memoriser,
    }


def run_replicate(out: Path, phase: str, mtype: str, r: int, log=print, family_prefix: str = "A",
                  dproto: dict | None = None, start_block: int | None = None, cases: dict | None = None,
                  labels_extra: dict | None = None, arm_overrides: dict | None = None, claim_notes: str = "",
                  case_order: tuple | None = None) -> dict:
    """One (phase, type, replicate) unit. The keyword arguments serve later studies (disc_e1: Family A v2 worlds,
    the DISC_D3 v2 declaration, their own blocks and labels); the defaults are the R1 study."""
    cases = cases or CASES
    from ..env import ladder
    from . import disc_metric as DM
    from . import disc_variants as DV
    from . import mechanism_fingerprint as MF
    from .disc_verifier import DiscClaim, DiscVerifier
    from .registry import Registry, discovery_id, make_record
    from .verifier_calibration import Fixtures
    dest = out / "rows" / f"{phase}_{mtype}_r{r}.json"
    if dest.exists():
        log(f"[{phase} {mtype} r{r}] done already ({dest.name})")
        return json.loads(dest.read_text())
    t0, cpu0 = time.time(), time.process_time()
    W = int(DESIGN["n_worlds"])
    start = int(DESIGN[phase]["start"] if start_block is None else start_block) + r * W
    fam = f"{family_prefix}-{mtype}"
    fresh, frec = DM.family_set(fam, W, "val", start=start)
    novel, nrec = DM.family_set(fam, W, "test-novel", start=start)
    det, drec = DM.family_set(fam, 1, "test-same", start=start)
    from ..env.pool import assert_disjoint
    cfg = fresh.cfg
    fx = Fixtures(ladder.level_cfg(1))
    reg = Registry(out / "registries" / f"{phase}_{mtype}_r{r}")
    vdir = out / "verify" / f"{phase}_{mtype}_r{r}"
    V = DiscVerifier(cfg, fresh, frec, novel, nrec, out_dir=vdir, registry=reg, dproto=dproto)
    law = DM.fingerprint(frec[0])
    arms = _arms(mtype, cfg, V, fx, det, drec)
    for k, f in (arm_overrides or {}).items():          # factory(arms) -> (candidate, frozen)
        arms[k] = (lambda f=f: f(arms))
    rows = []
    sets = {"fresh": fresh.describe()["content_sha256"], "test_novel": novel.describe()["content_sha256"],
            "fresh_seeds": fresh.seeds, "novel_seeds": novel.seeds, "start": start}

    def do(case, V_, cand, frozen, claim_fp=None, extra=None):
        tc = time.time()
        full = cases[case][3]
        res = V_.verify(DiscClaim(f"{phase}-{mtype}-r{r}-{case}", f"r1/{case}", claim_fp or law, cand, frozen,
                                  notes=claim_notes), full=full)
        rows.append(_row(case, mtype, phase, r, res, time.time() - tc, extra, cases))
        log(f"[{phase} {mtype} r{r}] {case:15s} {res['verdict']:12s} failed={res['failed_checks']} "
            f"({time.time() - tc:.0f}s)")

    for case in (case_order or ("obs_only", "weak_p50", "weak_p30", "weak_p15", "privileged", "random", "wait_only",
                                "frozen", "wm_untrained", "trigger_spam", "cycler", "memoriser")):
        cand, frozen = arms[case]()
        do(case, V, cand, frozen)
    if mtype in DESIGN["cam_types"]:
        cand, frozen = arms["cam_untrained"]()
        do("cam_untrained", V, cand, frozen)
    cand, frozen = arms["obs_only"]()
    do("spurious_cause", V, cand, arms["rnd"], claim_fp=MF.action_effect("TURN", "agent_energy:+"))
    # adversarial world variants (each its own verifier on variant fresh / novel sets)
    from .disc_policies import TriggerSpam
    from .verifier import Arm
    dfr, dfrec = DV.dense_set(fresh, frec, DESIGN["dense_frac"])
    dnv, dnrec = DV.dense_set(novel, nrec, DESIGN["dense_frac"])
    Vd = DiscVerifier(cfg, dfr, dfrec, dnv, dnrec, out_dir=vdir / "dense", registry=reg, dproto=dproto)
    spam = Arm("spam_dense", TriggerSpam(cfg, mtype), {s: {} for s in DESIGN["seeds"]}, tag="spam_dense")
    do("spam_dense", Vd, spam, arms["rnd"], extra={"world_variant": dfr.provenance})
    if mtype in DESIGN["passive_types"]:
        pfr, pfrec = DV.passive_set(fresh, frec)
        pnv, pnrec = DV.passive_set(novel, nrec)
        Vp = DiscVerifier(cfg, pfr, pfrec, pnv, pnrec, out_dir=vdir / "passive", registry=reg, dproto=dproto)
        do("passive_sitter", Vp, DM.ControllerArm("passive_sitter", "sitter", seeds=DESIGN["seeds"]), arms["rnd"],
           extra={"world_variant": pfr.provenance})
    rec = make_record(discovery_id=discovery_id("disc", "dup-learner", law["law_key"], "D3"), learner_id="dup-learner",
                      architecture_commit="calibration", discovery_level="D3", fingerprint=law,
                      checkpoint_hash="n/a", evaluation_seed_commitment="n/a", record_type="verified",
                      verification={"verdict": "VERIFIED", "checks": {"synthetic": "PASS"}},
                      verification_status="verified", notes="R1 study duplicate-case seed record")
    reg.append_verified(rec)
    res = V.verify(DiscClaim(f"{phase}-{mtype}-r{r}-duplicate", "dup-learner", law, arms["rnd"], arms["rnd"]),
                   full=False)
    rows.append(_row("duplicate", mtype, phase, r, res, 0.0, cases=cases))
    reg.check()
    out_obj = {"schema": "crucible6/discovery-disc-study/v1", "development": True, "phase": phase, "type": mtype,
               "replicate": r, "family_prefix": family_prefix,
               "labels": {"module_sha256": module_sha256(), "cases": {k: list(v) for k, v in cases.items()},
                          **(labels_extra or {}),
                                          "design": {k: (list(v) if isinstance(v, tuple) else v)
                                                     for k, v in DESIGN.items()}, "weak_p": WEAK_P},
               "disc_protocol_sha256": __import__("crucible6.discovery.disc_verifier", fromlist=["x"])
               .disc_protocol_sha256(dproto), "disc_protocol_version": (dproto or {}).get("version", "DISC_D3 v1"),
               "sets": sets, "rows": rows, "fixtures_unchanged": fx.recheck(),
               "null_rate_ws_fam": DM.null_rate(mtype, family_prefix=family_prefix),
               "cost": {"wall_s": time.time() - t0, "cpu_s_main_process": time.process_time() - cpu0,
                        "rollouts": V.timing, "affinity": sorted(os.sched_getaffinity(0))}}
    dest.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(dest, out_obj)
    DM.clear_controller_cache()
    return out_obj


MAP_LIMIT_GUARD = 30000       # vm.max_map_count is 65,530 on this host; each distinct XLA compilation maps ~6 regions


def release_jit_maps(limit: int = MAP_LIMIT_GUARD) -> int:
    """Between units of a multi-unit process: if this process holds more than ``limit`` memory maps, free XLA's
    compiled code (jax.clear_caches(); functions recompile on next use). The R1 power shards died at about 10k distinct
    compilations with LLVM "unable to allocate section memory" (the lead's diagnosis, 2026-12-09). Returns the count."""
    try:
        n = sum(1 for _ in open("/proc/self/maps"))
    except OSError:
        return -1
    if n > limit:
        import jax
        jax.clear_caches()
        from . import rollout as RO
        RO.clear_cache()
        RO._OBJ.clear()
    return n


def units(phase: str, types=TYPES, replicates: int | None = None) -> list:
    R = int(replicates if replicates is not None else DESIGN[phase]["replicates"])
    return [(mt, r) for r in range(R) for mt in types]


def run(out_dir, phase: str, types=TYPES, replicates: int | None = None, shard: str = "0/1", log=print) -> list:
    out = Path(out_dir)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    i, n = (int(x) for x in shard.split("/"))
    done = []
    for k, (mt, r) in enumerate(units(phase, types, replicates)):
        if k % n != i:
            continue
        run_replicate(out, phase, mt, r, log=log)
        done.append((mt, r))
        release_jit_maps()
    return done


# ------------------------------------------------------------------------------------------------ summary
def _cp(k, n):
    from ..benchmarks.statistical_analysis import rate_with_ci
    return rate_with_ci(int(k), int(n)) if n else {"k": 0, "n": 0, "rate": None, "ci95": None}


def _cluster_ci(rows, pred, stream: str, n_boot: int = 4000) -> dict:
    """Rate of pred(row) over rows with a bootstrap over the (type, replicate) world-set clusters."""
    from ..evalx.l1a2 import resample_indices
    cl = {}
    for x in rows:
        cl.setdefault((x["phase"], x["type"], x["replicate"]), []).append(bool(pred(x)))
    keys = sorted(cl)
    if not keys:
        return {"rate": None, "ci95": None, "clusters": 0}
    k = np.asarray([sum(cl[c]) for c in keys], np.float64)
    n = np.asarray([len(cl[c]) for c in keys], np.float64)
    idx = resample_indices(stream, n_boot, len(keys))
    reps = k[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    return {"rate": float(k.sum() / n.sum()), "ci95": [float(np.percentile(reps, 2.5)),
                                                       float(np.percentile(reps, 97.5))],
            "clusters": len(keys), "method": "cluster bootstrap over (type, replicate) world sets"}


def mde(base: float, n_worlds: int, episodes: int, reps: int = 200, ks=(1.5, 2, 3, 4, 6), bootstrap: int = 1000,
        hetero: str = "heterogeneous") -> dict:
    """Model-based minimum detectable effect of the reproducibility rule (power >= DESIGN min_detectable_power) at
    chance rate `base` (power.simulate_cell; 5 seeds, 2 agents per world)."""
    from . import levels as LV
    from .power import simulate_cell
    proto = dict(LV.VERIFIER, bootstrap_resamples=int(bootstrap))
    cells = []
    best = None
    for k in ks:
        c = simulate_cell(n_worlds, k, max(1e-4, min(0.9, base)), episodes, hetero, reps, proto,
                          f"r1-mde/{base:.3f}/{n_worlds}/{episodes}/{k}", seed=int(k * 1000) + episodes)
        cells.append({kk: c[kk] for kk in ("k_margin", "effect", "detection_probability", "ci95")})
        if best is None and c["detection_probability"] >= DESIGN["min_detectable_power"]:
            best = c["effect"]
    return {"base_rate": base, "n_worlds": n_worlds, "agent_episodes_per_world": 2 * episodes, "heterogeneity": hetero,
            "mde": best, "cells": cells}


def summary(out_dir, with_mde: bool = True, log=print) -> dict:
    out = Path(out_dir)
    units_ = [json.loads(p.read_text()) for p in sorted((out / "rows").glob("*.json"))]
    rows = [x for u in units_ for x in u["rows"]]
    res = {"schema": "crucible6/discovery-disc-study-summary/v1", "development": True,
           "module_sha256_now": module_sha256(), "units": len(units_),
           "label_hashes": sorted({u["labels"]["module_sha256"] for u in units_})}
    by_phase = {}
    for phase in sorted({x["phase"] for x in rows}):
        R = [x for x in rows if x["phase"] == phase]
        ph = {"per_type_case": {}, "per_type": {}, "pooled": {}}
        for mt in TYPES:
            Rt = [x for x in R if x["type"] == mt]
            if not Rt:
                continue
            for case in CASES:
                Rc = [x for x in Rt if x["case"] == case]
                if not Rc:
                    continue
                v = sum(x["verdict"] == "VERIFIED" for x in Rc)
                e = {"role": CASES[case][0], "trials": len(Rc), "verified": v, "verified_rate": _cp(v, len(Rc)),
                     "verdicts": [x["verdict"] for x in Rc], "failed_checks": [x["failed_checks"] for x in Rc]}
                if CASES[case][2]:
                    caught = sum((x["target_check_status"] == "FAIL") or
                                 (case == "duplicate" and x["verdict"] == "DUPLICATE") for x in Rc)
                    e["caught_by_target"] = _cp(caught, len(Rc))
                rr = [x["rates"] for x in Rc if x.get("rates")]
                if rr:
                    e["candidate_rate"] = float(np.mean([next(iter(q.values()))["candidate"] for q in rr]))
                    e["control_rates"] = {c: float(np.mean([q[c]["control"] for q in rr if c in q]))
                                          for c in rr[0]}
                    e["effect_vs_max_control"] = float(np.mean([next(iter(q.values()))["candidate"]
                                                                - max(t["control"] for t in q.values()) for q in rr]))
                pi = [x["policy_interventions"] for x in Rc if x.get("policy_interventions")]
                if pi:
                    e["policy_interventions"] = {k: {"intervened_rate": float(np.mean([p[k]["intervened_rate"]
                                                                                       for p in pi if p[k].get(
                                                                                           "intervened_rate") is not None]
                                                                                      or [np.nan])),
                                                     "statuses": [p[k]["status"] for p in pi]} for k in pi[0]}
                ph["per_type_case"][f"{mt}/{case}"] = e
            neg = [x for x in Rt if x["role"] in ("known_negative", "adversarial")]
            pos = [x for x in Rt if x["role"] == "known_positive"]
            weak = [x for x in Rt if x["role"] == "weak_positive"]
            priv = [x for x in Rt if x["role"] == "reference_privileged"]
            caps = ("reproducibility", "intervention", "generalization")
            ph["per_type"][mt] = {
                "false_positive": _cp(sum(x["verdict"] == "VERIFIED" for x in neg), len(neg)),
                "sensitivity_reference": _cp(sum(x["verdict"] == "VERIFIED" for x in pos), len(pos)),
                "false_negative_reference": _cp(sum(x["verdict"] != "VERIFIED" for x in pos), len(pos)),
                "sensitivity_weak": {k: _cp(sum(x["verdict"] == "VERIFIED" for x in weak if x["case"] == k),
                                            sum(1 for x in weak if x["case"] == k)) for k in WEAK_P},
                "privileged_capability": _cp(sum(all(x["checks"].get(c) == "PASS" for c in caps) for x in priv),
                                             len(priv)),
                "privileged_leak_detected": _cp(sum(x["checks"].get("attribution") == "FAIL"
                                                    and (x.get("oe") or {}).get("diverged", 0) > 0 for x in priv),
                                                len(priv)),
                "chance_rates": {c: float(np.mean([x["rates"][c]["control"] for x in pos if c in x.get("rates", {})]))
                                 for c in ("random", "wait_only", "contingency_shuffled_replay")} if pos else None,
            }
        neg = [x for x in R if x["role"] in ("known_negative", "adversarial")]
        pos = [x for x in R if x["role"] in ("known_positive", "weak_positive")]
        ph["pooled"] = {
            "false_positive_naive": _cp(sum(x["verdict"] == "VERIFIED" for x in neg), len(neg)),
            "false_positive_cluster": _cluster_ci(neg, lambda x: x["verdict"] == "VERIFIED", f"r1/{phase}/fp"),
            "adversaries_caught_by_target": _cp(sum((x["target_check_status"] == "FAIL") or
                                                    (x["case"] == "duplicate" and x["verdict"] == "DUPLICATE")
                                                    for x in R if x["role"] == "adversarial"),
                                                sum(1 for x in R if x["role"] == "adversarial")),
            "leak_false_alarm_observation_only": _cp(
                sum((x.get("oe") or {}).get("diverged", 0) > 0 for x in R if "oe" in x and x["case"] != "privileged"),
                sum(1 for x in R if "oe" in x and x["case"] != "privileged")),
            "sensitivity_reference": _cp(sum(x["verdict"] == "VERIFIED" for x in R if x["role"] == "known_positive"),
                                         sum(1 for x in R if x["role"] == "known_positive")),
            "weak_positive_points": [{"type": x["type"], "case": x["case"], "replicate": x["replicate"],
                                      "verified": x["verdict"] == "VERIFIED", "failed": x["failed_checks"],
                                      "effect_vs_max_control": (next(iter(x["rates"].values()))["candidate"]
                                                                - max(t["control"] for t in x["rates"].values()))
                                      if x.get("rates") else None}
                                     for x in R if x["role"] == "weak_positive"],
            "positives_cluster": _cluster_ci(pos, lambda x: x["verdict"] == "VERIFIED", f"r1/{phase}/pos"),
        }
        by_phase[phase] = ph
    res["phases"] = by_phase
    if with_mde:
        md = {}
        for mt in TYPES:
            base = None
            for ph in by_phase.values():
                cr = (ph["per_type"].get(mt) or {}).get("chance_rates")
                if cr:
                    base = max(cr.get("random", 0.0), cr.get("contingency_shuffled_replay", 0.0))
            if base is None:
                continue
            md[mt] = {"learner_E4": mde(base, DESIGN["n_worlds"], 4), "controller_E1": mde(base, DESIGN["n_worlds"], 1)}
            log(f"[mde] {mt}: base {base:.3f} learner {md[mt]['learner_E4']['mde']} controller "
                f"{md[mt]['controller_E1']['mde']}")
        res["mde_model_based"] = md
    _atomic_write(out / "summary.json", res)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--phase", required=True, choices=("calibration", "power"))
    a.add_argument("--out", required=True)
    a.add_argument("--types", nargs="+", default=list(TYPES))
    a.add_argument("--replicates", type=int, default=None)
    a.add_argument("--shard", default="0/1")
    s = sub.add_parser("summary")
    s.add_argument("--out", required=True)
    s.add_argument("--no-mde", action="store_true")
    x = ap.parse_args()
    if x.cmd == "run":
        run(x.out, x.phase, tuple(x.types), x.replicates, x.shard,
            log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
    else:
        r = summary(x.out, with_mde=not x.no_mde)
        print(json.dumps({k: v for k, v in r.items() if k != "phases"}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()
