"""Discovery scoring of saved learner checkpoints (WS-EXP Phase 2; protocol section 11). EVALUATOR-SIDE.

    from crucible6.discovery import scoring
    out = scoring.score_checkpoints(
        learner_id="ppo_rnn", factory=make,                  # factory(cfg, seed) -> fresh initialised v5 Learner
        checkpoints={0: b"...", 1: b"...", 2: b"..."},     # learner seed -> checkpoint bytes, all at ONE training step
        checkpoint={"id": "u00100", "transitions": 1_000_000, "previous_transitions": 300_000},
        types=("intake", "thermal"), held_out=scoring.HeldOut(start=4000, n_worlds=32, exclude_seeds=train_seeds),
        out_dir="/workspace/crucible6-runs/exp/.../discovery", architecture_commit="<sha>")

    python -m crucible6.discovery.scoring --factory crucible6.discovery.scoring:example_random_factory \\
        --ckpt 0=PATH --ckpt 1=PATH --checkpoint-id u100 --transitions 1000000 --previous-transitions 300000 \\
        --types intake thermal --start 4000 --worlds 32 --exclude-seeds SEEDS.json --learner-id ppo_rnn --out DIR

What it does, per Family A type:
* D3 (every learner): disc_verifier.DiscVerifier on a HELD-OUT world set (gen.disc val / test-novel blocks from
  ``start``; refused if any world seed is in ``exclude_seeds``, the training pools). A learner with a fused core
  (learn.base functional API: PPO, random, frozen, WS-WM, curiosity) runs as a fused arm; others (CAM) on the object
  path (FrozenView over a fresh learner loaded from the checkpoint bytes). The frozen control is the factory's
  initial weights of the same seeds (paired), unless ``frozen_checkpoints`` is given.
* D1 / D2: predictive.applicability on a learner rebuilt from the checkpoint; when APPLICABLE (a history-conditioned
  prediction with a scoreable readout for the type), predictive.verify on in-context queries of the same held-out
  set (marginal controls from a train-split block; the learner's own initial weights as the frozen control). For
  A-intake and a learner with only predict_action_effect (CAM), ``onpolicy=True`` runs onpolicy.py (its own frozen
  episodes queried at decision points). Otherwise the outcome is UNAVAILABLE with its reason, never a failure.
Records: for every (type, level) a candidate record and its verification outcome go to the candidate store, and a
VERIFIED outcome also to the verified store (unless the law is already verified for the learner: then the outcome
is ``duplicate`` and nothing is appended). Timing is only ever the checkpoint interval (previous_transitions,
transitions]; no discovery time inside it is claimed.

Cost (development timing, 2 logical CPUs): a fused learner about 1-2 min per type and checkpoint at 32 worlds with
full=False (stops at the first failing check); CAM about 1 s per tick at 256 actors on the object path, so its
episodes per world default to 1 (``object_episodes``).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import time
from pathlib import Path

import numpy as np

from . import disc_metric as DM
from . import levels as LV

SCHEMA = "crucible6/discovery-scoring/v1"


@dataclasses.dataclass
class HeldOut:
    """Held-out development worlds: gen.disc val (fresh) and test-novel blocks [start, start + n_worlds) per type,
    plus a train-split block for the D1 marginal controls. ``exclude_seeds``: every training world seed (refused)."""
    start: int
    n_worlds: int = 32
    exclude_seeds: tuple = ()
    store_start: int | None = None

    def sets(self, mtype: str):
        fam = f"A-{mtype}"
        fresh, frec = DM.family_set(fam, self.n_worlds, "val", start=self.start)
        novel, nrec = DM.family_set(fam, self.n_worlds, "test-novel", start=self.start)
        ex = {int(s) for s in self.exclude_seeds}
        used = set()
        for ws, recs in ((fresh, frec), (novel, nrec)):
            used |= {int(s) for s in ws.seeds} | {int(r["seed_used"]) for r in recs}
        bad = sorted(used & ex)
        if bad:
            raise ValueError(f"held-out worlds overlap the excluded (training) seeds: {bad[:5]}")
        return fresh, frec, novel, nrec

    def store(self, mtype: str, n: int):
        st = self.store_start if self.store_start is not None else self.start
        return DM.family_set(f"A-{mtype}", n, "train", start=st)


def _cfg():
    from ..gen.disc.common import disc_config
    return disc_config("v1")


def learner_arm(name: str, factory, checkpoints: dict | None, cfg, object_episodes: int | None = 1, seeds=None):
    """A verifier arm for a v5 learner: fused (its core's policy_step with the loaded parameters) when it exposes a
    fused core, else the object path. ``checkpoints`` None: the factory's initial weights (the frozen control)."""
    from .disc_verifier import ObjectArm
    from .verifier import Arm
    seeds = sorted(checkpoints) if checkpoints is not None else list(seeds)
    probe = factory(cfg, int(seeds[0]))
    core = probe.fused_core() if hasattr(probe, "fused_core") else None
    if core is not None:
        params = {}
        for s in seeds:
            L = factory(cfg, int(s))
            if checkpoints is not None:
                L.load_checkpoint(checkpoints[s])
            params[int(s)] = L.fused_core().policy_params(L.state)
        arm = Arm(name, core, params, tag=name)
        if checkpoints is not None:
            arm.checkpoint_bytes = {int(s): checkpoints[s] for s in seeds}
        return arm

    def make(seed):
        return factory(cfg, int(seed))
    if checkpoints is None:
        checkpoints = {int(s): make(s).save_checkpoint() for s in seeds}
    return ObjectArm(name, make, {int(s): b for s, b in checkpoints.items()}, tag=name, episodes=object_episodes)


def _record(level, mtype, learner_id, fp, ck_hash, commit, seed_commit, res, interval, cand_id=None, outcome=None):
    from .registry import discovery_id, make_record
    did = discovery_id("disc", learner_id, fp["law_key"], level, extra=f"{interval['checkpoint']}")
    return make_record(discovery_id=did, learner_id=learner_id, architecture_commit=commit, discovery_level=level,
                       fingerprint=fp, checkpoint_hash=ck_hash, evaluation_seed_commitment=seed_commit,
                       record_type="candidate" if outcome is None else outcome[0],
                       verification_status="pending" if outcome is None else outcome[1],
                       verification_interval=interval if outcome else None,
                       first_verified_checkpoint=(interval["checkpoint"] if outcome and outcome[1] == "verified"
                                                  else None),
                       intervention_score=(res or {}).get("scores", {}).get("intervention_score"),
                       generalization_score=(res or {}).get("scores", {}).get("generalization_score"),
                       evidence_paths=[res["evidence_path"]] if res and res.get("evidence_path") else [],
                       timeline=({"first_competent_checkpoint": interval, "first_independent_verification":
                                  {"run": (res or {}).get("claim", {}).get("claim_id"),
                                   "evaluation_seed_commitment": seed_commit}}
                                 if outcome and outcome[1] == "verified" else None),
                       verification=({"verdict": res["verdict"], "checks": {c: v.get("status") for c, v in
                                                                            res["checks"].items()},
                                      "family_mechanism_type": mtype}
                                     if res and "checks" in res else res),
                       answers=cand_id, notes=f"Family A {mtype}; DEVELOPMENT")


_STATUS = {"VERIFIED": "verified", "REJECTED": "rejected", "INCONCLUSIVE": "inconclusive", "DUPLICATE": "duplicate",
           "INVALID": "rejected", "UNAVAILABLE": "not_testable"}


def score_checkpoints(learner_id: str, factory, checkpoints: dict, checkpoint: dict, types=DM.MTYPES,
                      held_out: HeldOut | None = None, out_dir=None, architecture_commit: str = "unknown",
                      frozen_checkpoints: dict | None = None, levels=("D3", "D1", "D2"), full: bool = False,
                      object_episodes: int | None = 1, store_worlds: int = 64, registry_root=None, proto=None,
                      onpolicy: bool = False, log=print) -> dict:
    """See the module docstring. Returns {"checkpoint", "interval", "results": {type: {level: outcome}},
    "records": [...] (as appended), "cost"}."""
    from .disc_verifier import DiscClaim, DiscVerifier, ObjectArm
    from .registry import Registry
    t0, cpu0 = time.time(), time.process_time()
    if held_out is None:
        raise ValueError("a held-out world set is required (HeldOut(start=..., exclude_seeds=training seeds))")
    if len(checkpoints) < int(LV.VERIFIER["min_seeds"]):
        log(f"[score] only {len(checkpoints)} learner seed(s): every verdict will be INCONCLUSIVE (min_seeds "
            f"{LV.VERIFIER['min_seeds']})")
    proto = dict(proto or LV.VERIFIER)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    reg = Registry(Path(registry_root) if registry_root else out / "registry")
    cfg = _cfg()
    interval = {"checkpoint": str(checkpoint["id"]), "after_transitions": int(checkpoint.get("previous_transitions", 0)),
                "by_transitions": int(checkpoint["transitions"])}
    ck_hash = hashlib.sha256(b"".join(hashlib.sha256(checkpoints[s]).digest() for s in sorted(checkpoints))).hexdigest()
    seeds = sorted(checkpoints)
    cand = learner_arm(learner_id, factory, checkpoints, cfg, object_episodes)
    frozen = learner_arm(f"{learner_id}#init", factory, frozen_checkpoints, cfg, object_episodes, seeds=seeds)
    results, records = {}, []
    for mt in types:
        fresh, frec, novel, nrec = held_out.sets(mt)
        fp = DM.fingerprint(frec[0])
        results[mt] = {}
        known = reg.verified_law_keys(learner_id).get(fp["law_key"])
        if "D3" in levels:
            scratch = Registry(out / "scratch" / f"{interval['checkpoint']}_{mt}")
            V = DiscVerifier(cfg, fresh, frec, novel, nrec, out_dir=out / "evidence" / f"{interval['checkpoint']}_{mt}",
                             registry=scratch, proto=proto)
            res = V.verify(DiscClaim(f"{learner_id}-{interval['checkpoint']}-{mt}-D3", learner_id, fp, cand, frozen,
                                     architecture_commit=architecture_commit,
                                     checkpoint={"id": interval["checkpoint"], "sha256": ck_hash}), full=full)
            results[mt]["D3"] = {"verdict": res["verdict"], "failed_checks": res["failed_checks"],
                                 "checks": {c: v.get("status") for c, v in res["checks"].items()},
                                 "evidence": res.get("evidence_path"),
                                 "candidate_rate": res["checks"]["reproducibility"].get("tests", {}).get(
                                     "random", {}).get("candidate_mean"),
                                 "random_rate": res["checks"]["reproducibility"].get("tests", {}).get(
                                     "random", {}).get("control_mean")}
            records += _write(reg, "D3", mt, learner_id, fp, ck_hash, architecture_commit,
                              fresh.content_sha256(), res, res["verdict"], interval, known)
            log(f"[score {learner_id} {interval['checkpoint']}] {mt} D3 {res['verdict']} {res['failed_checks']}")
        for lvl in [x for x in levels if x in ("D1", "D2")]:
            o = _predictive(lvl, mt, learner_id, factory, checkpoints, frozen_checkpoints, cfg, held_out, fresh, frec,
                            novel, nrec, store_worlds, out, interval, proto, onpolicy)
            results[mt][lvl] = {k: v for k, v in o.items() if k != "result"}
            res = o.get("result")
            records += _write(reg, lvl, mt, learner_id, fp, ck_hash, architecture_commit, fresh.content_sha256(),
                              res if res else {"verdict": "UNAVAILABLE", "reason": o.get("applicability")},
                              o["verdict"], interval, known)
            log(f"[score {learner_id} {interval['checkpoint']}] {mt} {lvl} {o['verdict']}")
    reg.check()
    summary = {"schema": SCHEMA, "development": True, "learner_id": learner_id, "checkpoint": checkpoint,
               "interval": interval, "checkpoint_sha256": ck_hash, "seeds": seeds,
               "arm_kind": "object" if isinstance(cand, ObjectArm) else "fused",
               "held_out": dataclasses.asdict(held_out) | {"exclude_seeds": len(held_out.exclude_seeds)},
               "levels": list(levels), "protocol": {k: proto[k] for k in ("bootstrap_resamples",
                                                                          "disc_episodes_per_world", "min_seeds")},
               "results": results, "records": [r["discovery_id"] for r in records],
               "registry": str(reg.root),
               "cost": {"wall_s": time.time() - t0, "cpu_s_main_process": time.process_time() - cpu0}}
    (out / f"scoring_{learner_id.replace('/', '_')}_{interval['checkpoint']}.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True, default=str))
    return summary


def _write(reg, level, mt, learner_id, fp, ck_hash, commit, seed_commit, res, verdict, interval, known) -> list:
    c = _record(level, mt, learner_id, fp, ck_hash, commit, seed_commit, None, interval)
    c = reg.append_candidate(c)
    st = _STATUS.get(verdict, "inconclusive")
    if st == "verified" and known:
        st = "duplicate"
    o = _record(level, mt, learner_id, fp, ck_hash, commit, seed_commit, res, interval, cand_id=c["discovery_id"],
                outcome=("verification_outcome", st))
    o = reg.append_candidate(o)
    out = [c, o]
    if st == "verified":
        v = _record(level, mt, learner_id, fp, ck_hash, commit, seed_commit, res, interval,
                    cand_id=c["discovery_id"], outcome=("verified", "verified"))
        out.append(reg.append_verified(v))
    return out


def _onpolicy(lvl, learner_id, factory, checkpoints, frozen_checkpoints, cfg, held_out, fresh, frec, novel, nrec,
              store_worlds, interval, proto, app) -> dict:
    from ..learners.interface import FrozenView
    from . import capability_scoring as CS
    from . import onpolicy as OP
    seeds = sorted(checkpoints)

    def view(seed, ck):
        L = factory(cfg, int(seed))
        if ck is not None:
            L.load_checkpoint(ck)
        return FrozenView(L)
    runs = {}
    for name, ws, recs in (("fresh", fresh, frec), ("novel", novel, nrec)):
        cand = {s: OP.run(cfg, view(s, checkpoints[s]), ws, recs) for s in seeds}
        frz = {s: OP.run(cfg, view(s, None if frozen_checkpoints is None else frozen_checkpoints[s]), ws, recs)
               for s in seeds}
        runs[name] = (cand, frz)
    store, srec = held_out.store("intake", store_worlds)
    res = OP.verify(cfg, runs["fresh"], runs["novel"], CS.lab_queries(store, srec), lvl,
                    f"{learner_id}-{interval['checkpoint']}-intake-{lvl}-onpolicy", proto=proto)
    return {"verdict": res["verdict"], "applicability": dict(app, mode="on_policy"),
            "failed_checks": res["failed_checks"], "checks": {c: v.get("status") for c, v in res["checks"].items()},
            "decision_points": res["checks"]["reproducibility"].get("decision_points"), "result": res}


def _predictive(lvl, mt, learner_id, factory, checkpoints, frozen_checkpoints, cfg, held_out, fresh, frec, novel,
                nrec, store_worlds, out, interval, proto, onpolicy=False) -> dict:
    from . import predictive as PR
    seeds = sorted(checkpoints)
    L = factory(cfg, int(seeds[0]))
    L.load_checkpoint(checkpoints[seeds[0]])
    app = PR.applicability(L, lvl, mt, "in_context")
    if app["status"] != "APPLICABLE":
        caps = set(L.capabilities())
        if mt == "intake" and "predict_action_effect" in caps:
            if not onpolicy:
                return {"verdict": "UNAVAILABLE", "applicability": app,
                        "note": "the on-policy mode (onpolicy.py) applies: pass onpolicy=True (CAM: about 4 object-path "
                                "rollouts per seed)"}
            return _onpolicy(lvl, learner_id, factory, checkpoints, frozen_checkpoints, cfg, held_out, fresh, frec,
                             novel, nrec, store_worlds, interval, proto, app)
        return {"verdict": "UNAVAILABLE", "applicability": app}
    fq = PR.demo_probe_queries(fresh, frec)
    if not fq["rows"]:
        return {"verdict": "INCONCLUSIVE", "applicability": app, "reason": "no in-context queries"}
    pv, status = PR.probe_value(L, fq["rows"][0])
    if pv is None:
        return {"verdict": "INCONCLUSIVE" if status == "failed" else "UNAVAILABLE", "applicability": app,
                "capability_status": status}
    app = PR.applicability(L, lvl, mt, "in_context", probe_value=pv)
    if app["status"] != "APPLICABLE":
        return {"verdict": "UNAVAILABLE", "applicability": app}
    nq = PR.demo_probe_queries(novel, nrec)
    store, srec = held_out.store(mt, store_worlds)
    sq = PR.demo_probe_queries(store, srec)
    tt = PR.twin_truth(fresh, frec, fq)

    def make(seed):
        return factory(cfg, int(seed))
    cand = {s: PR.LearnerPredictor(learner_id, make, checkpoints[s], s, cfg) for s in seeds}
    frz = {s: PR.LearnerPredictor(f"{learner_id}#init", make,
                                  None if frozen_checkpoints is None else frozen_checkpoints[s], s, cfg)
           for s in seeds}
    res = PR.verify(cfg, fq, nq, sq, tt, PR.PredictiveClaim(f"{learner_id}-{interval['checkpoint']}-{mt}-{lvl}",
                                                             learner_id, lvl, cand, frz), proto=proto,
                    out_dir=out / "evidence" / f"{interval['checkpoint']}_{mt}")
    return {"verdict": res["verdict"], "applicability": app, "failed_checks": res["failed_checks"],
            "checks": {c: v.get("status") for c, v in res["checks"].items()}, "n_queries": res["n_queries"],
            "result": res}


# ------------------------------------------------------------------------------------------------ CLI
def example_random_factory(cfg, seed):
    """A factory example (and a test double): the v5 random baseline."""
    from ..learners.baselines import RandomLearner
    L = RandomLearner()
    L.initialize(cfg, int(seed))
    return L


def _load_factory(spec: str):
    mod, fn = spec.split(":", 1)
    return getattr(importlib.import_module(mod), fn)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--factory", required=True, help="module:function, function(cfg, seed) -> initialised Learner")
    ap.add_argument("--ckpt", action="append", required=True, help="SEED=PATH (one per learner seed, same step)")
    ap.add_argument("--checkpoint-id", required=True)
    ap.add_argument("--transitions", type=int, required=True)
    ap.add_argument("--previous-transitions", type=int, default=0)
    ap.add_argument("--learner-id", required=True)
    ap.add_argument("--types", nargs="+", default=list(DM.MTYPES))
    ap.add_argument("--levels", nargs="+", default=["D3", "D1", "D2"])
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--exclude-seeds", help="JSON list of training world seeds (or a pool record with seeds_used)")
    ap.add_argument("--architecture-commit", default="unknown")
    ap.add_argument("--full", action="store_true", help="run every check (default: stop at the first failure)")
    ap.add_argument("--object-episodes", type=int, default=1)
    ap.add_argument("--registry", default=None)
    ap.add_argument("--onpolicy", action="store_true", help="on-policy D1/D2 for A-intake when in-context is "
                                                             "unavailable (CAM)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ex = []
    if a.exclude_seeds:
        d = json.loads(Path(a.exclude_seeds).read_text())
        ex = d if isinstance(d, list) else list(d.get("seeds_used", [])) + list(d.get("seeds_requested", []))
    cks = {}
    for x in a.ckpt:
        s, p = x.split("=", 1)
        cks[int(s)] = Path(p).read_bytes()
    r = score_checkpoints(a.learner_id, _load_factory(a.factory), cks,
                          {"id": a.checkpoint_id, "transitions": a.transitions,
                           "previous_transitions": a.previous_transitions},
                          types=tuple(a.types), held_out=HeldOut(start=a.start, n_worlds=a.worlds,
                                                                 exclude_seeds=tuple(int(v) for v in ex)),
                          out_dir=a.out, architecture_commit=a.architecture_commit, levels=tuple(a.levels),
                          full=a.full, object_episodes=a.object_episodes, registry_root=a.registry,
                          onpolicy=a.onpolicy)
    print(json.dumps(r["results"], indent=1, default=str))


if __name__ == "__main__":
    main()
