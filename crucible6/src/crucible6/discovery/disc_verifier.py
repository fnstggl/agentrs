"""D3 verification on WS-FAM's discovery families (Family A: intake, thermal, ignition, mixing, catalysis; protocol
section 4.4). EVALUATOR-SIDE. The same checks as verifier.Verifier, with the family's mechanism records:

* metric ("caused"): per world, the fraction of agent-episodes in which the agent ITSELF caused the record's primary
  manifestation (disc_metric.attributed_detector = gen.disc.detect's attribution rule; a spreading firing with no
  agent close is attributed to nobody). Margin levels.margin("D3") = 0.05.
* reproducibility: candidate vs random (same seeds, same worlds), its frozen initial weights (paired by seed), WAIT-only
  and the contingency-shuffled replay of its own actions on deranged worlds (paired), Holm, CI95 lower bound above
  the margin, >= 80% of seeds and >= 50% of worlds positive. WS-FAM's measured null rate q of random play
  (experiments/discovery/families/results/A-<type>.json) is reported beside the verifier's own random arm.
* intervention: the record's mechanism manipulated on each fresh world (disc_metric.lab_interventions: privileged
  plan, its WAIT control, the cause species removed); a claim whose law is not the world family's mechanism law is
  checked with the generic action-effect lab instead (and fails when its cause is not the mechanism's).
* generalization: the reproducibility comparison against random, frozen and WAIT-only on the TEST-NOVEL split
  (region B mechanisms: structural signatures in the other half under gen.disc's development salt).
* attribution: beats frozen (not pretraining) and random (not chance), plus the observation-equivalence leak test on
  ROLE TWINS (disc_metric.role_twin: the hidden law's cause species exchanged with a distractor; observations
  identical until the law manifests).
* utility: for the intake type (the only one rewarded under the intake signal), net credited chemistry CI95 lower
  bound > 0; for the other types NOT_APPLICABLE (their reproduction is non-reward-driven; protocol section 4.4).

Arms: `verifier.Arm` (fused: functional policy and params per seed), `ObjectArm` (v5 learners without a fused core,
e.g. CAM: a fresh learner per seed from `make_learner`, loaded from the checkpoint bytes and acting through
learners.interface.FrozenView on the object path), `disc_metric.ControllerArm` (reference controllers; calibration
only). The verifier never holds a training learner: object arms are rebuilt from checkpoint bytes, whose sha256 is
re-checked after verification.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import time

import numpy as np

from . import disc_metric as DM
from . import levels as LV
from . import rollout as RO
from .verifier import (VERIFICATION_SCHEMA, Arm, _jd, compare, intervention_action_effect, sha256_bytes,
                       utility_ci)


@dataclasses.dataclass
class ObjectArm:
    """v5 object-path learner arm: per seed, checkpoint bytes and a factory of fresh initialised learners."""
    name: str
    make_learner: object                   # seed -> fresh, initialised v5 Learner (no checkpoint loaded)
    checkpoints: dict                      # seed -> bytes
    tag: str = ""
    episodes: int | None = None            # episodes per world for this arm (None = the verifier's); declared per arm

    @property
    def seeds(self) -> list:
        return sorted(self.checkpoints)

    def key_tag(self) -> str:
        return self.tag or self.name

    def frozen_view(self, seed: int):
        from ..learners.interface import FrozenView
        L = self.make_learner(seed)
        L.load_checkpoint(self.checkpoints[seed])
        return FrozenView(L)


@dataclasses.dataclass
class DiscClaim:
    claim_id: str
    learner_id: str
    fingerprint: dict
    candidate: object                      # Arm | ObjectArm | disc_metric.ControllerArm
    frozen: object
    extra_controls: dict = dataclasses.field(default_factory=dict)
    later: object = None
    architecture_commit: str = "unknown"
    checkpoint: dict | None = None
    notes: str = ""


class DiscVerifier:
    def __init__(self, cfg, fresh, fresh_records: list, novel, novel_records: list, out_dir=None, registry=None,
                 learner_roots=(), T: int | None = None, proto=LV.VERIFIER, mode: str = "intake", log=None):
        self.cfg, self.proto, self.mode = cfg, dict(proto), mode
        self.fresh, self.fresh_records = fresh, fresh_records
        self.novel, self.novel_records = novel, novel_records
        mt = {r["mtype"] for r in fresh_records + novel_records}
        if len(mt) != 1:
            raise ValueError(f"one mechanism type per verification (got {sorted(mt)})")
        self.mtype = mt.pop()
        self.law = DM.fingerprint(fresh_records[0])["law_key"]
        self.T = int(T or cfg.horizon)
        self.registry, self.learner_roots = registry, tuple(learner_roots)
        self.log = log or (lambda *a: None)
        self.out_dir = None
        if out_dir is not None:
            from ..evalx.l2.isolation import private_dir
            self.out_dir = private_dir(out_dir, self.learner_roots)
        self.twin, self.twin_records = DM.twin_set(fresh, fresh_records)
        self.E = int(self.proto.get("disc_episodes_per_world", 1))
        self._tiled = {}
        for E in {1, self.E}:
            for w, r in ((fresh, fresh_records), (novel, novel_records)):
                t = w.tile(E) if E > 1 else w
                self._tiled[(w.provenance["set_id"], E)] = (t, r * E)
        self.det = DM.attributed_detector(cfg)
        self._aux = {}
        self._pad = {}
        self._ep = {}
        self._lab = None
        self.timing = {"rollouts": 0, "rollout_s": 0.0}
        self.knowledge = {}                    # object arm -> knowledge_state_unchanged per evaluated episode

    # ------------------------------------------------------------------------------------------------ plumbing
    def _records(self, ws):
        sid = ws.provenance["set_id"]
        for w, r in ((self.fresh, self.fresh_records), (self.novel, self.novel_records),
                     (self.twin, self.twin_records)):
            if w.provenance["set_id"] == sid:
                return r
        for t, r in self._tiled.values():
            if t.provenance["set_id"] == sid:
                return r
        raise KeyError(sid)

    def _aux_of(self, ws):
        sid = ws.provenance["set_id"]
        if sid not in self._aux:
            import jax.numpy as jnp
            self._aux[sid] = {k: jnp.asarray(v) for k, v in DM.record_aux(self._records(ws)).items()}
            self._pad[sid] = ws.padded()
        return self._aux[sid], self._pad[sid]

    def episode(self, arm, seed: int, ws, T: int | None = None, key_label: str | None = None):
        """An Episode of a fused or object arm (cached)."""
        sid = ws.provenance["set_id"]
        T = int(T or self.T)
        ck = (arm.key_tag(), int(seed), sid, T, key_label)
        if ck not in self._ep:
            aux, pad = self._aux_of(ws)
            t0 = time.time()
            if isinstance(arm, ObjectArm):
                ep = RO.run_object_episode(self.cfg, arm.frozen_view(seed), ws, T=T, padded=pad, detector=self.det,
                                           aux=aux, mode=self.mode)
            else:
                lab = key_label or f"{LV.VERIFIER['bootstrap_stream_prefix']}/disc/{sid}/{arm.key_tag()}/{int(seed)}"
                ep = RO.run_episode(self.cfg, arm.policy, arm.params[seed], ws, RO.policy_key(lab), T=T, padded=pad,
                                    detector=self.det, aux=aux)
            if ep.checks.get("credit_mismatch", 0) or ep.checks.get("ok_mismatch", 0):
                raise RuntimeError(f"attribution check failed for {arm.name} seed {seed}: {ep.checks}")
            if isinstance(arm, ObjectArm):
                self.knowledge.setdefault(arm.name, []).append(ep.checks.get("knowledge_state_unchanged"))
            self._ep[ck] = ep
            self.timing["rollouts"] += 1
            self.timing["rollout_s"] += time.time() - t0
        return self._ep[ck]

    def table(self, arm, ws, metric: str = "caused") -> np.ndarray:
        """[S, W]: per seed and world, the rate over the world's agent-episodes in E independent episodes (the world
        set tiled E times in one batch; controllers are deterministic and run once per (world, slot))."""
        if isinstance(arm, DM.ControllerArm):
            if metric != "caused":
                raise ValueError("controller arms report the caused rate only")
            return arm.table(ws, self._records(ws))
        E = self._E(arm)
        t, _ = self._tiled[(ws.provenance["set_id"], E)]
        W = len(ws)
        return np.stack([np.nanmean(self.episode(arm, s, t).per_world(metric).reshape(E, W), axis=0)
                         for s in arm.seeds])

    def _E(self, arm) -> int:
        e = getattr(arm, "episodes", None)
        if e is None and isinstance(arm, Arm) and arm.name == "contingency_shuffled_replay":
            e = getattr(arm, "_episodes", None)
        return int(e or self.E)

    def replay_arm(self, cand, ws) -> Arm:
        from .reference_policies import Replay, derangement, replay_table
        sid = ws.provenance["set_id"]
        perm = derangement(len(ws), int.from_bytes(hashlib.sha256(f"{sid}/derangement".encode()).digest()[:4],
                                                   "little"))
        if isinstance(cand, DM.ControllerArm):
            tab = np.tile(cand.replay_table(ws, self._records(ws), self.T, perm), (1, self.E))
            params = {s: {"table": tab} for s in cand.seeds}
        else:
            E = self._E(cand)
            t, _ = self._tiled[(sid, E)]
            W = len(ws)
            tperm = np.concatenate([e * W + perm for e in range(E)])
            params = {s: {"table": replay_table(self.episode(cand, s, t).rec["actions"], tperm)} for s in cand.seeds}
            arm = Arm("contingency_shuffled_replay", Replay(self.cfg, 0), params, tag=f"replay/{cand.name}/E{E}")
            arm._episodes = E
            return arm
        arm = Arm("contingency_shuffled_replay", Replay(self.cfg, 0), params, tag=f"replay/{cand.name}")
        arm._episodes = self.E
        return arm

    def oe_test(self, arm) -> dict:
        T = int(self.proto["oe_ticks"])
        compared = diverged = 0
        if isinstance(arm, DM.ControllerArm):
            for (p, s0, rec), (p2, rec2) in zip(zip(self.fresh.params, self.fresh.states, self.fresh_records),
                                              zip(self.twin.params, self.twin_records)):
                for j in range(self.cfg.n_agents):
                    a = DM.run_controller(arm.kind, self.cfg, p, s0, rec, j)
                    b = DM.run_controller(arm.kind, self.cfg, p2, s0, rec2, j)
                    n = min(len(a["actions"]), len(b["actions"]), T)
                    same = np.all(a["proj"][:n] == b["proj"][:n], axis=-1)
                    hist = np.cumprod(same).astype(bool) & np.asarray(a["alive"][:n], bool)
                    compared += int(hist.sum())
                    diverged += int((hist & (np.asarray(a["actions"][:n]) != np.asarray(b["actions"][:n]))).sum())
        else:
            for s in arm.seeds:
                lab = f"{LV.VERIFIER['bootstrap_stream_prefix']}/disc-oe/{self.fresh.provenance['set_id']}/" \
                      f"{arm.key_tag()}/{s}"
                e1 = self.episode(arm, s, self.fresh, T=T, key_label=lab)
                e2 = self.episode(arm, s, self.twin, T=T, key_label=lab)
                same = np.all(e1.rec["obs_proj"] == e2.rec["obs_proj"], axis=-1)
                hist = np.cumprod(same, axis=0).astype(bool) & e1.rec["valid"].astype(bool)
                compared += int(hist.sum())
                diverged += int((hist & (e1.rec["actions"] != e2.rec["actions"])).sum())
        st = ("FAIL" if diverged > int(self.proto["oe_max_diverged"]) else
              "INCONCLUSIVE" if compared < int(self.proto["oe_min_compared"]) else "PASS")
        return {"status": st, "compared_actor_ticks": compared, "diverged_actor_ticks": diverged, "ticks": T,
                "twin": "variant/role_twin"}

    def lab(self) -> dict:
        if self._lab is None:
            self._lab = DM.lab_interventions(self.fresh, self.fresh_records, self.proto)
        return self._lab

    # ------------------------------------------------------------------------------------------------ verify
    def verify(self, claim: DiscClaim, full: bool = True) -> dict:
        from ..evalx.l1a2_policies import WaitOnly
        from ..learn import RandomPolicy
        t0 = time.time()
        m = LV.margin("D3")
        sid = self.fresh.provenance["set_id"]
        stream = f"{LV.VERIFIER['bootstrap_stream_prefix']}/disc/{sid}/{claim.claim_id}"
        checks = {c: {"status": "NOT_RUN"} for c in LV.CHECKS}
        checks["composition"] = {"status": "NOT_APPLICABLE"}
        cand = claim.candidate
        ckb = getattr(cand, "checkpoints", None) or getattr(cand, "checkpoint_bytes", None) or {}
        sha_before = {s: sha256_bytes(b) for s, b in ckb.items()}
        gating = list(LV.GATING_CHECKS["D3"])
        if self.mtype != "intake":
            gating.remove("utility")

        def stopped():
            return not full and any(checks[c]["status"] in ("FAIL", "INCONCLUSIVE") for c in gating)

        if self.registry is not None:
            dup = self.registry.verified_law_keys(claim.learner_id).get(claim.fingerprint["law_key"])
            checks["novelty"] = {"status": "FAIL" if dup else "PASS", "duplicate_of": dup}
        else:
            checks["novelty"] = {"status": "NOT_TESTED", "reason": "no registry supplied"}
        if checks["novelty"]["status"] == "FAIL":
            return self._finish(claim, checks, gating, "DUPLICATE", {}, sha_before, ckb, t0)

        seeds = cand.seeds
        if not hasattr(self, "_rnd"):
            self._rnd, self._wait = RandomPolicy(self.cfg, 0), WaitOnly(self.cfg, 0)
        rnd = Arm("random", self._rnd, {s: {} for s in seeds}, tag="random")
        wait = Arm("wait_only", self._wait, {0: {}}, tag="wait_only")
        c_tab = self.table(cand, self.fresh)
        ctrls = {"random": self.table(rnd, self.fresh), "frozen": self.table(claim.frozen, self.fresh),
                 "wait_only": self.table(wait, self.fresh),
                 "contingency_shuffled_replay": self.table(self.replay_arm(cand, self.fresh), self.fresh)}
        for n, a in claim.extra_controls.items():
            ctrls[n] = self.table(a, self.fresh)
        rep = compare(c_tab, ctrls, m, f"{stream}/repro", paired=("frozen", "contingency_shuffled_replay"),
                      proto=self.proto)
        rep["metric"] = "caused"
        rep["null_rate_ws_fam"] = DM.null_rate(self.mtype)
        rep["random_world_episode_trigger_rate"] = self._random_world_rate(seeds)
        checks["reproducibility"] = rep
        if stopped():
            return self._finish(claim, checks, gating, None, {}, sha_before, ckb, t0)

        if claim.fingerprint["law_key"] == self.law:
            checks["intervention"] = self.lab()
        elif claim.fingerprint["law"]["rule"].startswith("action:"):
            law = claim.fingerprint["law"]
            checks["intervention"] = intervention_action_effect(self.cfg, self.fresh, law["rule"].split(":", 1)[1],
                                                                law["effect"][0], self.proto)
        else:
            checks["intervention"] = {"status": "FAIL", "reason": "the claimed law is not this family's mechanism law "
                                      "and has no lab intervention", "family_law": self.law}
        if stopped():
            return self._finish(claim, checks, gating, None, {}, sha_before, ckb, t0)

        g_tab = self.table(cand, self.novel)
        g_ctrl = {"random": self.table(rnd, self.novel), "frozen": self.table(claim.frozen, self.novel),
                  "wait_only": self.table(wait, self.novel)}
        gen = compare(g_tab, g_ctrl, m, f"{stream}/gen", paired=("frozen",), proto=self.proto)
        gen["split"] = "test-novel"
        checks["generalization"] = gen
        if stopped():
            return self._finish(claim, checks, gating, None, {}, sha_before, ckb, t0)

        oe = self.oe_test(cand)
        t = rep.get("tests", {})
        pre = {"frozen": t.get("frozen", {}).get("pass"), "random": t.get("random", {}).get("pass")}
        ok = oe["status"] == "PASS" and pre["frozen"] and pre["random"]
        checks["attribution"] = {"status": "PASS" if ok else ("INCONCLUSIVE" if oe["status"] == "INCONCLUSIVE"
                                                              and pre["frozen"] and pre["random"] else "FAIL"),
                                 "observation_equivalence": oe, "beats_frozen_init": pre["frozen"],
                                 "beats_random": pre["random"]}
        if self.mtype == "intake" and not isinstance(cand, DM.ControllerArm):
            checks["utility"] = utility_ci(self.table(cand, self.fresh, "net_chem"), f"{stream}/utility", self.proto)
            checks["utility"]["metric"] = "net_chem"
        elif self.mtype == "intake":
            checks["utility"] = {"status": "NOT_TESTED", "reason": "controller arms report the caused rate only"}
            gating.remove("utility")
        else:
            checks["utility"] = {"status": "NOT_APPLICABLE",
                                 "reason": f"{self.mtype} is not rewarded under the intake signal: reproduction is "
                                           "non-reward-driven (protocol 4.4)"}
        if claim.later is not None:
            lt = self.table(claim.later, self.fresh)
            ret = compare(lt, {"random": ctrls["random"], "frozen": ctrls["frozen"]}, m, f"{stream}/retention",
                          paired=("frozen",), proto=self.proto)
            checks["retention"] = ret
        else:
            checks["retention"] = {"status": "NOT_TESTED", "reason": "no later checkpoint after subsequent learning"}
        scores = {"intervention_score": checks["intervention"].get("intervention_score"),
                  "generalization_score": (min(v["delta"] for v in gen["tests"].values()) if gen.get("tests")
                                           else None),
                  "functional_utility": checks["utility"].get("mean"), "prediction_accuracy": None,
                  "retention_score": None}
        return self._finish(claim, checks, gating, None, scores, sha_before, ckb, t0)

    def _random_world_rate(self, seeds) -> float:
        """The verifier's random arm: fraction of world-episodes with any trigger (comparable with WS-FAM's q)."""
        from ..learn import RandomPolicy
        rows = []
        t, _ = self._tiled[(self.fresh.provenance["set_id"], self.E)]
        for s in seeds:
            ep = self.episode(Arm("random", self._rnd if hasattr(self, "_rnd") else RandomPolicy(self.cfg, 0),
                                  {s: {}}, tag="random"), s, t)
            rows.append(np.any(ep.world["disc_trigger"], axis=0).mean())
        return float(np.mean(rows))

    def _finish(self, claim, checks, gating, forced, scores, sha_before, ckb, t0) -> dict:
        sha_after = {s: sha256_bytes(b) for s, b in ckb.items()}
        unchanged = sha_before == sha_after
        if forced:
            verdict = forced
        elif not unchanged:
            verdict = "INVALID"
        elif any(checks[c]["status"] == "FAIL" for c in gating):
            verdict = "REJECTED"
        elif any(checks[c]["status"] in ("INCONCLUSIVE", "NOT_RUN", "NOT_TESTED") for c in gating):
            verdict = "INCONCLUSIVE"
        else:
            verdict = "VERIFIED"
        res = {"schema": VERIFICATION_SCHEMA, "protocol_sha256": LV.protocol_sha256(), "level": "D3",
               "family_mechanism_type": self.mtype,
               "claim": {"claim_id": claim.claim_id, "learner_id": claim.learner_id, "fingerprint": claim.fingerprint,
                         "candidate_arm": claim.candidate.name, "candidate_seeds": list(claim.candidate.seeds),
                         "candidate_kind": type(claim.candidate).__name__, "checkpoint": claim.checkpoint,
                         "architecture_commit": claim.architecture_commit, "notes": claim.notes},
               "world_sets": {"fresh": self.fresh.describe(), "test_novel": self.novel.describe(),
                              "role_twin": self.twin.describe()},
               "evaluation_seed_commitment": self.fresh.content_sha256(), "checks": checks, "gating_checks": gating,
               "verdict": verdict, "failed_checks": [c for c in gating if checks[c]["status"] == "FAIL"],
               "scores": scores, "episodes_per_world": {"candidate": self._E(claim.candidate)
                                                        if not isinstance(claim.candidate, DM.ControllerArm) else 1,
                                                        "controls": self.E},
               "isolation": {"checkpoint_sha256_before": sha_before, "checkpoint_sha256_after": sha_after,
                             "checkpoints_unchanged": unchanged, "update_calls": 0,
                             "knowledge_state_unchanged": self.knowledge.get(claim.candidate.name),
                             "learner_inputs": "env.observe only (v5 Observation on the object path)"},
               "wall_s": time.time() - t0}
        if self.out_dir is not None:
            from ..evalx.l2.isolation import write_private
            write_private(self.out_dir / f"{claim.claim_id}.json",
                          json.dumps(res, indent=1, sort_keys=True, default=_jd).encode(), self.learner_roots)
            res["evidence_path"] = str(self.out_dir / f"{claim.claim_id}.json")
        return res
