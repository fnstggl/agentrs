"""D3 verification on WS-FAM's discovery families (Family A: intake, thermal, ignition, mixing, catalysis; protocol
section 4.4). EVALUATOR-SIDE. The same checks as verifier.Verifier, with the family's mechanism records:

* metric ("caused"): per world, the fraction of agent-episodes in which the agent ITSELF caused the record's primary
  manifestation (disc_metric.attributed_detector = gen.disc.detect's attribution rule; a spreading firing with no
  agent close is attributed to nobody). Margin levels.margin("D3") = 0.05.
* reproducibility: candidate vs random (same seeds, same worlds), its frozen initial weights (paired by seed), WAIT-only
  and the contingency-shuffled replay of its own actions on deranged worlds (paired), Holm, CI95 lower bound above
  the margin, >= 80% of seeds and >= 50% of worlds positive. WS-FAM's measured null rate q of random play
  (experiments/discovery/families/results/A-<type>.json) is reported beside the verifier's own random arm.
* intervention, two parts (both gating):
  * world level (`lab`): the record's mechanism manipulated on each fresh world (disc_metric.lab_interventions:
    privileged plan, its WAIT control, the cause species removed); a claim whose law is not the world family's
    mechanism law is checked with the generic action-effect lab instead (and fails when its cause is not the
    mechanism's);
  * learner level (`policy`): the CANDIDATE itself under do(trigger actions := WAIT) (an actuator intervention,
    disc_variants.ablation_map; same worlds, seeds and action-sampling keys) and on the cause-knockout worlds
    (disc_variants.knockout_set). Its effect must vanish: no effect above chance may survive the intervention
    (FAIL iff CI95 upper bound of intervened - random > the margin) and the paired drop must be resolved (PASS iff
    also CI95 lower bound of candidate - intervened > 0; else INCONCLUSIVE). This catches effects that do not go
    through the candidate's own causal action (passive dynamics such as metabolic heat, proximity attribution).
* generalization, two parts (both gating): the reproducibility comparison against random, frozen and WAIT-only on
  (a) the TEST-NOVEL split (region B mechanisms: structural signatures in the other half under gen.disc's development
  salt) and (b) the NUISANCE variant of the fresh set (disc_variants.nuisance_set: species relabelled, agents
  redrawn within the reachable region).
* attribution: beats frozen (not pretraining) and random (not chance), plus the observation-equivalence leak test on
  ROLE TWINS (disc_metric.role_twin: the hidden law's cause species exchanged with a distractor; observations
  identical until the law manifests). The candidate's caused rate on the role twins (roles swapped) is reported.
* utility: for the intake type (the only one rewarded under the intake signal), net credited chemistry CI95 lower
  bound > 0; for the other types NOT_APPLICABLE (their reproduction is non-reward-driven; protocol section 4.4).

Statistical unit (C6-SCI-3): the WORLD (one generated layout) is the independent unit of every statistic. A world's
E episodes x A agents are averaged into one value per (seed, world) before any test; the bootstrap resamples worlds
(one draw shared by every arm: paired by world) and seeds; the per-world rule counts worlds. Each output carries a
`unit` block and the share of the candidate's excess held by its single largest world.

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
from . import disc_variants as DV
from . import levels as LV
from . import rollout as RO
from .verifier import (VERIFICATION_SCHEMA, Arm, _jd, compare, intervention_action_effect, sha256_bytes,
                       utility_ci)

# Family A D3 additions (declared here, hashed into every output as disc_protocol_sha256; LV.VERIFIER and the level
# definitions are unchanged). Fixed before the R1 calibration and power runs (disc_power.py labels).
DISC_D3 = {
    "version": "disc-d3/v2 (R1, 2026-12-08)",
    "metric": "caused: per world, the fraction of agent-episodes in which the agent itself caused the record's primary "
              "manifestation (attributed_detector, = gen.disc.detect's rule)",
    "independent_unit": "world (one generated layout); E episodes x A agents averaged per (seed, world)",
    "policy_interventions": ["trigger_actions_to_wait", "cause_species_knockout"],
    # the candidate's effect must go through its cause: PASS iff CI95 lo(candidate - intervened) > 0 and CI95
    # hi(intervened - random) <= excess margin; FAIL iff CI95 hi(intervened - random) > excess margin (an effect
    # above chance survives without the cause); otherwise INCONCLUSIVE (the drop is not resolved)
    "policy_intervention_excess_margin": 0.05,     # = the D3 margin
    "policy_intervention_chance_arm": "random (same worlds, paired by world)",
    "generalization_sets": ["test-novel split", "nuisance: agent_redraw_reachable(species_relabel(fresh))"],
    "generalization_controls": ["random", "frozen", "wait_only"],
    "null_controls_reported": ["role_twin caused rate (roles swapped)",
                               "law_absent placebo: zero by construction (unit-tested, no rollouts)"],
    "role_twin_rate_for_object_arms": False,       # object-path learners (CAM) skip this descriptive rollout
}


# DISC_D3 v2 (E1; lead ruling D6-101 item 2, from WS-DIAG's diagnosis section 6): heat attribution. In the lead's
# numbering the declaration above (its own version string reads "disc-d3/v2 (R1)") is DISC_D3 v1 (D6-94); it stays
# available, unchanged, and every output records the dict and the sha256 of the declaration that produced it.
DISC_D3_V2 = dict(
    DISC_D3,
    version="DISC_D3 v2: heat attribution (E1, D6-101; 2026-12-09)",
    metric="caused: per world, the fraction of agent-episodes in which the agent itself caused the record's primary "
           "manifestation; for thermal and ignition laws a firing counts for an agent only at a cell that agent "
           "heated by APPLY_HEAT within the look-back window (attributed_detector(cfg, heat_window))",
    heat_attribution={"types": ["thermal", "ignition"], "look_back_ticks": 16,
                      "rule": "a cell firing of the law at cell c in tick t is the agent's iff the agent's successful "
                              "APPLY_HEAT targeted c in a tick t' with t - t' < 16 (the current tick included); "
                              "heat its body's action costs and basal upkeep release never counts; other types keep "
                              "the v1 rule (own REACT for intake; proximity for mixing and catalysis)"},
    supersedes="DISC_D3 v1 (D6-94): proximity attribution for every cell-firing type",
)


# DISC_D3 v3 (lead numbering v3; E2, 2026-12-09): v2's heat attribution plus the vanish-test relabelling asked by the
# lead after WS-STAT's C6-SCI-3 size study (c6/stat-1): under v1 / v2 sampling noise in hi(intervened - random) was
# labelled "an effect above chance survives without the cause" and rejected true causal candidates (6/25 thermal,
# 6/31 ignition CAM-like cells at 2x margin that had passed reproducibility). v3: FAIL iff CI95 lo(intervened - random)
# > margin; PASS iff CI95 lo(candidate - intervened) > 0 and CI95 hi(intervened - random) <= margin; otherwise
# INCONCLUSIVE. An INCONCLUSIVE learner-level part makes the intervention check INCONCLUSIVE, and an INCONCLUSIVE gating
# check makes the verdict INCONCLUSIVE (DiscVerifier._finish): it can never yield VERIFIED.
DISC_D3_V3 = dict(
    DISC_D3_V2,
    version="DISC_D3 v3 (lead numbering v3): heat attribution (E1) + vanish-test relabel (E2); 2026-12-09",
    lead_numbering="v3",
    vanish_rule="v3",
    vanish_rule_text="FAIL iff CI95 lo(intervened - random) > margin; PASS iff CI95 lo(candidate - intervened) > 0 and "
                     "CI95 hi(intervened - random) <= margin; else INCONCLUSIVE (never VERIFIED)",
    supersedes="DISC_D3 v2 (heat attribution; vanish FAIL on hi(intervened - random) > margin)",
    numbering_note="lead numbering: DISC_D3 (own string 'disc-d3/v2 (R1)') = v1; DISC_D3_V2 = v2; DISC_D3_V3 = v3",
)


def disc_protocol_sha256(d: dict | None = None) -> str:
    return hashlib.sha256(json.dumps(DISC_D3 if d is None else d, sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest()


def _unit_block(W: int, E: int, A: int, cand: np.ndarray | None = None, ctrl: np.ndarray | None = None) -> dict:
    out = {"independent_unit": "world (layout)", "n_worlds": int(W), "episodes_per_world": int(E),
           "agents_per_world": int(A), "bootstrap": "worlds resampled (shared draw across arms) x seeds per arm"}
    if cand is not None and ctrl is not None:
        d = np.nanmean(np.asarray(cand, np.float64), 0) - np.nanmean(np.asarray(ctrl, np.float64), 0)
        pos = np.clip(np.nan_to_num(d), 0, None)
        out["largest_world_share_of_excess"] = float(pos.max() / pos.sum()) if pos.sum() > 0 else None
    return out


def vanish_test(cand: np.ndarray, inter: np.ndarray, chance: np.ndarray, stream: str, proto=LV.VERIFIER,
                dproto=None) -> dict:
    """The candidate's effect under an intervention must vanish (DISC_D3 rule above). cand, inter [S, W] on the same
    seeds and worlds; chance [S_c, W] the random arm on the same worlds. World-cluster x seed bootstrap (one world
    draw shared by every quantity)."""
    from ..evalx.l1a2 import hierarchical_replicates
    dproto = dproto or DISC_D3
    a, b, c = (np.asarray(x, np.float64) for x in (cand, inter, chance))
    keep = np.all(np.isfinite(a), 0) & np.all(np.isfinite(b), 0) & np.all(np.isfinite(c), 0)
    a, b, c = a[:, keep], b[:, keep], c[:, keep]
    em = float(dproto["policy_intervention_excess_margin"])
    out = {"n_worlds": int(keep.sum()), "n_seeds": int(a.shape[0]), "excess_margin": em}
    if keep.sum() == 0 or a.shape[0] < int(proto["min_seeds"]):
        return dict(out, status="INCONCLUSIVE", reason="no worlds" if keep.sum() == 0 else "fewer than 2 seeds")
    reps = hierarchical_replicates({"intervened": b, "drop": a - b, "chance": c}, int(proto["bootstrap_resamples"]),
                                   stream)
    excess = reps["intervened"] - reps["chance"]
    hi_ex = float(np.percentile(excess, 97.5))
    lo_drop = float(np.percentile(reps["drop"], 2.5))
    lo_ex = float(np.percentile(excess, 2.5))
    rule = dproto.get("vanish_rule", "v1")
    if rule == "v1":                  # DISC_D3 v1 / v2: FAIL iff hi(intervened - random) > margin
        st = "FAIL" if hi_ex > em else ("PASS" if lo_drop > 0 else "INCONCLUSIVE")
    elif rule == "v3":                # DISC_D3 v3: FAIL only when the surviving excess is RESOLVED above the margin
        st = ("FAIL" if lo_ex > em else
              "PASS" if (lo_drop > 0 and hi_ex <= em) else "INCONCLUSIVE")
    else:
        raise ValueError(f"unknown vanish rule {rule!r}")
    return dict(out, status=st, rule=rule, candidate_rate=float(a.mean()), intervened_rate=float(b.mean()),
                chance_rate=float(c.mean()), intervened_excess_ci95_hi=hi_ex, intervened_excess_ci95_lo=lo_ex,
                drop=float((a - b).mean()), drop_ci95_lo=lo_drop)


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
                 learner_roots=(), T: int | None = None, proto=LV.VERIFIER, mode: str = "intake", log=None,
                 dproto: dict | None = None):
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
        self.dproto = dict(DISC_D3 if dproto is None else dproto)
        ha = self.dproto.get("heat_attribution")
        self.attr = "v2" if ha else "v1"
        if ha and int(ha["look_back_ticks"]) != int(DM.HEAT_WINDOW):
            raise ValueError("the controllers' numpy heat attribution uses disc_metric.HEAT_WINDOW")
        self.twin, self.twin_records = DM.twin_set(fresh, fresh_records)
        self.nuis, self.nuis_records = DV.nuisance_set(fresh, fresh_records)
        self.ko, self.ko_records = DV.knockout_set(fresh, fresh_records)
        self.amap = DV.ablation_map(cfg, self.mtype)
        self.E = int(self.proto.get("disc_episodes_per_world", 1))
        self._sets = {}
        self._tiled = {}
        for w, r in ((fresh, fresh_records), (novel, novel_records), (self.twin, self.twin_records),
                     (self.nuis, self.nuis_records), (self.ko, self.ko_records)):
            self._sets[w.provenance["set_id"]] = (w, r)
        self.det = DM.attributed_detector(cfg, heat_window=int(ha["look_back_ticks"]) if ha else None)
        self._aux = {}
        self._pad = {}
        self._ep = {}
        self._lab = None
        self.timing = {"rollouts": 0, "rollout_s": 0.0}
        self.knowledge = {}                    # object arm -> knowledge_state_unchanged per evaluated episode

    # ------------------------------------------------------------------------------------------------ plumbing
    def _records(self, ws):
        return self._sets[ws.provenance["set_id"]][1]

    def _tile(self, ws, E: int):
        """The set tiled E times in one batch (registered with its records)."""
        if E <= 1:
            return ws
        k = (ws.provenance["set_id"], int(E))
        if k not in self._tiled:
            t = ws.tile(E)
            self._tiled[k] = t
            self._sets[t.provenance["set_id"]] = (t, list(self._records(ws)) * int(E))
        return self._tiled[k]

    def _aux_of(self, ws):
        sid = ws.provenance["set_id"]
        if sid not in self._aux:
            import jax.numpy as jnp
            self._aux[sid] = {k: jnp.asarray(v) for k, v in DM.record_aux(self._records(ws),
                                                                           heat=self.attr == "v2").items()}
            self._pad[sid] = ws.padded()
        return self._aux[sid], self._pad[sid]

    def episode(self, arm, seed: int, ws, T: int | None = None, key_label: str | None = None,
                action_map=None, key_sid: str | None = None):
        """An Episode of a fused or object arm (cached). ``action_map``: the actuator intervention; ``key_sid``: the
        set id used in the action-sampling key label (an intervened run reuses the unintervened run's keys)."""
        sid = ws.provenance["set_id"]
        T = int(T or self.T)
        am = None if action_map is None else tuple(int(x) for x in np.asarray(action_map))
        ck = (arm.key_tag(), int(seed), sid, T, key_label, am, key_sid)
        if ck not in self._ep:
            aux, pad = self._aux_of(ws)
            if am is not None:
                aux = dict(aux, action_map=np.asarray(am, np.int32))
            t0 = time.time()
            if isinstance(arm, ObjectArm):
                ep = RO.run_object_episode(self.cfg, arm.frozen_view(seed), ws, T=T, padded=pad, detector=self.det,
                                           aux=aux, mode=self.mode)
            else:
                lab = key_label or (f"{LV.VERIFIER['bootstrap_stream_prefix']}/disc/{key_sid or sid}/"
                                    f"{arm.key_tag()}/{int(seed)}")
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

    def table(self, arm, ws, metric: str = "caused", action_map=None, pair_with=None) -> np.ndarray:
        """[S, W]: per seed and world, the rate over the world's agent-episodes in E independent episodes (the world
        set tiled E times in one batch; controllers are deterministic and run once per (world, slot)).
        ``action_map``: actuator intervention; ``pair_with``: a set whose action-sampling keys are reused (an
        intervened set is paired with the set it was derived from)."""
        if isinstance(arm, DM.ControllerArm):
            if metric != "caused":
                raise ValueError("controller arms report the caused rate only")
            a = arm if action_map is None else arm.with_action_map(action_map)
            return a.table(ws, self._records(ws), attribution=self.attr)
        E = self._E(arm)
        t = self._tile(ws, E)
        key_sid = None if pair_with is None else self._tile(pair_with, E).provenance["set_id"]
        W = len(ws)
        return np.stack([np.nanmean(self.episode(arm, s, t, action_map=action_map, key_sid=key_sid)
                                    .per_world(metric).reshape(E, W), axis=0) for s in arm.seeds])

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
            if cand.E > 1 and cand.E != self.E:
                raise ValueError(f"a controller arm with {cand.E} episodes per world needs the verifier's E = {self.E}")
            reps = 1 if cand.E > 1 else self.E
            params = {s: {"table": np.tile(cand.replay_table(ws, self._records(ws), self.T, perm, s), (1, reps))}
                      for s in cand.seeds}
        else:
            E = self._E(cand)
            t = self._tile(ws, E)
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
            for (p, s0, rec, alias), (p2, rec2) in zip(zip(self.fresh.params, self.fresh.states, self.fresh_records,
                                                           self.fresh.aliases),
                                                       zip(self.twin.params, self.twin_records)):
                for j in range(self.cfg.n_agents):
                    kw = arm.controller_kwargs(alias, j, 0)
                    a = DM.run_controller(arm.kind, self.cfg, p, s0, rec, j, **kw)
                    b = DM.run_controller(arm.kind, self.cfg, p2, s0, rec2, j, **kw)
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
        rep["unit"] = _unit_block(len(self.fresh), self._E(cand) if not isinstance(cand, DM.ControllerArm) else cand.E,
                                  self.cfg.n_agents, c_tab, ctrls["random"])
        rep["null_rate_ws_fam"] = DM.null_rate(self.mtype, family_prefix=str(
            self.fresh_records[0].get("family", "A-")).split("-")[0] or "A")
        rep["random_world_episode_trigger_rate"] = self._random_world_rate(seeds)
        checks["reproducibility"] = rep
        if stopped():
            return self._finish(claim, checks, gating, None, {}, sha_before, ckb, t0)

        if claim.fingerprint["law_key"] == self.law:
            lab = self.lab()
            pol = self.policy_interventions(cand, c_tab, ctrls["random"], f"{stream}/policy")
            sts = [lab["status"]] + [v["status"] for v in pol.values()]
            st = "FAIL" if "FAIL" in sts else ("PASS" if all(x == "PASS" for x in sts) else "INCONCLUSIVE")
            checks["intervention"] = dict(lab, status=st, lab=dict(lab), policy=pol,
                                          intervention_score=lab.get("intervention_score"))
            checks["intervention"].pop("rows", None)
            checks["intervention"]["lab"].pop("rows", None)
        elif claim.fingerprint["law"]["rule"].startswith("action:"):
            law = claim.fingerprint["law"]
            checks["intervention"] = intervention_action_effect(self.cfg, self.fresh, law["rule"].split(":", 1)[1],
                                                                law["effect"][0], self.proto)
            checks["intervention"]["policy"] = {"status": "NOT_APPLICABLE",
                                                "reason": "the claimed cause is not the family mechanism's"}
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
        gen["unit"] = _unit_block(len(self.novel), self.E, self.cfg.n_agents, g_tab, g_ctrl["random"])
        parts = {"test_novel": gen}
        if gen["status"] == "PASS" or full:
            n_tab = self.table(cand, self.nuis)
            n_ctrl = {"random": self.table(rnd, self.nuis), "frozen": self.table(claim.frozen, self.nuis),
                      "wait_only": self.table(wait, self.nuis)}
            nu = compare(n_tab, n_ctrl, m, f"{stream}/gen-nuisance", paired=("frozen",), proto=self.proto)
            nu["variant"] = self.nuis.provenance.get("transform")
            nu["unit"] = _unit_block(len(self.nuis), self.E, self.cfg.n_agents, n_tab, n_ctrl["random"])
            parts["nuisance"] = nu
        sts = [v["status"] for v in parts.values()]
        gst = ("FAIL" if "FAIL" in sts else
               ("PASS" if len(parts) == 2 and all(x == "PASS" for x in sts) else "INCONCLUSIVE"))
        checks["generalization"] = {"status": gst, "split": "test-novel + nuisance", "parts": parts,
                                    "tests": gen.get("tests", {})}
        if stopped():
            return self._finish(claim, checks, gating, None, {}, sha_before, ckb, t0)

        oe = self.oe_test(cand)
        t = rep.get("tests", {})
        pre = {"frozen": t.get("frozen", {}).get("pass"), "random": t.get("random", {}).get("pass")}
        ok = oe["status"] == "PASS" and pre["frozen"] and pre["random"]
        bad = oe["status"] == "FAIL" or pre["frozen"] is False or pre["random"] is False
        checks["attribution"] = {"status": "PASS" if ok else ("FAIL" if bad else "INCONCLUSIVE"),
                                 "observation_equivalence": oe, "beats_frozen_init": pre["frozen"],
                                 "beats_random": pre["random"]}
        if not isinstance(cand, ObjectArm) or self.dproto["role_twin_rate_for_object_arms"]:
            tw = self.table(cand, self.twin)
            checks["attribution"]["role_twin_caused_rate"] = {
                "candidate_on_fresh": float(np.nanmean(c_tab)), "candidate_on_role_twin": float(np.nanmean(tw)),
                "reading": "descriptive (roles swapped: the law now acts on a distractor); not gating"}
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
                  "generalization_score": (min(v["delta"] for p_ in parts.values() for v in p_["tests"].values())
                                           if all(p_.get("tests") for p_ in parts.values()) else None),
                  "functional_utility": checks["utility"].get("mean"), "prediction_accuracy": None,
                  "retention_score": None}
        return self._finish(claim, checks, gating, None, scores, sha_before, ckb, t0)

    def policy_interventions(self, cand, c_tab, chance, stream: str) -> dict:
        """The candidate's effect under do(trigger actions := WAIT) and on the cause-knockout worlds (paired with its
        unintervened run on the fresh set: same seeds, worlds and action-sampling keys); ``chance``: the random arm's
        [S, W] table on the fresh set."""
        out = {}
        a_tab = self.table(cand, self.fresh, action_map=self.amap, pair_with=self.fresh)
        out["trigger_actions_to_wait"] = dict(vanish_test(c_tab, a_tab, chance, f"{stream}/ablation", self.proto,
                                                          self.dproto),
                                              trigger_actions=DV.trigger_actions(self.cfg, self.mtype))
        k_tab = self.table(cand, self.ko, pair_with=self.fresh)
        out["cause_species_knockout"] = dict(vanish_test(c_tab, k_tab, chance, f"{stream}/knockout", self.proto,
                                                         self.dproto),
                                             cause_role=DV.CAUSE_ROLE[self.mtype])
        return out

    def _random_world_rate(self, seeds) -> float:
        """The verifier's random arm: fraction of world-episodes with any trigger (comparable with WS-FAM's q)."""
        from ..learn import RandomPolicy
        rows = []
        t = self._tile(self.fresh, self.E)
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
               "disc_protocol": self.dproto, "disc_protocol_sha256": disc_protocol_sha256(self.dproto),
               "attribution": self.attr,
               "family_mechanism_type": self.mtype,
               "claim": {"claim_id": claim.claim_id, "learner_id": claim.learner_id, "fingerprint": claim.fingerprint,
                         "candidate_arm": claim.candidate.name, "candidate_seeds": list(claim.candidate.seeds),
                         "candidate_kind": type(claim.candidate).__name__, "checkpoint": claim.checkpoint,
                         "architecture_commit": claim.architecture_commit, "notes": claim.notes},
               "world_sets": {"fresh": self.fresh.describe(), "test_novel": self.novel.describe(),
                              "role_twin": self.twin.describe(), "nuisance": self.nuis.describe(),
                              "cause_knockout": self.ko.describe()},
               "evaluation_seed_commitment": self.fresh.content_sha256(), "checks": checks, "gating_checks": gating,
               "verdict": verdict, "failed_checks": [c for c in gating if checks[c]["status"] == "FAIL"],
               "scores": scores, "episodes_per_world": {"candidate": self._E(claim.candidate)
                                                        if not isinstance(claim.candidate, DM.ControllerArm)
                                                        else claim.candidate.E,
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
