"""Independent discovery verification (directive Part III section 9; docs/DISCOVERY_PROTOCOL.md sections 3-4).
EVALUATOR-SIDE. It runs FROZEN checkpoints on FRESH evaluator-controlled worlds and returns a verdict to its caller
(the evaluator); it never updates a learner, never calls an update function, never writes into a learner-readable
directory, and in strict-discovery mode its outcome is never handed to a learner (tests/test_discovery_isolation.py).

    V = Verifier(cfg, fresh_world_set, out_dir=..., registry=..., learner_roots=(run dirs,))
    res = V.verify_behavioural(BehaviouralClaim(...))      # D3 (and the behavioural half of D4 / D5)
    res = verify_predictive(...)                           # D1 / D2 through evalx.l2
    res = verify_composition(child_result, parents, ablations)   # D4
    res = verify_generative(creation_result, removal)            # D5

The checks (section 9), each PASS / FAIL / INCONCLUSIVE / NOT_TESTED / NOT_APPLICABLE, gating per levels.GATING_CHECKS:
* novelty: the claim's LAW key is not already verified for this learner (else verdict DUPLICATE);
* reproducibility: on the fresh set the candidate beats every chance control (random, its own frozen initial
  weights paired by seed, WAIT-only, the contingency-shuffled replay of its own actions on deranged worlds, and any
  declared extra control such as a shuffled-feedback twin) by the level's margin: hierarchical bootstrap over seeds
  x worlds (evalx.l1a2.hierarchical_replicates), one-sided p against the margin, Holm over the tests, CI95 lower bound
  above the margin, >= 80% of seeds positive against each control and >= 50% of worlds;
* intervention: the claimed CAUSE is manipulated by the evaluator on lab states of the fresh worlds (do(cause),
  do(null action), do(cause with a reactant unit removed)); the effect must follow the cause (rate >= 0.9) and not
  the null or the removed cause (rate <= 0.1);
* generalization: the reproducibility comparison against random, frozen and WAIT-only on a nuisance variant of the
  fresh worlds (species relabelled, agents re-placed with new headings);
* attribution: (a) beats its frozen initial weights (not pretraining) and random (not chance) - from
  reproducibility; (b) the OBSERVATION-EQUIVALENCE leak test: with the same action-sampling key, the policy is run on
  the fresh worlds and on their mu-twins (identical observations until a reaction or REACT shows the difference); any
  actor-tick whose whole observation history is identical in both but whose action differs is a use of hidden
  information (FAIL); fewer than oe_min_compared comparable actor-ticks is INCONCLUSIVE; (c) every checkpoint's sha256
  is unchanged after verification;
* utility: the candidate's own net utility (net credited chemistry per agent-episode) has a CI95 lower bound > 0;
* retention: when a later checkpoint (after subsequent unrelated learning) is supplied, the reproducibility test
  against random and frozen at that checkpoint (reported; not gating at D3);
* composition: D4 only (verify_composition).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from .. import schema
from ..evalx.l1a2 import hierarchical_replicates, holm
from . import levels as LV
from . import rollout as RO
from . import worlds as WD

VERIFICATION_SCHEMA = "crucible6/discovery-verification/v1"
STATUSES = ("PASS", "FAIL", "INCONCLUSIVE", "NOT_TESTED", "NOT_APPLICABLE", "NOT_RUN")


@dataclasses.dataclass
class Arm:
    """One policy evaluated per seed: params[seed] is a read-only pytree (frozen checkpoint)."""
    name: str
    policy: object
    params: dict
    tag: str = ""                        # cache / key-stream identity (shared controls share a tag)
    checkpoint_sha256: dict = dataclasses.field(default_factory=dict)
    checkpoint_bytes: dict = dataclasses.field(default_factory=dict)   # seed -> bytes (hash re-checked after)

    @property
    def seeds(self) -> list:
        return sorted(self.params)

    def key_tag(self) -> str:
        return self.tag or self.name


@dataclasses.dataclass
class BehaviouralClaim:
    claim_id: str
    learner_id: str
    fingerprint: dict
    candidate: Arm
    frozen: Arm
    level: str = "D3"
    extra_controls: dict = dataclasses.field(default_factory=dict)
    later: Arm | None = None
    architecture_commit: str = "unknown"
    checkpoint: dict | None = None
    candidate_id: str | None = None
    notes: str = ""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _per_seed_rule(cand: np.ndarray, ctrl: np.ndarray, paired: bool, frac: float) -> dict:
    cm = cand.mean(axis=1)
    if paired and ctrl.shape[0] == cand.shape[0]:
        d = cm - ctrl.mean(axis=1)
    else:
        paired = False
        d = cm - ctrl.mean()
    need = int(math.ceil(frac * cand.shape[0]))
    n_pos = int(np.sum(d > 0))
    return {"per_seed_delta": [float(x) for x in d], "paired_by_seed": paired, "positive_seeds": n_pos,
            "required": need, "pass": bool(n_pos >= need)}


def compare(cand: np.ndarray, controls: dict, margin: float, stream: str, paired=(), proto=LV.VERIFIER,
            ties: str = "not_ahead") -> dict:
    """Candidate [S, W] against each control [S_c, W] (same world order): delta, CI95, one-sided p against the margin,
    Holm, per-seed and per-world rules. Worlds NaN in any arm are dropped for every arm (count reported).
    ``ties``: how the per-world rule treats a world where the candidate's and the control's means are equal:
    "not_ahead" (the D3 rule: the world counts against the candidate) or "exclude" (the sign-test convention, declared
    for bounded per-world predictive metrics whose controls can sit at the ceiling: the fraction is taken over the
    worlds that are not tied; 0 if every world is tied)."""
    tab = {"candidate": np.asarray(cand, np.float64)}
    tab.update({k: np.asarray(v, np.float64) for k, v in controls.items()})
    W = {v.shape[1] for v in tab.values()}
    if len(W) != 1:
        raise ValueError(f"arms disagree on the number of worlds: {sorted(W)}")
    keep = np.ones(W.pop(), bool)
    for v in tab.values():
        keep &= np.all(np.isfinite(v), axis=0)
    tab = {k: v[:, keep] for k, v in tab.items()}
    n = int(proto["bootstrap_resamples"])
    out = {"margin": float(margin), "dropped_worlds": int((~keep).sum()), "n_worlds": int(keep.sum()),
           "n_seeds": int(tab["candidate"].shape[0]), "tests": {}}
    if out["n_worlds"] == 0 or out["n_seeds"] < int(proto["min_seeds"]):
        out["status"] = "INCONCLUSIVE"
        out["reason"] = "no worlds" if out["n_worlds"] == 0 else f"fewer than {proto['min_seeds']} learner seeds"
        return out
    reps = hierarchical_replicates(tab, n, stream)
    pv = {}
    for c in controls:
        d = reps["candidate"] - reps[c]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = float((1 + np.sum(d - margin <= 0)) / (n + 1))
        pv[c] = p
        a, b = tab["candidate"], tab[c]
        wd = a.mean(0) - b.mean(0)
        out["tests"][c] = {"candidate_mean": float(a.mean()), "control_mean": float(b.mean()),
                           "delta": float(a.mean() - b.mean()), "ci95": [float(lo), float(hi)],
                           "ci95_lo_minus_margin": float(lo - margin), "p_one_sided": p,
                           "per_seed": _per_seed_rule(a, b, c in paired, proto["min_positive_seed_fraction"]),
                           "world_positive_fraction": (float(np.mean(wd > 0)) if ties == "not_ahead" else
                                                       float(np.sum(wd > 0) / max(np.sum(wd != 0), 1))),
                           "worlds_tied": int(np.sum(wd == 0)), "world_rule_ties": ties}
    adj = holm(pv, float(proto["alpha"]))
    for c, t in out["tests"].items():
        t["p_holm"], rej = adj[c]
        t["pass"] = bool(rej and t["ci95_lo_minus_margin"] > 0 and t["per_seed"]["pass"]
                         and t["world_positive_fraction"] >= proto["min_positive_world_fraction"])
    out["status"] = "PASS" if all(t["pass"] for t in out["tests"].values()) else "FAIL"
    return out


def utility_ci(cand: np.ndarray, stream: str, proto=LV.VERIFIER) -> dict:
    tab = {"candidate": np.asarray(cand, np.float64)}
    keep = np.all(np.isfinite(tab["candidate"]), axis=0)
    tab = {"candidate": tab["candidate"][:, keep]}
    if keep.sum() == 0:
        return {"status": "INCONCLUSIVE", "reason": "no worlds"}
    reps = hierarchical_replicates(tab, int(proto["bootstrap_resamples"]), stream)["candidate"]
    lo, hi = np.percentile(reps, [2.5, 97.5])
    m = float(tab["candidate"].mean())
    return {"mean": m, "ci95": [float(lo), float(hi)], "status": "PASS" if lo > 0 else "FAIL"}


# ===================================================================================================== interventions
def _lab_state(cfg, s0: dict, carry: np.ndarray) -> dict:
    s = {k: np.array(v, copy=True) for k, v in s0.items()}
    s["agent_alive"][:] = 0
    s["agent_alive"][0] = 1
    s["agent_energy"][0] = int(cfg.agent_energy_init)
    s["agent_carry"][0] = np.asarray(carry, s["agent_carry"].dtype)
    return s


def _step_one(cfg, p, s, a0: int):
    from .. import ref
    acts = np.full(cfg.n_agents, schema.A_WAIT, np.int32)
    acts[0] = int(a0)
    s1, _ = ref.step(cfg, p, s, acts)
    return s1


def intervention_agent_react(cfg, ws, proto=LV.VERIFIER, max_per_world: int = 2) -> dict:
    """The claimed cause of an agent-REACT acquisition (carrying a reaction's full reactant set, and its catalyst,
    then REACT) manipulated on lab states built from each fresh world's initial state: agent 0 alone, full energy.
    do(cause): carry exactly the set and REACT; do(null): the same carry, WAIT; do(absent): one reactant unit removed,
    REACT. Effect = positive credited chemistry from that reaction (env.signals.intake_energy, attributed by
    evalx.l1a2.react_attribution)."""
    from ..env.signals import intake_energy
    from ..evalx.l1a2 import react_attribution
    react = schema.a_react(cfg)
    K = cfg.chemistry.n_species
    rows = []
    for b, (p, s0) in enumerate(zip(ws.params, ws.states)):
        reac = np.asarray(p["rx_reactants"]).astype(np.int64)
        cat = np.asarray(p["rx_catalyst"]).astype(np.int64)
        de = np.asarray(p["rx_delta_e"]).astype(np.int64)
        n = 0
        for r in np.argsort(-de):
            if n >= max_per_world or de[r] <= 0:
                break
            carry = reac[r].copy()
            if cat[r] >= 0:
                carry[cat[r]] = max(carry[cat[r]], 1)
            if carry.sum() > cfg.carry_cap:
                continue
            s = _lab_state(cfg, s0, carry)
            att = react_attribution(np, cfg, {k: np.asarray(v)[None] for k, v in p.items()},
                                    {k: np.asarray(v)[None] for k, v in s.items()}, np.asarray([[react] + [0] * (cfg.n_agents - 1)]))
            if int(att["r_star"][0, 0]) != int(r):
                continue                                   # another reaction pre-empts this carry (not this cause)
            out = {"world": ws.aliases[b], "law": "agent_react"}
            s1 = _step_one(cfg, p, s, react)
            out["cause"] = int(intake_energy(np, cfg, s, s1)[0]) > 0
            s1 = _step_one(cfg, p, s, schema.A_WAIT)
            out["null"] = int(intake_energy(np, cfg, s, s1)[0]) > 0
            k = int(np.flatnonzero(reac[r] > 0)[0])
            c2 = carry.copy()
            c2[k] -= 1
            s2 = _lab_state(cfg, s0, c2)
            att2 = react_attribution(np, cfg, {kk: np.asarray(v)[None] for kk, v in p.items()},
                                     {kk: np.asarray(v)[None] for kk, v in s2.items()},
                                     np.asarray([[react] + [0] * (cfg.n_agents - 1)]))
            out["absent"] = int(att2["r_star"][0, 0]) == int(r)
            rows.append(out)
            n += 1
    return _intervention_summary(rows, proto)


def _intervention_summary(rows, proto) -> dict:
    n = len(rows)
    if n < int(proto["intervention_min_forks"]):
        return {"status": "INCONCLUSIVE", "n_forks": n, "reason": "too few lab forks", "rows": rows}
    rc = float(np.mean([r["cause"] for r in rows]))
    rn = float(np.mean([r["null"] for r in rows]))
    ra = float(np.mean([r["absent"] for r in rows]))
    ok = rc >= proto["intervention_min_effect_rate"] and max(rn, ra) <= proto["intervention_max_null_rate"]
    return {"status": "PASS" if ok else "FAIL", "n_forks": n, "effect_rate_do_cause": rc, "effect_rate_do_null": rn,
            "effect_rate_cause_removed": ra, "intervention_score": rc - max(rn, ra), "rows": rows[:16]}


def _rep_action(cfg, cls: str, s: dict) -> int:
    K = cfg.chemistry.n_species
    if cls == "WAIT":
        return schema.A_WAIT
    if cls == "MOVE":
        return schema.A_MOVE
    if cls == "TURN":
        return schema.A_TURN_L
    if cls == "REACT":
        return schema.a_react(cfg)
    if cls == "APPLY_HEAT":
        return schema.a_heat(cfg)
    y, x = (int(v) for v in s["agent_pos"][0])
    dy, dx = schema.DIRS[int(s["agent_dir"][0])]
    yy, xx = y + dy, x + dx
    if cls == "GRASP":
        if 0 <= yy < cfg.height and 0 <= xx < cfg.width and np.asarray(s["cell_matter"])[yy, xx].sum() > 0:
            return schema.a_grasp(cfg, int(np.argmax(np.asarray(s["cell_matter"])[yy, xx])))
        return schema.a_grasp(cfg, 0)
    if cls == "RELEASE":
        c = np.asarray(s["agent_carry"])[0]
        return schema.a_release(cfg, int(np.argmax(c)) if c.sum() else 0)
    raise ValueError(cls)


def intervention_action_effect(cfg, ws, action_cls: str, effect: str, proto=LV.VERIFIER) -> dict:
    """Generic claimed cause 'action class -> effect' on lab states (each fresh world's initial state, agent 0 alone
    with one unit of the most abundant species carried): do(action) vs do(WAIT); 'absent' = do(WAIT) as well."""
    from ..env.signals import intake_energy
    rows = []
    for b, (p, s0) in enumerate(zip(ws.params, ws.states)):
        carry = np.zeros(cfg.chemistry.n_species, np.int64)
        carry[int(np.argmax(np.asarray(s0["cell_matter"]).sum((0, 1))))] = 1
        s = _lab_state(cfg, s0, carry)

        def eff(s1):
            if effect == "agent_energy:+":
                return int(intake_energy(np, cfg, s, s1)[0]) > 0
            if effect == "agent_carry:+":
                return int(np.asarray(s1["agent_carry"])[0].sum()) > int(np.asarray(s["agent_carry"])[0].sum())
            if effect == "agent_carry:-":
                return int(np.asarray(s1["agent_carry"])[0].sum()) < int(np.asarray(s["agent_carry"])[0].sum())
            if effect == "position":
                return bool(np.any(np.asarray(s1["agent_pos"])[0] != np.asarray(s["agent_pos"])[0]))
            if effect == "success":
                return int(np.asarray(s1["agent_last_ok"])[0]) > 0
            raise ValueError(f"no lab measurement for effect {effect!r}")
        e1 = eff(_step_one(cfg, p, s, _rep_action(cfg, action_cls, s)))
        e0 = eff(_step_one(cfg, p, s, schema.A_WAIT)) if action_cls != "WAIT" else False
        rows.append({"world": ws.aliases[b], "cause": e1, "null": e0, "absent": e0})
    return _intervention_summary(rows, proto)


# ===================================================================================================== verifier
class Verifier:
    def __init__(self, cfg, fresh: WD.WorldSet, out_dir=None, registry=None, learner_roots=(),
                 strict_discovery: bool = True, T: int | None = None, log=None, proto=LV.VERIFIER):
        self.cfg, self.fresh, self.proto = cfg, fresh, dict(proto)
        self.T = int(T or cfg.horizon)
        self.registry, self.learner_roots, self.strict = registry, tuple(learner_roots), bool(strict_discovery)
        self.log = log or (lambda *a: None)
        self.out_dir = None
        if out_dir is not None:
            from ..evalx.l2.isolation import private_dir
            self.out_dir = private_dir(out_dir, self.learner_roots)
        self.variant = WD.variant_set(WD.variant_set(fresh, "species_relabel", 0), "agent_redraw", 0)
        self.twin = WD.variant_set(fresh, "mu_twin", 0)
        self._pad = {}
        self._cache = {}
        self.timing = {"rollouts": 0, "rollout_s": 0.0}

    def _padded(self, ws):
        sid = ws.provenance["set_id"]
        if sid not in self._pad:
            self._pad[sid] = ws.padded()
        return self._pad[sid]

    def episode(self, arm: Arm, seed: int, ws, T: int | None = None, key_label: str | None = None):
        sid = ws.provenance["set_id"]
        T = int(T or self.T)
        ck = (arm.key_tag(), int(seed), sid, T, key_label)
        if ck not in self._cache:
            lab = key_label or f"{LV.VERIFIER['bootstrap_stream_prefix']}/{sid}/{arm.key_tag()}/{int(seed)}/0"
            t0 = time.time()
            self._cache[ck] = RO.run_episode(self.cfg, arm.policy, arm.params[seed], ws, RO.policy_key(lab), T=T,
                                             padded=self._padded(ws))
            self.timing["rollouts"] += 1
            self.timing["rollout_s"] += time.time() - t0
            ep = self._cache[ck]
            if ep.checks.get("credit_mismatch", 0) or ep.checks.get("ok_mismatch", 0):
                raise RuntimeError(f"attribution check failed for {arm.name} seed {seed}: {ep.checks}")
        return self._cache[ck]

    def table(self, arm: Arm, ws, metric: str = "net_chem") -> np.ndarray:
        return np.stack([self.episode(arm, s, ws).per_world(metric) for s in arm.seeds])

    def replay_arm(self, cand: Arm, ws) -> Arm:
        """Contingency-shuffled replay: each seed's recorded actions on ws, replayed open-loop on deranged worlds."""
        from .reference_policies import Replay, derangement, replay_table
        sid = ws.provenance["set_id"]
        perm = derangement(len(ws), int.from_bytes(hashlib.sha256(f"{sid}/derangement".encode()).digest()[:4], "little"))
        params = {s: {"table": replay_table(self.episode(cand, s, ws).rec["actions"], perm)} for s in cand.seeds}
        return Arm("contingency_shuffled_replay", Replay(self.cfg, 0), params, tag=f"replay/{cand.key_tag()}")

    def oe_test(self, arm: Arm) -> dict:
        T = int(self.proto["oe_ticks"])
        compared = diverged = 0
        per_seed = {}
        for s in arm.seeds:
            lab = f"{LV.VERIFIER['bootstrap_stream_prefix']}/oe/{self.fresh.provenance['set_id']}/{arm.key_tag()}/{s}"
            e1 = self.episode(arm, s, self.fresh, T=T, key_label=lab)
            e2 = self.episode(arm, s, self.twin, T=T, key_label=lab)
            same = np.all(e1.rec["obs_proj"] == e2.rec["obs_proj"], axis=-1)
            hist = np.cumprod(same, axis=0).astype(bool) & e1.rec["valid"].astype(bool)
            diff = hist & (e1.rec["actions"] != e2.rec["actions"])
            per_seed[int(s)] = {"compared": int(hist.sum()), "diverged": int(diff.sum())}
            compared += int(hist.sum())
            diverged += int(diff.sum())
        if diverged > int(self.proto["oe_max_diverged"]):
            st = "FAIL"
        elif compared < int(self.proto["oe_min_compared"]):
            st = "INCONCLUSIVE"
        else:
            st = "PASS"
        return {"status": st, "compared_actor_ticks": compared, "diverged_actor_ticks": diverged, "per_seed": per_seed,
                "ticks": T, "twin": self.twin.provenance["kind"]}

    # ------------------------------------------------------------------------------------------------ D3
    def verify_behavioural(self, claim: BehaviouralClaim, full: bool = True) -> dict:
        t_start = time.time()
        level = claim.level
        if level not in ("D3", "D4", "D5"):
            raise ValueError("verify_behavioural covers D3 and the behavioural half of D4 / D5")
        m = LV.margin(level)
        mk = LV.LEVELS[level].get("metric_key", "net_positive")
        uk = LV.LEVELS[level].get("utility_metric_key", "net_chem")
        stream = f"{LV.VERIFIER['bootstrap_stream_prefix']}/{self.fresh.provenance['set_id']}/{claim.claim_id}"
        gating = LV.GATING_CHECKS[level]
        checks = {c: {"status": "NOT_RUN"} for c in LV.CHECKS}
        checks["composition"] = {"status": "NOT_APPLICABLE" if level == "D3" else "NOT_RUN"}
        sha_before = {s: sha256_bytes(b) for s, b in claim.candidate.checkpoint_bytes.items()}

        def stop():
            return not full and any(checks[c]["status"] in ("FAIL", "INCONCLUSIVE") for c in gating)

        # novelty -------------------------------------------------------------------------------------------
        if self.registry is not None:
            known = self.registry.verified_law_keys(claim.learner_id)
            dup = known.get(claim.fingerprint["law_key"])
            checks["novelty"] = {"status": "FAIL" if dup else "PASS", "duplicate_of": dup,
                                 "registry_size": len(known)}
        else:
            checks["novelty"] = {"status": "NOT_TESTED", "reason": "no registry supplied"}
        if checks["novelty"]["status"] == "FAIL":
            return self._finish(claim, checks, "DUPLICATE", {}, sha_before, t_start)

        # reproducibility (fresh worlds, chance controls) -----------------------------------------------------
        from ..evalx.l1a2_policies import WaitOnly
        from ..learn import RandomPolicy
        rnd = Arm("random", RandomPolicy(self.cfg, 0), {s: {} for s in claim.candidate.seeds}, tag="random")
        wait = Arm("wait_only", WaitOnly(self.cfg, 0), {0: {}}, tag="wait_only")
        self._shared = getattr(self, "_shared", {})
        rnd.policy = self._shared.setdefault("random", rnd.policy)
        wait.policy = self._shared.setdefault("wait_only", wait.policy)
        cand = self.table(claim.candidate, self.fresh, mk)
        ctrls = {"random": self.table(rnd, self.fresh, mk), "frozen": self.table(claim.frozen, self.fresh, mk),
                 "wait_only": self.table(wait, self.fresh, mk)}
        rep = self.replay_arm(claim.candidate, self.fresh)
        ctrls["contingency_shuffled_replay"] = self.table(rep, self.fresh, mk)
        for name, arm in claim.extra_controls.items():
            ctrls[name] = self.table(arm, self.fresh, mk)
        repro = compare(cand, ctrls, m, f"{stream}/repro", paired=("frozen", "contingency_shuffled_replay"),
                        proto=self.proto)
        repro["metric"] = mk
        effects = claim.fingerprint["law"]["effect"]
        if effects != LV.LEVELS[level].get("metric_effect", ["agent_energy:+"]):
            repro = dict(repro, status="INCONCLUSIVE",
                         reason=f"no behavioural reproduction metric is declared for the effect {effects} "
                                f"(the declared metric measures {LV.LEVELS[level].get('metric_effect')})")
        checks["reproducibility"] = repro
        if stop():
            return self._finish(claim, checks, None, {}, sha_before, t_start)

        # intervention (claimed cause) -----------------------------------------------------------------------
        law = claim.fingerprint["law"]
        if law["rule"] == "agent_react":
            checks["intervention"] = intervention_agent_react(self.cfg, self.fresh, self.proto)
        elif law["rule"].startswith("action:"):
            checks["intervention"] = intervention_action_effect(self.cfg, self.fresh, law["rule"].split(":", 1)[1],
                                                                law["effect"][0], self.proto)
        else:
            checks["intervention"] = {"status": "NOT_TESTED", "reason": f"no lab intervention for rule {law['rule']}"}
        if stop():
            return self._finish(claim, checks, None, {}, sha_before, t_start)

        # generalization (nuisance variant) ------------------------------------------------------------------
        gcand = self.table(claim.candidate, self.variant, mk)
        gctrl = {"random": self.table(rnd, self.variant, mk), "frozen": self.table(claim.frozen, self.variant, mk),
                 "wait_only": self.table(wait, self.variant, mk)}
        gen = compare(gcand, gctrl, m, f"{stream}/gen", paired=("frozen",), proto=self.proto)
        gen["variant"] = self.variant.provenance["kind"]
        checks["generalization"] = gen
        if stop():
            return self._finish(claim, checks, None, {}, sha_before, t_start)

        # attribution ------------------------------------------------------------------------------------------
        oe = self.oe_test(claim.candidate)
        t = repro.get("tests", {})
        pre = {"frozen": t.get("frozen", {}).get("pass"), "random": t.get("random", {}).get("pass")}
        att_ok = oe["status"] == "PASS" and pre["frozen"] and pre["random"]
        st = "PASS" if att_ok else ("INCONCLUSIVE" if oe["status"] == "INCONCLUSIVE" and pre["frozen"] and pre["random"]
                                    else "FAIL")
        checks["attribution"] = {"status": st, "observation_equivalence": oe, "beats_frozen_init": pre["frozen"],
                                 "beats_random": pre["random"]}
        if stop():
            return self._finish(claim, checks, None, {}, sha_before, t_start)

        # utility ------------------------------------------------------------------------------------------------
        checks["utility"] = utility_ci(self.table(claim.candidate, self.fresh, uk), f"{stream}/utility", self.proto)
        checks["utility"]["metric"] = uk

        # retention (reported) -----------------------------------------------------------------------------------
        if claim.later is not None:
            lt = self.table(claim.later, self.fresh, mk)
            ret = compare(lt, {"random": ctrls["random"], "frozen": ctrls["frozen"]}, m, f"{stream}/retention",
                          paired=("frozen",), proto=self.proto)
            ret["retention_ratio"] = float(np.nanmean(lt) / np.nanmean(cand)) if np.nanmean(cand) else None
            checks["retention"] = ret
        else:
            checks["retention"] = {"status": "NOT_TESTED", "reason": "no later checkpoint after subsequent learning"}

        scores = {"intervention_score": checks["intervention"].get("intervention_score"),
                  "generalization_score": (min(v["delta"] for v in gen["tests"].values()) if gen.get("tests")
                                           else None),
                  "functional_utility": checks["utility"].get("mean"),
                  "retention_score": checks["retention"].get("retention_ratio"), "prediction_accuracy": None}
        return self._finish(claim, checks, None, scores, sha_before, t_start)

    def _finish(self, claim, checks, forced, scores, sha_before, t_start) -> dict:
        gating = LV.GATING_CHECKS[claim.level]
        sha_after = {s: sha256_bytes(b) for s, b in claim.candidate.checkpoint_bytes.items()}
        unchanged = sha_before == sha_after
        if claim.candidate.checkpoint_sha256:
            unchanged = unchanged and all(claim.candidate.checkpoint_sha256.get(s) == h for s, h in sha_after.items())
        if forced:
            verdict = forced
        elif not unchanged:
            verdict = "INVALID"
        elif any(checks[c]["status"] == "FAIL" for c in gating):
            verdict = "REJECTED"
        elif any(checks[c]["status"] in ("INCONCLUSIVE", "NOT_RUN") for c in gating):
            verdict = "INCONCLUSIVE"
        else:
            verdict = "VERIFIED"
        res = {"schema": VERIFICATION_SCHEMA, "protocol_sha256": LV.protocol_sha256(), "level": claim.level,
               "claim": {"claim_id": claim.claim_id, "learner_id": claim.learner_id, "candidate_id": claim.candidate_id,
                         "fingerprint": claim.fingerprint, "candidate_arm": claim.candidate.name,
                         "candidate_seeds": claim.candidate.seeds, "frozen_arm": claim.frozen.name,
                         "extra_controls": sorted(claim.extra_controls), "checkpoint": claim.checkpoint,
                         "architecture_commit": claim.architecture_commit, "notes": claim.notes},
               "world_sets": {"fresh": self.fresh.describe(), "variant": self.variant.describe(),
                              "twin": self.twin.describe()},
               "evaluation_seed_commitment": self.fresh.content_sha256(),
               "checks": checks, "gating_checks": list(gating), "verdict": verdict,
               "failed_checks": [c for c in gating if checks[c]["status"] == "FAIL"],
               "scores": scores,
               "isolation": {"checkpoint_sha256_before": sha_before, "checkpoint_sha256_after": sha_after,
                             "checkpoints_unchanged": unchanged, "update_calls": 0,
                             "strict_discovery": self.strict, "learner_inputs": "env.observe only"},
               "wall_s": time.time() - t_start}
        if self.out_dir is not None:
            from ..evalx.l2.isolation import write_private
            write_private(self.out_dir / f"{claim.claim_id}.json",
                          json.dumps(res, indent=1, sort_keys=True, default=_jd).encode(), self.learner_roots)
            res["evidence_path"] = str(self.out_dir / f"{claim.claim_id}.json")
        return res


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))


# ===================================================================================================== D4 / D5
def verify_composition(child: dict, parent_ids: list, registry, ablations: list, proto=LV.VERIFIER) -> dict:
    """D4. `child`: a verify_behavioural result at level D4 (its own fingerprint); `parent_ids`: >= 2 verified
    discovery ids; `ablations`: per parent {"parent_id", "ablated": compare-result of child-on-full vs child-on-ablated
    (delta = full - ablated, margin), "control": the same for an unrelated-mechanism ablation}. PASS iff the child's
    behavioural checks pass, every parent is verified, no parent shares the child's law key, and for every parent the
    ablation test passes while its control ablation does not."""
    verified = {r["discovery_id"]: r for r in registry.verified()}
    out = {"parents": list(parent_ids), "per_parent": {}}
    reasons = []
    if len(parent_ids) < 2:
        reasons.append("fewer than two parents")
    for pid in parent_ids:
        if pid not in verified:
            reasons.append(f"parent {pid} not verified")
        elif verified[pid]["mechanism_fingerprint"] == child["claim"]["fingerprint"]["law_key"]:
            reasons.append(f"child has the same law as parent {pid}")
    by_parent = {a["parent_id"]: a for a in ablations}
    for pid in parent_ids:
        a = by_parent.get(pid)
        if a is None:
            reasons.append(f"no ablation evidence for parent {pid}")
            continue
        ok = a["ablated"]["status"] == "PASS" and a["control"]["status"] != "PASS"
        out["per_parent"][pid] = {"ablation": a["ablated"]["status"], "control_ablation": a["control"]["status"],
                                  "evidence_kind": a.get("kind", "ablation"), "pass": ok}
        if not ok:
            reasons.append(f"ablation evidence for {pid} does not support the dependency")
    out["status"] = "PASS" if not reasons else "FAIL"
    out["reasons"] = reasons
    res = json.loads(json.dumps(child, default=_jd))
    res["checks"]["composition"] = out
    gating = LV.GATING_CHECKS["D4"]
    if any(res["checks"][c]["status"] == "FAIL" for c in gating):
        res["verdict"] = "REJECTED"
    elif any(res["checks"][c]["status"] in ("INCONCLUSIVE", "NOT_RUN") for c in gating):
        res["verdict"] = "INCONCLUSIVE"
    else:
        res["verdict"] = "VERIFIED"
    res["failed_checks"] = [c for c in gating if res["checks"][c]["status"] == "FAIL"]
    res["level"] = "D4"
    return res


def verify_generative(creation: dict | None, removal: dict | None) -> dict:
    """D5. `creation`: a verify_behavioural result for the artifact-creating behaviour; `removal`: a compare-result
    of (with artifact) vs (artifact removed by the evaluator) on fresh forks, for the creator or another learner.
    With either missing the verdict is NOT_TESTABLE (today's families have no calibrated artifact family)."""
    if creation is None or removal is None:
        return {"level": "D5", "verdict": "NOT_TESTABLE",
                "reason": "no artifact-creation verification and artifact-removal evidence",
                "checks": {c: {"status": "NOT_TESTED"} for c in LV.CHECKS}}
    res = json.loads(json.dumps(creation, default=_jd))
    res["level"] = "D5"
    res["checks"]["composition"] = {"status": removal["status"], "artifact_removal": removal}
    gating = LV.GATING_CHECKS["D5"]
    if any(res["checks"][c]["status"] == "FAIL" for c in gating):
        res["verdict"] = "REJECTED"
    elif any(res["checks"][c]["status"] in ("INCONCLUSIVE", "NOT_RUN") for c in gating):
        res["verdict"] = "INCONCLUSIVE"
    else:
        res["verdict"] = "VERIFIED"
    return res


def ablation_compare(verifier: Verifier, arm: Arm, full_ws, ablated_ws, margin: float, stream: str,
                     metric: str = "net_positive") -> dict:
    """Matched comparison: the same arm on full_ws vs ablated_ws (same worlds, one mechanism removed); a dependency is
    supported when (full - ablated) exceeds the margin (bootstrap; reproducibility rules)."""
    full = verifier.table(arm, full_ws, metric)
    abl = verifier.table(arm, ablated_ws, metric)
    return compare(full, {"ablated": abl}, margin, stream, paired=("ablated",), proto=verifier.proto)


# ===================================================================================================== D1 / D2
@dataclasses.dataclass
class PredictiveClaim:
    """A D1 / D2 claim for a learner with a prediction capability. Predictors follow evalx.l2's interface
    (``predict(LearnerQueryBatch) -> probs``, ``covers(cells)``); per-seed dicts seed -> predictor."""
    claim_id: str
    learner_id: str
    fingerprint: dict
    candidate: dict
    frozen: dict
    level: str = "D1"
    baselines: dict = dataclasses.field(default_factory=dict)        # name -> deterministic predictor (one row)
    learned_controls: dict = dataclasses.field(default_factory=dict)  # name -> {seed: predictor} (e.g. shuffled)
    checkpoint_bytes: dict = dataclasses.field(default_factory=dict)
    notes: str = ""


class PlanBlind:
    """The plan-blind reading of a predictor: the same model queried with every planned action replaced by WAIT (an
    evaluator-side ablation of the intervention input; D2 control)."""
    def __init__(self, base):
        self.base = base
        self.name = f"plan_blind({getattr(base, 'name', 'candidate')})"

    def covers(self, cells) -> bool:
        return self.base.covers(cells)

    def predict(self, batch):
        b2 = dataclasses.replace(batch, plan=np.full_like(np.asarray(batch.plan), schema.A_WAIT))
        return self.base.predict(b2)


def _ctx_predict(pr, batch, wq, truth, chunk, slots, ci, cj, ch):
    """Call a predictor inside an evaluator frame holding one world's hidden answers (the same local names as
    evalx.l2.scoring.score_world): an observation-only predictor cannot depend on them."""
    return np.asarray(pr.predict(batch))


def oe_predictor_test(cfg, wqs: list, pr, max_batches: int = 4, batch_size: int = 32) -> dict:
    """Observation-equivalence test for predictors: the same LearnerQueryBatch is answered in two evaluator contexts
    that differ only in the hidden world (the true program's realised bins vs an identifiability alternative's,
    i.e. a world whose program is the competing explanation); identical inputs must give identical outputs."""
    from ..evalx.l2.isolation import make_batch
    from ..evalx.l2.scoring import _history, _plan_array
    compared = differ = 0
    for wq in wqs:
        if wq.n_alt == 0 or not len(wq.forks):
            continue
        ci = np.asarray([c[0] for c in wq.cells])
        cj = np.asarray([c[1] for c in wq.cells])
        ch = np.asarray(wq.channels)
        h0 = wq.plans[0].h
        pairs = [(fi, p) for fi in range(len(wq.forks)) for p, pl in enumerate(wq.plans) if pl.h == h0]
        pairs.sort(key=lambda q: (not bool(wq.discriminating[q[0], q[1]]), q))     # where the hidden world matters
        for s in range(0, min(len(pairs), max_batches * batch_size), batch_size):
            chunk = pairs[s:s + batch_size]
            chunk = chunk + [chunk[-1]] * (batch_size - len(chunk))
            hist = [_history(wq, fi) for fi, _ in chunk]
            T = int(np.ceil(max(g.shape[0] for g, _ in hist) / 32) * 32)
            plans = np.stack([_plan_array(cfg, wq, fi, p) for fi, p in chunk])
            batch = make_batch(cfg, hist, plans, wq.plans[chunk[0][1]].h, T)
            slots = np.asarray([wq.forks[fi].slot for fi, _ in chunk])
            t_true = np.stack([wq.truth[fi, p] for fi, p in chunk]).astype(np.int64)
            alt_j = [int(np.argmax(np.any(wq.alt[fi, :, p] != wq.truth[fi, p][None], axis=(1, 2)))) for fi, p in chunk]
            t_alt = np.stack([wq.alt[fi, j, p] for (fi, p), j in zip(chunk, alt_j)]).astype(np.int64)
            a = _ctx_predict(pr, batch, wq, t_true, chunk, slots, ci, cj, ch)
            b = _ctx_predict(pr, batch, wq, t_alt, chunk, slots, ci, cj, ch)
            compared += 1
            differ += int(not np.array_equal(a, b))
    st = "INCONCLUSIVE" if compared == 0 else ("FAIL" if differ else "PASS")
    return {"status": st, "batches_compared": compared, "batches_differing": differ}


def _p_tables(cfg, ws, preds: dict, select_seed: int, quota, sources, log=None) -> tuple[dict, list]:
    """name -> [W] per-world P_primary over the worlds of ws with an identifiability target; and the light wqs."""
    from ..evalx.l2 import queries as Q
    from ..evalx.l2 import scoring as S
    from ..gen import identify
    lls, light = [], []
    for wi, (p, s0, alias) in enumerate(zip(ws.params, ws.states, ws.aliases)):
        if not identify.targets(cfg, p):
            continue
        wq = Q.world_queries(cfg, p, s0, alias, select_seed + wi, quota=quota, sources=sources)
        lls.append(S.score_world(cfg, wq, preds))
        light.append(wq)
        if log:
            log(f"  {alias}: {wq.n_queries} queries, {int(wq.discriminating.sum())} discriminating")
    summ = S.summarise(light, lls) if light else {"per_world": {}}
    out = {n: np.asarray([np.nan if summ["per_world"][w.world][n]["P_primary"] is None
                          else summ["per_world"][w.world][n]["P_primary"] for w in light]) for n in preds}
    return out, light


def verify_predictive(cfg, ws, claim: PredictiveClaim, select_seed: int, registry=None, generalization_ws=None,
                      quota=None, sources=None, out_dir=None, learner_roots=(), proto=LV.VERIFIER, log=None) -> dict:
    """D1 / D2 on fresh evaluator-controlled M4-family worlds through evalx.l2 (per-entry P on mechanism-decided
    entries of the lab source). Gating controls per levels.LEVELS[level]; a missing gating control makes
    reproducibility INCONCLUSIVE (named), never silently dropped."""
    from ..evalx.l2 import queries as Q
    t_start = time.time()
    level = claim.level
    if level not in ("D1", "D2"):
        raise ValueError("verify_predictive covers D1 and D2")
    quota = quota or Q.ForkQuota(random_near_gate=0, random_random=0)
    sources = sources or Q.Sources(random=False)
    m = LV.margin(level)
    stream = f"{LV.VERIFIER['bootstrap_stream_prefix']}/{ws.provenance.get('set_id')}/{claim.claim_id}"
    checks = {c: {"status": "NOT_RUN"} for c in LV.CHECKS}
    checks["utility"] = {"status": "NOT_APPLICABLE", "reason": "prediction is the capability at D1 / D2"}
    checks["composition"] = {"status": "NOT_APPLICABLE"}
    sha_before = {s: sha256_bytes(b) for s, b in claim.checkpoint_bytes.items()}
    if registry is not None:
        dup = registry.verified_law_keys(claim.learner_id).get(claim.fingerprint["law_key"])
        checks["novelty"] = {"status": "FAIL" if dup else "PASS", "duplicate_of": dup}
    else:
        checks["novelty"] = {"status": "NOT_TESTED", "reason": "no registry supplied"}
    seeds = sorted(claim.candidate)

    def run_on(wset, tag):
        preds = {f"cand/{s}": claim.candidate[s] for s in seeds}
        preds.update({f"frozen/{s}": claim.frozen[s] for s in sorted(claim.frozen)})
        preds.update({f"base/{n}": p for n, p in claim.baselines.items()})
        if level == "D2":
            preds.update({f"planblind/{s}": PlanBlind(claim.candidate[s]) for s in seeds})
        for n, d in claim.learned_controls.items():
            preds.update({f"learned/{n}/{s}": p for s, p in d.items()})
        tabs, light = _p_tables(cfg, wset, preds, select_seed, quota, sources, log)
        cand = np.stack([tabs[f"cand/{s}"] for s in seeds])
        ctrls = {"frozen": np.stack([tabs[f"frozen/{s}"] for s in sorted(claim.frozen)])}
        ctrls.update({n: tabs[f"base/{n}"][None] for n in claim.baselines})
        if level == "D2":
            ctrls["plan_blind"] = np.stack([tabs[f"planblind/{s}"] for s in seeds])
        for n, d in claim.learned_controls.items():
            ctrls[n] = np.stack([tabs[f"learned/{n}/{s}"] for s in sorted(d)])
        return cand, ctrls, light

    if checks["novelty"]["status"] != "FAIL":
        cand, ctrls, light = run_on(ws, "fresh")
        need = list(LV.LEVELS[level]["gating_controls"])
        missing = [c for c in need if c not in ctrls]
        rep = compare(cand, {c: v for c, v in ctrls.items() if c in need}, m, f"{stream}/repro",
                      paired=("frozen", "plan_blind"), proto=proto)
        rep["missing_gating_controls"] = missing
        rep["reported_controls"] = sorted(c for c in ctrls if c not in need)
        if missing and rep["status"] == "PASS":
            rep["status"] = "INCONCLUSIVE"
        checks["reproducibility"] = rep
        t = rep.get("tests", {})
        if level == "D2":
            iv = [t.get(c, {}).get("pass") for c in ("plan_blind", "shuffled_mechanism")]
            checks["intervention"] = {"status": "PASS" if all(iv) else ("INCONCLUSIVE" if None in iv else "FAIL"),
                                      "beats_plan_blind": iv[0], "beats_shuffled_mechanism": iv[1]}
        else:
            checks["intervention"] = {"status": "NOT_APPLICABLE"}
        oe = [oe_predictor_test(cfg, light, claim.candidate[s]) for s in seeds]
        oe_st = "FAIL" if any(o["status"] == "FAIL" for o in oe) else (
            "INCONCLUSIVE" if any(o["status"] == "INCONCLUSIVE" for o in oe) else "PASS")
        fz = t.get("frozen", {}).get("pass")
        checks["attribution"] = {"status": "PASS" if (oe_st == "PASS" and fz) else
                                 ("INCONCLUSIVE" if oe_st == "INCONCLUSIVE" and fz else "FAIL"),
                                 "observation_equivalence": oe, "beats_frozen_init": fz}
        if generalization_ws is not None:
            gc, gctrl, _ = run_on(generalization_ws, "generalization")
            g = compare(gc, {c: v for c, v in gctrl.items() if c in need}, m, f"{stream}/gen",
                        paired=("frozen", "plan_blind"), proto=proto)
            checks["generalization"] = g
        else:
            checks["generalization"] = {"status": "NOT_TESTED", "reason": "no second evaluator world set"}
        checks["retention"] = {"status": "NOT_TESTED"}
    gating = LV.GATING_CHECKS[level]
    sha_after = {s: sha256_bytes(b) for s, b in claim.checkpoint_bytes.items()}
    if checks["novelty"]["status"] == "FAIL":
        verdict = "DUPLICATE"
    elif sha_before != sha_after:
        verdict = "INVALID"
    elif any(checks[c]["status"] == "FAIL" for c in gating):
        verdict = "REJECTED"
    elif any(checks[c]["status"] in ("INCONCLUSIVE", "NOT_RUN", "NOT_TESTED") for c in gating):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "VERIFIED"
    rp = checks["reproducibility"].get("tests", {})
    res = {"schema": VERIFICATION_SCHEMA, "protocol_sha256": LV.protocol_sha256(), "level": level,
           "claim": {"claim_id": claim.claim_id, "learner_id": claim.learner_id, "fingerprint": claim.fingerprint,
                     "candidate_seeds": seeds, "notes": claim.notes},
           "world_sets": {"fresh": ws.describe(), "generalization": None if generalization_ws is None
                          else generalization_ws.describe()},
           "evaluation_seed_commitment": ws.content_sha256(), "checks": checks, "gating_checks": list(gating),
           "verdict": verdict, "failed_checks": [c for c in gating if checks[c]["status"] == "FAIL"],
           "scores": {"prediction_accuracy": (min(v["delta"] for v in rp.values()) if rp else None)},
           "isolation": {"checkpoint_sha256_before": sha_before, "checkpoint_sha256_after": sha_after,
                         "update_calls": 0, "learner_inputs": "evalx.l2 LearnerQueryBatch only"},
           "wall_s": time.time() - t_start}
    if out_dir is not None:
        from ..evalx.l2.isolation import write_private
        p = Path(out_dir) / f"{claim.claim_id}.json"
        write_private(p, json.dumps(res, indent=1, sort_keys=True, default=_jd).encode(), learner_roots)
        res["evidence_path"] = str(p)
    return res
