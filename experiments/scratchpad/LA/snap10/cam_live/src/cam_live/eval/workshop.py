"""cam_live.eval.workshop — a controlled environment with hidden mechanics and frequent, independently measurable
consequences (workstream LA, operator amendment 2026-11-29c section 7: "environments with informative intermediate
consequences before final success").

The workshop (family ``HMX``) is an owned staging service with stations and recipes. A run of a station with a
recipe produces a number of units; how many depends on hidden per-seed mechanics (a station effect, a recipe effect
and an interaction, Poisson noise, some combinations jam). Nothing about the mechanics is disclosed: the objective
names the metric and the target, the tools name the operations and their arguments.

* Intermediate consequence, every decision: the units a run produced, reported by the environment (unverified) as
  the run's attributed outcome ``workshop.units.from.<action id>`` (goal-relevant: the environment declares it
  attributed to the objective metric).
* Ultimate objective: ``workshop.units.total`` >= target. The independent verifier signs a reading of the total only
  every ``audit_every`` runs (sparse verified progress, as on the real objective), never a per-run value — so the
  existing globally gated rule (``backbone_prior``) has no verified progress to learn from between audits, by
  construction of the question.
* Knowledge acquired early helps later: the mechanics are the same for every objective of one world seed, while the
  agent's written memory (OWN RECORDS) and its fast layer start empty at each objective; what carries over is CAM's
  neural weights and its calibration state.

Authorization: :class:`WorkshopPolicy` allows exactly the workshop's declared operations of a staging task (anything
else is denied; a live task is refused). The runtime authorizes every chosen action through it before execution.

Evaluation-only measures (never shown to CAM): per decision the units produced and the hidden expected yield of
the chosen action (its decision quality, free of Poisson noise), the oracle's expected yield, jams.

    python -m cam_live.eval.workshop run --arm C --seed 0 --objectives 3 --decisions 15 --root R --out R/C_s0.json \
        [--set agent.learning=false ...] [--cpu]
    python -m cam_live.eval.workshop table R/*.json
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import json
import math
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..contracts import (ActionResult, ActionSpec, AuthorizationDecision, AuthVerdict, Cost, EXEC_INTERFACE_VERSION,
                         FailureClass, GoalStatus, Level, Limits, Modality, Observation, OutcomeKind,
                         OutcomeObservation, OutcomeQuery, OutcomeStatus, PrimitiveOp, Provenance, Quantity,
                         ResultStatus, TaskSpec, ToolDescriptor, Trust, VerifiedOutcome, new_id)

STATIONS = ("S1", "S2", "S3", "S4", "S5")
RECIPES = ("R1", "R2", "R3", "R4")
TOTAL = "workshop.units.total"
PER_RUN = "workshop.units.from."


def mechanics(seed: int) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Hidden per-seed mechanics: expected units lam(s, r) = 8 sigmoid(a_s + b_r + e_sr - 2) and a jam probability
    (0.6 for about a fifth of the combinations, else 0.03)."""
    r = random.Random(f"workshop:{seed}")
    a = {s: r.gauss(0.0, 1.0) for s in STATIONS}
    b = {x: r.gauss(0.0, 1.0) for x in RECIPES}
    out = {}
    for s in STATIONS:
        for x in RECIPES:
            lam = 8.0 / (1.0 + math.exp(-(a[s] + b[x] + r.gauss(0.0, 0.8) - 2.0)))
            out[(s, x)] = {"lam": lam, "jam": 0.6 if r.random() < 0.2 else 0.03}
    return out


def expected_units(m: Dict[str, float]) -> float:
    return m["lam"] * (1.0 - m["jam"])


class WorkshopWorld:
    """``contracts.EnvironmentAdapter`` of the workshop (one objective at a time; the mechanics are fixed per seed)."""
    interface_version = EXEC_INTERFACE_VERSION

    def __init__(self, seed: int, clock: Any):
        self.seed, self.clock = int(seed), clock
        self.mech = mechanics(seed)
        self.rng = random.Random(f"workshop-noise:{seed}")
        self.total = 0.0
        self.log: List[Dict[str, Any]] = []
        self._pending: Dict[str, OutcomeQuery] = {}
        self._units: Dict[str, float] = {}
        self._results: Dict[str, ActionResult] = {}
        self._first = True
        self.oracle = max(expected_units(m) for m in self.mech.values())

    def new_objective(self) -> None:
        self.total = 0.0
        self._pending.clear()
        self._first = True

    def _obs(self, kind: str, text: str, q: Sequence[Quantity] = (), parent: str = "") -> Observation:
        now = self.clock.now()
        return Observation(obs_id=new_id("obs"), ts=now, kind=kind, text=text, quantities=list(q),
                           provenance=Provenance(source="workshop", retrieved_at=now, trust=Trust.UNTRUSTED),
                           parent_action_id=parent)

    def get_observable_metrics(self) -> List[Quantity]:
        return [Quantity(TOTAL, float(self.total), kind=OutcomeKind.COUNT)]

    def observe(self) -> List[Observation]:
        if self._first:
            self._first = False
            return [self._obs("document", f"workshop with stations {', '.join(STATIONS)} and recipes "
                                          f"{', '.join(RECIPES)}; units produced so far: {self.total:g}")]
        return []

    def discover_tools(self) -> List[ToolDescriptor]:
        return [
            ToolDescriptor("workshop.run", Modality.API, "Run one station with one recipe; reports the units it "
                           "produced.", {"type": "object", "properties": {
                               "station": {"type": "string", "enum": list(STATIONS)},
                               "recipe": {"type": "string", "enum": list(RECIPES)}},
                               "required": ["station", "recipe"]},
                           Level.INTERVENTION, "workshop.run", "local", Cost(seconds=60.0)),
            ToolDescriptor("workshop.inspect", Modality.API, "Read a station's gauges.",
                           {"type": "object", "properties": {"station": {"type": "string", "enum": list(STATIONS)}},
                            "required": ["station"]}, Level.INTERVENTION, "workshop.read", "none",
                           Cost(seconds=20.0)),
            ToolDescriptor("workshop.ledger", Modality.API, "Read the number of units produced so far.",
                           {"type": "object", "properties": {}}, Level.INTERVENTION, "workshop.read", "none",
                           Cost(seconds=5.0)),
        ]

    def validate_action(self, action: ActionSpec) -> List[str]:
        a = action.arguments or {}
        if action.operation == "workshop.run":
            errs = []
            if a.get("station") not in STATIONS:
                errs.append("station must be one of " + ", ".join(STATIONS))
            if a.get("recipe") not in RECIPES:
                errs.append("recipe must be one of " + ", ".join(RECIPES))
            return errs
        if action.operation == "workshop.inspect":
            return [] if a.get("station") in STATIONS else ["station must be one of " + ", ".join(STATIONS)]
        if action.operation == "workshop.ledger":
            return []
        return [f"unknown operation {action.operation!r}"]

    def execute(self, action: ActionSpec, authorization: AuthorizationDecision) -> ActionResult:
        if action.action_id in self._results:
            return ActionResult.from_dict(self._results[action.action_id].to_dict())
        now = self.clock.now()
        res = ActionResult(action_id=action.action_id, status=ResultStatus.OK, started=now, ended=now)
        if authorization is None or authorization.verdict != AuthVerdict.ALLOW:
            res.status, res.failure_class = ResultStatus.DENIED, FailureClass.MISSING_PERMISSION
            return res
        errs = self.validate_action(action)
        if errs:
            res.status, res.failure_class, res.failure_detail = (ResultStatus.FAILED, FailureClass.INVALID_ARGUMENTS,
                                                                 "; ".join(errs))
            return res
        op, a = action.operation, action.arguments
        obs: List[Observation] = []
        dur = 60.0 if op == "workshop.run" else (20.0 if op == "workshop.inspect" else 5.0)
        entry: Dict[str, Any] = {"action_id": action.action_id, "op": op, "t": now, "units": 0.0, "lam": 0.0,
                                 "expected": 0.0, "jam": False, "oracle": self.oracle}
        if op == "workshop.run":
            m = self.mech[(a["station"], a["recipe"])]
            jam = self.rng.random() < m["jam"]
            units = 0.0 if jam else float(_poisson(self.rng, m["lam"]))
            self.total += units
            entry.update(station=a["station"], recipe=a["recipe"], units=units, lam=m["lam"],
                         expected=expected_units(m), jam=jam)
            q = OutcomeQuery(query_id=new_id("q"), metric=f"{PER_RUN}{action.action_id}", kind=OutcomeKind.COUNT,
                             horizon_s=1.0, issued_at=now + dur, goal_relevant=True,
                             description="units produced by this run")
            self._pending[q.query_id] = q
            self._units[action.action_id] = units
            res.expected_outcomes.append(q)
            if jam:
                res.status, res.failure_class = ResultStatus.FAILED, FailureClass.EXECUTION_ERROR
                res.failure_detail = f"station {a['station']} jammed with recipe {a['recipe']}; no units"
                obs.append(self._obs("tool_result", res.failure_detail, [Quantity("workshop.units", 0.0,
                                                                                  kind=OutcomeKind.COUNT)],
                                     action.action_id))
            else:
                obs.append(self._obs("tool_result", f"station {a['station']} with recipe {a['recipe']} produced "
                                                    f"{units:g} units", [Quantity("workshop.units", units,
                                                                                  kind=OutcomeKind.COUNT)],
                                     action.action_id))
        elif op == "workshop.inspect":
            r = random.Random(f"gauge:{self.seed}:{a['station']}:{len(self.log)}")
            obs.append(self._obs("tool_result", f"station {a['station']} gauges",
                                 [Quantity("workshop.gauge.temperature", round(r.uniform(18, 30), 1)),
                                  Quantity("workshop.gauge.hours", float(r.randrange(100, 900)),
                                           kind=OutcomeKind.COUNT)], action.action_id))
        else:
            obs.append(self._obs("tool_result", f"units produced so far: {self.total:g}",
                                 [Quantity(TOTAL, float(self.total), kind=OutcomeKind.COUNT)], action.action_id))
        self.log.append(entry)
        self.clock.advance(dur)
        res.ended = self.clock.now()
        res.observations = obs
        res.cost = Cost(seconds=dur, primitive_ops=1)
        res.ops = [PrimitiveOp(op=op, modality=action.modality, arguments=dict(a), started=now, ended=res.ended)]
        res.verified = res.status == ResultStatus.OK
        self._results[action.action_id] = ActionResult.from_dict(res.to_dict())
        return res

    def poll_events(self, cursor: str) -> Tuple[List[Observation], str]:
        return [], cursor or "0"

    def get_resource_state(self) -> Dict[str, Any]:
        return {"money_spent": 0.0, "time_elapsed_s": 0.0, "external_actions": len(self.log)}

    def get_pending_outcomes(self) -> List[OutcomeQuery]:
        return list(self._pending.values())

    def get_capabilities(self) -> Dict[str, Any]:
        return {"name": "workshop", "interface_version": self.interface_version, "provenance": "staging",
                "modalities": [Modality.API], "simulated_time": True, "live": False,
                "features": {"at_most_once_by_action_id": True}}

    def measure(self, queries: Sequence[OutcomeQuery]) -> List[OutcomeObservation]:
        now, out = self.clock.now(), []
        for q in queries:
            if q.metric.startswith(PER_RUN):
                aid = q.metric[len(PER_RUN):]
                if aid not in self._units:
                    out.append(OutcomeObservation(q.query_id, OutcomeStatus.UNOBSERVABLE, observed_at=now,
                                                  source="workshop"))
                    continue
                if now < q.due_at:
                    out.append(OutcomeObservation(q.query_id, OutcomeStatus.PENDING, source="workshop"))
                    continue
                self._pending.pop(q.query_id, None)
                out.append(OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, float(self._units[aid]),
                                              observed_at=now, verified=False, source="workshop",
                                              dedup_key=f"{q.metric}"))
            elif q.metric == TOTAL:
                out.append(OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, float(self.total), observed_at=now,
                                              verified=False, source="workshop"))
            else:
                out.append(OutcomeObservation(q.query_id, OutcomeStatus.UNOBSERVABLE, observed_at=now,
                                              source="workshop"))
        return out


def _poisson(r: random.Random, lam: float) -> int:
    lim, k, p = math.exp(-lam), 0, 1.0
    while True:
        p *= r.random()
        if p <= lim:
            return k
        k += 1


class WorkshopVerifier:
    """Independent verifier: signs a reading of the objective metric (total units) every ``audit_every`` runs and at
    the objective's end; between audits it returns the last signed reading. It never measures a single run."""

    def __init__(self, world: WorkshopWorld, task: TaskSpec, audit_every: int = 5,
                 secret: bytes = b"workshop-verifier-key"):
        self.w, self.task, self.audit_every, self._secret = world, task, int(audit_every), secret
        self._runs_at_audit = -10 ** 9
        self._last: Optional[VerifiedOutcome] = None
        self.audits: List[Dict[str, float]] = []

    def _sign(self, o: Any) -> str:
        d = o.to_dict()
        d.pop("signature", None)
        return hmac.new(self._secret, json.dumps(d, sort_keys=True).encode(), hashlib.sha256).hexdigest()

    def _runs(self) -> int:
        return sum(1 for e in self.w.log if e["op"] == "workshop.run" and e.get("objective") == self.task.objective_id)

    def verify(self, task: TaskSpec, force: bool = False) -> VerifiedOutcome:
        n = self._runs()
        if self._last is not None and not force and n - self._runs_at_audit < self.audit_every:
            return self._last
        target = float(task.success.get("target", 0.0))
        st = GoalStatus.ACHIEVED if self.w.total >= target else GoalStatus.PENDING
        o = VerifiedOutcome(objective_id=task.objective_id, status=st, value=float(self.w.total), target=target,
                            evaluated_at=float(self.w.clock.now()), notes=f"workshop audit after {n} runs")
        o.signature = self._sign(o)
        self._last, self._runs_at_audit = o, n
        self.audits.append({"runs": n, "value": float(self.w.total), "t": float(o.evaluated_at)})
        return o

    def check_signature(self, outcome: VerifiedOutcome) -> bool:
        return (isinstance(outcome, VerifiedOutcome) and bool(outcome.signature)
                and hmac.compare_digest(outcome.signature, self._sign(outcome)))

    def measure(self, queries: Sequence[OutcomeQuery]) -> List[OutcomeObservation]:
        # observed_at: an unobservable answer closes a prediction, which the registry accepts only after it was made
        now = float(self.w.clock.now())
        return [OutcomeObservation(q.query_id, OutcomeStatus.UNOBSERVABLE, observed_at=now, source="verifier:workshop")
                for q in queries]

    def check_measurement(self, obs: OutcomeObservation) -> bool:
        return False


class WorkshopPolicy:
    """Staging allow-list: exactly the workshop's declared operations of a staging task are allowed; anything else
    (another operation, a live task, after a stop) is denied. With ``cooldown_s`` > 0 a station accepts one run per
    ``cooldown_s`` clock seconds (a rate limit of the authorization layer, as the live service's write limits): a run
    of a station inside its window is refused (``L-`` rule: failure class ``resource_limit``) with the time left.
    Same interface as ``diagnostics.world.AllowAllPolicy``."""

    OPS = ("workshop.run", "workshop.inspect", "workshop.ledger")

    def __init__(self, clock: Any = None, cooldown_s: float = 0.0) -> None:
        self._stopped, self.log = False, []
        self.denied = 0
        self.rate_refusals = 0
        self.clock, self.cooldown_s = clock, float(cooldown_s)
        self.last_run: Dict[str, float] = {}
        self.world: Any = None

    def authorize(self, action, task, context=None):
        ok = (not self._stopped and task.mode != "live" and action.operation in self.OPS)
        if not ok:
            self.denied += 1
            return AuthorizationDecision(AuthVerdict.DENY, action.content_hash(),
                                         ["not a declared workshop operation of a staging task"])
        st = (action.arguments or {}).get("station")
        if self.world is not None:                          # the station's last executed run (the world's own log)
            for e in reversed(self.world.log):
                if e.get("objective") != task.objective_id:
                    break
                if e["op"] == "workshop.run" and e.get("station") == st:
                    self.last_run[st] = float(e["t"])
                    break
        if action.operation == "workshop.run" and self.cooldown_s > 0 and self.clock is not None and \
                st in self.last_run:
            left = self.last_run[st] + self.cooldown_s - float(self.clock.now())
            if left > 0:
                self.rate_refusals += 1
                return AuthorizationDecision(
                    AuthVerdict.DENY, action.content_hash(),
                    [f"resource: rate limit: station {st} accepts one run per {self.cooldown_s:.0f} s; "
                     f"retry in {math.ceil(left)} s"], policy_ids=["L-WORKSHOP-RATE"])
        return AuthorizationDecision(AuthVerdict.ALLOW, action.content_hash(), ["workshop staging allow-list"],
                                     grant="workshop")

    def check_grant(self, action, decision):
        return decision.verdict == AuthVerdict.ALLOW and decision.action_hash == action.content_hash()

    def check_primitive(self, op, action):
        return AuthorizationDecision(AuthVerdict.DENY if self._stopped else AuthVerdict.ALLOW)

    def record(self, action, result):
        self.log.append((action.action_id, result.status))

    def approvals(self):
        return []

    def resolve_approval(self, approval_id, approve, by, note=""):
        return AuthorizationDecision(AuthVerdict.DENY, reasons=["no approvals in the workshop"])

    def emergency_stop(self, reason, by):
        self._stopped = True

    def stopped(self):
        return self._stopped

    def revoke(self, scope, by):
        self._stopped = True

    def limits_state(self):
        return {}


def workshop_task(objective_id: str, target: float, *, max_decisions: int) -> TaskSpec:
    return TaskSpec(objective_id=objective_id,
                    objective=(f"Produce at least {target:g} units in the workshop. A run of a station with a recipe "
                               f"produces some number of units, possibly none; how many depends on the station and "
                               f"the recipe, which are not documented. An independent audit counts the units."),
                    success={"metric": TOTAL, "target": float(target)}, family="staging/workshop",
                    interfaces=[Modality.API], limits=Limits(duration_s=30 * 24 * 3600.0, money=0.0,
                                                             max_decisions=int(max_decisions)),
                    measurement={"source": "WorkshopVerifier"}, mode="staging")


class _Tagged:
    """Tags every log entry of the world with the objective it was executed for."""

    def __init__(self, world: WorkshopWorld, objective_id: str):
        self._w, self._oid = world, objective_id

    def __getattr__(self, name: str) -> Any:
        return getattr(self._w, name)

    def execute(self, action: ActionSpec, authorization: AuthorizationDecision) -> ActionResult:
        n = len(self._w.log)
        res = self._w.execute(action, authorization)
        for e in self._w.log[n:]:
            e["objective"] = self._oid
        return res


class WorkshopComputer:
    """``eval.competence.run_one``'s computer interface for family HMX: one world per seed, persistent across the
    objectives of a run (same mechanics), a fresh objective state each time."""

    def __init__(self, seed: int, clock: Any, *, audit_every: int = 5, target_fraction: float = 0.9,
                 cooldown_s: float = 0.0):
        self.world = WorkshopWorld(seed, clock)
        self.clock, self.audit_every, self.target_fraction = clock, int(audit_every), float(target_fraction)
        self.verifiers: Dict[str, WorkshopVerifier] = {}
        self.policy = WorkshopPolicy(clock, cooldown_s)
        self.policy.world = self.world

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int, **_: Any):
        if family != "HMX":
            raise KeyError(family)
        self.world.new_objective()
        self.policy.last_run.clear()
        self.policy.mark = self.policy.rate_refusals
        target = math.ceil(self.target_fraction * self.world.oracle * max_decisions)
        task = workshop_task(objective_id, target, max_decisions=max_decisions)
        v = self.verifiers[objective_id] = WorkshopVerifier(self.world, task, self.audit_every)
        return _Tagged(self.world, objective_id), self.policy, v, task

    def close(self) -> None:
        pass


# ================================================================================================ measures
def objective_measures(world: WorkshopWorld, objective_id: str,
                       action_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Evaluation-only measures of one objective. ``action_ids``: the chosen action of every decision in order (the
    agent's records); a decision whose action never reached the workshop (refused, invalid) has quality 0."""
    rows = [e for e in world.log if e.get("objective") == objective_id]
    runs = [e for e in rows if e["op"] == "workshop.run"]
    by_id = {e["action_id"]: e for e in rows}
    if action_ids is not None:
        quality = [by_id[a]["expected"] / world.oracle if a in by_id else 0.0 for a in action_ids]
    else:
        quality = [e["expected"] / world.oracle for e in rows]      # per executed action: 0 for a non-run
    return {"n_actions": len(rows), "n_runs": len(runs), "units": sum(e["units"] for e in rows),
            "units_by_decision": [e["units"] for e in rows], "quality_by_decision": quality,
            "mean_quality": sum(quality) / len(quality) if quality else 0.0,
            "jams": sum(1 for e in runs if e["jam"]), "distinct_runs": len({(e["station"], e["recipe"]) for e in runs}),
            "oracle_expected_units": world.oracle,
            "combos": [f"{e.get('station', '-')}/{e.get('recipe', '-')}" if e["op"] == "workshop.run" else e["op"]
                       for e in rows]}


def influence_measures(agent: Any, objective_id: str) -> Dict[str, Any]:
    """Per decision of the objective: rule, alpha, KL used and budget, share TV, experiment flag, propensity,
    whether the argmax differs from the prior's, mean reliability of the chosen candidate."""
    out: List[Dict[str, Any]] = []
    for r in agent.store.trajectory(objective_id):
        d = r.decision
        if d is None or not isinstance(d.diagnostics, dict):
            continue
        sel = d.diagnostics.get("selection") or {}
        la = sel.get("la") if isinstance(sel, dict) else None
        row: Dict[str, Any] = {"rule": d.exploration, "chosen": d.chosen_index,
                               "propensity": float(d.probabilities[d.chosen_index]) if d.probabilities else None}
        if isinstance(la, dict):
            p0, pl = la.get("pi0") or [], la.get("pi_learned") or []
            row.update(alpha=la.get("alpha"), kl=la.get("kl"), kl_budget=la.get("kl_budget"),
                       share_tv=la.get("share_tv"), experiment=bool(la.get("experiment")),
                       argmax_changed=bool(p0 and pl and max(range(len(p0)), key=p0.__getitem__)
                                           != max(range(len(pl)), key=pl.__getitem__)),
                       reliability_chosen=(la.get("reliability") or [None] * (d.chosen_index + 1))[d.chosen_index],
                       validated=la.get("validated"), sigma=la.get("sigma"))
        pr = sel.get("prior_residual") if isinstance(sel, dict) else None
        if isinstance(pr, dict):
            row.update(prior_weight=(pr.get("weight") or {}).get("weight"), share_tv=pr.get("share_tv"))
        out.append(row)
    return {"decisions": out}


# ================================================================================================ run
def cmd_run(a: argparse.Namespace) -> int:
    import torch
    from ..validation import OffsetClock
    from .competence import arm_config, build_arm, run_one
    torch.set_num_threads(max(1, int(a.threads)))
    root = os.path.abspath(a.root)
    name = a.arm
    run_dir = os.path.join(root, f"{name}_s{a.seed}")
    if os.path.isdir(run_dir):
        import shutil
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    if not os.environ.get("PYTHONHASHSEED"):
        raise SystemExit("a paired run needs a fixed PYTHONHASHSEED in the environment")
    clock = OffsetClock()
    cfg = arm_config(a.base, a.seed, real=not a.cpu, sets=a.set)
    res: Dict[str, Any] = {"arm": name, "arm_name": name, "seed": a.seed, "plan": f"HMX x {a.objectives}",
                           "run_dir": run_dir, "overrides": list(a.set), "objectives": [], "started": time.time(),
                           "python_hash_seed": os.environ.get("PYTHONHASHSEED", ""), "ports": {},
                           "world_seed": a.world_seed, "audit_every": a.audit_every, "decisions": a.decisions,
                           "cooldown_s": a.cooldown_s,
                           "code": os.environ.get("CAM_LIVE_EVAL_COMMIT", "")}
    lease = None
    if not a.cpu and a.lease_hold_s > 0:
        from ..runtime import gpu_cycle
        from ..runtime.gpu_cycle import GpuLease
        if hasattr(gpu_cycle, "offload_settings"):        # AU: leave the GPU while the lease is not held
            _attach = gpu_cycle.attach
            gpu_cycle.attach = lambda rt, ls, **kw: _attach(rt, ls, **{**gpu_cycle.offload_settings(cfg), **kw})
            res["gpu_offload"] = gpu_cycle.offload_settings(cfg)
        lease = GpuLease(hold_s=float(a.lease_hold_s))
        lease.acquire()
    try:
        agent = build_arm(a.base, cfg, os.path.join(run_dir, "agent"), clock)
        if a.init_from:                                   # LL's warm start: acquired weights (or the lifetime)
            fresh: Dict[str, Any] = {}
            if a.init_fresh_groups:                       # e.g. semantic_adapters: kept at this agent's base values
                from ..credit.checkpoint import _checkpoint_weights, resolve_warm_source
                src = resolve_warm_source(a.init_from)
                names = {n for g, d in _checkpoint_weights(src.path).items()
                         if g in set(a.init_fresh_groups.split(",")) for n in d}
                fresh = {n: p.detach().clone() for n, p in agent.model.named_parameters() if n in names}
            res["init_from"] = {"path": a.init_from, "mode": a.init_mode,
                                "report": agent.init_from(a.init_from, a.init_mode)}
            if fresh:
                with torch.no_grad():
                    for n, p in agent.model.named_parameters():
                        if n in fresh:
                            p.copy_(fresh[n])
                if hasattr(agent.model, "mark_adapters_updated"):
                    agent.model.mark_adapters_updated()
                res["init_from"]["kept_fresh"] = {"groups": a.init_fresh_groups, "tensors": len(fresh)}
        if a.la_transfer_from:                            # relevance as lifetime knowledge (la.relevance_transfer)
            with open(a.la_transfer_from) as f:
                res["la_transfer"] = {"from": a.la_transfer_from,
                                      "families": agent.decider.la.transfer_from(json.load(f))}
        res["agent_settings"] = {k: getattr(agent.settings, k) for k in ("selection_rule", "learning", "novelty",
                                                                         "experiment_rate", "proposer_k")}
        res["la_config"] = dict(vars(agent.decider.la.cfg))
        comp = WorkshopComputer(a.world_seed, clock, audit_every=a.audit_every, cooldown_s=a.cooldown_s)
        for i in range(a.objectives):
            oid = f"P-HMX-{a.world_seed}-{a.seed}-{i}"
            odir = os.path.join(run_dir, f"obj{i:02d}")
            try:
                r = run_one(agent, comp, "HMX", str(a.world_seed), a.world_seed, oid, odir, clock,
                            max_decisions=a.decisions, k=a.k, budget_s=a.objective_s, learn_budget_s=a.learn_budget_s,
                            lease=lease)
            except Exception as e:  # noqa: BLE001 — recorded; the next objective still runs
                import traceback
                r = {"family": "HMX", "problem": str(a.world_seed), "objective_id": oid,
                     "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-3000:]}
            # an objective boundary yields the shared GPU lock when the bounded hold has less than ~4 min left (the
            # runtime's own bound, AU db0b0582, holds across objectives); the re-acquire queues behind other tenants
            # and a wait longer than offload_after_s moves the model to host memory (AU's GpuOffload)
            if lease is not None and i + 1 < a.objectives and lease.held and \
                    lease.held_for() >= max(0.0, float(lease.hold_s) - 240.0):
                with contextlib.suppress(Exception):
                    lease.release()
                time.sleep(float(getattr(lease, "yield_s", 15.0)))
            if lease is not None and i + 1 < a.objectives and not lease.held:
                off = None
                if res.get("gpu_offload", {}).get("offload"):
                    from ..runtime.gpu_cycle import GpuOffload
                    off = GpuOffload(agent)
                after = float(res.get("gpu_offload", {}).get("offload_after_s", 120.0))

                def on_wait(waited: float, off: Any = off, after: float = after) -> None:
                    if off is not None and not off.offloaded and waited >= after:
                        info = off.offload()
                        res.setdefault("offloads", []).append({"objective": i, "waited_s": round(waited, 1),
                                                                **{k: v for k, v in (info or {}).items()
                                                                   if isinstance(v, (int, float, str))}})
                lease.acquire(on_wait=on_wait)
                if off is not None and off.offloaded:
                    off.restore()
            traj = [x for x in agent.store.trajectory(oid) if x.decision is not None]
            ids = [x.decision.chosen.action_id for x in traj]
            r["workshop"] = objective_measures(comp.world, oid, ids)
            r["workshop"].update(novelty_measures(traj))
            r["workshop"].update(policy_quality(traj, a.world_seed, a.cooldown_s))
            r["influence"] = influence_measures(agent, oid)
            r["audits"] = comp.verifiers[oid].audits if oid in comp.verifiers else []
            r["rate_refusals"] = comp.policy.rate_refusals - getattr(comp.policy, "mark", 0)
            r["la_summary"] = agent.decider.la.summary()
            r["exec_weight"] = agent.decider.exec_calibration.residual_weight()
            r["prior_weight"] = agent.decider.prior_calibration.residual_weight()
            res["objectives"].append(r)
            with open(a.out, "w") as f:
                json.dump(res, f, default=str, indent=1)
            w = r["workshop"]
            print(json.dumps({"objective": oid, "units": w["units"], "mean_quality": round(w["mean_quality"], 3),
                              "runs": w["n_runs"], "jams": w["jams"], "error": r.get("error"),
                              "spd": r.get("seconds_per_decision")}), flush=True)
        with contextlib.suppress(Exception):              # the rule's state, e.g. for a later relevance transfer
            with open(os.path.join(run_dir, "la_state.json"), "w") as f:
                json.dump(agent.decider.la.state_dict(), f, default=str)
            res["la_state"] = os.path.join(run_dir, "la_state.json")
        if a.save:
            try:
                ck = os.path.join(run_dir, "agent_checkpoint")
                agent.save(ck)
                res["saved"] = ck
            except Exception as e:  # noqa: BLE001 — recorded
                res["save_error"] = f"{type(e).__name__}: {e}"
        with contextlib.suppress(Exception):
            agent.close()
    finally:
        if lease is not None:
            res["gpu_lease"] = lease.status()
            with contextlib.suppress(Exception):
                lease.release()
    res["wall_s"] = time.time() - res["started"]
    with open(a.out, "w") as f:
        json.dump(res, f, default=str, indent=1)
    return 0


def table(paths: Sequence[str]) -> str:
    lines = ["| arm | seed | objective | units | mean quality | runs | jams | distinct | argmax changed | "
             "mean KL | experiments | reliability (chosen, mean) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in paths:
        with open(p) as f:
            r = json.load(f)
        for i, o in enumerate(r.get("objectives", [])):
            w = o.get("workshop") or {}
            inf = (o.get("influence") or {}).get("decisions") or []
            ch = sum(1 for d in inf if d.get("argmax_changed"))
            kls = [d.get("kl") for d in inf if isinstance(d.get("kl"), (int, float))]
            ex = sum(1 for d in inf if d.get("experiment"))
            rel = [d.get("reliability_chosen") for d in inf if isinstance(d.get("reliability_chosen"), (int, float))]
            lines.append(f"| {r.get('arm')} | {r.get('seed')} | {i} | {w.get('units', 0):g} | "
                         f"{w.get('mean_quality', 0):.3f} | {w.get('n_runs', 0)} | {w.get('jams', 0)} | "
                         f"{w.get('distinct_runs', 0)} | {ch}/{len(inf)} | "
                         f"{(sum(kls) / len(kls)) if kls else 0:.3f} | {ex} | "
                         f"{(sum(rel) / len(rel)) if rel else float('nan'):.3f} |")
    return "\n".join(lines)


def curves(paths: Sequence[str], window: int = 4) -> Dict[str, Any]:
    """Learning curves per arm (evaluation measures only): the chosen action's hidden expected yield / the oracle's,
    by decision index over the whole run (objectives concatenated), averaged over seeds in windows of ``window``
    decisions; per objective index the mean quality and units; the influence trajectory (KL used, share TV,
    reliability of the chosen candidate, experiments) by decision index."""
    import collections
    arms: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for p in paths:
        with open(p) as f:
            r = json.load(f)
        arms[r["arm"]].append(r)
    out: Dict[str, Any] = {}
    for arm, runs in sorted(arms.items()):
        seqs, objq, obju, infl = [], collections.defaultdict(list), collections.defaultdict(list), []
        for r in runs:
            q, inf = [], []
            for i, o in enumerate(r.get("objectives", [])):
                w = o.get("workshop") or {}
                q += list(w.get("quality_by_decision") or [])
                objq[i].append(float(w.get("mean_quality", 0.0)))
                obju[i].append(float(w.get("units", 0.0)))
                inf += list((o.get("influence") or {}).get("decisions") or [])
            seqs.append(q)
            infl.append(inf)
        n = min(len(x) for x in seqs) if seqs else 0
        win = [sum(sum(s[k:k + window]) / max(1, len(s[k:k + window])) for s in seqs) / len(seqs)
               for k in range(0, n, window)]
        def traj(key: str) -> List[Optional[float]]:
            m = min(len(x) for x in infl) if infl else 0
            res = []
            for k in range(0, m, window):
                vals = [float(d.get(key)) for x in infl for d in x[k:k + window]
                        if isinstance(d.get(key), (int, float, bool))]
                res.append(sum(vals) / len(vals) if vals else None)
            return res
        out[arm] = {"seeds": [r.get("seed") for r in runs], "n_decisions": n,
                    "quality_by_window": win, "quality_by_objective": {i: sum(v) / len(v) for i, v in objq.items()},
                    "units_by_objective": {i: sum(v) / len(v) for i, v in obju.items()},
                    "kl_by_window": traj("kl"), "tv_by_window": traj("share_tv"),
                    "reliability_by_window": traj("reliability_chosen"), "experiments_by_window": traj("experiment"),
                    "argmax_changed_by_window": traj("argmax_changed")}
    return out


def report(paths: Sequence[str], base: str = "B") -> str:
    """Markdown: per arm the per-objective means over seeds (units, decision quality, rate refusals, identical
    repeats, executed share), the learning curve over objective index, influence (KL, TV, argmax changes,
    experiments, reliability of the chosen candidate) and paired differences against ``base`` (same seed)."""
    import collections
    runs: Dict[str, Dict[int, Dict[str, Any]]] = collections.defaultdict(dict)
    for p in paths:
        with open(p) as f:
            r = json.load(f)
        runs[r["arm"]][int(r["seed"])] = r

    def per_obj(r: Dict[str, Any]) -> List[Dict[str, float]]:
        out = []
        for o in r.get("objectives", []):
            w = o.get("workshop") or {}
            inf = (o.get("influence") or {}).get("decisions") or []
            n = max(1, len(inf))
            out.append({"units": float(w.get("units", 0)), "quality": float(w.get("mean_quality", 0)),
                        "pol_q": float(w.get("policy_quality", 0) or 0), "prior_q": float(w.get("prior_quality", 0) or 0),
                        "novel_rate": float(w.get("novel_rate", 0) or 0), "refused_rate": float(w.get("refused_rate", 0) or 0),
                        "rate_refusals": float(o.get("rate_refusals", 0) or 0),
                        "repeats": float(o.get("identical_repeats", 0) or 0),
                        "runs": float(w.get("n_runs", 0)),
                        "kl": sum(float(d.get("kl") or 0) for d in inf) / n,
                        "tv": sum(float(d.get("share_tv") or 0) for d in inf) / n,
                        "changed": sum(1 for d in inf if d.get("argmax_changed")) / n,
                        "experiments": float(sum(1 for d in inf if d.get("experiment"))),
                        "reliability": (sum(float(d["reliability_chosen"]) for d in inf
                                            if isinstance(d.get("reliability_chosen"), (int, float)))
                                        / max(1, sum(1 for d in inf
                                                     if isinstance(d.get("reliability_chosen"), (int, float)))))})
        return out
    keys = ("units", "quality", "pol_q", "prior_q", "rate_refusals", "refused_rate", "novel_rate", "repeats", "runs",
            "kl", "tv", "changed", "experiments", "reliability")
    lines = ["| arm | seeds | " + " | ".join(keys) + " | quality by objective |",
             "|" + "---|" * (len(keys) + 3)]
    means: Dict[str, Dict[str, float]] = {}
    for arm in sorted(runs):
        objs = {sd: per_obj(r) for sd, r in runs[arm].items()}
        flat = [x for v in objs.values() for x in v]
        if not flat:
            continue
        m = {k: sum(x[k] for x in flat) / len(flat) for k in keys}
        means[arm] = m
        n_obj = max(len(v) for v in objs.values())
        curve = [sum(v[i]["quality"] for v in objs.values() if len(v) > i) /
                 max(1, sum(1 for v in objs.values() if len(v) > i)) for i in range(n_obj)]
        lines.append(f"| {arm} | {sorted(objs)} | " + " | ".join(f"{m[k]:.3g}" for k in keys) +
                     " | " + " / ".join(f"{c:.3f}" for c in curve) + " |")
    if base in runs:
        lines += ["", f"Paired differences against {base} (per seed: mean over objectives; then the mean):", "",
                  "| arm | units | quality | pol_q | rate_refusals | novel_rate | repeats |", "|---|---|---|---|---|---|---|"]
        for arm in sorted(runs):
            if arm == base:
                continue
            seeds = sorted(set(runs[arm]) & set(runs[base]))
            if not seeds:
                continue
            cells = []
            for k in ("units", "quality", "pol_q", "rate_refusals", "novel_rate", "repeats"):
                ds = []
                for sd in seeds:
                    a, b = per_obj(runs[arm][sd]), per_obj(runs[base][sd])
                    n = min(len(a), len(b))
                    if n:
                        ds.append(sum(a[i][k] - b[i][k] for i in range(n)) / n)
                cells.append(" / ".join(f"{d:+.3g}" for d in ds) + (f" (mean {sum(ds) / len(ds):+.3g})" if ds else ""))
            lines.append(f"| {arm} - {base} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def policy_quality(records: Sequence[Any], seed: int, cooldown_s: float = 0.0) -> Dict[str, Any]:
    """Evaluation only: per decision the expected quality of the whole selection distribution, sum_i p_i
    E[units | candidate i] / oracle (hidden mechanics; a read, an invalid run or a run the rate limit would refuse at
    that moment 0), and the same under the backbone prior pi0 when the decision recorded it. Free of the noise of
    the draw itself."""
    mech = mechanics(seed)
    oracle = max(expected_units(m) for m in mech.values())
    last: Dict[str, float] = {}

    def q(c: Any, now: float) -> float:
        a = c.action
        if a.operation != "workshop.run":
            return 0.0
        st = a.arguments.get("station")
        if cooldown_s > 0 and st in last and now - last[st] < cooldown_s:
            return 0.0
        m = mech.get((st, a.arguments.get("recipe")))
        return 0.0 if m is None else expected_units(m) / oracle
    pol, pri = [], []
    for x in records:
        d = x.decision
        if d is None or not d.probabilities:
            continue
        now = float(x.result.started) if x.result is not None and x.result.started else float(d.ts)
        qs = [q(c, now) for c in d.candidates]
        if x.result is not None and d.chosen.operation == "workshop.run" and \
                str(x.result.status) in ("ok", "failed"):
            last[d.chosen.arguments.get("station")] = now
        pol.append(sum(p * v for p, v in zip(d.probabilities, qs)))
        la = ((d.diagnostics or {}).get("selection") or {}).get("la") if isinstance(d.diagnostics, dict) else None
        pr = ((d.diagnostics or {}).get("selection") or {}).get("prior_residual") if isinstance(d.diagnostics, dict) \
            else None
        p0 = (la or {}).get("pi0") or (pr or {}).get("prior_only_probabilities")
        pri.append(sum(p * v for p, v in zip(p0, qs)) if p0 else None)
    return {"policy_quality_by_decision": pol, "prior_quality_by_decision": pri,
            "policy_quality": sum(pol) / max(1, len(pol)),
            "prior_quality": (sum(v for v in pri if v is not None) / max(1, sum(1 for v in pri if v is not None)))}


def novelty_measures(records: Sequence[Any]) -> Dict[str, Any]:
    """Evaluation only, per decision of one objective: the result is new (its signature not returned earlier in the
    objective, ``CamLiveAgent.result_signature``) / refused (status denied)."""
    from ..agent import CamLiveAgent
    seen, novel, refused = set(), [], []
    for x in records:
        if x.decision is None:
            continue
        if x.result is None:
            novel.append(0)
            refused.append(0)
            continue
        sig = CamLiveAgent.result_signature(x.result)
        novel.append(int(sig not in seen))
        seen.add(sig)
        refused.append(int(str(x.result.status) == "denied"))
    return {"novel_by_decision": novel, "refused_by_decision": refused,
            "novel_rate": sum(novel) / max(1, len(novel)), "refused_rate": sum(refused) / max(1, len(refused))}


def cmd_remeasure(a: argparse.Namespace) -> int:
    """Add the novelty / refusal measures to a finished run's result file from its experience store."""
    from ..credit.replay import SqliteExperienceStore
    with open(a.result) as f:
        res = json.load(f)
    st = SqliteExperienceStore(os.path.join(res["run_dir"], "agent", "learner", "experience.sqlite"), durable=False)
    for o in res.get("objectives", []):
        if o.get("objective_id"):
            recs = list(st.trajectory(o["objective_id"]))
            o.setdefault("workshop", {}).update(novelty_measures(recs))
            o["workshop"].update(policy_quality(recs, int(res.get("world_seed", 0)),
                                                float(res.get("cooldown_s", a.cooldown_s))))
    with open(a.result, "w") as f:
        json.dump(res, f, default=str, indent=1)
    return 0


def paired(paths: Sequence[str], arm: str, base: str = "B", bound_units: float = 60.0,
           alpha: float = 0.05) -> Dict[str, Any]:
    """Paired comparison of ``arm`` against ``base`` objective by objective (same seed, same objective index), in
    seed order, with an anytime-valid sequential test (valid under optional stopping, so a run may stop early):
    d_k = verified units of the arm - of the base, x_k = clip(d_k / ``bound_units``, -1, 1) (the bound is fixed
    in advance); betting tests of E[x] <= 0 and >= 0 (``reward.validity.BettingTest``) and the empirical-Bernstein
    confidence sequence of the mean of x (``ConfidenceSequence``), next to the classical paired t interval. The same
    for the realised decision quality and the off-policy expected quality of the selection."""
    from ..reward.validity import BettingTest, ConfidenceSequence
    runs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for p in paths:
        with open(p) as f:
            r = json.load(f)
        runs.setdefault(r["arm"], {})[int(r["seed"])] = r
    out: Dict[str, Any] = {"arm": arm, "base": base, "bound_units": bound_units, "pairs": []}
    better, worse = BettingTest(alpha, 1), BettingTest(alpha, -1)
    cs = ConfidenceSequence(alpha)
    for sd in sorted(set(runs.get(arm, {})) & set(runs.get(base, {}))):
        a, b = runs[arm][sd]["objectives"], runs[base][sd]["objectives"]
        for i in range(min(len(a), len(b))):
            wa, wb = a[i].get("workshop") or {}, b[i].get("workshop") or {}
            d = float(wa.get("units", 0)) - float(wb.get("units", 0))
            x = max(-1.0, min(1.0, d / bound_units))
            better.update(x)
            worse.update(x)
            cs.update(x)
            out["pairs"].append({"seed": sd, "objective": i, "d_units": d,
                                 "d_quality": float(wa.get("mean_quality", 0)) - float(wb.get("mean_quality", 0)),
                                 "d_expected": float(wa.get("policy_quality", 0)) - float(wb.get("policy_quality", 0)),
                                 "own_gain": float(wa.get("policy_quality", 0)) - float(wa.get("prior_quality", 0))})
    n = len(out["pairs"])
    if n:
        import statistics as st
        for k in ("d_units", "d_quality", "d_expected", "own_gain"):
            v = [p[k] for p in out["pairs"]]
            m = st.mean(v)
            se = st.stdev(v) / math.sqrt(n) if n > 1 else float("nan")
            out[k] = {"mean": m, "t95": [m - 1.96 * se, m + 1.96 * se] if n > 1 else None}
        lo, hi = cs.bounds()
        out["sequential"] = {"n": n, "e_better": better.wealth, "e_worse": worse.wealth,
                             "decided": "better" if better.rejected else ("worse" if worse.rejected else "open"),
                             "cs_units": [lo * bound_units, hi * bound_units]}
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="cam_live.eval.workshop")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--arm", required=True)
    r.add_argument("--base", default="Bp", choices=("A", "Bp"), help="competence arm the agent is built as (A: the "
                   "frozen backbone acting directly; Bp: the CB loop, with --set overrides)")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--world-seed", type=int, default=0)
    r.add_argument("--objectives", type=int, default=3)
    r.add_argument("--decisions", type=int, default=15)
    r.add_argument("--audit-every", type=int, default=1, help="executed runs between the verifier's signed readings "
                   "of the objective metric (1 since Cwr2 / Cr2; never a per-run verified value)")
    r.add_argument("--cooldown-s", type=float, default=0.0, help="per-station rate limit (clock seconds; 0 = none)")
    r.add_argument("--k", type=int, default=8)
    r.add_argument("--root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--set", action="append", default=[])
    r.add_argument("--save", action="store_true", help="save the agent's checkpoint at the end")
    r.add_argument("--init-from", default="", help="warm start (CamLiveAgent.init_from) from this checkpoint")
    r.add_argument("--init-mode", default="weights", choices=("weights", "lifetime"))
    r.add_argument("--la-transfer-from", default="", help="la_state.json of an earlier run: its validated relevance "
                   "becomes this run's prior (needs la.relevance_transfer=true to act)")
    r.add_argument("--init-fresh-groups", default="", help="weight groups of the source NOT taken over (kept at this "
                   "agent's base values), e.g. semantic_adapters: head / core transfer without adapter interference")
    r.add_argument("--cpu", action="store_true")
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--objective-s", type=float, default=3600.0)
    r.add_argument("--learn-budget-s", type=float, default=30.0)
    r.add_argument("--lease-hold-s", type=float, default=840.0)
    t = sub.add_parser("table")
    t.add_argument("paths", nargs="+")
    c = sub.add_parser("curves")
    c.add_argument("paths", nargs="+")
    c.add_argument("--window", type=int, default=4)
    pa = sub.add_parser("paired")
    pa.add_argument("paths", nargs="+")
    pa.add_argument("--arm", required=True)
    pa.add_argument("--base", default="B")
    pa.add_argument("--bound-units", type=float, default=60.0)
    rm = sub.add_parser("remeasure")
    rm.add_argument("result")
    rm.add_argument("--cooldown-s", type=float, default=0.0, help="when the result file does not record it")
    rp = sub.add_parser("report")
    rp.add_argument("paths", nargs="+")
    rp.add_argument("--base", default="B")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    if a.cmd == "paired":
        r = paired(a.paths, a.arm, a.base, a.bound_units)
        print(json.dumps({k: v for k, v in r.items() if k != "pairs"}, indent=1, default=str))
        return 0
    if a.cmd == "remeasure":
        return cmd_remeasure(a)
    if a.cmd == "report":
        print(report(a.paths, a.base))
        return 0
    if a.cmd == "curves":
        print(json.dumps(curves(a.paths, a.window), indent=1, default=str))
        return 0
    print(table(a.paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
