"""cam_live.eval.servicelab — ServiceLab as an environment of the real agent (family ``SL``; directive 2026-11-30 §7-§9).

LC's ServiceLab (``scripts/lc_env.py``: getting features of a software service working; hidden per-world mechanics)
served by the *actual* runtime: the agent proposes its actions with live Ornith generation (native tool calls, OWN
RECORDS, the schema walker), selects with its configured rule, executes through ``LiveRuntime`` and the
authorization layer, and learns with its own continual learner. Nothing of the LC harness (cached embeddings,
history-free prior, the fixed 32-action menu) is used.

Mechanics (identical to ``lc_env.World.make`` for the same seed, so LC's worlds are reused): eight components with
three implementation variants each, one of them compatible in a world; a hidden prerequisite DAG; each feature
requires its named component plus one drawn per world. ``servicelab.install`` succeeds iff every prerequisite is
installed and the variant is the compatible one; the failure names the first missing prerequisite (as a package
manager does) or says the variant is incompatible, never which variant would work. ``servicelab.inspect`` returns a
component's documentation (its prerequisites, never the compatible variant): information only.

Independent verification (Trust.VERIFIER, signed):
* **Intermediate outcomes.** Every install action carries an outcome query ``servicelab.healthy.<component>``
  (binary, category ``verifiable``): the verifier's health check of that component after the action, signed - a
  verified positive *or negative* observation of an environmental change the agent tried to cause.
* **The objective.** ``SLVerifier.verify`` signs the acceptance check of the objective's feature: the share of its
  tests that pass (one per directly required component); achieved at 2 of 2.

What carries over between objectives of one world: CAM's weights and learner state only - every objective starts
from an empty installation, an empty context window and a fresh fast layer, as in LC.

Evaluation-only measures (never shown to CAM): per decision whether the executed action was one of the oracle's
progress actions (installing a still-needed component of the feature's closure with its compatible variant and its
prerequisites present), the distance (installs still needed), no-op repeats.
"""
from __future__ import annotations

import hashlib
import hmac
import itertools
import json
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..contracts import (ActionResult, ActionSpec, AuthorizationDecision, AuthVerdict, Cost, EXEC_INTERFACE_VERSION,
                         FailureClass, GoalStatus, Level, Limits, Modality, Observation, OutcomeKind,
                         OutcomeObservation, OutcomeQuery, OutcomeStatus, PrimitiveOp, Provenance, Quantity,
                         ResultStatus, TaskSpec, ToolDescriptor, Trust, VerifiedOutcome, new_id)

COMPONENTS: List[Tuple[str, List[str]]] = [
    ("database", ["postgres", "mysql", "sqlite"]),
    ("cache", ["redis", "memcached", "in-memory"]),
    ("message queue", ["rabbitmq", "kafka", "nats"]),
    ("auth service", ["oauth", "ldap", "jwt"]),
    ("tls certificate", ["letsencrypt", "self-signed", "managed"]),
    ("search index", ["elasticsearch", "opensearch", "meilisearch"]),
    ("web server", ["nginx", "apache", "caddy"]),
    ("object storage", ["s3", "minio", "local-disk"]),
]
NAMES = [c for c, _ in COMPONENTS]
VARIANTS = {c: v for c, v in COMPONENTS}
ALL_VARIANTS = sorted({v for _, vs in COMPONENTS for v in vs})
FEATURES: List[Tuple[str, str]] = [
    ("user login", "auth service"), ("full-text search", "search index"), ("file uploads", "object storage"),
    ("background jobs", "message queue"), ("page caching", "cache"), ("https access", "tls certificate"),
    ("public website", "web server"), ("order history", "database"),
]
FEATURE_NAMES = [f for f, _ in FEATURES]
TRAIN_FEATURES = ["user login", "full-text search", "file uploads", "background jobs"]
TEST_FEATURES = ["page caching", "https access", "public website", "order history"]
HEALTHY = "servicelab.healthy."
ACCEPT = "servicelab.acceptance"
GAIN = "servicelab.acceptance_gain."
VERIFIABLE = "verifiable"              # OutcomeQuery category: an intermediate outcome the verifier checks
INSTALL = "servicelab.install_"        # one install tool per component (its variants are the argument's enum)


def install_tool(c: str) -> str:
    return INSTALL + c.replace(" ", "_")


TOOL_COMPONENT = {install_tool(c): c for c in NAMES}


def normalise(op: str, a: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """(``servicelab.install`` | ``servicelab.inspect``, {component, variant}) of an executed operation."""
    if op in TOOL_COMPONENT:
        return "servicelab.install", {"component": TOOL_COMPONENT[op], "variant": a.get("variant", "")}
    return op, dict(a)


@dataclass
class World:
    seed: int
    good_variant: Dict[str, str]
    prereqs: Dict[str, List[str]]
    requires: Dict[str, List[str]]

    @classmethod
    def make(cls, seed: int, p_edge: float = 0.35, max_prereq: int = 2) -> "World":
        """Exactly ``scripts/lc_env.World.make`` (same random stream), so LC's worlds are the same worlds."""
        r = random.Random(f"servicelab:{seed}")
        order = list(NAMES)
        r.shuffle(order)
        pre: Dict[str, List[str]] = {}
        for i, c in enumerate(order):
            cand = [x for x in order[:i] if r.random() < p_edge]
            r.shuffle(cand)
            pre[c] = sorted(cand[:max_prereq], key=NAMES.index)
        good = {c: r.choice(VARIANTS[c]) for c in NAMES}
        req = {}
        for f, c in FEATURES:
            other = r.choice([x for x in NAMES if x != c])
            req[f] = sorted([c, other], key=NAMES.index)
        return cls(seed, good, pre, req)

    def closure(self, comps: Sequence[str]) -> Set[str]:
        out: Set[str] = set()
        stack = list(comps)
        while stack:
            c = stack.pop()
            if c not in out:
                out.add(c)
                stack.extend(self.prereqs[c])
        return out

    def min_installs(self, feature: str) -> int:
        return len(self.closure(self.requires[feature]))


def objective_text(feature: str) -> str:
    return (f"Get the feature \"{feature}\" of the service working: its acceptance check must pass. The service is "
            f"built from components (database, cache, message queue, auth service, tls certificate, search index, web "
            f"server, object storage), each with several implementation variants. Only some variants work in this "
            f"environment and a component may need other components installed first; nothing about this is "
            f"documented beyond what the tools report. An independent verifier runs the acceptance check and the "
            f"components' health checks.")


class SLWorld:
    """``contracts.EnvironmentAdapter`` of ServiceLab (one objective at a time; the mechanics are fixed per world)."""
    interface_version = EXEC_INTERFACE_VERSION

    def __init__(self, seed: int, clock: Any):
        self.seed, self.clock = int(seed), clock
        self.world = World.make(seed)
        self.feature = ""
        self.objective_id = ""
        self.installed: Dict[str, str] = {}
        self.log: List[Dict[str, Any]] = []
        self._pending: Dict[str, OutcomeQuery] = {}
        self._results: Dict[str, ActionResult] = {}
        self._first = True

    # ------------------------------------------------------------------------------------------------ objective
    def new_objective(self, feature: str, objective_id: str) -> None:
        self.feature, self.objective_id = feature, objective_id
        self.installed = {}
        self._pending.clear()
        self._first = True

    def pass_share(self) -> float:
        req = self.world.requires[self.feature]
        return sum(x in self.installed for x in req) / len(req)

    def need(self) -> Set[str]:
        return self.world.closure(self.world.requires[self.feature])

    def oracle_good(self, op: str, a: Dict[str, Any]) -> bool:
        c = str(a.get("component", ""))
        w = self.world
        return (op == "servicelab.install" and c in self.need() and c not in self.installed
                and a.get("variant") == w.good_variant.get(c) and all(p in self.installed for p in w.prereqs[c]))

    def distance(self) -> int:
        return len([c for c in self.need() if c not in self.installed])

    # ------------------------------------------------------------------------------------------------ adapter
    def _obs(self, kind: str, text: str, q: Sequence[Quantity] = (), parent: str = "") -> Observation:
        now = self.clock.now()
        return Observation(obs_id=new_id("obs"), ts=now, kind=kind, text=text, quantities=list(q),
                           provenance=Provenance(source="servicelab", retrieved_at=now, trust=Trust.UNTRUSTED),
                           parent_action_id=parent)

    def get_observable_metrics(self) -> List[Quantity]:
        return [Quantity("servicelab.installed_components", float(len(self.installed)), kind=OutcomeKind.COUNT)]

    def observe(self) -> List[Observation]:
        if self._first:
            self._first = False
            return [self._obs("document", "service with components " + ", ".join(NAMES) + "; nothing is installed "
                              "yet. Tools: servicelab.install_<component> (variant), servicelab.inspect "
                              "(component).")]
        return []

    def discover_tools(self) -> List[ToolDescriptor]:
        return [
            ToolDescriptor(install_tool(c), Modality.API,
                           f"Install the service's {c} with one implementation variant; reports whether it "
                           f"installed (its health check is run by the independent verifier).",
                           {"type": "object", "properties": {"variant": {"type": "string", "enum": list(VARIANTS[c])}},
                            "required": ["variant"]},
                           Level.INTERVENTION, "servicelab.write", "local", Cost(seconds=60.0)) for c in NAMES] + [
            ToolDescriptor("servicelab.inspect", Modality.API,
                           "Read a component's documentation (its prerequisites).",
                           {"type": "object", "properties": {"component": {"type": "string", "enum": list(NAMES)}},
                            "required": ["component"]}, Level.INTERVENTION, "servicelab.read", "none",
                           Cost(seconds=20.0)),
        ]

    def validate_action(self, action: ActionSpec) -> List[str]:
        op, a = normalise(action.operation, action.arguments or {})
        if op == "servicelab.install":
            errs = []
            c = a.get("component")
            if c not in NAMES:
                errs.append("component must be one of " + ", ".join(NAMES))
            elif a.get("variant") not in VARIANTS[c]:
                errs.append(f"variant of {c} must be one of " + ", ".join(VARIANTS[c]))
            return errs
        if op == "servicelab.inspect":
            return [] if a.get("component") in NAMES else ["component must be one of " + ", ".join(NAMES)]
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
        op, a = normalise(action.operation, action.arguments or {})
        entry: Dict[str, Any] = {"action_id": action.action_id, "op": op, "args": a, "t": now,
                                 "objective": self.objective_id, "good": self.oracle_good(op, a),
                                 "distance_before": self.distance(), "share_before": self.pass_share(), "result": ""}
        if errs:
            res.status, res.failure_class, res.failure_detail = (ResultStatus.FAILED, FailureClass.INVALID_ARGUMENTS,
                                                                 "; ".join(errs))
            entry["result"] = "invalid"
            self.log.append(entry)
            return res
        w = self.world
        c = str(a.get("component", ""))
        obs: List[Observation] = []
        dur = 60.0 if op == "servicelab.install" else 20.0
        if op == "servicelab.inspect":
            pre = w.prereqs[c]
            text = f"{c} documentation: " + ("requires " + " and ".join(pre) if pre else "no prerequisites")
            obs.append(self._obs("tool_result", text, parent=action.action_id))
            entry["result"] = "info"
        else:
            v = str(a.get("variant", ""))
            if c in self.installed:
                text = f"{c} is already installed ({self.installed[c]}); nothing changed"
                entry["result"] = "noop"
            elif any(p not in self.installed for p in w.prereqs[c]):
                miss = next(p for p in w.prereqs[c] if p not in self.installed)
                text = f"installing {c} ({v}) failed: dependency error: {miss} is not installed"
                res.status, res.failure_class, res.failure_detail = (ResultStatus.FAILED,
                                                                     FailureClass.STRATEGIC, text)
                entry["result"] = "dependency"
            elif v != w.good_variant[c]:
                text = f"installing {c} ({v}) failed: incompatible with this environment"
                res.status, res.failure_class, res.failure_detail = (ResultStatus.FAILED,
                                                                     FailureClass.STRATEGIC, text)
                entry["result"] = "incompatible"
            else:
                self.installed[c] = v
                text = f"{c} ({v}) installed"
                entry["result"] = "installed"
            obs.append(self._obs("tool_result", text, parent=action.action_id))
        if op != "servicelab.inspect" and entry["result"] != "noop":
            # a verifiable change was attempted: the verifier checks the component's health (a no-op install could
            # change nothing and carries no query)
            q = OutcomeQuery(query_id=new_id("q"), metric=f"{HEALTHY}{c}", kind=OutcomeKind.BINARY, horizon_s=1.0,
                             issued_at=now + dur, goal_relevant=False, categories=[VERIFIABLE],
                             description=f"component healthy: {c}")
            self._pending[q.query_id] = q
            res.expected_outcomes.append(q)
            # the objective's acceptance share gained through this action (attributed, verified by the verifier)
            g = OutcomeQuery(query_id=new_id("q"), metric=f"{GAIN}{action.action_id}", kind=OutcomeKind.REAL,
                             horizon_s=1.0, issued_at=now + dur, goal_relevant=True,
                             description="acceptance-check share gained through this action")
            self._pending[g.query_id] = g
            res.expected_outcomes.append(g)
        entry["distance_after"] = self.distance()
        entry["share_after"] = self.pass_share()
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
        return {"name": "servicelab", "interface_version": self.interface_version, "provenance": "staging",
                "modalities": [Modality.API], "simulated_time": True, "live": False,
                "features": {"at_most_once_by_action_id": True}}

    def measure(self, queries: Sequence[OutcomeQuery]) -> List[OutcomeObservation]:
        # the environment itself never answers a verifiable query (the verifier does); the rest is unobservable
        now = self.clock.now()
        return [OutcomeObservation(q.query_id, OutcomeStatus.UNOBSERVABLE, observed_at=now, source="servicelab")
                for q in queries]


class SLVerifier:
    """Independent verifier: the feature's acceptance check (signed ``VerifiedOutcome``: share of passing tests) and
    the components' health checks (signed ``OutcomeObservation`` for ``servicelab.healthy.<c>`` queries)."""

    def __init__(self, env: SLWorld, task: TaskSpec, secret: bytes = b"servicelab-verifier-key"):
        self.env, self.task, self._secret = env, task, secret
        self.readings: List[Dict[str, float]] = []

    def _sign(self, o: Any) -> str:
        d = o.to_dict()
        d.pop("signature", None)
        return hmac.new(self._secret, json.dumps(d, sort_keys=True).encode(), hashlib.sha256).hexdigest()

    def verify(self, task: TaskSpec, force: bool = False) -> VerifiedOutcome:
        share = self.env.pass_share() if self.env.objective_id == task.objective_id else 0.0
        req = self.env.world.requires.get(self.env.feature, [])
        k = int(round(share * len(req)))
        st = GoalStatus.ACHIEVED if share >= 1.0 else GoalStatus.PENDING
        o = VerifiedOutcome(objective_id=task.objective_id, status=st, value=float(share), target=1.0,
                            evaluated_at=float(self.env.clock.now()),
                            notes=f"acceptance check ({self.env.feature}): {k} of {len(req)} tests pass")
        o.signature = self._sign(o)
        if not self.readings or self.readings[-1]["value"] != share:
            self.readings.append({"value": float(share), "t": float(o.evaluated_at)})
        return o

    def check_signature(self, outcome: VerifiedOutcome) -> bool:
        return (isinstance(outcome, VerifiedOutcome) and bool(outcome.signature)
                and hmac.compare_digest(outcome.signature, self._sign(outcome)))

    def measure(self, queries: Sequence[OutcomeQuery]) -> List[OutcomeObservation]:
        now = float(self.env.clock.now())
        out = []
        for q in queries:
            if q.metric.startswith(GAIN):
                aid = q.metric[len(GAIN):]
                e = next((x for x in self.env.log if x["action_id"] == aid), None)
                if e is None:
                    o = OutcomeObservation(q.query_id, OutcomeStatus.UNOBSERVABLE, observed_at=now,
                                           source="verifier:servicelab")
                else:
                    o = OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED,
                                           float(e.get("share_after", 0.0)) - float(e.get("share_before", 0.0)),
                                           observed_at=now, verified=True, source="verifier:servicelab",
                                           dedup_key=q.query_id)
                    o.signature = self._sign(o)
                out.append(o)
                continue
            if q.metric.startswith(HEALTHY):
                c = q.metric[len(HEALTHY):]
                o = OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, 1.0 if c in self.env.installed else 0.0,
                                       observed_at=now, verified=True, source="verifier:servicelab",
                                       dedup_key=q.query_id)
                o.signature = self._sign(o)
            else:
                o = OutcomeObservation(q.query_id, OutcomeStatus.UNOBSERVABLE, observed_at=now,
                                       source="verifier:servicelab")
            out.append(o)
        return out

    def check_measurement(self, obs: OutcomeObservation) -> bool:
        return (isinstance(obs, OutcomeObservation) and bool(obs.signature)
                and hmac.compare_digest(obs.signature, self._sign(obs)))


class SLPolicy:
    """Staging allow-list: exactly ServiceLab's operations of a staging task (same interface as WorkshopPolicy)."""

    OPS = tuple(install_tool(c) for c in NAMES) + ("servicelab.inspect",)

    def __init__(self) -> None:
        self._stopped, self.log, self.denied = False, [], 0

    def authorize(self, action, task, context=None):
        if self._stopped or task.mode == "live" or action.operation not in self.OPS:
            self.denied += 1
            return AuthorizationDecision(AuthVerdict.DENY, action.content_hash(),
                                         ["not a declared ServiceLab operation of a staging task"])
        return AuthorizationDecision(AuthVerdict.ALLOW, action.content_hash(), ["servicelab staging allow-list"],
                                     grant="servicelab")

    def check_grant(self, action, decision):
        return decision.verdict == AuthVerdict.ALLOW and decision.action_hash == action.content_hash()

    def check_primitive(self, op, action):
        return AuthorizationDecision(AuthVerdict.DENY if self._stopped else AuthVerdict.ALLOW)

    def record(self, action, result):
        self.log.append((action.action_id, result.status))

    def approvals(self):
        return []

    def resolve_approval(self, approval_id, approve, by, note=""):
        return AuthorizationDecision(AuthVerdict.DENY, reasons=["no approvals in ServiceLab"])

    def emergency_stop(self, reason, by):
        self._stopped = True

    def stopped(self):
        return self._stopped

    def revoke(self, scope, by):
        self._stopped = True

    def limits_state(self):
        return {}


def sl_task(feature: str, objective_id: str, *, max_decisions: int) -> TaskSpec:
    return TaskSpec(objective_id=objective_id, objective=objective_text(feature),
                    success={"metric": ACCEPT, "target": 1.0}, family="staging/servicelab",
                    interfaces=[Modality.API], limits=Limits(duration_s=30 * 24 * 3600.0, money=0.0,
                                                             max_decisions=int(max_decisions)),
                    measurement={"source": "SLVerifier"}, mode="staging")


class SLComputer:
    """``eval.competence.run_one``'s computer interface for family SL: one world per seed, persistent across the
    objectives of a run (same mechanics), an empty installation each time. ``problem`` is the feature."""

    def __init__(self, seed: int, clock: Any):
        self.env = SLWorld(seed, clock)
        self.clock = clock
        self.verifiers: Dict[str, SLVerifier] = {}
        self.policy = SLPolicy()

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int, **_: Any):
        if family != "SL":
            raise KeyError(family)
        if problem not in FEATURE_NAMES:
            raise KeyError(problem)
        self.env.new_objective(problem, objective_id)
        task = sl_task(problem, objective_id, max_decisions=max_decisions)
        v = self.verifiers[objective_id] = SLVerifier(self.env, task)
        return self.env, self.policy, v, task

    def close(self) -> None:
        pass


# ================================================================================================ measures
def objective_measures(env: SLWorld, objective_id: str, action_ids: Optional[Sequence[str]] = None,
                       experiment_flags: Optional[Sequence[bool]] = None) -> Dict[str, Any]:
    """Evaluation-only measures of one objective (from the world's own log; ``action_ids``: the chosen action of
    every decision in order, from the agent's records; a decision whose action never reached the world counts as not
    good). ``experiment_flags``: per decision, whether it was a designated experiment (ordinary decisions are
    measured separately)."""
    rows = [e for e in env.log if e.get("objective") == objective_id]
    by_id = {e["action_id"]: e for e in rows}
    ids = list(action_ids) if action_ids is not None else [e["action_id"] for e in rows]
    good = [bool(by_id[a]["good"]) if a in by_id else False for a in ids]
    res = [by_id[a]["result"] if a in by_id else "not_executed" for a in ids]
    flags = list(experiment_flags) if experiment_flags is not None else [False] * len(ids)
    ordinary = [g for g, x in zip(good, flags) if not x]
    exper = [g for g, x in zip(good, flags) if x]
    achieved_at = next((i for i, e in enumerate(rows) if e.get("share_after", 0.0) >= 1.0), None)
    gamma = 0.9
    # discounted verified return: the verified change of the acceptance share at each decision (sums to 1)
    ret, prev = 0.0, 0.0
    for i, e in enumerate(rows):
        s = float(e.get("share_after", prev))
        ret += gamma ** i * max(0.0, s - prev)
        prev = max(prev, s)
    return {"n_actions": len(rows), "achieved": achieved_at is not None,
            "decisions_to_achieve": None if achieved_at is None else achieved_at + 1,
            "final_share": prev, "discounted_return": ret,
            "good_rate": sum(good) / len(good) if good else 0.0,
            "good_rate_ordinary": sum(ordinary) / len(ordinary) if ordinary else None,
            "good_rate_experiment": sum(exper) / len(exper) if exper else None,
            "n_ordinary": len(ordinary), "n_experiment": len(exper),
            "results": dict((k, res.count(k)) for k in sorted(set(res))),
            "noops": res.count("noop"), "incompatible": res.count("incompatible"),
            "dependency": res.count("dependency"), "inspects": res.count("info"),
            "min_installs": env.world.min_installs(env.feature) if env.feature else None,
            "sequence": [f"{e['op'].split('.')[-1]}:{e['args'].get('component', '')}"
                         f"{'/' + e['args']['variant'] if e['args'].get('variant') else ''}={e['result']}"
                         for e in rows]}


def all_world_texts() -> List[str]:
    """Inventory of texts ServiceLab can produce (diagnostics only)."""
    out = [objective_text(f) for f in FEATURE_NAMES]
    for c in NAMES:
        others = [x for x in NAMES if x != c]
        for k in (0, 1, 2):
            for sub in itertools.combinations(others, k):
                out.append(f"{c} documentation: " + ("requires " + " and ".join(sub) if sub else "no prerequisites"))
    return out


# ================================================================================================ run
def lcl_measures(agent: Any, objective_id: str) -> Dict[str, Any]:
    """Per decision of the objective (from the agent's records): rule, LCL mode, authority, argmax change against
    the base distribution, intention."""
    rows = []
    for r in agent.store.trajectory(objective_id):
        d = r.decision
        if d is None or not isinstance(d.diagnostics, dict):
            continue
        sel = d.diagnostics.get("selection") or {}
        lc = sel.get("lcl") if isinstance(sel, dict) else None
        row: Dict[str, Any] = {"rule": d.exploration, "chosen": d.chosen_index,
                               "propensity": float(d.probabilities[d.chosen_index]) if d.probabilities else None,
                               "action": d.chosen.action_id, "op": d.chosen.operation,
                               "args": dict(d.chosen.arguments or {}), "provenance": d.chosen.provenance,
                               "n_candidates": len(d.candidates)}
        if isinstance(lc, dict):
            row.update(mode=lc.get("mode"), alpha=lc.get("alpha"), levels=lc.get("levels"),
                       argmax_changed=lc.get("argmax_changed"), intention=lc.get("intention"))
        rows.append(row)
    return {"decisions": rows}


def save_latest(agent: Any, run_dir: str, ck: str, i: int) -> str:
    """Save the agent after objective ``i`` into a new directory (checkpoints are immutable: saving again at the same
    path raises - until 2026-12-02 every save after the first objective failed silently, so ``agent_checkpoint`` held
    the weights after the FIRST objective only; found by the multiscale workstream, feat/cam-multiscale 84b77cd1c) and
    point ``ck`` (a symlink) at it; the previous one is removed."""
    import os
    import shutil
    path = os.path.join(run_dir, f"agent_checkpoint_obj{i:02d}")
    if os.path.isdir(path):
        shutil.rmtree(path)
    agent.save(path)
    old = os.path.realpath(ck) if os.path.islink(ck) else None
    tmp = ck + ".tmp"
    if os.path.lexists(tmp):
        os.remove(tmp)
    os.symlink(os.path.basename(path), tmp)
    if os.path.isdir(ck) and not os.path.islink(ck):
        shutil.rmtree(ck)                     # a directory left by the earlier (pre-fix) code
    os.replace(tmp, ck)
    if old and os.path.isdir(old) and os.path.realpath(old) != os.path.realpath(path):
        shutil.rmtree(old, ignore_errors=True)
    return path


def cmd_run(a: Any) -> int:
    import contextlib
    import os
    import time
    import torch
    from ..validation import OffsetClock
    from .competence import arm_config, build_arm, run_one
    torch.set_num_threads(max(1, int(a.threads)))
    root = os.path.abspath(a.root)
    run_dir = os.path.join(root, a.name)
    out_path = a.out or os.path.join(root, f"{a.name}.json")
    if not os.environ.get("PYTHONHASHSEED"):
        raise SystemExit("a paired run needs a fixed PYTHONHASHSEED in the environment")
    feats = [f.strip() for f in a.features.split(",") if f.strip()]
    for f in feats:
        if f not in FEATURE_NAMES:
            raise SystemExit(f"unknown feature {f!r}")
    plan = feats * int(a.passes)
    res: Dict[str, Any] = {"name": a.name, "arm_base": a.base, "seed": a.seed, "world": a.world, "plan": plan,
                           "run_dir": run_dir, "overrides": list(a.set), "objectives": [], "started": time.time(),
                           "python_hash_seed": os.environ.get("PYTHONHASHSEED", ""), "decisions": a.decisions,
                           "code": os.environ.get("CAM_LIVE_EVAL_COMMIT", "")}
    ck = os.path.join(run_dir, "agent_checkpoint")
    start = 0
    if a.resume and os.path.exists(out_path) and os.path.isdir(ck):
        with open(out_path) as f:
            prev = json.load(f)
        if prev.get("plan") == plan and prev.get("overrides") == list(a.set):
            res = prev
            start = len(prev.get("objectives", []))
            res.setdefault("resumed", []).append({"at_objective": start, "t": time.time()})
    elif os.path.isdir(run_dir):
        import shutil
        shutil.rmtree(run_dir)
    os.makedirs(run_dir, exist_ok=True)
    if start >= len(plan):
        print(json.dumps({"done": a.name}))
        return 0
    clock = OffsetClock()
    cfg = arm_config(a.base, a.seed, real=not a.cpu, sets=a.set, config=a.config)
    agent = build_arm(a.base, cfg, os.path.join(run_dir, "agent"), clock)
    if start > 0:
        res.setdefault("restore", []).append({"from": ck, "report": str(agent.load(ck))[:400]})
    elif a.init_from:
        res["init_from"] = {"path": a.init_from, "mode": a.init_mode,
                            "report": agent.init_from(a.init_from, a.init_mode)}
    res["agent_settings"] = {k: getattr(agent.settings, k) for k in ("selection_rule", "learning", "novelty",
                                                                     "proposer_k")}
    if getattr(agent, "lcl", None) is not None:
        res["lcl_config"] = dict(vars(agent.lcl.c))
    comp = SLComputer(a.world, clock)
    try:
        for i in range(start, len(plan)):
            feat = plan[i]
            oid = f"P-SL-{a.world}-{a.seed}-{i}"
            odir = os.path.join(run_dir, f"obj{i:02d}")
            try:
                r = run_one(agent, comp, "SL", feat, a.world, oid, odir, clock, max_decisions=a.decisions, k=a.k,
                            budget_s=a.objective_s, learn_budget_s=a.learn_budget_s)
            except Exception as e:  # noqa: BLE001 — recorded; the next objective still runs
                import traceback
                r = {"family": "SL", "problem": feat, "objective_id": oid, "error": f"{type(e).__name__}: {e}",
                     "traceback": traceback.format_exc()[-3000:]}
            traj = [x for x in agent.store.trajectory(oid) if x.decision is not None]
            ids = [x.decision.chosen.action_id for x in traj]
            flags = []
            for x in traj:
                sel = (x.decision.diagnostics or {}).get("selection") or {}
                lc = sel.get("lcl") if isinstance(sel, dict) else None
                flags.append(bool(isinstance(lc, dict) and lc.get("mode") in ("experiment", "probe")))
            r["feature"] = feat
            r["servicelab"] = objective_measures(comp.env, oid, ids, flags)
            r["lcl"] = lcl_measures(agent, oid)
            if getattr(agent, "lcl", None) is not None:
                r["lcl_state"] = agent.lcl.state.summary()
                r["lcl_updates"] = agent.lcl.updates
            res["objectives"].append(r)
            try:
                res["saved"] = save_latest(agent, run_dir, ck, i)
                res["saved_after_objective"] = i
            except Exception as e:  # noqa: BLE001 - recorded (it was silently suppressed before 2026-12-02)
                res.setdefault("save_errors", []).append({"objective": i, "error": f"{type(e).__name__}: {e}"[:300]})
            with open(out_path, "w") as f:
                json.dump(res, f, default=str, indent=1)
            w = r["servicelab"]
            print(json.dumps({"objective": oid, "feature": feat, "achieved": w["achieved"],
                              "return": round(w["discounted_return"], 3), "good": round(w["good_rate"], 3),
                              "good_ord": w["good_rate_ordinary"], "n": w["n_actions"], "error": r.get("error"),
                              "spd": r.get("seconds_per_decision"),
                              "alpha": (r.get("lcl_state") or {}).get("alpha")}), flush=True)
    finally:
        with contextlib.suppress(Exception):
            agent.close()
    res["wall_s"] = time.time() - res["started"]
    with open(out_path, "w") as f:
        json.dump(res, f, default=str, indent=1)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m cam_live.eval.servicelab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--name", required=True)
    r.add_argument("--base", default="C", help="eval.competence arm whose agent settings start the arm (A = frozen "
                                                "backbone acting directly)")
    r.add_argument("--world", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--features", default=",".join(TRAIN_FEATURES))
    r.add_argument("--passes", type=int, default=2)
    r.add_argument("--decisions", type=int, default=16)
    r.add_argument("--k", type=int, default=16)
    r.add_argument("--objective-s", type=float, default=3600.0)
    r.add_argument("--learn-budget-s", type=float, default=30.0)
    r.add_argument("--root", required=True)
    r.add_argument("--out", default="")
    r.add_argument("--config", default="")
    r.add_argument("--set", action="append", default=[])
    r.add_argument("--init-from", default="")
    r.add_argument("--init-mode", default="weights")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--cpu", action="store_true")
    r.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return cmd_run(a)
    return 2


if __name__ == "__main__":
    import sys
    sys.exit(main())
