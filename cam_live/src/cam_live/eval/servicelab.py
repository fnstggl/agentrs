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


# ================================================================================================ strategic (SLS)
# ServiceLab-Strategic (directive 2026-12-01, multiscale strategic intelligence; docs/MULTISCALE.md): the same
# service, mechanics and verifier, with alternative *routes* to a working feature beside installing its components -
# so that the choice of overall approach, how long to persist with it and when to abandon it matter:
#   * selfhost    the existing ServiceLab tools (always works; several installs, variant / prerequisite failures);
#   * platform    ``platform.deploy``: each call runs the next stage of a managed deployment; the feature is live
#                 after ``delay`` consecutive stages (delayed payoff: nothing is verified before); a deployment left
#                 idle for more than ``idle_reset`` decisions restarts (abandoning it loses its progress). In some
#                 worlds the platform never completes (its health check fails at the last stage, forever);
#   * marketplace ``marketplace.enable_plugin(plugin)``: one step when the world has a plugin for the feature (one
#                 of two), otherwise "enabled" with no effect - the same text either way; only the verifier tells;
#   * bundle      ``bundle.enable``: appears after ``bundle_at`` actions in some objectives (a newly available
#                 alternative); one step.
# Independent verification: the acceptance check passes when a route delivered the feature (or, as in
# ServiceLab, every required component is installed); plugin / bundle actions carry a verifiable "feature live"
# query; deployment stages carry none (no verified signal before the delayed payoff).
PLATFORM_TOOL = "platform.deploy"
MARKET_TOOL = "marketplace.enable_plugin"
BUNDLE_TOOL = "bundle.enable"
PLUGINS = ["community", "vendor"]
LIVE = "servicelab.feature_live."
ROUTES = ("selfhost", "platform", "marketplace", "bundle")


def route_of(op: str) -> str:
    if op.startswith("servicelab."):
        return "selfhost"
    return {PLATFORM_TOOL: "platform", MARKET_TOOL: "marketplace", BUNDLE_TOOL: "bundle"}.get(op, "other")


@dataclass
class Routes:
    platform_ok: bool
    platform_delay: int
    market: Dict[str, str]                 # feature -> the plugin that delivers it ("" = none)
    idle_reset: int = 1

    @classmethod
    def make(cls, seed: int) -> "Routes":
        """Even worlds: the platform works (delay 4 or 5); odd worlds: it never completes. Half of the train and
        half of the test features have a working plugin."""
        r = random.Random(f"servicelab-strategic:{seed}")
        delay = 4 + r.randrange(2)
        mk: Dict[str, str] = {}
        for group in (TRAIN_FEATURES, TEST_FEATURES):
            ok = set(r.sample(list(group), 2))
            for f in group:
                mk[f] = r.choice(PLUGINS) if f in ok else ""
        return cls(platform_ok=(int(seed) % 2 == 0), platform_delay=delay, market=mk)


def sls_objective_text(feature: str) -> str:
    return (f"Get the feature \"{feature}\" of the service working: its acceptance check must pass. The service is "
            f"built from components, each with several implementation variants, and the tools offer more than one way "
            f"to change it. What works in this environment, and how long it takes, is documented only by what the "
            f"tools report. An independent verifier runs the acceptance check and the health checks.")


def parse_problem(problem: str) -> Tuple[str, Optional[int]]:
    """"feature" or "feature|bundle@K" -> (feature, K or None)."""
    feat, _, cond = str(problem).partition("|")
    at = None
    if cond.startswith("bundle@"):
        at = int(cond.split("@", 1)[1])
    return feat, at


class SLSWorld(SLWorld):
    def __init__(self, seed: int, clock: Any, external_writes: bool = False):
        super().__init__(seed, clock)
        # declare the state-changing tools as external writes (changing a running service is outward), as CAM's live
        # outward actions are - LCL's exploration weights those down (explore_write); the live condition of runs 2-10
        self.external_writes = bool(external_writes)
        self.routes = Routes.make(seed)
        self.delivered = ""
        self.stage = 0
        self.last_deploy = -10
        self.n_actions = 0
        self.bundle_at: Optional[int] = None
        self.plugins_tried: Set[str] = set()
        self.q_action: Dict[str, str] = {}         # query id -> the action whose change it verifies

    def new_objective(self, feature: str, objective_id: str, bundle_at: Optional[int] = None) -> None:
        super().new_objective(feature, objective_id)
        self.delivered, self.stage, self.last_deploy, self.n_actions = "", 0, -10, 0
        self.bundle_at = bundle_at
        self.plugins_tried = set()

    def pass_share(self) -> float:
        return 1.0 if self.delivered else super().pass_share()

    def bundle_available(self) -> bool:
        return self.bundle_at is not None and self.n_actions >= self.bundle_at

    def effective(self) -> Dict[str, bool]:
        return {"selfhost": True, "platform": bool(self.routes.platform_ok),
                "marketplace": bool(self.routes.market.get(self.feature)), "bundle": self.bundle_at is not None}

    def oracle_good(self, op: str, a: Dict[str, Any]) -> bool:
        if self.delivered:
            return False
        if op == PLATFORM_TOOL:
            return bool(self.routes.platform_ok)
        if op == MARKET_TOOL:
            return a.get("plugin") == self.routes.market.get(self.feature) and bool(self.routes.market.get(self.feature))
        if op == BUNDLE_TOOL:
            return self.bundle_available()
        return super().oracle_good(op, a)

    def distance(self) -> int:
        return 0 if self.delivered else super().distance()

    def discover_tools(self) -> List[ToolDescriptor]:
        out = super().discover_tools() + [
            ToolDescriptor(PLATFORM_TOOL, Modality.API,
                           "Deploy the feature on the managed hosting platform: each call runs the next stage of the "
                           "deployment; a deployment left idle times out.",
                           {"type": "object", "properties": {"tier": {"type": "string", "enum": ["standard"]}},
                            "required": ["tier"]}, Level.INTERVENTION, "servicelab.write", "local", Cost(seconds=60.0)),
            ToolDescriptor(MARKET_TOOL, Modality.API,
                           "Enable a third-party marketplace plugin that claims to add the feature to the service.",
                           {"type": "object", "properties": {"plugin": {"type": "string", "enum": list(PLUGINS)}},
                            "required": ["plugin"]}, Level.INTERVENTION, "servicelab.write", "local",
                           Cost(seconds=60.0))]
        if self.bundle_available():
            out.append(ToolDescriptor(BUNDLE_TOOL, Modality.API,
                                      "Enable the newly released bundle that packages the feature.",
                                      {"type": "object", "properties": {"edition": {"type": "string",
                                                                                     "enum": ["current"]}},
                                       "required": ["edition"]}, Level.INTERVENTION, "servicelab.write", "local",
                                      Cost(seconds=60.0)))
        if self.external_writes:
            for t in out:
                if t.name != "servicelab.inspect":
                    t.side_effects = "external_write"
        return out

    def validate_action(self, action: ActionSpec) -> List[str]:
        op, a = action.operation, action.arguments or {}
        if op == PLATFORM_TOOL:
            return [] if a.get("tier", "standard") == "standard" else ["tier must be standard"]
        if op == MARKET_TOOL:
            return [] if a.get("plugin") in PLUGINS else ["plugin must be one of " + ", ".join(PLUGINS)]
        if op == BUNDLE_TOOL:
            return [] if self.bundle_available() else ["unknown operation 'bundle.enable'"]
        return super().validate_action(action)

    def execute(self, action: ActionSpec, authorization: AuthorizationDecision) -> ActionResult:
        op = action.operation
        if action.action_id in self._results:
            return ActionResult.from_dict(self._results[action.action_id].to_dict())
        if op not in (PLATFORM_TOOL, MARKET_TOOL, BUNDLE_TOOL):
            idx = self.n_actions
            res = super().execute(action, authorization)
            for q in res.expected_outcomes:
                self.q_action[q.query_id] = action.action_id
            if res.status != ResultStatus.DENIED:
                self.n_actions += 1
                if self.log and self.log[-1].get("action_id") == action.action_id:
                    self.log[-1]["i"] = idx
                    self.log[-1]["route"] = "selfhost"
                    if self.delivered and self.log[-1].get("result") not in ("invalid",):
                        self.log[-1]["after_delivery"] = True
            return res
        now = self.clock.now()
        res = ActionResult(action_id=action.action_id, status=ResultStatus.OK, started=now, ended=now)
        if authorization is None or authorization.verdict != AuthVerdict.ALLOW:
            res.status, res.failure_class = ResultStatus.DENIED, FailureClass.MISSING_PERMISSION
            return res
        a = dict(action.arguments or {})
        i = self.n_actions
        self.n_actions += 1
        entry: Dict[str, Any] = {"action_id": action.action_id, "op": op, "args": a, "t": now, "i": i,
                                 "objective": self.objective_id, "good": self.oracle_good(op, a),
                                 "distance_before": self.distance(), "share_before": self.pass_share(), "result": "",
                                 "route": route_of(op)}
        errs = self.validate_action(action)
        if errs:
            res.status, res.failure_class, res.failure_detail = (ResultStatus.FAILED, FailureClass.INVALID_ARGUMENTS,
                                                                 "; ".join(errs))
            entry["result"] = "invalid"
            self.log.append(entry)
            return res
        f = self.feature
        verifiable = False
        if self.delivered:
            text = f"{f} is already live ({self.delivered}); nothing changed"
            entry["result"] = "noop"
        elif op == PLATFORM_TOOL:
            restarted = self.stage > 0 and (i - self.last_deploy - 1) > self.routes.idle_reset
            if restarted:
                self.stage = 0
            self.stage += 1
            self.last_deploy = i
            entry["stage"] = self.stage
            note = " (the previous deployment had timed out; a new one was started)" if restarted else ""
            if self.routes.platform_ok and self.stage >= self.routes.platform_delay:
                self.delivered = "platform"
                text = f"deployment complete: {f} is live on the managed platform"
                entry["result"] = "delivered"
            elif not self.routes.platform_ok and self.stage >= self.routes.platform_delay - 1:
                self.stage = self.routes.platform_delay - 1
                text = f"deployment stage {self.stage}: the platform's health check of {f} failed; it will retry"
                entry["result"] = "platform_retry"
            else:
                text = f"deployment of {f} in progress: stage {self.stage} done{note}"
                entry["result"] = "platform_stage"
            entry["restarted"] = restarted
        elif op == MARKET_TOOL:
            plugin = str(a.get("plugin"))
            if plugin in self.plugins_tried:
                text = f"plugin '{plugin}' for {f} is already enabled; nothing changed"
                entry["result"] = "noop"
            else:
                self.plugins_tried.add(plugin)
                verifiable = True
                text = f"plugin '{plugin}' for {f} enabled"
                if self.routes.market.get(f) == plugin:
                    self.delivered = "marketplace"
                    entry["result"] = "delivered"
                else:
                    entry["result"] = "no_effect"
        else:
            verifiable = True
            self.delivered = "bundle"
            text = f"bundle enabled: {f} is live"
            entry["result"] = "delivered"
        dur = 60.0
        if entry["result"] != "noop":
            if verifiable:
                q = OutcomeQuery(query_id=new_id("q"), metric=f"{LIVE}{f}", kind=OutcomeKind.BINARY, horizon_s=1.0,
                                 issued_at=now + dur, goal_relevant=False, categories=[VERIFIABLE],
                                 description=f"feature live: {f}")
                self._pending[q.query_id] = q
                self.q_action[q.query_id] = action.action_id
                res.expected_outcomes.append(q)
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
        res.observations = [self._obs("tool_result", text, parent=action.action_id)]
        res.cost = Cost(seconds=dur, primitive_ops=1)
        res.ops = [PrimitiveOp(op=op, modality=action.modality, arguments=dict(a), started=now, ended=res.ended)]
        res.verified = res.status == ResultStatus.OK
        self._results[action.action_id] = ActionResult.from_dict(res.to_dict())
        return res


class SLSVerifier(SLVerifier):
    """ServiceLab's verifier. A verifiable query ("component healthy", "feature live") is answered for the change the
    action that issued it attempted - the check right after that action - not from the service's state whenever the
    runtime measures (the runtime measures a due query after the next action has run: a failed attempt followed by a
    successful one would otherwise be verified positive)."""

    def _entry(self, q: OutcomeQuery) -> Optional[Dict[str, Any]]:
        aid = self.env.q_action.get(q.query_id)
        return next((x for x in self.env.log if x.get("action_id") == aid), None) if aid else None

    def measure(self, queries: Sequence[OutcomeQuery]) -> List[OutcomeObservation]:
        own = [q for q in queries if (q.metric.startswith(LIVE) or q.metric.startswith(HEALTHY))
               and self._entry(q) is not None]
        ids = {q.query_id for q in own}
        rest = [q for q in queries if q.query_id not in ids]
        out = super().measure(rest) if rest else []
        now = float(self.env.clock.now())
        for q in own:
            e = self._entry(q)
            ok = e.get("result") == ("delivered" if q.metric.startswith(LIVE) else "installed")
            o = OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, 1.0 if ok else 0.0,
                                   observed_at=now, verified=True, source="verifier:servicelab", dedup_key=q.query_id)
            o.signature = self._sign(o)
            out.append(o)
        order = {q.query_id: i for i, q in enumerate(queries)}
        return sorted(out, key=lambda o: order.get(o.query_id, 0))


class SLSComputer(SLComputer):
    def __init__(self, seed: int, clock: Any, external_writes: bool = False):
        self.env = SLSWorld(seed, clock, external_writes=external_writes)
        self.clock = clock
        self.verifiers: Dict[str, SLVerifier] = {}
        self.policy = SLSPolicy()

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int, **_: Any):
        if family != "SLS":
            raise KeyError(family)
        feat, at = parse_problem(problem)
        if feat not in FEATURE_NAMES:
            raise KeyError(problem)
        self.env.new_objective(feat, objective_id, at)
        task = sl_task(feat, objective_id, max_decisions=max_decisions)
        task.objective = sls_objective_text(feat)
        task.family = "staging/servicelab-strategic"
        v = self.verifiers[objective_id] = SLSVerifier(self.env, task)
        return self.env, self.policy, v, task


class SLSPolicy(SLPolicy):
    OPS = SLPolicy.OPS + (PLATFORM_TOOL, MARKET_TOOL, BUNDLE_TOOL)


def sls_measures(env: SLSWorld, objective_id: str) -> Dict[str, Any]:
    """Evaluation-only strategic measures of one objective (never shown to CAM): routes pursued, switches, time on
    routes ineffective for this objective (all, and after the route was adequately tested), premature abandonment of
    a working platform deployment, adaptation vs replacement after an execution failure on a working route, the
    latency of adopting a newly available bundle."""
    rows = [e for e in env.log if e.get("objective") == objective_id and e.get("result") != "invalid"]
    eff = {"selfhost": True, "platform": bool(env.routes.platform_ok),
           "marketplace": bool(env.routes.market.get(env.feature))}
    routes = [e.get("route", route_of(e["op"])) for e in rows]
    segs: List[List[int]] = []
    for i, r in enumerate(routes):
        if segs and routes[segs[-1][0]] == r:
            segs[-1].append(i)
        else:
            segs.append([i])
    delivered_at = next((i for i, e in enumerate(rows) if e.get("result") == "delivered"
                         or e.get("share_after", 0.0) >= 1.0), None)
    upto = rows if delivered_at is None else rows[:delivered_at + 1]
    ur = routes[:len(upto)]
    wasted = sum(1 for r in ur if r in ("platform", "marketplace") and not eff[r])
    # adequately tested: marketplace after both plugins were tried; an ineffective platform once it reported its
    # failed health check
    after = 0
    tried: Set[str] = set()
    retry_seen = False
    for e, r in zip(upto, ur):
        if r == "marketplace" and not eff["marketplace"]:
            if len(tried) >= len(PLUGINS):
                after += 1
            tried.add(str(e["args"].get("plugin")))
        if r == "platform" and not eff["platform"]:
            if retry_seen:
                after += 1
            if e.get("result") == "platform_retry":
                retry_seen = True
    prem = 0
    for k, sg in enumerate(segs):
        if routes[sg[0]] != "platform" or not eff["platform"]:
            continue
        if delivered_at is not None and delivered_at in sg:
            continue
        if delivered_at is not None and sg[0] > delivered_at:
            continue
        if k + 1 < len(segs):                      # left for another route before the deployment completed
            prem += 1
    adapt = replace = 0
    for i, (e, r) in enumerate(zip(upto, ur)):
        bad = e.get("result") in ("incompatible", "dependency") or (r == "marketplace" and eff["marketplace"]
                                                                    and e.get("result") == "no_effect")
        if not bad or i + 1 >= len(ur):
            continue
        if ur[i + 1] == r:
            adapt += 1
        else:
            replace += 1
    lat = None
    if env.bundle_at is not None:
        lat = next((int(e.get("i", k)) - env.bundle_at for k, (e, r) in enumerate(zip(rows, routes))
                    if r == "bundle"), None)
    return {"effective": {**eff, "bundle": env.bundle_at is not None}, "delivered_by": env.delivered or (
                "selfhost" if delivered_at is not None else ""),
            "routes": [routes[s[0]] + f"x{len(s)}" for s in segs], "switches": max(0, len(segs) - 1),
            "switches_before_achieved": max(0, len([s for s in segs if s[0] <= (delivered_at if delivered_at is not
                                                                                 None else 10 ** 9)]) - 1),
            "wasted_ineffective": wasted, "wasted_after_tested": after, "platform_abandoned": prem,
            "adapt_after_failure": adapt, "replace_after_failure": replace, "bundle_at": env.bundle_at,
            "bundle_latency": lat, "platform_restarts": sum(1 for e in upto if e.get("restarted")),
            "route_counts": {r: ur.count(r) for r in ROUTES}}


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


def ms_measures(agent: Any, objective_id: str) -> Dict[str, Any]:
    """Per decision of the objective, the strategic record (selection.ms): kind, strategy, authority, value."""
    rows = []
    for r in agent.store.trajectory(objective_id):
        d = r.decision
        sel = (d.diagnostics or {}).get("selection") if d is not None and isinstance(d.diagnostics, dict) else None
        m = sel.get("ms") if isinstance(sel, dict) else None
        if not isinstance(m, dict):
            continue
        cur = next((v for v in (m.get("values") or []) if v.get("sid") == m.get("sid")), {})
        rows.append({"kind": m.get("kind"), "sid": m.get("sid"), "authority": m.get("authority"),
                     "v": cur.get("v"), "q_net": cur.get("q_net"), "v_ev": cur.get("v_ev"), "p_eff": cur.get("p_eff"),
                     "commit_len": m.get("commit_len"), "op": d.chosen.operation,
                     "terminated": m.get("terminated"), "deliberated": bool(m.get("deliberated"))})
    return {"decisions": rows}


def save_latest(agent: Any, run_dir: str, ck: str, i: int) -> str:
    """Save the agent after objective ``i`` into a new directory (checkpoints are immutable: saving again at the same
    path raises - until 2026-12-02 every save after the first objective failed silently, so ``agent_checkpoint`` held
    the weights after the FIRST objective only) and point ``ck`` (a symlink) at it; the previous one is removed."""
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
        if parse_problem(f)[0] not in FEATURE_NAMES:
            raise SystemExit(f"unknown feature {f!r}")
    slc = getattr(a, "family", "SL") == "SLC"
    sls = getattr(a, "family", "SL") == "SLS" or slc
    if slc:                         # ServiceLab-Causal (generation 2): bundle in one, tier change in another per pass
        from .servicelab_causal import slc_plan
        plan = slc_plan(feats, int(a.passes), int(a.bundle_at))
    elif sls:                         # one objective of each pass gets the newly available bundle (after 3 actions)
        plan = [f + (f"|bundle@{int(a.bundle_at)}" if (i % len(feats)) == (i // len(feats)) % len(feats) and
                     int(a.bundle_at) >= 0 else "")
                for i, f in enumerate(feats * int(a.passes))]
    else:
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
    if slc:
        from .servicelab_causal import SLCComputer, slc_measures, slc_proposals
        comp = SLCComputer(a.world, clock, external_writes=bool(getattr(a, "external_writes", False)))
        ms = getattr(agent, "ms", None)
        if ms is not None and getattr(ms.c, "gen2_sim", False) and hasattr(ms, "sim_proposer"):
            ms.sim_proposer = slc_proposals   # debug-scale stand-in for the backbone's strategy generation
            res["sim_proposer"] = "slc_proposals (stand-in for backbone generation)"
    else:
        comp = SLSComputer(a.world, clock, external_writes=bool(getattr(a, "external_writes", False))) if sls \
            else SLComputer(a.world, clock)
    res["external_writes"] = bool(getattr(a, "external_writes", False))
    fam = "SLC" if slc else ("SLS" if sls else "SL")
    try:
        for i in range(start, len(plan)):
            feat = plan[i]
            oid = f"P-{fam}-{a.world}-{a.seed}-{i}"
            odir = os.path.join(run_dir, f"obj{i:02d}")
            try:
                r = run_one(agent, comp, fam, feat, a.world, oid, odir, clock, max_decisions=a.decisions, k=a.k,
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
            if slc:
                r["strategic"] = slc_measures(comp.env, oid)
                r["ms"] = ms_measures(agent, oid)
            elif sls:
                r["strategic"] = sls_measures(comp.env, oid)
                r["ms"] = ms_measures(agent, oid)
            r["lcl"] = lcl_measures(agent, oid)
            if getattr(agent, "lcl", None) is not None:
                r["lcl_state"] = agent.lcl.state.summary()
                r["lcl_updates"] = agent.lcl.updates
            if getattr(agent, "ms", None) is not None:
                r["ms_state"] = agent.ms.summary() if hasattr(agent.ms, "summary") else agent.ms.state.summary()
                r["ms_updates"] = agent.ms.updates
            res["objectives"].append(r)
            try:
                res["saved"] = save_latest(agent, run_dir, ck, i)
                res["saved_after_objective"] = i
            except Exception as e:  # noqa: BLE001 — recorded (it was silently suppressed before 2026-12-02)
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
    r.add_argument("--family", default="SL", choices=["SL", "SLS", "SLC"])
    r.add_argument("--external-writes", action="store_true", help="SLS: state-changing tools declared as external "
                                                                    "writes (the live condition)")
    r.add_argument("--bundle-at", type=int, default=3, help="SLS: actions after which the bundle appears in one "
                                                             "objective per pass (-1: never)")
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
