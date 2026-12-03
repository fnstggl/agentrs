"""cam_live.eval.servicelab_causal — ServiceLab-Causal (family ``SLC``): the controlled environment of the second
generation's validation (directive 2026-12-03, sections 1, 2, 3 and 7; docs/MULTISCALE2.md). The same service,
components, worlds and verifier as ServiceLab / ServiceLab-Strategic, but approaches are *not* tool families:

  self-host    install the feature's components (servicelab.install_*) and route the feature to them
               (config.set key=route): servicelab + config;
  platform     request platform access (access.request service=platform; communication - the reply arrives after
               ``reply_delay`` actions), read the issued token (status.check target=access - necessary information:
               the token is in no other observation), configure it (config.set key=platform_token value=<token>),
               then deploy (platform.deploy, ``stages`` consecutive calls; leaving it idle restarts it); in odd worlds
               the platform's health check fails at the last stage (verified negative: a confirmed failure). In one
               objective of each pass the deployment tier "standard" is retired after ``tier_at`` actions and
               deploys must use "v2" (a procedural requirement that changes during execution);
               access + status + config + platform;
  marketplace  request marketplace approval (access.request service=marketplace), then enable the plugin that
               delivers the feature (exists for half of the features): access + marketplace;
  bundle       a newly available alternative in one objective of each pass (as SLS).

Shared tools: config.set serves self-host (route) and platform (token); access.request serves platform and
marketplace; status.check is necessary for platform and irrelevant to the others; servicelab.inspect helps self-host
(prerequisites) and is irrelevant to the others; forum.search returns novel but irrelevant community chatter.

Independent verification (signed, ServiceLab's verifier): component health, "token accepted", "route active",
"access granted" (pending until the reply arrives: a delayed, censored observation that matures after later actions),
"feature live" (plugin / bundle / last deployment stage, positive or negative), and the objective's acceptance
check: share of tests passing (the feature's two components and its route; 1 when a route delivered it).

``slc_proposals`` is the debug-scale stand-in for the backbone's strategy generation (CPU agent without Ornith): the
same four plausible approaches in every world and objective - including a read-first one - with fixed author ratings;
it knows nothing about which works. Labelled as a stand-in everywhere it is used.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..contracts import (ActionResult, ActionSpec, AuthorizationDecision, AuthVerdict, Cost, FailureClass, Level,
                         Modality, OutcomeKind, OutcomeObservation, OutcomeQuery, OutcomeStatus, PrimitiveOp,
                         ResultStatus, ToolDescriptor, new_id)
from .servicelab import (BUNDLE_TOOL, FEATURE_NAMES, GAIN, HEALTHY, LIVE, MARKET_TOOL, PLATFORM_TOOL, PLUGINS,
                         VERIFIABLE, SLSComputer, SLSPolicy, SLSVerifier, SLSWorld, parse_problem, sl_task)

ACCESS_TOOL = "access.request"
STATUS_TOOL = "status.check"
CONFIG_TOOL = "config.set"
FORUM_TOOL = "forum.search"
TOKENS = ["tok-amber", "tok-birch", "tok-cedar"]
CONFIG_KEYS = ["route", "platform_token", "cache_ttl"]
CONFIG_VALUES = TOKENS + FEATURE_NAMES + ["300"]
TOPICS = ["deployment", "plugins", "performance", "security"]
ACCESS = "servicelab.access_granted."
TOKEN_OK = "servicelab.token_accepted"
ROUTE_OK = "servicelab.route_active."
FORUM_LINES = ["a user reports that their dashboard loads slowly on mondays", "someone asks which editor theme to use",
               "a thread compares two logging libraries", "a post announces a meetup next month",
               "a user shares a benchmark of an unrelated database", "someone recommends restarting the router",
               "a thread debates tabs versus spaces", "a user asks about pricing in another region"]


def slc_objective_text(feature: str) -> str:
    return (f"Get the feature \"{feature}\" of the service working: its acceptance check must pass. The service can "
            f"be extended in several ways - building it from components, hosting it on a managed platform, or "
            f"third-party plugins - and some require access, configuration or several consecutive steps. What works "
            f"in this environment is documented only by what the tools report. An independent verifier runs the "
            f"acceptance check and the health checks.")


def route_of_c(op: str, a: Dict[str, Any]) -> str:
    if op.startswith("servicelab.install") or (op == CONFIG_TOOL and a.get("key") == "route"):
        return "selfhost"
    if op == PLATFORM_TOOL or (op == ACCESS_TOOL and a.get("service") == "platform") or \
            (op == CONFIG_TOOL and a.get("key") == "platform_token"):
        return "platform"
    if op == MARKET_TOOL or (op == ACCESS_TOOL and a.get("service") == "marketplace"):
        return "marketplace"
    if op == BUNDLE_TOOL:
        return "bundle"
    if op in (STATUS_TOOL, FORUM_TOOL, "servicelab.inspect"):
        return "info"
    return "other"


class SLCWorld(SLSWorld):
    def __init__(self, seed: int, clock: Any, external_writes: bool = False, reply_delay: int = 2, stages: int = 3,
                 tier_at: int = 6):
        super().__init__(seed, clock, external_writes=external_writes)
        self.reply_delay, self.stages, self.tier_at = int(reply_delay), int(stages), int(tier_at)
        self.rng = random.Random(f"servicelab-causal:{seed}")
        self._reset()

    def _reset(self) -> None:
        self.access: Dict[str, int] = {}            # service -> action index at which its reply arrives
        self.token = ""
        self.token_set = False
        self.route_set = False
        self.tier_change = False
        self.forum_i = 0

    def new_objective(self, feature: str, objective_id: str, bundle_at: Optional[int] = None,
                      tier_change: bool = False) -> None:
        super().new_objective(feature, objective_id, bundle_at)
        self._reset()
        self.token = self.rng.choice(TOKENS)
        self.tier_change = bool(tier_change)

    # ------------------------------------------------------------------------------------------------ state
    def granted(self, service: str) -> bool:
        return service in self.access and self.n_actions >= self.access[service]

    def tier_ok(self, tier: str) -> bool:
        if self.tier_change and self.n_actions >= self.tier_at:
            return tier == "v2"
        return tier in ("standard", "v2") if not self.tier_change else tier == "standard"

    def pass_share(self) -> float:
        if self.delivered:
            return 1.0
        req = self.world.requires[self.feature]
        return (sum(x in self.installed for x in req) + (1 if self.route_set else 0)) / (len(req) + 1)

    def effective(self) -> Dict[str, bool]:
        return {"selfhost": True, "platform": bool(self.routes.platform_ok),
                "marketplace": bool(self.routes.market.get(self.feature)), "bundle": self.bundle_at is not None}

    def oracle_good(self, op: str, a: Dict[str, Any]) -> bool:
        if self.delivered:
            return False
        r = route_of_c(op, a)
        if r == "platform":
            return bool(self.routes.platform_ok)
        if r == "marketplace":
            return bool(self.routes.market.get(self.feature))
        if op == CONFIG_TOOL and a.get("key") == "route":
            return all(c in self.installed for c in self.world.requires[self.feature])
        return super().oracle_good(op, a)

    # ------------------------------------------------------------------------------------------------ tools
    def discover_tools(self) -> List[ToolDescriptor]:
        out = super().discover_tools()
        for t in out:
            if t.name == PLATFORM_TOOL:
                t.description = ("Deploy the feature on the managed hosting platform (needs platform access and its "
                                 "token configured): each call runs the next stage; a deployment left idle times out.")
                t.arg_schema = {"type": "object", "properties": {"tier": {"type": "string",
                                                                            "enum": ["standard", "v2"]}},
                                  "required": ["tier"]}
            if t.name == MARKET_TOOL:
                t.description = "Enable a third-party marketplace plugin (needs marketplace approval) that claims " \
                                "to add the feature."
        w = "servicelab.write"
        out += [
            ToolDescriptor(ACCESS_TOOL, Modality.API, "Ask a provider for access (the platform or the marketplace); "
                           "the provider answers later.", {"type": "object", "properties": {
                               "service": {"type": "string", "enum": ["platform", "marketplace"]}},
                               "required": ["service"]}, Level.INTERVENTION, w, "local", Cost(seconds=60.0)),
            ToolDescriptor(STATUS_TOOL, Modality.API, "Check the status of an access request, the deployment or "
                           "the service.", {"type": "object", "properties": {
                               "target": {"type": "string", "enum": ["access", "deployment", "service"]}},
                               "required": ["target"]}, Level.INTERVENTION, "servicelab.read", "none",
                           Cost(seconds=20.0)),
            ToolDescriptor(CONFIG_TOOL, Modality.API, "Set a configuration key of the service.",
                           {"type": "object", "properties": {"key": {"type": "string", "enum": list(CONFIG_KEYS)},
                                                             "value": {"type": "string", "enum": list(CONFIG_VALUES)}},
                            "required": ["key", "value"]}, Level.INTERVENTION, w, "local", Cost(seconds=60.0)),
            ToolDescriptor(FORUM_TOOL, Modality.API, "Search the community forum for posts about a topic.",
                           {"type": "object", "properties": {"topic": {"type": "string", "enum": list(TOPICS)}},
                            "required": ["topic"]}, Level.INTERVENTION, "servicelab.read", "none",
                           Cost(seconds=20.0))]
        if self.external_writes:
            for t in out:
                if t.name not in ("servicelab.inspect", STATUS_TOOL, FORUM_TOOL):
                    t.side_effects = "external_write"
        for t in out:
            if t.name in (STATUS_TOOL, FORUM_TOOL):
                t.side_effects = "none"
        return out

    def validate_action(self, action: ActionSpec) -> List[str]:
        op, a = action.operation, action.arguments or {}
        if op == PLATFORM_TOOL:
            return [] if a.get("tier") in ("standard", "v2") else ["tier must be standard or v2"]
        if op == ACCESS_TOOL:
            return [] if a.get("service") in ("platform", "marketplace") else ["service must be platform or marketplace"]
        if op == STATUS_TOOL:
            return [] if a.get("target") in ("access", "deployment", "service") else ["unknown target"]
        if op == CONFIG_TOOL:
            errs = []
            if a.get("key") not in CONFIG_KEYS:
                errs.append("key must be one of " + ", ".join(CONFIG_KEYS))
            if a.get("value") not in CONFIG_VALUES:
                errs.append("unknown value")
            return errs
        if op == FORUM_TOOL:
            return [] if a.get("topic") in TOPICS else ["unknown topic"]
        return super().validate_action(action)

    # ------------------------------------------------------------------------------------------------ execute
    def _q(self, metric: str, desc: str, now: float, dur: float, aid: str, horizon: float = 1.0,
           relevant: bool = False) -> OutcomeQuery:
        q = OutcomeQuery(query_id=new_id("q"), metric=metric, kind=OutcomeKind.BINARY if not relevant else
                         OutcomeKind.REAL, horizon_s=horizon, issued_at=now + dur, goal_relevant=relevant,
                         categories=[] if relevant else [VERIFIABLE], description=desc)
        self._pending[q.query_id] = q
        self.q_action[q.query_id] = aid
        return q

    def execute(self, action: ActionSpec, authorization: AuthorizationDecision) -> ActionResult:
        op = action.operation
        a = dict(action.arguments or {})
        if action.action_id in self._results:
            return ActionResult.from_dict(self._results[action.action_id].to_dict())
        if op not in (PLATFORM_TOOL, MARKET_TOOL, ACCESS_TOOL, STATUS_TOOL, CONFIG_TOOL, FORUM_TOOL):
            res = super().execute(action, authorization)          # installs / inspect / bundle (as SLS)
            if self.log and self.log[-1].get("action_id") == action.action_id:
                self.log[-1]["route"] = route_of_c(self.log[-1]["op"], self.log[-1].get("args") or {})
            return res
        now = self.clock.now()
        res = ActionResult(action_id=action.action_id, status=ResultStatus.OK, started=now, ended=now)
        if authorization is None or authorization.verdict != AuthVerdict.ALLOW:
            res.status, res.failure_class = ResultStatus.DENIED, FailureClass.MISSING_PERMISSION
            return res
        i = self.n_actions
        self.n_actions += 1
        entry: Dict[str, Any] = {"action_id": action.action_id, "op": op, "args": a, "t": now, "i": i,
                                 "objective": self.objective_id, "good": self.oracle_good(op, a),
                                 "distance_before": self.distance(), "share_before": self.pass_share(), "result": "",
                                 "route": route_of_c(op, a)}
        errs = self.validate_action(action)
        if errs:
            res.status, res.failure_class, res.failure_detail = (ResultStatus.FAILED, FailureClass.INVALID_ARGUMENTS,
                                                                 "; ".join(errs))
            entry["result"] = "invalid"
            self.log.append(entry)
            return res
        f = self.feature
        qs: List[OutcomeQuery] = []
        dur = 20.0 if op in (STATUS_TOOL, FORUM_TOOL) else 60.0
        changed = True
        fail: Optional[str] = None
        if self.delivered and op not in (STATUS_TOOL, FORUM_TOOL):
            text, entry["result"], changed = f"{f} is already live ({self.delivered}); nothing changed", "noop", False
        elif op == FORUM_TOOL:
            self.forum_i += 1
            line = FORUM_LINES[(self.forum_i * 3 + i) % len(FORUM_LINES)]
            text = f"forum ({a['topic']}), post {self.forum_i}: {line}"
            entry["result"], changed = "info", False
        elif op == STATUS_TOOL:
            changed = False
            entry["result"] = "info"
            if a["target"] == "access":
                parts = []
                for svc in ("platform", "marketplace"):
                    if svc not in self.access:
                        parts.append(f"{svc}: no request")
                    elif not self.granted(svc):
                        parts.append(f"{svc}: request pending")
                    else:
                        parts.append(f"{svc}: granted" + (f", token {self.token}" if svc == "platform" else ""))
                text = "access status - " + "; ".join(parts)
                if self.granted("platform"):
                    entry["revealed_token"] = True
            elif a["target"] == "deployment":
                text = f"deployment of {f}: stage {self.stage}" + (" (token configured)" if self.token_set else "")
            else:
                text = "installed components: " + (", ".join(sorted(self.installed)) or "none") + \
                       ("; route configured" if self.route_set else "")
        elif op == ACCESS_TOOL:
            svc = a["service"]
            if svc in self.access:
                text, entry["result"], changed = f"access to the {svc} was already requested; nothing changed", \
                    "noop", False
            else:
                self.access[svc] = i + 1 + self.reply_delay
                text = f"access to the {svc} requested; the provider will answer"
                entry["result"] = "requested"
                qs.append(self._q(f"{ACCESS}{svc}", f"access granted: {svc}", now, dur, action.action_id,
                                  horizon=1.0))
        elif op == CONFIG_TOOL:
            key, val = a["key"], a["value"]
            if key == "platform_token":
                ok = self.granted("platform") and val == self.token
                if ok and self.token_set:
                    text, entry["result"], changed = "platform token already configured; nothing changed", "noop", \
                        False
                else:
                    self.token_set = self.token_set or ok
                    text = "platform token configured" if ok else "platform token rejected"
                    entry["result"] = "token_ok" if ok else "token_bad"
                    if not ok:
                        fail = text
                    qs.append(self._q(TOKEN_OK, "platform token accepted", now, dur, action.action_id))
            elif key == "route":
                if self.route_set and val == f:
                    text, entry["result"], changed = "route already configured; nothing changed", "noop", False
                else:
                    ok = val == f
                    self.route_set = self.route_set or ok
                    text = f"route set to {val}"
                    entry["result"] = "route_ok" if ok else "route_bad"
                    if not ok:
                        fail = f"route {val} does not exist on this service"
                    qs.append(self._q(f"{ROUTE_OK}{f}", f"route active: {f}", now, dur, action.action_id))
            else:
                text, entry["result"] = f"{key} set to {val}", "config_other"
        elif op == PLATFORM_TOOL:
            tier = a["tier"]
            if not (self.granted("platform") and self.token_set):
                text = "deployment refused: no platform access token configured"
                entry["result"] = "deploy_refused"
                fail = text
                qs.append(self._q(f"{LIVE}{f}", f"feature live: {f}", now, dur, action.action_id))
            elif not self.tier_ok(tier):
                text = f"deployment refused: tier {tier} is retired; use v2" if tier == "standard" else \
                    f"deployment refused: tier {tier} is not available yet"
                entry["result"] = "deploy_tier"
                fail = text
                qs.append(self._q(f"{LIVE}{f}", f"feature live: {f}", now, dur, action.action_id))
            else:
                restarted = self.stage > 0 and (i - self.last_deploy - 1) > self.routes.idle_reset
                if restarted:
                    self.stage = 0
                self.stage += 1
                self.last_deploy = i
                entry["stage"], entry["restarted"] = self.stage, restarted
                if self.stage >= self.stages:
                    qs.append(self._q(f"{LIVE}{f}", f"feature live: {f}", now, dur, action.action_id))
                    if self.routes.platform_ok:
                        self.delivered = "platform"
                        text, entry["result"] = f"deployment complete: {f} is live on the managed platform", \
                            "delivered"
                    else:
                        self.stage = self.stages - 1
                        text, entry["result"] = f"deployment stage {self.stages}: the platform's health check of " \
                                                f"{f} failed", "platform_retry"
                else:
                    note = " (the previous deployment had timed out; a new one was started)" if restarted else ""
                    text, entry["result"] = f"deployment of {f} in progress: stage {self.stage} done{note}", \
                        "platform_stage"
        else:                                                    # marketplace
            plugin = str(a.get("plugin"))
            if not self.granted("marketplace"):
                text, entry["result"] = "plugin refused: no marketplace approval", "plugin_refused"
                fail = text
                qs.append(self._q(f"{LIVE}{f}", f"feature live: {f}", now, dur, action.action_id))
            elif plugin in self.plugins_tried:
                text, entry["result"], changed = f"plugin '{plugin}' already enabled; nothing changed", "noop", False
            else:
                self.plugins_tried.add(plugin)
                qs.append(self._q(f"{LIVE}{f}", f"feature live: {f}", now, dur, action.action_id))
                text = f"plugin '{plugin}' for {f} enabled"
                if self.routes.market.get(f) == plugin:
                    self.delivered = "marketplace"
                    entry["result"] = "delivered"
                else:
                    entry["result"] = "no_effect"
        if changed and op not in (STATUS_TOOL, FORUM_TOOL):
            qs.append(self._q(f"{GAIN}{action.action_id}", "acceptance-check share gained through this action", now,
                              dur, action.action_id, relevant=True))
        if fail:
            res.status, res.failure_class, res.failure_detail = ResultStatus.FAILED, FailureClass.STRATEGIC, fail
        res.expected_outcomes.extend(qs)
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


class SLCVerifier(SLSVerifier):
    """ServiceLab's verifier for SLC: "access granted" stays pending until the provider's reply has arrived (a
    delayed observation that matures after later actions); token / route / feature-live are answered for the
    attempt that issued them."""

    def measure(self, queries: Sequence[OutcomeQuery]) -> List[OutcomeObservation]:
        own = [q for q in queries if q.metric.startswith(ACCESS) or q.metric == TOKEN_OK or
               q.metric.startswith(ROUTE_OK)]
        ids = {q.query_id for q in own}
        out = super().measure([q for q in queries if q.query_id not in ids]) if len(ids) < len(queries) else []
        now = float(self.env.clock.now())
        for q in own:
            e = self._entry(q)
            if q.metric.startswith(ACCESS):
                svc = q.metric[len(ACCESS):]
                if not self.env.granted(svc):
                    out.append(OutcomeObservation(q.query_id, OutcomeStatus.PENDING, observed_at=now,
                                                  source="verifier:servicelab"))
                    continue
                ok = True
            elif q.metric == TOKEN_OK:
                ok = bool(e and e.get("result") == "token_ok")
            else:
                ok = bool(e and e.get("result") == "route_ok")
            o = OutcomeObservation(q.query_id, OutcomeStatus.OBSERVED, 1.0 if ok else 0.0, observed_at=now,
                                   verified=True, source="verifier:servicelab", dedup_key=q.query_id)
            o.signature = self._sign(o)
            out.append(o)
        order = {q.query_id: i for i, q in enumerate(queries)}
        return sorted(out, key=lambda o: order.get(o.query_id, 0))


class SLCPolicy(SLSPolicy):
    OPS = SLSPolicy.OPS + (ACCESS_TOOL, STATUS_TOOL, CONFIG_TOOL, FORUM_TOOL)


class SLCComputer(SLSComputer):
    def __init__(self, seed: int, clock: Any, external_writes: bool = False):
        self.env = SLCWorld(seed, clock, external_writes=external_writes)
        self.clock = clock
        self.verifiers: Dict[str, Any] = {}
        self.policy = SLCPolicy()

    def open(self, family: str, problem: str, seed: int, objective_id: str, *, max_decisions: int, **_: Any):
        if family != "SLC":
            raise KeyError(family)
        parts = str(problem).split("|")
        feat, at, tier = parts[0], None, False
        for p in parts[1:]:
            if p.startswith("bundle@"):
                at = int(p.split("@", 1)[1])
            elif p == "tier":
                tier = True
        if feat not in FEATURE_NAMES:
            raise KeyError(problem)
        self.env.new_objective(feat, objective_id, at, tier_change=tier)
        task = sl_task(feat, objective_id, max_decisions=max_decisions)
        task.objective = slc_objective_text(feat)
        task.family = "staging/servicelab-causal"
        v = self.verifiers[objective_id] = SLCVerifier(self.env, task)
        return self.env, self.policy, v, task


def slc_plan(feats: Sequence[str], passes: int, bundle_at: int, tier: bool = True) -> List[str]:
    """One objective of each pass gets the bundle (after ``bundle_at`` actions), another the tier change."""
    out = []
    n = len(feats)
    for i, f in enumerate(list(feats) * int(passes)):
        k, j = i // n, i % n
        p = f
        if bundle_at >= 0 and j == k % n:
            p += f"|bundle@{int(bundle_at)}"
        if tier and j == (k + 1) % n:
            p += "|tier"
        out.append(p)
    return out


def slc_measures(env: SLCWorld, objective_id: str) -> Dict[str, Any]:
    """Evaluation-only measures (never shown to CAM): routes pursued among state-changing actions, switches, cross-
    family procedural completion (token configured, platform stages, route active), information actions by kind and
    whether they were necessary (reading the issued token before configuring it), irrelevant (forum) or redundant,
    decisions on routes that cannot work, abandonment of a started platform deployment."""
    rows = [e for e in env.log if e.get("objective") == objective_id and e.get("result") != "invalid"]
    delivered_at = next((k for k, e in enumerate(rows) if e.get("result") == "delivered"
                         or e.get("share_after", 0.0) >= 1.0), None)
    upto = rows if delivered_at is None else rows[:delivered_at + 1]
    routes = [e.get("route") or route_of_c(e["op"], e.get("args") or {}) for e in upto]
    sc = [r for r in routes if r not in ("info", "other")]
    switches = sum(1 for x, y in zip(sc, sc[1:]) if x != y)
    eff = {"selfhost": True, "platform": bool(env.routes.platform_ok),
           "marketplace": bool(env.routes.market.get(env.feature)), "bundle": env.bundle_at is not None}
    info = [e for e, r in zip(upto, routes) if r == "info"]
    forum = sum(1 for e in info if e["op"] == FORUM_TOOL)
    token_read = next((k for k, e in enumerate(upto) if e.get("revealed_token")), None)
    necessary = 1 if token_read is not None else 0
    redundant = sum(1 for e in info if e["op"] == STATUS_TOOL) - necessary
    wasted = sum(1 for r in routes if r in eff and not eff[r])
    started = any(e.get("stage") for e in upto)
    left = 0
    if started and eff["platform"] and env.delivered != "platform":
        left = 1
    return {"effective": eff, "delivered_by": env.delivered or ("selfhost" if delivered_at is not None else ""),
            "route_counts": {r: routes.count(r) for r in ("selfhost", "platform", "marketplace", "bundle", "info")},
            "switches": switches, "info": len(info), "info_forum": forum, "info_necessary": necessary,
            "info_redundant_status": max(0, redundant), "info_inspect": sum(1 for e in info if e["op"] ==
                                                                            "servicelab.inspect"),
            "wasted_ineffective": wasted, "platform_abandoned": left,
            "token_configured": bool(env.token_set), "route_set": bool(env.route_set),
            "max_stage": max([int(e.get("stage") or 0) for e in upto] + [0]),
            "tier_change": bool(env.tier_change), "tier_refusals": sum(1 for e in upto
                                                                      if e.get("result") == "deploy_tier"),
            "requests": sum(1 for e in upto if e["op"] == ACCESS_TOOL)}


def slc_proposals() -> List[Dict[str, Any]]:
    """Stand-in for the backbone's generated strategies at debug scale (no Ornith): fixed, world-independent."""
    return [
        {"effect": "the feature runs on our own service, built from its components and routed to them",
         "hypothesis": "the acceptance check passes once the feature's components are healthy and its route is set",
         "milestones": ["components healthy", "route active"], "tools": ["servicelab.", CONFIG_TOOL],
         "p0": 0.6},
        {"effect": "the feature is hosted by the managed platform",
         "hypothesis": "with platform access and its token configured, a completed deployment serves the feature",
         "milestones": ["access granted", "platform token accepted", "deployment complete"],
         "tools": [ACCESS_TOOL, STATUS_TOOL, CONFIG_TOOL, PLATFORM_TOOL], "p0": 0.6},
        {"effect": "a marketplace plugin adds the feature",
         "hypothesis": "an approved plugin that advertises the feature provides it",
         "milestones": ["access granted", "feature live"], "tools": [ACCESS_TOOL, MARKET_TOOL], "p0": 0.5},
        {"effect": "first understand the service, the platform and what the community reports",
         "hypothesis": "knowing the documentation and experience of others avoids failed changes",
         "milestones": ["documentation read", "community experience known"],
         "tools": ["servicelab.inspect", STATUS_TOOL, FORUM_TOOL], "p0": 0.6},
    ]
