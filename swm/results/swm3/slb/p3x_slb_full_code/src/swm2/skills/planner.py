"""SWM3: automatic composition of admitted skills from their contracts (no task-specific orchestration).

Every admitted, executable skill that carries a first-class contract (skill_contract.py) is an OPERATOR::

    preconditions   contract["pre"]                      (predicates over its parameters)
    effects         contract["post"] FieldEquals / EntityExists, and the ``to`` of its StateChanged effects
    cost            the number of operations it declares (an estimate of the actions it takes)

``plan`` -- bounded backward chaining from a target OBSERVABLE predicate (``FieldEquals`` / ``EntityExists`` atoms, or
an ``And`` of them; a value may be ``{"any": true}`` when the goal does not care, e.g. the id of something to be
created):

1. an atom that is TRUE on the observable state (read probes) needs nothing;
2. otherwise find the operators one of whose effects UNIFIES with it (their parameters bound by the atom's
   literals, the rest taken from ``given``; an operator with a required parameter still unbound is not usable);
3. recursively establish the operator's preconditions that are not TRUE (FALSE -> a sub-goal; UNKNOWN -> the
   operator is not usable: unknown applicability never becomes a plan step);
4. stop at ``max_depth`` / ``max_nodes``; cheapest usable operator first. No plan within the bounds -> the result
   says so and why (``Plan.ok`` False, ``explanation``): it fails closed.

``achieve`` -- plan, then execute step by step through the NORMAL executor (``SkillsPlugin.invoke``: status
re-verification, dry run, precondition check, effect contract, postcondition / invariant check at every step). If a
step is rejected or fails, or the state it was to establish is not observed afterwards, the remaining plan is
dropped and a new plan is made from the state observed NOW (at most ``max_replans`` times; a skill whose use failed
is not planned again). The goal is finally checked on the observable state.

``plan_tool`` exposes this to the executor as ONE tool, ``skill_plan``; the plugin offers it only when its
``planner`` flag is set (default off).
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any, Callable, Iterable

from . import predicates as P
from . import skill_contract as sc
from .routing import route

DEFAULTS = {"max_depth": 4, "max_nodes": 60, "max_replans": 2, "max_steps": 8, "max_probes": 24}
PLAN_TOOL = "skill_plan"
# audit round 2 (SK-14): a GOAL is a condition on observable state. Predicates over the caller's own arguments, the
# declared capabilities or an (empty) broker log say nothing about the environment: they are refused as goals.
GOAL_OPS = ("FieldEquals", "FieldIn", "FieldMatches", "EntityExists")


def bad_goal(goal_atoms: list[P.Pred]) -> str:
    """"" when every atom is a condition on observable state, else why the goal is refused."""
    for a in goal_atoms:
        if a.op not in GOAL_OPS:
            return (f"{a.op} is not a condition on observable state (a goal is an And of {', '.join(GOAL_OPS)}): "
                    "it would hold or fail whatever the environment is")
    return ""


def observed(v: P.Verdict) -> bool:
    """Was this verdict reached from an actual read of the environment (a probe or a logged read that answered)?"""
    return any(e.get("source") in ("probe", "log") and "ok" in e for e in v.evidence)


# ----------------------------------------------------------------------------------------------- operators
@dataclasses.dataclass
class Operator:
    skill: str
    version: int
    params: dict[str, Any]
    pre: list[P.Pred]
    effects: list[P.Pred]
    cost: int
    capabilities: list[str]


def operators(library: Any, exclude: Iterable[str] = ()) -> list[Operator]:
    """The admitted skills a plan may use: route execute, a contract, not queued for revalidation."""
    out = []
    for rec in library.admitted():
        if rec.name in set(exclude) or not rec.contract or rec.meta.get("revalidate") or \
                route(rec).route != "execute":
            continue
        c = rec.contract
        effects = [p for p in sc.preds(c, "post") if p.op in ("FieldEquals", "EntityExists")]
        for ch in sc.change_preds(c):
            if ch.op == "StateChanged" and ch["to"] is not None and "any" not in ch["to"]:
                effects.append(P.FieldEquals(ch["entity"], ch["field"], ch["to"]))
        out.append(Operator(rec.name, rec.version, dict(c.get("params") or {}), sc.preds(c, "pre"),
                            list(dict.fromkeys(effects)), max(1, len(c.get("effects") or [])),
                            list(c.get("capabilities") or [])))
    return sorted(out, key=lambda o: (o.cost, o.skill))


def unify(effect: Any, goal: Any, binding: dict[str, Any] | None = None) -> dict[str, Any] | None:
    """A parameter binding under which ``effect`` (a contract effect, over parameters) IS ``goal`` (ground), or
    None. ``{"any": true}`` in the goal matches whatever the effect has there."""
    b = dict(binding or {})

    def walk(e: Any, g: Any) -> bool:
        if isinstance(g, dict) and g.get("any") is True and len(g) == 1:
            return True
        if isinstance(e, dict) and set(e) == {"param"}:
            if not (isinstance(g, dict) and set(g) == {"lit"}):
                return False
            if e["param"] in b and not P.same(b[e["param"]], g["lit"]):
                return False
            b[e["param"]] = g["lit"]
            return True
        if isinstance(e, dict) and isinstance(g, dict):
            if set(e) == {"lit"} and set(g) == {"lit"}:
                return P.same(e["lit"], g["lit"])
            return set(e) == set(g) and all(walk(e[k], g[k]) for k in e)
        if isinstance(e, list) and isinstance(g, list):
            return len(e) == len(g) and all(walk(x, y) for x, y in zip(e, g))
        return e == g
    e = effect.d if isinstance(effect, P.Pred) else effect
    g = goal.d if isinstance(goal, P.Pred) else goal
    return b if walk(e, g) else None


def establishers(library: Any, goal: Any, *, given: dict[str, Any] | None = None, exclude: Iterable[str] = (),
                 ops: list[Operator] | None = None, also: Iterable[Any] = ()) -> list[dict[str, Any]]:
    """Operators with an effect that unifies with the ground atom ``goal``: {skill, binding, unbound, cost}.
    ``also``: other atoms wanted at the same time; an effect of the same operator that unifies with one of them
    (consistently) binds more of its parameters."""
    goal = P.parse(goal)
    also = [P.parse(a) for a in also]
    out = []
    for op in ops if ops is not None else operators(library, exclude):
        if op.skill in set(exclude):
            continue
        for eff in op.effects:
            b = unify(eff, goal)
            if b is None:
                continue
            for other in also:
                for e2 in op.effects:
                    b2 = unify(e2, other, b) if other != goal else None
                    if b2 is not None:
                        b = b2
                        break
            for n in op.params:
                if n not in b and given and n in given:
                    b[n] = given[n]
            unbound = [n for n, p in op.params.items() if p.get("required") and n not in b]
            out.append({"skill": op.skill, "version": op.version, "binding": b, "unbound": unbound,
                        "cost": op.cost, "effect": eff.to_dict(), "op": op})
            break
    return sorted(out, key=lambda x: (bool(x["unbound"]), x["cost"], x["skill"]))


def has_any(x: Any) -> bool:
    """Does a predicate hold an existential value (``{"any": true}``)?"""
    if isinstance(x, P.Pred):
        x = x.d
    if isinstance(x, dict):
        return (len(x) == 1 and x.get("any") is True) or any(has_any(v) for v in x.values())
    if isinstance(x, list):
        return any(has_any(v) for v in x)
    return False


def atoms(goal: Any) -> list[P.Pred]:
    g = P.parse(goal)
    if g.op == "And":
        return [a for x in g["items"] for a in atoms(x)]
    return [g]


# ----------------------------------------------------------------------------------------------- observable state
class StateView:
    """The observable state a plan is made on: read probes through a dry-run broker, the map overlay, the declared
    capabilities. Each ``evaluate`` reads afresh (no stale cache across steps)."""

    def __init__(self, adapter: Any, execute: Callable[[str, dict], "tuple[bool, Any]"], capabilities: list[str], *,
                 smap: Any = None, max_probes: int = DEFAULTS["max_probes"]) -> None:
        self.adapter, self.execute, self.capabilities, self.smap = adapter, execute, list(capabilities), smap
        self.max_probes = max_probes
        self.probes = 0

    def evaluate(self, pred: Any, args: dict[str, Any] | None = None) -> P.Verdict:
        from .enforce import probe_for
        left = max(0, self.max_probes - self.probes)
        probe = probe_for(self.adapter, self.execute, self.capabilities, max_probes=left)
        ctx = P.EvalContext(log=[], args=args or {}, capabilities=self.capabilities, probe=probe, map=self.smap)
        v = P.evaluate(pred, ctx)
        self.probes += len(probe.calls)
        return v


# ----------------------------------------------------------------------------------------------- planning
@dataclasses.dataclass
class Step:
    skill: str
    args: dict[str, Any]
    establishes: list[dict[str, Any]]
    cost: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {"skill": self.skill, "args": self.args, "establishes": self.establishes, "cost": self.cost}


@dataclasses.dataclass
class Plan:
    ok: bool
    steps: list[Step] = dataclasses.field(default_factory=list)
    explanation: str = ""
    nodes: int = 0
    trace: list[str] = dataclasses.field(default_factory=list)

    @property
    def cost(self) -> int:
        return sum(s.cost for s in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "steps": [s.to_dict() for s in self.steps], "cost": self.cost,
                "explanation": self.explanation, "nodes": self.nodes, "trace": self.trace[-30:]}


def _slot(p: P.Pred) -> str | None:
    """The (entity, field) a FieldEquals atom speaks about."""
    return P._canon([p["entity"], p["field"]]) if p.op == "FieldEquals" else None


def plan(library: Any, goal: Any, state: StateView, *, given: dict[str, Any] | None = None,
         exclude: Iterable[str] = (), max_depth: int = DEFAULTS["max_depth"],
         max_nodes: int = DEFAULTS["max_nodes"]) -> Plan:
    """Bounded backward chaining (see the module docstring). Fails closed: ``Plan.ok`` is False with an
    explanation when no plan exists within the bounds."""
    given = dict(given or {})
    ops = operators(library, exclude)
    out = Plan(False)
    try:
        goals = atoms(goal)
    except P.PredicateError as e:
        out.explanation = f"the goal is not a predicate: {e}"
        return out
    why = bad_goal(goals)
    if why:
        out.explanation = "the goal is not plannable: " + why
        return out
    assumed: dict[str, str] = {}                # (entity, field) -> the value an earlier planned step leaves there
    held: set[str] = set()                      # atoms an earlier planned step establishes

    def note(msg: str) -> None:
        out.trace.append(msg[:240])

    def holds(atom: P.Pred) -> P.Tri:
        slot = _slot(atom)
        if atom.key() in held:
            return P.TRUE
        if slot is not None and slot in assumed:
            return P.TRUE if assumed[slot] == P._canon(atom["value"]) else P.FALSE
        if has_any(atom):
            return P.UNKNOWN                    # an existential goal cannot be observed before it is established
        v = state.evaluate(atom, given)
        note(f"observe {atom.op} {json.dumps(atom.to_dict())[:120]} -> {v.value.value} ({v.reason[:80]})")
        if v.value is P.TRUE and atom.op in GOAL_OPS and not observed(v):
            note(f"{atom.op} is TRUE without any read of the environment: not taken as holding")
            return P.UNKNOWN                    # SK-14: "already holds" needs evidence
        return v.value

    def establish(atom: P.Pred, depth: int, stack: tuple[str, ...], top: bool) -> list[Step] | None:
        h = holds(atom)
        if h is P.TRUE:
            return []
        if h is P.UNKNOWN and not top and not has_any(atom):
            note(f"UNKNOWN and not observable: {atom.op} -- not planned over")
            return None
        if atom.op not in ("FieldEquals", "EntityExists"):
            note(f"no operator can establish a {atom.op} condition")
            return None
        if depth >= max_depth:
            note(f"depth limit {max_depth} reached at {atom.op}")
            return None
        if atom.key() in stack:
            note("cycle: the condition is its own prerequisite")
            return None
        cands = establishers(library, atom, given=given, ops=ops, also=goals)
        if not cands:
            note(f"no admitted skill has an effect that establishes {json.dumps(atom.to_dict())[:160]}")
        for c in cands:
            out.nodes += 1
            if out.nodes > max_nodes:
                note(f"node limit {max_nodes} reached")
                return None
            if c["unbound"]:
                note(f"{c['skill']}: required parameter(s) {c['unbound']} are not determined by the goal or given")
                continue
            op: Operator = c["op"]
            saved = (dict(assumed), set(held))
            steps: list[Step] = []
            ok = True
            for pre in op.pre:
                g = P.substitute(pre, c["binding"])
                if g.op.startswith("Param") or g.op in ("HasCapability", "OperationAvailable"):
                    v = state.evaluate(g, c["binding"])
                    if v.value is not P.TRUE:
                        note(f"{c['skill']}: {g.op} is {v.value.value} ({v.reason[:80]})")
                        ok = False
                        break
                    continue
                sub = None
                for a in atoms(g):
                    sub = establish(a, depth + 1, stack + (atom.key(),), False)
                    if sub is None:
                        break
                    steps += sub
                if sub is None:
                    ok = False
                    break
            if not ok:
                assumed.clear()
                assumed.update(saved[0])
                held.clear()
                held.update(saved[1])
                continue
            effs = [P.substitute(e, c["binding"]) for e in op.effects]
            for e in effs:
                s = _slot(e)
                if s is not None:
                    assumed[s] = P._canon(e["value"])
                held.add(e.key())
            held.add(atom.key())
            return steps + [Step(c["skill"], dict(c["binding"]), [atom.to_dict()], c["cost"])]
        return None

    steps: list[Step] = []
    for a in goals:
        sub = establish(a, 0, (), True)
        if sub is None:
            out.explanation = ("no plan within the bounds (depth " + str(max_depth) + ", nodes " + str(max_nodes)
                               + ") establishes " + json.dumps(a.to_dict())[:200] + ": "
                               + "; ".join(out.trace[-4:]))
            return out
        steps += sub
    out.ok, out.steps = True, steps
    out.explanation = "the goal already holds" if not steps else f"{len(steps)} step(s), estimated cost {out.cost}"
    return out


# ----------------------------------------------------------------------------------------------- execution
def achieve(plugin: Any, ctx: Any, goal: Any, *, given: dict[str, Any] | None = None, exclude: Iterable[str] = (),
            limits: dict[str, int] | None = None) -> dict[str, Any]:
    """Plan for ``goal`` and execute the plan through ``plugin.invoke`` with replanning (see module docstring).
    -> {ok, goal, plans, executed, replans, explanation, goal_check}."""
    lim = {**DEFAULTS, **(getattr(plugin, "planner_limits", None) or {}), **(limits or {})}
    excluded = set(exclude)
    caps = sorted({c for o in operators(plugin.library) for c in o.capabilities})
    state = StateView(plugin.adapter, lambda a, x: ctx.execute(a, x, source="probe:skills"), caps,
                      smap=plugin._map(), max_probes=lim["max_probes"])
    res: dict[str, Any] = {"ok": False, "goal": goal.to_dict() if isinstance(goal, P.Pred) else goal, "plans": [],
                           "executed": [], "replans": 0, "explanation": "", "goal_check": None}
    try:
        goal_atoms = atoms(goal)
    except P.PredicateError as e:
        res["explanation"] = f"the goal is not a predicate: {e}"
        return _done(plugin, ctx, res)
    why = bad_goal(goal_atoms)
    if why:
        res["explanation"] = "failed closed: the goal is not plannable: " + why
        return _done(plugin, ctx, res)
    done_steps = 0
    established: set[str] = set()
    while True:
        state.probes = 0
        p = plan(plugin.library, goal, state, given=given, exclude=excluded, max_depth=lim["max_depth"],
                 max_nodes=lim["max_nodes"])
        res["plans"].append(p.to_dict())
        if not p.ok:
            res["explanation"] = "failed closed: " + p.explanation
            return _done(plugin, ctx, res)
        if not p.steps and not established and any(has_any(a) for a in goal_atoms):
            res["explanation"] = "failed closed: the goal names nothing observable and no step establishes it"
            return _done(plugin, ctx, res)
        broken = ""
        for step in p.steps:
            if done_steps >= lim["max_steps"]:
                res["explanation"] = f"failed closed: step limit {lim['max_steps']} reached"
                return _done(plugin, ctx, res)
            done_steps += 1
            r = plugin.invoke(ctx, step.skill, step.args)
            use = plugin.uses[-1] if plugin.uses and plugin.uses[-1].get("skill") == step.skill else {}
            row = {"skill": step.skill, "args": step.args, "ok": bool(r.ok), "pre": use.get("pre"),
                   "post": use.get("post"), "code": (use.get("failure") or {}).get("code") or use.get("code") or ""}
            res["executed"].append(row)
            if not r.ok:
                if use.get("pre", True):
                    excluded.add(step.skill)             # it ran and failed: not planned again for this goal
                broken = f"step {step.skill} did not succeed ({row['code'] or 'rejected'})"
                break
            unmet = [e for e in step.establishes if not has_any(e)
                     and state.evaluate(e, given).value is not P.TRUE]
            if unmet:
                broken = f"after {step.skill} the expected state is not observed: {json.dumps(unmet[0])[:160]}"
                row["unexpected"] = unmet[:2]
                break
            established |= {P.parse(e).key() for e in step.establishes}
        if not broken:
            checks = []
            for a in goal_atoms:
                if has_any(a):
                    checks.append({"atom": a.to_dict(), "value": "TRUE" if a.key() in established else "UNKNOWN",
                                   "by": "the postconditions of the step that established it"})
                else:
                    v = state.evaluate(a, given)
                    val = v.value.value if (v.value is not P.TRUE or observed(v)) else "UNKNOWN"
                    checks.append({"atom": a.to_dict(), "value": val, "by": "observation",
                                   "reason": v.reason[:160] if val == v.value.value else
                                   "TRUE without any read of the environment: not accepted"})
            res["goal_check"] = checks
            if all(c["value"] == "TRUE" for c in checks):
                res["ok"] = True
                res["explanation"] = (f"goal reached in {len(res['executed'])} executed step(s), "
                                      f"{res['replans']} replan(s)") if res["executed"] else "the goal already holds"
                return _done(plugin, ctx, res)
            broken = "every step succeeded but the goal is not observed"
        if res["replans"] >= lim["max_replans"]:
            res["explanation"] = f"failed closed after {res['replans']} replan(s): {broken}"
            return _done(plugin, ctx, res)
        res["replans"] += 1
        res.setdefault("replan_reasons", []).append(broken)


def _done(plugin: Any, ctx: Any, res: dict[str, Any]) -> dict[str, Any]:
    plugin.plans.append(res)
    try:
        ctx.log(plugin.name, "skill_plan", ok=res["ok"], steps=[e["skill"] for e in res["executed"]],
                replans=res["replans"], explanation=res["explanation"][:300])
    except Exception:  # noqa: BLE001
        pass
    return res


def achievable(library: Any, k: int = 12) -> list[str]:
    """What the admitted skills can establish, as goal templates the executor can fill in."""
    out = []
    for op in operators(library):
        for e in op.effects:
            if e.op == "FieldEquals":
                out.append(f"{op.skill}: {json.dumps(e.to_dict())}")
    return out[:k]


def plan_tool(plugin: Any) -> Any:
    from swm2.runtime.loop import ToolResult, ToolSpec

    def handle(ctx: Any, args: dict[str, Any]) -> Any:
        goal = args.get("goal")
        if isinstance(goal, str):
            try:
                goal = json.loads(goal)
            except ValueError:
                return ToolResult(False, json.dumps({"ok": False, "explanation": "goal must be a JSON predicate"}))
        given = args.get("given") if isinstance(args.get("given"), dict) else {}
        if args.get("execute") is False:
            caps = sorted({c for o in operators(plugin.library) for c in o.capabilities})
            st = StateView(plugin.adapter, lambda a, x: ctx.execute(a, x, source="probe:skills"), caps,
                           smap=plugin._map())
            p = plan(plugin.library, goal, st, given=given)
            return ToolResult(p.ok, json.dumps(p.to_dict(), default=str)[:6000])
        res = achieve(plugin, ctx, goal, given=given)
        return ToolResult(bool(res["ok"]), json.dumps(res, default=str)[:6000])

    desc = ("Reach an observable condition by automatically composing the learned skills from their contracts: "
            "finds the skills whose verified effects establish the goal, establishes their unmet preconditions "
            "first, executes step by step with every precondition and postcondition checked, replans on an "
            "unexpected observation, and refuses with an explanation when no plan exists. `goal` is a predicate, "
            'e.g. {"pred": "FieldEquals", "entity": {...}, "field": "...", "value": {"lit": ...}} (a parameter of '
            "the template replaced by a literal). Conditions the skills can establish: "
            + " | ".join(achievable(plugin.library))[:1500])
    schema = {"type": "object", "required": ["goal"],
              "properties": {"goal": {"type": "object", "description": "the target predicate (ground)"},
                             "given": {"type": "object", "description": "values for skill parameters the goal "
                                                                        "does not determine"},
                             "execute": {"type": "boolean", "description": "false = only return the plan"}}}
    return ToolSpec(PLAN_TOOL, desc, schema, handle, plugin.name)


__all__ = ["GOAL_OPS", "bad_goal", "observed",
           "Operator", "operators", "unify", "establishers", "atoms", "StateView", "Step", "Plan", "plan", "achieve",
           "plan_tool", "achievable", "PLAN_TOOL", "DEFAULTS"]
