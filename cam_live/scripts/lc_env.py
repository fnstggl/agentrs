"""LC environment: ServiceLab - getting features of a software service working (mechanism discovery with delayed,
independently verifiable consequences). Workstream LC, amendment 2026-11-29d Directive 1 §8-§9.

A world (seed) is a service with eight components. Each component has three implementation variants of which exactly
one is compatible with this world, and a hidden set of prerequisite components (a random DAG). A feature works when
all components it requires are installed and healthy. The mechanics are the same for every objective of a world;
every objective starts from an empty installation.

Actions (the complete action set is offered at every decision, as the schema walker offers it):
* ``install(component, variant)``: succeeds iff every prerequisite is installed and the variant is the compatible
  one. The result says which kind of failure occurred ("dependency error" / "incompatible with this environment"),
  never which prerequisite or variant would work.
* ``inspect(component)``: an information action; returns the component's documentation (its prerequisites, not the
  compatible variant). Never counts as achievement.

Independent verification: after every action the environment's health checks verify each newly healthy component,
and the objective's acceptance check reports the share of its tests that pass (one test per component the feature
requires directly; prerequisites have no test of their own, so preparing them earns nothing immediately). These are
Trust.VERIFIER items in the window. The objective's reward is the verified change of that share (it sums to 1 at
achievement, like SW's hidden-test pass fraction); the verified outcomes (a component healthy, the feature check
passed) are the only outcomes the learner may treat as achieved (hindsight goals) - consequences before final-goal
success.

Evaluation only (never given to the learner): ``oracle_good`` (the actions that install a still-missing required
component with its compatible variant and its prerequisites present), ``distance`` (installs still needed).
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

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
#: feature -> the component its name refers to (the other requirement is drawn per world)
FEATURES: List[Tuple[str, str]] = [
    ("user login", "auth service"),
    ("full-text search", "search index"),
    ("file uploads", "object storage"),
    ("background jobs", "message queue"),
    ("page caching", "cache"),
    ("https access", "tls certificate"),
    ("public website", "web server"),
    ("order history", "database"),
]
FEATURE_NAMES = [f for f, _ in FEATURES]
TRAIN_FEATURES = ["user login", "full-text search", "file uploads", "background jobs"]
TEST_FEATURES = ["page caching", "https access", "public website", "order history"]

TOOLS_TEXT = "available tools: inspect, install"
OBJECTIVE_FMT = "feature check passed: {feature}"
COMPONENT_OK_FMT = "component healthy: {component}"


def dependency_text(c: str, v: str, missing: str) -> str:
    return f"installing {c} ({v}) failed: dependency error: {missing} is not installed"


def inspect_text_for(c: str, prereqs: Sequence[str]) -> str:
    return f"{c} documentation: " + ("requires " + " and ".join(prereqs) if prereqs else "no prerequisites")


def progress_reading(f: str, k: int, n: int) -> str:
    return f"acceptance check ({f}): {k} of {n} tests pass"


def feature_outcome(f: str) -> str:
    return OBJECTIVE_FMT.format(feature=f)


def component_outcome(c: str) -> str:
    return COMPONENT_OK_FMT.format(component=c)


@dataclass
class World:
    seed: int
    good_variant: Dict[str, str]
    prereqs: Dict[str, List[str]]
    requires: Dict[str, List[str]]          # feature -> required components (direct)

    @classmethod
    def make(cls, seed: int, p_edge: float = 0.35, max_prereq: int = 2) -> "World":
        """Worlds with p_edge / max_prereq other than the defaults draw other DAGs from the same seed."""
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
            if c in out:
                continue
            out.add(c)
            stack.extend(self.prereqs[c])
        return out

    def inspect_text(self, c: str) -> str:
        return inspect_text_for(c, self.prereqs[c])


def all_actions() -> List[Tuple[str, Dict[str, str]]]:
    out = [("inspect", {"component": c}) for c in NAMES]
    for c in NAMES:
        for v in VARIANTS[c]:
            out.append(("install", {"component": c, "variant": v}))
    return out


@dataclass
class StepResult:
    status: str                    # ok | failed
    failure_class: str             # none | dependency | incompatible | noop | info
    text: str                      # the environment's observation text
    verified: List[str] = field(default_factory=list)     # outcome descriptions verified at this step
    readings: List[str] = field(default_factory=list)     # the objective's acceptance-check reading, when it changed
    reward: float = 0.0            # verified change of the objective's pass share
    achieved: bool = False         # the objective's feature check passed at this step


class Episode:
    """One objective (feature) in a world: empty installation, a decision budget."""

    def __init__(self, world: World, feature: str, budget: int, informative: bool = False):
        self.world, self.feature, self.budget = world, feature, int(budget)
        self.informative = bool(informative)
        self.installed: Dict[str, str] = {}
        self.t = 0
        self.done = False
        self.need = world.closure(world.requires[feature])

    @property
    def objective_outcome(self) -> str:
        return feature_outcome(self.feature)

    def step(self, op: str, args: Dict[str, str]) -> StepResult:
        if self.done:
            raise RuntimeError("episode finished")
        w = self.world
        c = args.get("component", "")
        self.t += 1
        if op == "inspect":
            res = StepResult("ok", "info", w.inspect_text(c))
        elif op == "install":
            v = args.get("variant", "")
            if c in self.installed:
                res = StepResult("ok", "noop", f"{c} is already installed ({self.installed[c]}); nothing changed")
            elif any(p not in self.installed for p in w.prereqs[c]):
                if self.informative:             # the error names the first missing prerequisite (as a real
                    miss = next(p for p in w.prereqs[c] if p not in self.installed)      # package manager does)
                    res = StepResult("failed", "dependency", dependency_text(c, v, miss))
                else:
                    res = StepResult("failed", "dependency", f"installing {c} ({v}) failed: dependency error")
            elif v != w.good_variant[c]:
                res = StepResult("failed", "incompatible",
                                 f"installing {c} ({v}) failed: incompatible with this environment")
            else:
                before = self.pass_share()
                self.installed[c] = v
                res = StepResult("ok", "none", f"{c} ({v}) installed; health check passed",
                                 verified=[component_outcome(c)])
                after = self.pass_share()
                if after > before:
                    res.reward = after - before
                    req = w.requires[self.feature]
                    k = sum(x in self.installed for x in req)
                    res.readings.append(progress_reading(self.feature, k, len(req)))
                if after >= 1.0:
                    res.verified.append(feature_outcome(self.feature))
                    res.achieved = True
        else:
            raise ValueError(op)
        if res.achieved or self.t >= self.budget:
            self.done = True
        return res

    def pass_share(self) -> float:
        req = self.world.requires[self.feature]
        return sum(x in self.installed for x in req) / len(req)

    # ---------------------------------------------------------------- evaluation only (never given to the learner)
    def distance(self) -> int:
        return len([c for c in self.need if c not in self.installed])

    def oracle_good(self, actions: Sequence[Tuple[str, Dict[str, str]]]) -> List[bool]:
        w = self.world
        out = []
        for op, a in actions:
            c = a.get("component", "")
            out.append(op == "install" and c in self.need and c not in self.installed
                       and a.get("variant") == w.good_variant[c]
                       and all(p in self.installed for p in w.prereqs[c]))
        return out


def all_texts(world_seeds: Sequence[int]) -> List[str]:
    """Every text the harness can put into CAM's experience for these worlds (embedding inventory)."""
    from lc_items import action_spec, executed_action_text, goal_for
    texts: List[str] = [TOOLS_TEXT]
    for f in FEATURE_NAMES:
        texts.append(goal_for(feature_outcome(f)))
        texts.append(feature_outcome(f))
        texts += [progress_reading(f, k, 2) for k in (1, 2)]
    for c in NAMES:
        texts.append(goal_for(component_outcome(c)))
        texts.append(component_outcome(c))
    for op, a in all_actions():
        spec = action_spec(op, a)
        texts.append(spec.render())
        for st, fc in (("ok", "none"), ("ok", "info"), ("ok", "noop"), ("failed", "dependency"),
                       ("failed", "incompatible")):
            texts.append(executed_action_text(spec, st, fc))
        c = a["component"]
        if op == "install":
            v = a["variant"]
            texts += [f"{c} ({v}) installed; health check passed", f"installing {c} ({v}) failed: dependency error",
                      f"installing {c} ({v}) failed: incompatible with this environment"]
            for v0 in VARIANTS[c]:
                texts.append(f"{c} is already installed ({v0}); nothing changed")
    for s in world_seeds:
        w = World.make(s)
        texts += [w.inspect_text(c) for c in NAMES]
    # every documentation text a DAG with <= 2 prerequisites can produce, and the informative dependency errors
    import itertools
    for c in NAMES:
        others = [x for x in NAMES if x != c]
        for k in (0, 1, 2):
            for sub in itertools.combinations(others, k):
                texts.append(inspect_text_for(c, sorted(sub, key=NAMES.index)))
        for v in VARIANTS[c]:
            for m in others:
                texts.append(dependency_text(c, v, m))
    seen, out = set(), []
    for t in texts:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out
