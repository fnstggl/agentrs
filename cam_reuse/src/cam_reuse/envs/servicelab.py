"""ServiceLab through the CAM Reuse experience contract.

The environment itself is CAM Live's (``cam_live/scripts/lc_env.py``, imported unchanged): a software service with
eight components, a hidden prerequisite DAG and one compatible variant per component per world; an objective is to
get one feature's acceptance check to pass. This module only adds the text interface every CAM Reuse learner uses
(objective text, observation text, a candidate set of canonical action texts) and evaluation-only oracle metrics.

Nothing here encodes a strategy: the observation is exactly the environment's result text plus the verifier's
readings, and every action of the world is offered at every decision (as CAM Live's schema walker offers it).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cam_reuse  # noqa: F401  (puts cam_live/scripts on sys.path)
import lc_env  # type: ignore  # CAM Live's ServiceLab, unchanged

from ..experience import Candidate

TOOLS = (
    "inspect(component): read the documentation of one component of the service.\n"
    "install(component, variant): install one component with the named implementation variant."
)


def action_text(op: str, args: Dict[str, str]) -> str:
    if op == "inspect":
        return f'inspect(component="{args["component"]}")'
    return f'install(component="{args["component"]}", variant="{args["variant"]}")'


def objective_text(feature: str) -> str:
    comps = "; ".join(f"{c} ({', '.join(v)})" for c, v in lc_env.COMPONENTS)
    return (f"Get the '{feature}' feature of the service working: its acceptance check must pass. The service starts "
            f"with nothing installed. Components and their implementation variants: {comps}.")


@dataclass
class Result:
    obs: str
    status: str
    failure_class: str
    reward: float
    done: bool
    achieved: bool
    verified: List[str]


class ServiceLabTask:
    """One objective attempt (episode) in one world."""

    def __init__(self, world: int, feature: str, budget: int = 20, informative: bool = False,
                 p_edge: float = 0.35, max_prereq: int = 2):
        self.world_seed = int(world)
        self.world = lc_env.World.make(world, p_edge=p_edge, max_prereq=max_prereq)
        self.feature = feature
        self.ep = lc_env.Episode(self.world, feature, budget, informative=informative)
        self.objective = objective_text(feature)
        self.env_id = f"servicelab:w{world}" + (":inf" if informative else "")
        self._acts: List[Tuple[str, Dict[str, str]]] = lc_env.all_actions()
        self.history: List[Tuple[str, str]] = []           # (action text, observation text)

    # ------------------------------------------------------------------ interface
    def candidates(self) -> List[Candidate]:
        return [Candidate(text=action_text(op, a), op=op, args=dict(a), provenance="walker") for op, a in self._acts]

    @property
    def done(self) -> bool:
        return self.ep.done

    def initial_obs(self) -> str:
        return "Nothing is installed yet. available tools: inspect, install"

    def step(self, cand: Candidate) -> Result:
        r = self.ep.step(cand.op, dict(cand.args))
        parts = [r.text] + list(r.readings) + [f"verified: {v}" for v in r.verified]
        obs = ". ".join(parts)
        self.history.append((cand.text, obs))
        return Result(obs=obs, status=r.status, failure_class=r.failure_class, reward=float(r.reward),
                      done=self.ep.done, achieved=bool(r.achieved), verified=list(r.verified))

    def step_invalid(self, reason: str) -> Result:
        """A generated action that is not an action of this environment (unknown tool, missing or unknown argument):
        it consumes the decision and changes nothing, as an invalid call to a real tool would."""
        if self.ep.done:
            raise RuntimeError("episode finished")
        self.ep.t += 1
        if self.ep.t >= self.ep.budget:
            self.ep.done = True
        obs = f"invalid action: {reason}; nothing changed"
        self.history.append(("invalid", obs))
        return Result(obs=obs, status="failed", failure_class="invalid", reward=0.0, done=self.ep.done,
                      achieved=False, verified=[])

    def match(self, call: Optional[Dict[str, object]]) -> Tuple[Optional[int], str]:
        """Index of the candidate a parsed tool call names, or (None, reason)."""
        if not call:
            return None, "no tool call"
        name = str(call.get("name", "")).strip()
        args = {str(k): str(v).strip() for k, v in (call.get("arguments") or {}).items()}
        if name not in ("inspect", "install"):
            return None, f"unknown tool {name!r}"
        c = args.get("component", "")
        if c not in lc_env.NAMES:
            return None, f"unknown component {c!r}"
        if name == "inspect":
            return self._acts.index(("inspect", {"component": c})), ""
        v = args.get("variant", "")
        if v not in lc_env.VARIANTS[c]:
            return None, f"unknown variant {v!r} of {c}"
        return self._acts.index(("install", {"component": c, "variant": v})), ""

    # ------------------------------------------------------------------ evaluation only (never shown to a learner)
    def oracle(self) -> Dict[str, object]:
        good = self.ep.oracle_good(self._acts)
        return {"distance": self.ep.distance(), "n_good": int(sum(good)), "good": good}

    def pass_share(self) -> float:
        return self.ep.pass_share()


def component_objective_text(component: str) -> str:
    """A practice objective the agent can pose itself about one component it has seen (self-questioning): get that
    component installed and passing its health check (the environment's own verified outcome)."""
    comps = "; ".join(f"{c} ({', '.join(v)})" for c, v in lc_env.COMPONENTS)
    return (f"Get the '{component}' component of the service installed and passing its health check. The service "
            f"starts with nothing installed. Components and their implementation variants: {comps}.")


def lifetime_objectives(spec: str) -> List[str]:
    """CAM Live LC's objective sequences (``lc_cycle.objectives``): trainN = N passes over the train features."""
    if spec.startswith("train") and spec[5:].isdigit():
        return lc_env.TRAIN_FEATURES * int(spec[5:])
    if spec == "test":
        return list(lc_env.TEST_FEATURES)
    if spec.startswith("test") and spec[4:].isdigit():
        return lc_env.TEST_FEATURES * int(spec[4:])
    if spec.startswith("all") and spec[3:].isdigit():
        return (lc_env.TRAIN_FEATURES + lc_env.TEST_FEATURES) * int(spec[3:])
    return spec.split(",")


def text_inventory(informative: bool = True) -> List[str]:
    """Every text this interface can show a learner (objectives, actions, observations) in any world with at most
    two prerequisites per component: the embedding inventory (like ``lc_env.all_texts``, for this interface's
    observation texts). Checked against random rollouts by the tests."""
    import itertools
    out: List[str] = [TOOLS, ServiceLabTask.initial_obs(None)]       # type: ignore[arg-type]
    out += [objective_text(f) for f in lc_env.FEATURE_NAMES]
    out += [action_text(op, a) for op, a in lc_env.all_actions()]
    names = lc_env.NAMES
    for c in names:
        others = [x for x in names if x != c]
        for k in (0, 1, 2):
            for sub in itertools.combinations(others, k):
                out.append(lc_env.inspect_text_for(c, sorted(sub, key=names.index)))
        for v in lc_env.VARIANTS[c]:
            out.append(f"{c} is already installed ({v}); nothing changed")
            out.append(f"installing {c} ({v}) failed: dependency error")
            out.append(f"installing {c} ({v}) failed: incompatible with this environment")
            if informative:
                out += [lc_env.dependency_text(c, v, m) for m in others]
            base = f"{c} ({v}) installed; health check passed"
            comp = f"verified: {lc_env.component_outcome(c)}"
            out.append(f"{base}. {comp}")
            for f in lc_env.FEATURE_NAMES:
                out.append(f"{base}. {lc_env.progress_reading(f, 1, 2)}. {comp}")
                out.append(f"{base}. {lc_env.progress_reading(f, 2, 2)}. {comp}. verified: {lc_env.feature_outcome(f)}")
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


FEATURES: Sequence[str] = lc_env.FEATURE_NAMES
TRAIN_FEATURES: Sequence[str] = lc_env.TRAIN_FEATURES
TEST_FEATURES: Sequence[str] = lc_env.TEST_FEATURES
