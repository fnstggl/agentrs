"""LC: how ServiceLab steps become CAM experience items and actions - the same item kinds, texts and quantities the
agent writes (``agent.action_item`` / ``observation_item`` / ``outcome_item`` / ``tools_item``)."""
from __future__ import annotations

from typing import Dict, List, Sequence

from cam_live.contracts import (ActionSpec, ExperienceItem, ItemKind, Level, Modality, OutcomeKind, Quantity,
                                ToolDescriptor, Trust)
from cam_live.predict.lc import goal_text

DECISION_S = 60.0


def goal_for(outcome: str) -> str:
    return goal_text(outcome)


def action_id(op: str, args: Dict[str, str]) -> str:
    return op + ":" + args["component"].replace(" ", "_") + (":" + args["variant"] if "variant" in args else "")


def action_spec(op: str, args: Dict[str, str]) -> ActionSpec:
    return ActionSpec(action_id=action_id(op, args), operation=op, modality=Modality.INTERNAL,
                      level=Level.PRIMITIVE, target=args["component"], arguments=dict(args), provenance="walker")


def executed_action_text(spec: ActionSpec, status: str, failure_class: str) -> str:
    return f"{spec.render()} => {status}/{failure_class}"


def tools() -> List[ToolDescriptor]:
    from lc_env import NAMES
    return [
        ToolDescriptor(name="inspect", modality=Modality.INTERNAL,
                       description="Read the documentation of one component of the service.",
                       arg_schema={"type": "object", "properties": {"component": {"type": "string", "enum": NAMES}},
                                   "required": ["component"]}),
        ToolDescriptor(name="install", modality=Modality.INTERNAL,
                       description="Install one component of the service with the named implementation variant.",
                       arg_schema={"type": "object", "properties": {
                           "component": {"type": "string", "enum": NAMES},
                           "variant": {"type": "string"}}, "required": ["component", "variant"]}),
    ]


def start_items(goal: str, t0: float, objective_id: str) -> List[ExperienceItem]:
    from lc_env import TOOLS_TEXT
    return [ExperienceItem(kind=ItemKind.GOAL, text=goal, ts=t0, ref=f"goal:{objective_id}", trust=Trust.OPERATOR),
            ExperienceItem(kind=ItemKind.TOOL, text=TOOLS_TEXT, ts=t0,
                           quantities=[Quantity("tools.available", 2.0, kind=OutcomeKind.COUNT)],
                           ref=f"tools:{objective_id}", trust=Trust.OPERATOR)]


def step_items(spec: ActionSpec, status: str, failure_class: str, text: str, verified: List[str], ts: float,
               n_healthy: int, k: int, readings: Sequence[str] = (), share: float = 0.0) -> List[ExperienceItem]:
    ok = status == "ok"
    items = [ExperienceItem(kind=ItemKind.ACTION if ok else ItemKind.FAILURE,
                            text=executed_action_text(spec, status, failure_class), ts=ts,
                            quantities=[Quantity("action.ok", 1.0 if ok else 0.0, kind=OutcomeKind.BINARY),
                                        Quantity("action.seconds", DECISION_S, "s")],
                            ref=f"{spec.action_id}:{k}:act", trust=Trust.SELF),
             ExperienceItem(kind=ItemKind.OBSERVATION, text=text, ts=ts + 1.0, ref=f"obs:{k}", trust=Trust.UNTRUSTED)]
    for j, v in enumerate(verified):
        items.append(ExperienceItem(kind=ItemKind.OUTCOME, text=v, ts=ts + 2.0,
                                    quantities=[Quantity("components.healthy", float(n_healthy),
                                                         kind=OutcomeKind.COUNT)],
                                    ref=f"out:{k}:{j}", trust=Trust.VERIFIER))
    for j, r in enumerate(readings):
        items.append(ExperienceItem(kind=ItemKind.OUTCOME, text=r, ts=ts + 3.0,
                                    quantities=[Quantity("acceptance.pass_share", float(share))],
                                    ref=f"reading:{k}:{j}", trust=Trust.VERIFIER))
    return items
