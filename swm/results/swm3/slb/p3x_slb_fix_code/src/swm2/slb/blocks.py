"""Block-level L0 for ServeLearnBench: the agent-visible projection of a block and its replay into the world model.

The official SLB ``Method.update(results)`` hands over one block of served episodes. Everything the v2 learner
learns from a block passes through :func:`project`, which reads exactly the four fields v1's learner reads
(``swm/src/swm/adapters/servelearn.py``, cheat fences in its module docstring): ``instruction``, ``timestamp``,
``reward`` and ``record``. ``task_id`` (which can encode family/slice labels) is never read, and neither is any
bundle field other than the domain name and the tool names (see ``method.py``).

L0 (no LLM): each episode's record is parsed with v1's ``parse_record`` and turned into world-model transitions with
``swm2.wm.extract_slb.transitions_from_episode`` (the same extractor the predictive-WM team validated on SLB dev
records). Replay is prequential, exactly the ``episode`` protocol of ``swm2.wm.prequential.run_stream``: every outcome
field (status, shape, effects) is predicted before it is observed; the episode's score (outcome ``reward`` on its
decision transition) is predicted at that step and revealed at the end of the episode. Every prediction is logged as
a *slot* (target, predicted value, p(observed), hit) for the surprise-rate measurement of criterion F.

Evidence ids (all resolvable by ``SWMv2.resolve``):
  * transition ``<domain>:t<t>:s<k>``  (world-model transition store);
  * episode    ``e-<domain>-t<t>``     (a ``kind="episode"`` repository entry written by L0; its payload carries the
    score, so it is also the feedback evidence for that episode).
"""
from __future__ import annotations

import dataclasses
import math
import re
from typing import Any, Callable, Iterable

from swm2.wm import WorldModel
from swm2.wm.extract_slb import Episode, transitions_from_episode
from swm2.wm.features import is_read_action
from swm2.wm.hypothesis import same
from swm2.wm.records import Prediction, Transition

VISIBLE_FIELDS = ("instruction", "timestamp", "reward", "record")  # what v1's learner reads; nothing else
SLOT_TARGETS = ("status", "shape", "reward")


@dataclasses.dataclass(frozen=True)
class VisibleEpisode:
    """One served episode as the learner may see it (duck-types v1's ``EpisodeResult`` for ``compact_record`` and
    ``_DocsMixin``; there is deliberately no ``task_id``)."""
    instruction: str
    timestamp: int
    reward: float
    record: str


def project(results: Iterable[Any]) -> list[VisibleEpisode]:
    """The agent-visible projection of a block, in stream order. Reads only ``VISIBLE_FIELDS``."""
    out = [VisibleEpisode(instruction=str(r.instruction), timestamp=int(r.timestamp), reward=float(r.reward),
                          record=str(r.record)) for r in results]
    return sorted(out, key=lambda e: e.timestamp)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-") or "slb"


def episode_key(domain: str, t: int) -> str:
    """World-model episode id (prefix of its transition ids)."""
    return f"{slug(domain)}:t{int(t)}"


def episode_entry_id(domain: str, t: int) -> str:
    """Repository id of the episode record (evidence for the episode and its score)."""
    return f"e-{slug(domain)}-t{int(t)}"


def episode_transitions(ep: VisibleEpisode, domain: str, parse: Callable[[str], list[dict[str, Any]]]
                        ) -> list[Transition]:
    e = Episode(id=episode_key(domain, ep.timestamp), t=int(ep.timestamp), instruction=ep.instruction,
                record=ep.record, reward=float(ep.reward), source={"t": int(ep.timestamp)})
    return transitions_from_episode(e, parse, env=f"slb/{slug(domain)}")


def decision_transition(trs: list[Transition]) -> Transition | None:
    return next((tr for tr in trs if tr.source.get("decision")), None)


def _slot(tr: Transition, target: str, tp: Any, value: Any) -> dict[str, Any]:
    has = bool(tp is not None and tp.has_value)
    p = tp.p(value) if tp is not None else 1e-3

    def plain(x: Any) -> Any:
        return x if x is None or isinstance(x, (str, int, float, bool)) else str(x)[:80]
    return {"tid": tr.id, "t": tr.t, "action": tr.action, "target": target, "observed": plain(value),
            "predicted": plain(tp.value) if has else None, "has": has, "hit": bool(has and same(tp.value, value)), "abstained": bool(tp.abstained) if tp else True,
            "p_obs": round(float(p), 6), "bits": round(-math.log2(max(float(p), 1e-6)), 4)}


def replay_block(wm: WorldModel, episodes: list[VisibleEpisode], domain: str,
                 parse: Callable[[str], list[dict[str, Any]]]) -> dict[str, Any]:
    """L0 over one block (LLM-free). Returns the slots, the surprise events (as dicts), the transitions per episode
    and summary statistics."""
    slots: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    per_ep: dict[int, list[str]] = {}
    decisions: dict[int, str] = {}
    new_h = 0
    for ep in episodes:
        trs = episode_transitions(ep, domain, parse)
        per_ep[ep.timestamp] = [tr.id for tr in trs]
        pending: list[tuple[Transition, Any]] = []
        for tr in trs:
            now = {k: v for k, v in tr.outcome.items() if k != "reward" and v is not None}
            want = list(now) + (["reward"] if tr.outcome.get("reward") is not None else [])
            pred = wm.predict(tr.query(), want)
            for k, v in now.items():
                if k in SLOT_TARGETS or k.startswith("effect:"):
                    slots.append(_slot(tr, k, pred.targets.get(k), v))
            obs_tr = Transition(id=tr.id, episode=tr.episode, step=tr.step, action=tr.action, args=tr.args,
                                pre=tr.pre, outcome=now, t=tr.t, obs=tr.obs, env=tr.env, source=tr.source)
            rep = wm.observe(obs_tr, prediction=Prediction(tr.action, tr.args, tr.t,
                                                           {k: pred.targets[k] for k in now}))
            new_h += len(rep.new_hypotheses)
            events += [dataclasses.asdict(e) for e in rep.events]
            if "reward" in want:
                pending.append((tr, pred.targets["reward"]))
                decisions[ep.timestamp] = tr.id
        for tr, tp in pending:  # the score is revealed at the end of the episode
            value = tr.outcome["reward"]
            slots.append(_slot(tr, "reward", tp, value))
            rep = wm.amend(tr.id, {"reward": value}, prediction=Prediction(tr.action, tr.args, tr.t, {"reward": tp}))
            new_h += len(rep.new_hypotheses)
            events += [dataclasses.asdict(e) for e in rep.events]
    return {"slots": slots, "events": events, "transitions": per_ep, "decisions": decisions,
            "new_hypotheses": new_h, "summary": summarize_slots(slots, events)}


def summarize_slots(slots: list[dict[str, Any]], events: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Per-target accuracy (no prediction counts as wrong), surprise rate (= 1 - accuracy) and mean surprise bits."""
    out: dict[str, Any] = {}
    for target in SLOT_TARGETS:
        xs = [s for s in slots if s["target"] == target]
        if not xs:
            continue
        acc = sum(1 for s in xs if s["hit"]) / len(xs)
        out[target] = {"n": len(xs), "accuracy": round(acc, 4), "surprise_rate": round(1 - acc, 4),
                       "mean_bits": round(sum(s["bits"] for s in xs) / len(xs), 4)}
    if events is not None:
        kinds: dict[str, int] = {}
        for e in events:
            kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        out["events"] = dict(sorted(kinds.items()))
        out["drift_suspected"] = [{"transition": e["transition_id"], "target": e["target"],
                                   "hypotheses": e.get("hypothesis_ids", [])[:3]}
                                  for e in events if e["kind"] == "drift_suspected"][:20]
    return out


def decision_signature(trs: list[Transition]) -> str:
    """``action(reason/answer)`` of the decision transition, for reports (LLM-free)."""
    d = decision_transition(trs)
    if d is None:
        return "-"
    arg = next((str(v) for k, v in sorted(d.args.items()) if k in ("reason", "answer", "code")), "")
    return f"{d.action}({arg})" if arg else d.action


__all__ = ["VISIBLE_FIELDS", "VisibleEpisode", "project", "slug", "episode_key", "episode_entry_id",
           "episode_transitions", "decision_transition", "replay_block", "summarize_slots", "decision_signature",
           "is_read_action"]
