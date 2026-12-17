"""READINGS: an experience-derived prior over WHERE to search (GML, level 3: how unfamiliar tasks tend to work).

Diagnosis behind it (results/swm3/transfer, arm A traces): the proposer explores about five independent readings per
instance (one per slot of the first wave; later calls repair the same reading), and on unfamiliar ARC-AGI-2 tasks
about 3% of its calls are right. Mechanism schemas are too specific to apply to unfamiliar families (coverage
analysis). A READING is one level more abstract than a mechanism: a way of perceiving a task (the entities and the
relation to look for), with an EXECUTABLE detector ``detect(pairs) -> bool`` saying whether the examples show the
structure the reading presupposes (falsifiable on any task's examples).

  * induced from experience: one model call over the verified mechanism schemas of the state (their roles, relations,
    applicability) asks for K readings that together cover them, each citing the schemas it covers; the detector of
    each is checked in the sandbox on the stored suites of the stream tasks: support = tasks of the cited schemas
    where it fires, false alarms = other stream tasks where it fires. Prior weight = (1 + support) / (2 + fires).
  * the CONTROL: the same number of readings written zero-shot by the same model, from no experience at all (same
    format, detectors checked only for running), uniform prior.
  * use on a new task (sandbox only): detectors run on the examples; readings ranked by (fires) then prior; the first
    wave's slot i is asked to examine the examples first under reading i (distinct readings for distinct slots).
    Everything else of the baseline is unchanged.
"""
from __future__ import annotations

import json
import re
from typing import Any

from swm2.carc.ensemble import EnsembleCarcLearner
from swm2.carc.sandbox import run_programs

SYSTEM_INDUCE = """You study MECHANISMS that explained earlier grid tasks (a grid is a list of rows of integers 0-9). \
Abstract a small vocabulary of READINGS: ways of perceiving a NEW task's examples, i.e. which entities to segment and \
which relation between input and output to look for. A reading is more general than any one mechanism: it should \
cover several of them and transfer to tasks never seen. For each reading also write a detector: Python (standard \
library only) `def detect(pairs):` returning True when the example pairs show the structure the reading presupposes \
(e.g. inputs containing full-length lines of one colour; outputs smaller than inputs; objects that keep their shape). \
Reply with ONE JSON object and nothing else:
{"readings": [{"name": "<2-5 words>", "look_for": "<1-2 sentences: what to segment and which relation to test>",
               "covers": [<numbers of the mechanisms it covers>], "detect": "<python source defining detect(pairs)>"}]}"""

SYSTEM_GENERIC = """Grid tasks map an input grid (a list of rows of integers 0-9) to an output grid by a hidden rule \
shown through a few example pairs. Write a small vocabulary of READINGS: ways of perceiving such a task's examples, \
i.e. which entities to segment and which relation between input and output to look for. For each reading also \
write a detector: Python (standard library only) `def detect(pairs):` returning True when the example pairs show the \
structure the reading presupposes. Reply with ONE JSON object and nothing else:
{"readings": [{"name": "<2-5 words>", "look_for": "<1-2 sentences: what to segment and which relation to test>",
               "covers": [], "detect": "<python source defining detect(pairs)>"}]}"""


def _det_program(src: str, pairs: list[list[Any]]) -> str:
    return (f"{src.rstrip()}\n\n_PAIRS = {json.dumps(pairs)}\n\ndef transform(grid):\n"
            "    return [[1 if detect([[p[0], p[1]] for p in _PAIRS]) else 0]]\n")


def detect_many(readings: list[dict[str, Any]], pairs: list[list[Any]]) -> list[bool | None]:
    """Each reading's detector on one task's pairs: True / False / None (it failed to run)."""
    if not readings or not pairs:
        return [None] * len(readings)
    res = run_programs([_det_program(r["detect"], pairs) for r in readings], [[[0]]])
    return [None if per[0][1] is not None else bool(per[0][0][0][0]) for per in res]


def _parse(text: str) -> list[dict[str, Any]]:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else {}
    except ValueError:
        return []
    out = []
    for r in obj.get("readings") or []:
        if isinstance(r, dict) and r.get("name") and r.get("look_for") and "def detect" in str(r.get("detect", "")):
            out.append({"name": " ".join(str(r["name"]).split())[:60], "look_for": " ".join(str(r["look_for"]).split())[:300],
                        "covers": [int(x) for x in (r.get("covers") or []) if str(x).isdigit()],
                        "detect": str(r["detect"]).rstrip()})
    return out


def induce(mech_state: dict[str, Any], carc_state: dict[str, Any], chat: Any, k: int = 8) -> dict[str, Any]:
    """Readings from experience (one model call), with sandbox-measured support on the stream tasks' suites."""
    mechs = list(mech_state["mechs"].values())
    lines = [f"{i + 1}. {m['name']} -- roles: {m.get('roles', '')} -- relations: {m.get('relations', '')} -- applies "
             f"when: {m.get('applicability', '')}" for i, m in enumerate(mechs)]
    text, _ = chat([{"role": "system", "content": SYSTEM_INDUCE},
                    {"role": "user", "content": f"{len(mechs)} MECHANISMS:\n" + "\n".join(lines)
                     + f"\n\nGive exactly {k} readings."}])
    readings = _parse(text)[:k]
    # support: on the suite of each stream task, does the detector fire, and is the task's mechanism cited?
    origin = {i + 1: m.get("origin") for i, m in enumerate(mechs)}
    tasks = [t for t in carc_state.get("demos", {}) if carc_state["demos"][t]]
    fires = {t: detect_many(readings, [list(p) for p in carc_state["demos"][t]]) for t in tasks}
    for j, r in enumerate(readings):
        cited = {origin.get(c) for c in r["covers"]}
        on = [t for t in tasks if fires[t][j]]
        r["fires"], r["support"] = len(on), sum(1 for t in on if t in cited)
        r["runs"] = sum(1 for t in tasks if fires[t][j] is not None)
        r["prior"] = (1 + r["support"]) / (2 + r["fires"]) * (1 + len(r["covers"]))
    return {"kind": "experience", "readings": readings, "n_mechs": len(mechs), "n_tasks": len(tasks)}


def generic(chat: Any, k: int = 8) -> dict[str, Any]:
    text, _ = chat([{"role": "system", "content": SYSTEM_GENERIC}, {"role": "user", "content": f"Give exactly {k} readings."}])
    readings = _parse(text)[:k]
    for r in readings:
        r.update(covers=[], fires=0, support=0, runs=0, prior=1.0)
    return {"kind": "generic", "readings": readings, "n_mechs": 0, "n_tasks": 0}


class ReadingCarcLearner(EnsembleCarcLearner):
    """The baseline, with the first conversation of each slot told which reading to examine the examples under."""

    def __init__(self, llm: Any, *, reading_state: dict[str, Any] | None = None, **kw: Any) -> None:
        super().__init__(llm, **kw)
        self.readings = list((reading_state or {}).get("readings") or [])
        self.c["readings_used"] = 0

    def _rank(self, w: Any) -> list[dict[str, Any]]:
        if getattr(w, "rd_n", -1) != len(w.pos):
            fired = detect_many(self.readings, w.pos)
            order = sorted(range(len(self.readings)),
                           key=lambda j: (not fired[j], -self.readings[j].get("prior", 1.0), j))
            w.rd, w.rd_n = [self.readings[j] for j in order], len(w.pos)
            w.rd_fired = [self.readings[j]["name"] for j in order if fired[j]]
        return w.rd

    def _first_message(self, w: Any, slot: int, old: dict[str, Any] | None) -> tuple[str, set[int]]:
        text, shown = super()._first_message(w, slot, old)
        if old is not None or not self.readings or not w.pos:
            return text, shown
        ranked = self._rank(w)
        used = getattr(w, "rd_used", None)
        if used is None:
            used = w.rd_used = []
        r = next((x for x in ranked if x["name"] not in used), None)
        if r is None:
            return text, shown
        used.append(r["name"])
        self.c["readings_used"] += 1
        note = (f"READING TO EXAMINE FIRST (your parallel attempts each start from a different reading; abandon it "
                f"if the examples contradict it): {r['name']} -- {r['look_for']}")
        return note + "\n\n" + text, shown

    def _emit(self, w: Any, info: dict[str, Any]) -> None:
        if getattr(w, "rd_used", None):
            info = {**info, "readings": {"used": list(w.rd_used), "fired": list(getattr(w, "rd_fired", []))}}
        super()._emit(w, info)


__all__ = ["induce", "generic", "detect_many", "ReadingCarcLearner"]
