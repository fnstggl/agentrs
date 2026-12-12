"""Decision cases from raw episodes: what a run OBSERVED (raw field values of its lookups), what it DECIDED (its
write operations with the argument values that are choices, not references) and the documents it read.

Unlike ``swm2.experience.decision`` (value classes only: never an identifier, a name or a number), the policy
learner keeps raw values: a hidden business rule may be keyed on an entity ("this payee"), on an enumerated field
or on an amount. Nothing here knows an environment: operations, JSON field paths and values only.

A FEATURE is ``<read operation>.<field path>`` (dict nesting with ``.``; a list contributes ``<path>#`` = its
length and nothing else). Its value is the JSON scalar the LAST successful call of that operation returned.
A DECISION is the canonical text of the successful non-read, non-documentation calls of the episode in order:
``op(arg=value, ...)`` joined by `` ; ``. An argument is a REFERENCE (dropped) when its value occurs in the
instruction, in a read's arguments or in a read's observation (an id the run copied); a long free text becomes
``<text>``; everything else (an enumerated reason, a flag, a number the run chose) is part of the decision. A
terminal call without choice arguments (``finish()``) is dropped when the episode has another write.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable

from swm2.experience.decision import numbers_in
from swm2.experience.extract import DOC_KEYS

MAX_FEATURES = 80
MAX_TEXT_ARG = 48
MAX_DOC_CHARS = 6000


def flatten(x: Any, prefix: str = "", out: dict[str, Any] | None = None, depth: int = 0) -> dict[str, Any]:
    out = {} if out is None else out
    if depth > 6 or len(out) >= MAX_FEATURES:
        return out
    if isinstance(x, dict):
        for k, v in x.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    elif isinstance(x, list):
        out[prefix + "#"] = len(x)
    elif isinstance(x, (str, int, float, bool)) or x is None:
        if not (isinstance(x, str) and len(x) > 80):
            out[prefix] = x
    return out


def read_features(op: str, observation: Any) -> dict[str, Any]:
    """``{<op>.<path>: scalar}`` of one successful read; {} when the observation is not a JSON object."""
    try:
        d = json.loads(observation) if isinstance(observation, str) else observation
    except ValueError:
        return {}
    if not isinstance(d, dict):
        return {}
    return {f"{op}.{p}": v for p, v in flatten(d).items() if p}


def _is_ref(v: Any, seen: "Seen") -> bool:
    """Is this argument value a reference -- something the run copied from the request or from a lookup?"""
    if isinstance(v, bool) or v is None:
        return False
    if isinstance(v, (int, float)):
        return v in seen.numbers or bool(re.search(r"(?<![\w.])" + re.escape(str(v)) + r"(?![\w.]|\.\d)", seen.text))
    s = str(v)
    return len(s) >= 2 and (s in seen.values or bool(re.search(r"(?<![\w-])" + re.escape(s) + r"(?![\w-])", seen.text)))


class Seen:
    """What a run has seen so far: the request text, and the VALUES (not the field names) of its lookups."""

    def __init__(self, instruction: str) -> None:
        self.text = str(instruction or "")
        self.values: set[str] = set()
        self.numbers: set[float] = set()

    def add(self, x: Any, depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(x, dict):
            for v in x.values():
                self.add(v, depth + 1)
        elif isinstance(x, list):
            for v in x[:200]:
                self.add(v, depth + 1)
        elif isinstance(x, bool) or x is None:
            return
        elif isinstance(x, (int, float)):
            self.numbers.add(float(x))
        elif isinstance(x, str):
            self.values.add(x)

    def add_text(self, obs: str) -> None:
        try:
            self.add(json.loads(obs))
        except ValueError:
            self.text += "\n" + obs[:4000]


def decision_part(op: str, args: dict[str, Any], haystack: "Seen") -> dict[str, Any]:
    kept: dict[str, Any] = {}
    for k, v in sorted((args or {}).items()):
        if isinstance(v, (dict, list)):
            continue
        if _is_ref(v, haystack):
            continue
        kept[str(k)] = "<text>" if isinstance(v, str) and len(v) > MAX_TEXT_ARG else v
    return {"op": op, "args": kept}


def part_text(p: dict[str, Any]) -> str:
    a = ", ".join(f"{k}={v}" for k, v in p["args"].items())
    return f"{p['op']}({a})" if a else p["op"]


def decision_text(parts: list[dict[str, Any]]) -> str:
    return " ; ".join(part_text(p) for p in parts)


def episode_case(instruction: str, transitions: list[dict[str, Any]], *,
                 keyer: Callable[[str, dict[str, Any]], tuple[str, dict[str, Any]]] | None = None,
                 is_read: Callable[[str], bool] | None = None) -> dict[str, Any] | None:
    """The decision case of one finished episode, or None when it made no successful write."""
    keyer = keyer or (lambda n, a: (n, dict(a or {})))
    is_read = is_read or (lambda k: k.startswith(("get_", "find_", "list_", "search_", "read_")))
    feats: dict[str, Any] = {}
    first_read = ""
    reads: list[str] = []
    docs = ""
    hay = Seen(instruction)
    writes: list[dict[str, Any]] = []
    for tr in transitions:
        if not tr.get("ok"):
            continue
        name, args = str(tr.get("action") or ""), dict(tr.get("args") or {})
        key = keyer(name, args)[0]
        obs = tr.get("observation")
        obs = obs if isinstance(obs, str) else json.dumps(obs, default=str)
        if key in DOC_KEYS or name in DOC_KEYS:
            docs += "\n" + obs[:2000]
            continue
        if is_read(key):
            if not writes:  # the decision context: lookups before the first write
                fs = read_features(key, obs)
                if fs:
                    first_read = first_read or key
                    if key not in reads:
                        reads.append(key)
                    feats.update(fs)
            hay.add(args)
            hay.add_text(obs)
            continue
        writes.append(decision_part(key, args, hay))   # references are judged against what was seen BEFORE it
    if not writes:
        return None
    parts = writes
    if len(parts) > 1:  # consecutive repeats collapse; an argument-less terminal call says nothing
        dedup = [p for i, p in enumerate(parts) if i == 0 or p != parts[i - 1]]
        parts = [p for i, p in enumerate(dedup) if p["args"] or i < len(dedup) - 1] or dedup[:1]
    return {"feats": dict(list(feats.items())[:MAX_FEATURES]), "anchor": first_read, "reads": reads,
            "parts": parts, "decision": decision_text(parts), "named": sorted(set(numbers_in(docs[:MAX_DOC_CHARS])))[:24],
            "docs": docs[:MAX_DOC_CHARS]}


__all__ = ["decision_part", "decision_text", "episode_case", "flatten", "part_text", "read_features"]
