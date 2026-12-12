"""Optional LLM enrichment of a stored experience (separate job, separate budget).

The learner LLM is asked for a better abstract goal, applicability conditions and exceptions, each claim citing
transition ids of the source episode. Nothing it says is trusted: ``validate`` accepts the answer only if it is
well-formed and every claim is supported by the trajectory it cites.

Checks (any failure rejects the whole answer; the stored minimum record is left untouched):
* shape: one JSON object ``{"goal": str, "applies_when": [claim], "exceptions": [claim]}``, claim =
  ``{"claim": str, "evidence": [ids]}``; at most ``MAX_CLAIMS`` per list, ``MAX_CHARS`` per text; no other keys;
* evidence: every claim cites at least one id, and every id is a transition of the source episode, its feedback
  id, or the literal ``"instruction"``;
* support: at least half of a claim's content words (stemmed, stop words dropped) occur in the material it cites
  (the cited transitions' action key, arguments and observation, or the instruction); a route or action key
  written in a claim must be the key of a cited transition; an exception must cite at least one failed transition;
  the goal's content words must be at least half covered by the instruction and the pattern's services/entities;
* no identifiers: no claim or goal may contain an identifier token (``hygiene.identifier_tokens``), an e-mail
  address, or a concrete value that the extractor turned into a slot.
"""
from __future__ import annotations

import json
import re
from typing import Any

from swm2.knowledge.hygiene import identifier_tokens
from swm2.knowledge.retrieval import tokenize

from .extract import _EMAIL, Slotter, normalise_steps

ENRICH_VERSION = "1"
MAX_CLAIMS = 4
MAX_CHARS = 240
MIN_COVER = 0.5
_KEYISH = re.compile(r"\b[a-z]+_[a-z0-9.]+/[\w./{}:-]+|(?<!\w)/[\w{}:-]+(?:/[\w{}:.-]+)+")

SYSTEM = ("You annotate a parameterized procedure extracted from one logged agent episode. Answer with one JSON "
          "object and nothing else.")
INSTRUCTIONS = """Return {"goal": "<one sentence: what this procedure achieves, no names, ids, dates or amounts>",
 "applies_when": [{"claim": "<a condition under which the procedure applies>", "evidence": ["<transition id>" or "instruction"]}],
 "exceptions": [{"claim": "<when a step fails or must change>", "evidence": ["<id of a FAILED transition>", ...]}]}
Rules: at most 4 claims per list; cite only ids listed below; an exception must cite a failed transition; do not
write any identifier, e-mail address, name or other concrete value from the episode; say nothing the cited
material does not show. Empty lists are fine."""


class EnrichmentRejected(ValueError):
    def __init__(self, kind: str, detail: str) -> None:
        self.kind = kind  # "malformed" | "unsupported" | "identifier"
        super().__init__(f"{kind}: {detail}")


def build_prompt(raw: dict[str, Any], payload: dict[str, Any], rendered: str) -> list[dict[str, str]]:
    steps = normalise_steps(raw)
    lines = []
    for s in steps:
        lines.append(f"- {s['id']} {'ok' if s['ok'] else 'FAILED'} {s['key']} args={json.dumps(s['args'], default=str)[:300]} "
                     f"-> {s['obs'][:200]}")
    user = (f"{INSTRUCTIONS}\n\n## Instruction\n{str(raw.get('instruction') or '')[:3000]}\n\n"
            f"## Extracted procedure ({payload.get('polarity')})\n{rendered}\n\n## Transitions of the episode\n"
            + "\n".join(lines[:120]) + f"\n\n## Feedback id\n{(raw.get('feedback') or {}).get('id')}")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse(text: str) -> dict[str, Any]:
    s = str(text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    try:
        d = json.loads(s)
    except ValueError as ex:
        raise EnrichmentRejected("malformed", f"not JSON ({ex})") from ex
    if not isinstance(d, dict):
        raise EnrichmentRejected("malformed", "not a JSON object")
    return d


def _claims(d: dict[str, Any], name: str) -> list[dict[str, Any]]:
    xs = d.get(name, [])
    if not isinstance(xs, list) or len(xs) > MAX_CLAIMS:
        raise EnrichmentRejected("malformed", f"{name} must be a list of at most {MAX_CLAIMS} claims")
    out = []
    for x in xs:
        if not (isinstance(x, dict) and set(x) <= {"claim", "evidence"} and isinstance(x.get("claim"), str)
                and x["claim"].strip() and len(x["claim"]) <= MAX_CHARS and isinstance(x.get("evidence"), list)
                and x["evidence"] and all(isinstance(i, str) and i for i in x["evidence"])
                and "\n" not in x["claim"]):
            raise EnrichmentRejected("malformed", f"{name}: each claim is {{'claim': one line <= {MAX_CHARS} chars, "
                                                  "'evidence': [ids]}}")
        out.append({"claim": " ".join(x["claim"].split()), "evidence": list(dict.fromkeys(x["evidence"]))})
    return out


def _cover(text: str, material: str) -> float:
    words = set(tokenize(text))
    if not words:
        return 0.0
    have = set(tokenize(material))
    return len(words & have) / len(words)


def validate(d: dict[str, Any], raw: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """The accepted enrichment ``{"goal", "applies_when", "exceptions"}`` or ``EnrichmentRejected``."""
    if not set(d) <= {"goal", "applies_when", "exceptions"}:
        raise EnrichmentRejected("malformed", f"unknown keys {sorted(set(d) - {'goal', 'applies_when', 'exceptions'})}")
    goal = d.get("goal", "")
    if not isinstance(goal, str) or not goal.strip() or len(goal) > MAX_CHARS or "\n" in goal:
        raise EnrichmentRejected("malformed", f"goal must be one non-empty line of at most {MAX_CHARS} chars")
    goal = " ".join(goal.split())
    applies, exceptions = _claims(d, "applies_when"), _claims(d, "exceptions")
    steps = normalise_steps(raw)
    by_id = {s["id"]: s for s in steps}
    instruction = str(raw.get("instruction") or "")
    fb_id = (raw.get("feedback") or {}).get("id")
    sl = Slotter(instruction, steps)
    for s in steps:
        sl.args(s, s["i"])
    concrete = [v for v in sl.by_value if len(v) >= 3]

    def no_ids(text: str, what: str) -> None:
        toks = [t for t, _ in identifier_tokens(text)]
        if toks or _EMAIL.search(text):
            raise EnrichmentRejected("identifier", f"{what} names identifiers {toks[:4] or 'an e-mail address'}")
        low = text.lower()
        for v in concrete:
            if re.search(r"(?<![\w])" + re.escape(v.lower()) + r"(?![\w])", low):
                raise EnrichmentRejected("identifier", f"{what} contains a concrete value of the episode")

    no_ids(goal, "goal")
    ctx = " ".join(payload.get("services", []) + payload.get("entities", []) + [p["key"] for p in payload.get("pattern", [])])
    if _cover(goal, instruction + " " + ctx) < MIN_COVER:
        raise EnrichmentRejected("unsupported", "goal is not grounded in the instruction or the pattern")
    for name, claims in (("applies_when", applies), ("exceptions", exceptions)):
        for c in claims:
            no_ids(c["claim"], f"{name} claim")
            cited = []
            for i in c["evidence"]:
                if i == "instruction" or (fb_id and i == fb_id):
                    continue
                if i not in by_id:
                    raise EnrichmentRejected("unsupported", f"{name}: evidence {i!r} is not a transition of the "
                                                            "source episode")
                cited.append(by_id[i])
            if name == "exceptions" and not any(not s["ok"] for s in cited):
                raise EnrichmentRejected("unsupported", "an exception must cite a failed transition")
            material = " ".join(f"{s['key']} {json.dumps(s['args'], default=str)} {s['obs']}" for s in cited)
            if "instruction" in c["evidence"]:
                material += " " + instruction
            if fb_id in c["evidence"]:
                material += " " + str((raw.get("feedback") or {}).get("text") or "")
            for m in _KEYISH.findall(c["claim"]):
                if not any(m in s["key"] or m.lstrip("/") in s["key"] for s in cited):
                    raise EnrichmentRejected("unsupported", f"{name}: {m!r} is not an action of the cited transitions")
            cov = _cover(c["claim"], material)
            if cov < MIN_COVER:
                raise EnrichmentRejected("unsupported", f"{name}: only {cov:.0%} of the claim's content words occur "
                                                        "in the cited material")
    return {"goal": goal, "applies_when": applies, "exceptions": exceptions}
