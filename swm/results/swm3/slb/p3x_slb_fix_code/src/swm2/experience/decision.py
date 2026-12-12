"""Decision-aware experiences (extraction version 3): what a run LOOKED AT before it chose its write, and under
which observed conditions that choice earned full score.

Why. The dependency slice of ``extract`` keeps a read only when one of its values flows literally into a later write
argument. A read that informed a DECISION (look up the case, then approve / escalate / deny) is dropped, so the
stored procedure was unconditional and was injected on every similar request -- including those where another write
is right. This module records the decision context, groups episodes that looked at the same things, and induces --
deterministically -- the observed condition that separates the writes that earned full score from those that did
not.

Decision context of one episode (``episode_case``)
--------------------------------------------------
The successful non-documentation READ steps before the first successful write, in order, consecutive repeats (same
generalised key and argument shape) collapsed: ``reads = [{key, args (argument paths), repeat, fields, observed}]``.
``shape`` = hash of ``[(key, argument shape)]`` (immediately repeated blocks collapsed); ``group`` = hash of (env,
scope, shape). An episode without a successful write, or without a read before its first write, has no decision
context (``state`` ``n/a`` / ``no_lookup``).

Value classes (``TaskObs``; never a free text, a name, an identifier or a number)
---------------------------------------------------------------------------------
A FEATURE is ``<read key>::<field path>`` (data keys are ``*``; list elements ``[]``), optionally compared against a
named threshold (``~<source>``). Its value in one episode is the sorted set of the classes of the leaves at that
path (at most ``MAX_CLASSES``; more = not low-cardinality, no value), joined by ``|``:

* ``bool:true`` / ``bool:false`` / ``null`` -- JSON constants;
* ``list:empty`` / ``list:nonempty`` -- at ``<path>[]#`` for every list;
* ``enum:<v>`` -- a string leaf that is enum-shaped (lower / snake / Capitalised / camelCase / UPPER_ENUM, 2..24
  characters, no digit, no whitespace, not an identifier), does NOT occur in the episode's instruction, and is
  ATTESTED: (a) documentation -- an earlier ``search_api`` / ``read_docs`` result of the episode names the value in a
  value position of the field (``extract.doc_names_value``: ``field: A, B`` / ``"field": "A"``; a value that merely
  occurs in a text that also mentions the field is not attested), or (b) across episodes -- >= 2 episodes of
  DIFFERENT task refs with different instructions (``fp``) of the same decision
  group observed that value at that feature, and the feature VARIES in the group: it shows between 2 and
  ``MAX_ENUM_VALUES`` distinct values (a string that is the same in every episode cannot discriminate and may be
  an instance value two tasks share). A string that is not attested yields no value for its feature in that
  episode;
* ``cmp:gt`` / ``cmp:lt`` / ``cmp:eq`` -- a scalar numeric leaf (not under a list) compared with a threshold the task
  NAMED: number ``j`` of the instruction (``~task#j``; instructions with 1..``MAX_THRESHOLDS`` numbers only; dates,
  e-mails, URLs and identifier-shaped tokens are not numbers), or number ``j`` of a text leaf (>= 8 words,
  1..``MAX_THRESHOLDS`` numbers) of a read (``~<read key>::<path>#j``). The numbers themselves are never stored.

A feature whose read happened but which has no leaf at the path has the value ``absent``.

Decision groups and condition induction (``induce``)
----------------------------------------------------
The cases of one scope with the same ``shape`` belong together. The source episodes of ONE experience (same
writes) may have made different lookups, so the decision group of a served positive experience with write
signature A is the union of the cases of every shape that a full-score episode of A has (at most ``MAX_CASES``, the
newest); a feature of a lookup that only some of those episodes made has no value in the others and so cannot
become a condition. A lower-score episode of ANOTHER shape that took the same write A after mostly the same
lookups (Jaccard of the read keys >= ``CONTRAST_READ_OVERLAP`` with a full-score episode of A) joins the group as
a contrast too: runs explore a little differently every time. In that group: P = full-score episodes that took A; N = episodes that took A
and scored below full (contrast); O = full-score episodes that took another write.
* N and O empty: ``conditional_unknown`` when |P| = 1 (it worked once, in a situation nobody recorded), else
  ``unconditional`` (it worked in >= 2 runs and nothing in the store contradicts it).
* otherwise a feature SEPARATES P from a set X when it has a value in every episode of P AND of X and no value
  of P occurs in X (an episode that did not show the field says nothing: nothing is claimed from absence).
  Separating features are ranked (bool, enum, null / list, cmp; then
  fewer distinct values; then name) and the first ``MAX_CONDITIONS`` are used:
  - ``applies_when`` = the features that separate P from O (which write fits), or -- when O is empty -- from N:
    predicates ``{key, path, against, op: "in", values (seen in P), excludes (seen in X), support: {full,
    contrast}}``;
  - ``not_when`` = the features that separate P from N (the same write scored below full): predicates with the
    values seen in N (``support: {below_full}``).
  State ``conditioned`` -- only when P is separated from O (if any) AND from N (if any).
* otherwise ``decision_ambiguous`` with ``alternatives`` (write keys and outcome counts).

Evaluation (``evaluate``) against the observations of a running task: UNKNOWN until every predicate's read happened;
FALSE when a ``not_when`` value or an ``excludes`` value is observed; TRUE when every ``applies_when`` predicate
observes one of its ``values``; UNKNOWN otherwise (a value nobody saw before).
"""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

from swm2.knowledge.hygiene import identifier_tokens

from .extract import (DOC_KEYS, _DATE, _DATETIME, _EMAIL, _URL, _data_key, _is_data_map, _never, bounded,
                      collapse_blocks, container_is_data, container_keys, doc_names_value, key_matches, route_vocab,
                      sha, shape)

TRUE, FALSE, UNKNOWN = "TRUE", "FALSE", "UNKNOWN"
ABSENT = "absent"
MAX_CLASSES = 4          # distinct classes of one feature in one episode
MAX_ENUM_VALUES = 6      # distinct enum values of one feature in a group
MAX_ENUM_LEN = 24
MAX_THRESHOLDS = 3       # numbers of an instruction / a text leaf that can serve as thresholds
MAX_FEATURES = 96        # per episode
MAX_FIELDS = 12          # field paths listed per read
MAX_CASES = 40           # episodes of a group that take part in the induction (the newest)
MAX_CONDITIONS = 3
CONTRAST_READ_OVERLAP = 0.5   # a lower-score run of the same write joins the group from this read-key overlap
MAX_EVIDENCE = 40        # evidence rows stored on an experience
STATES = ("n/a", "no_lookup", "conditional_unknown", "unconditional", "conditioned", "ambiguous")
CHECK_FIRST = ("conditional_unknown", "ambiguous")  # never rendered as a plan to follow
CHECK_LINE = "the right choice depends on what the lookup shows"

_ENUM = re.compile(r"^(?:[a-z]+(?:_[a-z]+)*|[A-Z][a-z]+|[a-z]+(?:[A-Z][a-z]+)+|[A-Z][A-Z_]*[A-Z])$")
_NUMBER = re.compile(r"(?<![\w.#/-])[$€£]?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)%?(?![\w/-]|\.\d)")
_TYPE_RANK = {"bool": 0, "enum": 1, "null": 2, "list": 2, "absent": 2, "cmp": 3}


def enum_shaped(s: Any) -> bool:
    return isinstance(s, str) and 2 <= len(s) <= MAX_ENUM_LEN and bool(_ENUM.match(s)) and not identifier_tokens(s)


def numbers_in(text: str) -> list[float]:
    """Numbers a text NAMES (dates, e-mails, URLs and identifier-shaped tokens are not numbers)."""
    s = str(text or "")
    for rx in (_EMAIL, _URL, _DATETIME, _DATE):
        s = rx.sub(" ", s)
    for tok, _ in identifier_tokens(s):
        s = s.replace(tok, " ")
    out = []
    for m in _NUMBER.finditer(s):
        try:
            out.append(float(m.group(1).replace(",", "")))
        except ValueError:
            continue
    return out


class Obs:
    """What one read returned, reduced to field paths, value classes, comparable numbers and threshold texts."""

    def __init__(self, text: str, instruction: str = "", key: str = "") -> None:
        self.classes: dict[str, set[str]] = {}
        self.enums: dict[str, set[str]] = {}       # path -> raw enum-shaped values (for attestation)
        self.many: set[str] = set()
        self.fields: list[str] = []
        self.nums: dict[str, float | None] = {}    # scalar numeric leaves not under a list (None: several values)
        self.texts: dict[str, list[float]] = {}    # text leaves that name 1..MAX_THRESHOLDS numbers
        self.json = False
        self._instruction = instruction
        # container-valued keys are data unless the operation's own route / generic API nouns attest them
        self._vocab = route_vocab(key, instruction) if key else None
        try:
            d = json.loads(str(text or ""))
        except ValueError:
            return
        self.json = True
        self._counts = container_keys(d)
        self._walk(d, "", 0)

    def _named(self, key: str) -> bool:
        return bounded(self._instruction, key)

    def _field(self, path: str) -> None:
        if path and path not in self.fields and "<key>" not in path:
            self.fields.append(path)

    def _cls(self, path: str, cls: str) -> None:
        self._field(path)
        if path in self.many:
            return
        cur = self.classes.setdefault(path, set())
        cur.add(cls)
        if len(cur) > MAX_CLASSES:
            self.many.add(path)
            del self.classes[path]

    def _walk(self, x: Any, path: str, depth: int, spath: str = "") -> None:
        if depth > 12 or len(self.fields) > 400:
            return
        if isinstance(x, dict):
            data_map = _is_data_map(x, _never)
            for k, v in x.items():
                ks = str(k)
                data = data_map or _data_key(ks, _never, self._named) or container_is_data(
                    ks, v, self._vocab, self._counts[(spath, ks)] >= 2, _never)
                seg = "*" if data else ks
                self._walk(v, f"{path}.{seg}" if path else seg, depth + 1, f"{spath}.{ks}")
        elif isinstance(x, list):
            self._cls(path + "[]#", "list:nonempty" if x else "list:empty")
            for v in x[:50]:
                self._walk(v, path + "[]", depth + 1, spath + "[]")
        elif isinstance(x, bool):
            self._cls(path, "bool:true" if x else "bool:false")
        elif x is None:
            self._cls(path, "null")
        elif isinstance(x, (int, float)):
            self._field(path)
            if "[]" not in path:
                self.nums[path] = None if path in self.nums else float(x)
        elif isinstance(x, str):
            s = x.strip()
            if s[:1] in "{[" and len(s) < 20000:
                try:
                    d = json.loads(s)
                except ValueError:
                    d = None
                if d is not None:
                    outer, self._counts = self._counts, container_keys(d)
                    self._walk(d, path, depth + 1)
                    self._counts = outer
                    return
            self._field(path)
            if enum_shaped(s) and not bounded(self._instruction, s, ci=True):
                self.enums.setdefault(path, set()).add(s)
                self._cls(path, "enum:" + s)
            elif len(s.split()) >= 8 and len(s) <= 4000:
                ns = numbers_in(s)
                if 1 <= len(ns) <= MAX_THRESHOLDS and path not in self.texts and len(self.texts) < 3:
                    self.texts[path] = ns
            else:
                self.many.add(path)   # free text / a name / an identifier: the field has no value class
                self.classes.pop(path, None)


def feature_id(key: str, path: str, against: str | None = None) -> str:
    return f"{key}::{path}" + (f"~{against}" if against else "")


def parse_feature(fid: str) -> dict[str, Any]:
    head, _, against = fid.partition("~")
    key, _, path = head.partition("::")
    return {"key": key, "path": path, "against": against or None}


class TaskObs:
    """The successful reads of one task so far, and the value of any feature against them. Used with generalised
    keys by the extractor (one finished episode) and with raw action keys by the controller (the running task)."""

    def __init__(self, instruction: str = "") -> None:
        self.instruction = str(instruction or "")
        self.reads: list[tuple[str, Obs]] = []
        ns = numbers_in(self.instruction)
        self.task_numbers = ns if 1 <= len(ns) <= MAX_THRESHOLDS else []

    def add(self, key: str, observation: str) -> Obs:
        o = Obs(observation, self.instruction, str(key))
        self.reads.append((str(key), o))
        return o

    def _matching(self, key: str) -> list[Obs]:
        return [o for k, o in self.reads if k == key or key_matches(key, k)]

    def seen(self, key: str) -> bool:
        return bool(self._matching(key))

    def _threshold(self, against: str) -> tuple[bool, float | None]:
        """(source read happened, the number or None)."""
        src, _, n = against.rpartition("#")
        j = int(n) - 1 if n.isdigit() else -1
        if src == "task":
            return True, (self.task_numbers[j] if 0 <= j < len(self.task_numbers) else None)
        key, _, path = src.partition("::")
        obs = self._matching(key)
        if not obs:
            return False, None
        for o in reversed(obs):
            ns = o.texts.get(path)
            if ns:
                return True, (ns[j] if 0 <= j < len(ns) else None)
        return True, None

    def value(self, key: str, path: str, against: str | None = None) -> str | None:
        """The feature's value class; ``ABSENT`` when the read happened without it; None before the read."""
        obs = self._matching(key)
        if not obs:
            return None
        if against:
            ready, thr = self._threshold(against)
            if not ready:
                return None
            x = next((o.nums[path] for o in reversed(obs) if o.nums.get(path) is not None), None)
            if thr is None or x is None:
                return ABSENT
            return "cmp:gt" if x > thr else ("cmp:lt" if x < thr else "cmp:eq")
        cls: set[str] = set()
        for o in obs:
            if path in o.many:
                return ABSENT
            cls |= o.classes.get(path, set())
        if not cls or len(cls) > MAX_CLASSES:
            return ABSENT
        return "|".join(sorted(cls))

    def features(self) -> dict[str, str]:
        """Every feature the reads so far give a value (keys as added)."""
        out: dict[str, str] = {}
        keys = list(dict.fromkeys(k for k, _ in self.reads))
        sources = [f"task#{j + 1}" for j in range(len(self.task_numbers))]
        for k, o in self.reads:
            for p, ns in o.texts.items():
                sources += [f"{feature_id(k, p)}#{j + 1}" for j in range(len(ns))]
        sources = list(dict.fromkeys(sources))
        for k in keys:
            paths = list(dict.fromkeys(p for kk, o in self.reads if kk == k for p in o.classes))
            for p in paths:
                v = self.value(k, p)
                if v and v != ABSENT:
                    out[feature_id(k, p)] = v
            nums = list(dict.fromkeys(p for kk, o in self.reads if kk == k for p in o.nums))[:8]
            for p in nums:
                for src in sources:
                    if src.startswith(feature_id(k, p) + "#"):
                        continue
                    v = self.value(k, p, src)
                    if v and v != ABSENT:
                        out[feature_id(k, p, src)] = v
            if len(out) >= MAX_FEATURES:
                break
        return dict(list(out.items())[:MAX_FEATURES])


# ================================================================================================ one episode
def write_signature(env: str, steps: list[dict[str, Any]], params: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """(the signature ``extract`` gives a positive experience with these writes, the write keys)."""
    seq: list[list[Any]] = []
    for s in steps:
        if s["ok"] and not s["read"]:
            item = [s["gkey"], shape(params[s["i"]])]
            if not seq or seq[-1] != item:
                seq.append(item)
    seq = collapse_blocks(seq)
    return sha(env, "positive", "writes", seq), [x[0] for x in seq]


def episode_case(raw: dict[str, Any], steps: list[dict[str, Any]], params: list[dict[str, Any]],
                 score: float, full: bool) -> dict[str, Any] | None:
    """The decision case of one learnable episode (``steps`` carry ``gkey``); None without a successful write."""
    first = next((s["i"] for s in steps if s["ok"] and not s["read"]), None)
    if first is None:
        return None
    env, scope = str(raw.get("env") or ""), str(raw.get("scope") or "")
    instruction = str(raw.get("instruction") or "")
    wsig, wkeys = write_signature(env, steps, params)
    tobs = TaskObs(instruction)
    reads: list[dict[str, Any]] = []
    seq: list[list[Any]] = []
    attested: set[str] = set()
    docs = ""
    for s in steps[:first]:
        if s["ok"] and s["key"] in DOC_KEYS:
            docs += "\n" + s["obs"]
            continue
        if not (s["ok"] and s["read"]):
            continue
        sh = shape(params[s["i"]])
        o = tobs.add(s["gkey"], s["obs"])
        for p, vals in o.enums.items():
            name = re.split(r"[.\[\]]+", p.replace("[]", ""))[-1]
            for v in vals:
                if name and name != "*" and doc_names_value(docs, name, v):
                    attested.add(f"{feature_id(s['gkey'], p)}={v}")
        if seq and seq[-1] == [s["gkey"], sh]:
            reads[-1]["repeat"] += 1
            for f in o.fields:
                if f not in reads[-1]["fields"] and len(reads[-1]["fields"]) < MAX_FIELDS:
                    reads[-1]["fields"].append(f)
            continue
        seq.append([s["gkey"], sh])
        reads.append({"key": s["gkey"], "args": [x[0] for x in sh], "repeat": 1, "fields": o.fields[:MAX_FIELDS]})
    sh16 = sha(env, "decision", collapse_blocks(list(seq)))[:16]
    return {"shape": sh16, "group": sha(env, scope, sh16)[:16] if reads else "", "reads": reads, "writes": wkeys,
            "wsig": wsig, "obs": tobs.features() if reads else {}, "attested": sorted(attested),
            "full": bool(full), "score": score, "fp": sha("case", instruction)[:12]}


def public(case: dict[str, Any] | None, read_only: bool = False) -> tuple[dict[str, Any], str]:
    """(the ``decision`` field of a fresh positive payload, its initial ``decision_state``): support 1, no contrast
    known. Only documentation-attested enum values are in ``observed`` until the group pass has run."""
    if case is None or read_only:
        return {"shape": "", "group": "", "reads": [], "writes": []}, "n/a"
    obs = final_obs(case, set(case.get("attested") or []))
    reads = []
    for r in case["reads"]:
        seen = {parse_feature(f)["path"]: v for f, v in obs.items()
                if parse_feature(f)["key"] == r["key"] and not parse_feature(f)["against"]}
        reads.append({**r, "observed": dict(sorted(seen.items())[:MAX_FIELDS])})
    return ({"shape": case["shape"], "group": case["group"], "reads": reads, "writes": list(case["writes"])},
            "conditional_unknown" if reads else "no_lookup")


# ================================================================================================ groups
def _enum_members(v: str) -> list[str]:
    return [c[5:] for c in v.split("|") if c.startswith("enum:")]


def attested_values(cases: Iterable[dict[str, Any]]) -> set[str]:
    """``<feature>=<value>`` for every enum value the group attests (module docstring, value classes)."""
    out: set[str] = set()
    refs: dict[str, dict[str, dict[str, str]]] = {}
    for c in cases:
        out.update(c.get("attested") or [])
        ref = str(c.get("ref") or c.get("episode"))
        for f, v in (c.get("obs") or {}).items():
            if "~" in f:
                continue
            for m in _enum_members(v):
                refs.setdefault(f, {}).setdefault(m, {})[ref] = str(c.get("fp") or ref)
    for f, by in refs.items():
        if not 2 <= len(by) <= MAX_ENUM_VALUES:
            continue
        # >= 2 task refs whose instructions differ (``fp``): one task replayed under two refs attests nothing
        out.update(f"{f}={m}" for m, rs in by.items() if len(rs) >= 2 and len(set(rs.values())) >= 2)
    return out


def final_obs(case: dict[str, Any], attested: set[str]) -> dict[str, str]:
    """The case's features with every unattested enum value removed (the feature then has no value)."""
    out = {}
    for f, v in (case.get("obs") or {}).items():
        if all(f"{f}={m}" in attested for m in _enum_members(v)):
            out[f] = v
    return out


def same_write_contrasts(wsig: str, own: list[dict[str, Any]], others: list[dict[str, Any]],
                         min_overlap: float = CONTRAST_READ_OVERLAP) -> list[dict[str, Any]]:
    """Lower-score cases of OTHER shapes that took the write ``wsig`` and whose lookups overlap (Jaccard of the
    read keys >= ``min_overlap``) with those of one of the write's full-score cases in ``own``."""
    full = [{r["key"] for r in c.get("reads") or []} for c in own if c.get("full") and c.get("wsig") == wsig]
    out = []
    for c in others:
        if c.get("full") or c.get("wsig") != wsig:
            continue
        ks = {r["key"] for r in c.get("reads") or []}
        if ks and any(len(ks & f) / len(ks | f) >= min_overlap for f in full if f):
            out.append(c)
    return out


def _pred(fid: str, values: Iterable[str], excludes: Iterable[str], support: dict[str, int]) -> dict[str, Any]:
    return {**parse_feature(fid), "op": "in", "values": sorted(values), "excludes": sorted(excludes),
            "support": support}


def induce(cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Conditions of one decision group. ``cases``: ``{episode, ref, t, wsig, writes, full, score, obs, attested}``
    of every learnable episode with the group's shape. -> ``{"by_write": {wsig: {...fields of the experience...}},
    "obs": {episode: final features}, "alternatives": [...]}``. Pure and deterministic."""
    cases = sorted(cases, key=lambda c: (c.get("t") if isinstance(c.get("t"), (int, float)) else 0,
                                         str(c.get("episode"))))[-MAX_CASES:]
    att = attested_values(cases)
    obs = {c["episode"]: final_obs(c, att) for c in cases}
    by: dict[str, dict[str, Any]] = {}
    for c in cases:
        a = by.setdefault(c["wsig"], {"writes": list(c.get("writes") or []), "full": 0, "below_full": 0})
        a["full" if c.get("full") else "below_full"] += 1
    alternatives = [{"writes": a["writes"], "full": a["full"], "below_full": a["below_full"], "write": w[:16]}
                    for w, a in sorted(by.items(), key=lambda kv: (-kv[1]["full"], kv[0]))]
    out: dict[str, Any] = {}
    for wsig in by:
        pos = [c for c in cases if c["wsig"] == wsig and c.get("full")]
        if not pos:
            continue
        same = [c for c in cases if c["wsig"] == wsig and not c.get("full")]
        other = [c for c in cases if c["wsig"] != wsig and c.get("full")]
        neg = same + other
        res: dict[str, Any] = {"applies_when": [], "not_when": [], "decision_ambiguous": False,
                               "conditional_unknown": False, "alternatives": []}
        if not neg:
            res["decision_state"] = "conditional_unknown" if len(pos) < 2 else "unconditional"
            res["conditional_unknown"] = len(pos) < 2
            out[wsig] = res
            continue
        feats = set(obs[pos[0]["episode"]])
        for c in pos[1:]:
            feats &= set(obs[c["episode"]])

        def separating(against: list[dict[str, Any]]) -> list[tuple[str, set[str], set[str]]]:
            sep = []
            for f in feats:
                vp = {obs[c["episode"]][f] for c in pos}
                vn = {obs[c["episode"]].get(f, ABSENT) for c in against}
                if ABSENT in vn:
                    continue   # an episode that did not show the field says nothing about it: no claim from absence
                if not vp & vn:
                    typ = next(iter(vp)).split(":")[0]
                    sep.append(((_TYPE_RANK.get(typ, 4), len(vp) + len(vn), f), f, vp, vn))
            return [x[1:] for x in sorted(sep, key=lambda x: x[0])]
        sep_o, sep_n = separating(other), separating(same)
        if (other and not sep_o) or (same and not sep_n):
            res.update(decision_state="ambiguous", decision_ambiguous=True, alternatives=alternatives)
            out[wsig] = res
            continue
        for f, vp, vn in (sep_o if other else sep_n)[:MAX_CONDITIONS]:
            res["applies_when"].append(_pred(f, vp, vn - {ABSENT}, {"full": len(pos), "contrast": len(
                other if other else same)}))
        for f, vp, vn in sep_n[:MAX_CONDITIONS] if same else []:
            if vn - {ABSENT}:
                res["not_when"].append(_pred(f, vn - {ABSENT}, (), {"below_full": len(same)}))
        res.update(decision_state="conditioned", alternatives=alternatives if len(by) > 1 else [])
        out[wsig] = res
    return {"by_write": out, "obs": obs, "alternatives": alternatives, "cases": cases}


def case_row(case: Any, episode: str, ref: Any, t: Any, feedback: Any) -> dict[str, Any] | None:
    """A decision case as the group pass uses it (None for an episode without a decision group)."""
    if not isinstance(case, dict) or not case.get("group"):
        return None
    return {**case, "episode": episode, "ref": ref, "t": t, "feedback": feedback}


def groups_of(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """write signature -> the induced decision group of the experience with that signature (module docstring): the
    cases of every shape that one of its full-score episodes has, plus the lower-score cases of other shapes that
    took the same write after mostly the same lookups (``same_write_contrasts``). Pure: used by the pipeline's
    decision pass (cases from the outcome files) and by the audit (cases from re-extraction of the raw records)."""
    by_group: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_group.setdefault(str(c["group"]), []).append(c)
    shapes: dict[str, set[str]] = {}
    for g, cs in by_group.items():
        for c in cs:
            if c.get("full"):
                shapes.setdefault(str(c.get("wsig")), set()).add(g)
    induced: dict[tuple[Any, ...], dict[str, Any]] = {}
    out = {}
    for wsig, gs in shapes.items():
        key = tuple(sorted(gs))
        own = [c for g in key for c in by_group[g]]
        extra = same_write_contrasts(wsig, own, [c for g, cs in by_group.items() if g not in gs for c in cs])
        full_key = (key, tuple(sorted(str(c.get("episode")) for c in extra)))
        if full_key not in induced:
            induced[full_key] = induce(own + extra)
        out[wsig] = induced[full_key]
    return out


def evidence_rows(group: dict[str, Any], wsig: str, used: Iterable[str]) -> list[dict[str, Any]]:
    """Provenance of an experience's conditions: one row per episode of the group (the newest ``MAX_EVIDENCE``),
    with its label and the value classes of the features the conditions use. Lower-score rows are the labelled
    contrast records."""
    used = list(used)
    rows = []
    for c in group["cases"]:
        if c["wsig"] == wsig:
            label = "support" if c.get("full") else "contrast_same_write"
        else:
            label = "alternative" if c.get("full") else "contrast_other_write"
        o = group["obs"][c["episode"]]
        rows.append({"episode": c["episode"], "feedback": c.get("feedback"), "ref": c.get("ref"), "t": c.get("t"),
                     "score": c.get("score"), "label": label, "write": str(c["wsig"])[:16],
                     "observed": {f: o.get(f, ABSENT) for f in used}})
    contrast = [r for r in rows if r["label"].startswith("contrast")]
    rest = [r for r in rows if not r["label"].startswith("contrast")]
    keep = contrast[-MAX_EVIDENCE:] + rest[-max(0, MAX_EVIDENCE - len(contrast)):]
    return sorted(keep, key=lambda r: (r["t"] if isinstance(r["t"], (int, float)) else 0, str(r["episode"])))


def apply(payload: dict[str, Any], group: dict[str, Any] | None) -> dict[str, Any]:
    """The payload with its decision fields set from the group's induction (None: no group -- the fields a fresh
    extraction gives). Never touches pattern, slots, goal, sources."""
    p = dict(payload)
    dec = dict(p.get("decision") or {})
    res = (group or {}).get("by_write", {}).get(str(p.get("signature")))
    if not dec.get("reads") or res is None:
        state = "n/a" if (p.get("read_only") or not dec.get("writes")) else \
            ("no_lookup" if not dec.get("reads") else
             ("conditional_unknown" if int(p.get("support") or 1) < 2 else "unconditional"))
        p.update(decision_state=state, applies_when=[], not_when=[], decision_ambiguous=False,
                 conditional_unknown=state == "conditional_unknown", alternatives=[], decision_evidence=[])
        return p
    used = list(dict.fromkeys(feature_id(c["key"], c["path"], c.get("against"))
                              for c in res["applies_when"] + res["not_when"]))
    origin = next((s.get("episode") for s in p.get("sources") or [] if s.get("role", "origin") == "origin"), None)
    obs = group["obs"].get(origin) or {}
    reads = []
    for r in dec["reads"]:
        seen = {parse_feature(f)["path"]: v for f, v in obs.items()
                if parse_feature(f)["key"] == r["key"] and not parse_feature(f)["against"]}
        reads.append({**r, "observed": dict(sorted(seen.items())[:MAX_FIELDS])})
    dec["reads"] = reads
    p.update(decision=dec, decision_state=res["decision_state"], applies_when=res["applies_when"],
             not_when=res["not_when"], decision_ambiguous=res["decision_ambiguous"],
             conditional_unknown=res["conditional_unknown"], alternatives=res["alternatives"],
             decision_evidence=evidence_rows(group, str(p.get("signature")), used))
    return p


def state_of(p: dict[str, Any]) -> str:
    """The decision state of a payload; payloads of older extraction versions are ``n/a`` (served as before)."""
    s = str(p.get("decision_state") or "")
    return s if s in STATES else "n/a"


def plan_allowed(p: dict[str, Any]) -> bool:
    """May this experience EVER be rendered as a plan to follow? (Conditioned ones only once ``evaluate`` is TRUE.)"""
    return state_of(p) not in CHECK_FIRST


# ================================================================================================ evaluation
def evaluate(p: dict[str, Any], tobs: TaskObs | None) -> tuple[str, list[str]]:
    """(TRUE | FALSE | UNKNOWN, the predicates that decided) for a ``conditioned`` payload against a running task."""
    ap, nw = list(p.get("applies_when") or []), list(p.get("not_when") or [])
    if tobs is None or not ap:
        return UNKNOWN, []
    unknown = False
    hits = []
    for c in nw:
        v = tobs.value(c["key"], c["path"], c.get("against"))
        if v is not None and v in c["values"]:
            return FALSE, [cond_text([c], neg=True)]
    for c in ap:
        v = tobs.value(c["key"], c["path"], c.get("against"))
        if v is None:
            unknown = True
        elif v in c["values"]:
            hits.append(cond_text([c]))
        elif v in (c.get("excludes") or []):
            return FALSE, [cond_text([c])]
        else:
            unknown = True
    return (UNKNOWN, []) if unknown else (TRUE, hits)


# ================================================================================================ text
def _short(key: str) -> str:
    return key.split("/")[-1] if "/" in key else key


def _value_text(v: str) -> str:
    parts = []
    for c in v.split("|"):
        typ, _, val = c.partition(":")
        parts.append({"bool": val, "null": "null", "list": val, "absent": "absent"}.get(typ, f"<{typ}:{val}>"
                                                                                       if val else typ))
    return " and ".join(parts) if len(parts) > 1 else parts[0]


def cond_text(preds: list[dict[str, Any]], neg: bool = False) -> str:
    """``status = <enum:open> and amount > the 1st number named in the task`` (operations, paths, classes only)."""
    out = []
    for c in preds:
        path = str(c["path"]).replace("[]#", " list").strip()
        if c.get("against"):
            src, _, j = str(c["against"]).rpartition("#")
            where = "the task" if src == "task" else f"{_short(src.partition('::')[0])}.{src.partition('::')[2]}"
            ops = sorted({"cmp:gt": ">", "cmp:lt": "<", "cmp:eq": "="}.get(v, v) for v in c["values"])
            out.append(f"{path} {' or '.join(ops)} <number {j} named in {where}>")
        elif len(c["values"]) == 1:
            v = c["values"][0]
            out.append(f"{path} is {_value_text(v)}" if v.startswith(("list:", "null", "absent"))
                       else f"{path} = {_value_text(v)}")
        else:
            out.append(f"{path} in {{{', '.join(_value_text(v) for v in c['values'])}}}")
    return (" or " if neg else " and ").join(out)


def lookups_text(p: dict[str, Any], show: Any = str, fields: int = 5) -> str:
    """``look up <op> {args} (fields: a, b), then <op>`` -- the reads of the decision context, in order."""
    mattered: dict[str, list[str]] = {}
    for c in list(p.get("applies_when") or []) + list(p.get("not_when") or []):
        mattered.setdefault(c["key"], [])
        if c["path"] not in mattered[c["key"]]:
            mattered[c["key"]].append(c["path"])
    parts = []
    reads, seen = [], set()
    for r in (p.get("decision") or {}).get("reads") or []:   # each operation once, in order of first use
        if r["key"] not in seen:
            seen.add(r["key"])
            reads.append(r)
    more = len(reads) - 6
    for r in reads[:6]:
        fs = mattered.get(r["key"]) or list(r.get("observed") or {})[:fields] or list(r.get("fields") or [])[:fields]
        label = "fields that mattered" if mattered.get(r["key"]) else "fields"
        rep = f" x{r['repeat']}" if int(r.get("repeat") or 1) > 1 else ""
        parts.append(f"{show(r['key'])}{rep}" + (f" ({label}: {', '.join(fs)})" if fs else ""))
    return ", then ".join(parts) + (f" (+{more} more lookups)" if more > 0 else "")


def tally(p: dict[str, Any]) -> str:
    c = (p.get("applies_when") or [{}])[0].get("support") or {}
    n = int(c.get("full") or p.get("support") or 1)
    return f"{n}/{n} full score"


def writes_text(p: dict[str, Any], show: Any = str) -> str:
    ws = [s["key"] for s in p.get("pattern") or [] if s.get("role") == "write"] or \
        list((p.get("decision") or {}).get("writes") or [])
    return " -> ".join(show(k) for k in list(dict.fromkeys(ws))[:4])


def branch_lines(members: list[dict[str, Any]], show: Any = str) -> list[str]:
    """One line per alternative of a decision item: ``if <cond> -> <writes> (n/n full score)``."""
    out = []
    for p in members:
        st = state_of(p)
        w = writes_text(p, show)
        if st == "conditioned":
            line = f"if {cond_text(p['applies_when'])} -> {w} ({tally(p)})"
            if p.get("not_when"):
                n = int((p["not_when"][0].get("support") or {}).get("below_full") or 0)
                line += f"; not when {cond_text(p['not_when'], neg=True)} ({n} run{'s' if n != 1 else ''} below " \
                        "full score)"
        elif st == "ambiguous":
            alts = "; ".join(f"{' -> '.join(show(k) for k in a['writes'][:3])}: {a['full']} full score, "
                             f"{a['below_full']} below" for a in (p.get("alternatives") or [])[:4])
            line = f"{w}: no recorded field separates the outcomes ({alts})"
        elif st == "conditional_unknown":
            line = f"{w}: worked once; the situation it fit was not recorded"
        else:
            line = f"{w}: worked in {int(p.get('support') or 1)} full-score runs"
        out.append(line)
    return out


def otherwise_text(members: list[dict[str, Any]], show: Any = str) -> str:
    src = next((c.get("key") for p in members for c in p.get("consulted") or []), None)
    return "otherwise decide from " + (f"the policy source {show(src)}" if src else "what the lookup shows")


__all__ = ["ABSENT", "CHECK_FIRST", "CHECK_LINE", "FALSE", "Obs", "STATES", "TRUE", "TaskObs", "UNKNOWN", "apply",
           "attested_values", "branch_lines", "case_row", "cond_text", "enum_shaped", "episode_case", "evaluate",
           "evidence_rows", "feature_id", "final_obs", "groups_of", "induce", "lookups_text", "numbers_in",
           "otherwise_text",
           "parse_feature", "plan_allowed", "public", "same_write_contrasts", "state_of", "tally", "write_signature", "writes_text"]
