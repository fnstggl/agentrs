"""Deterministic (LLM-free) extraction of structured experiences from one raw episode record (extraction version 3).

Eligibility (``extract``)
-------------------------
* ``raw["learn"] is False`` (a frozen probe run) -> nothing, skip reason ``frozen``.
* score >= full score (1.0)  -> exactly one **positive** experience, or the skip reason ``no_successful_actions``
  when the episode has no successful environment action.
* score < full score         -> **negative** experiences only when the trace carries causal information:
  - ``error_fix``: an errored action followed later by a successful corrected variant -- the same action key (the
    arguments changed), or the same method and service on a similar route (>= half of the static route segments
    shared); one experience per distinct error->fix signature, at most ``MAX_NEGATIVES``;
  - ``terminal_failure``: the last errored action that was never corrected, when it is a write or the last action
    of the episode.
  Otherwise the episode is skipped with ``failed_no_errors`` (no errored action at all) or
  ``failed_errors_without_fix_or_terminal_action``.

Where a value was seen (``Slotter``)
------------------------------------
For a string ``v`` used at step ``i`` (boundaries are letters, digits and ``_``):
* *instruction*: ``v`` occurs in the instruction as a bounded token (case-insensitive from 3 characters, exact
  for 2; numbers from 4 digits);
* *observation*: ``v`` is a whole leaf, or a bounded substring of a leaf / of the plain text, of the observation of
  an earlier successful non-documentation step (from 2 characters; case-insensitive from 4);
* *documentation*: ``v`` occurs (exact case, bounded) in the text an earlier ``search_api`` / ``read_docs`` step
  returned (a slot SOURCE; whether it makes ``v`` a constant is decided by the attestation rule below);
* *shown*: instruction, observation as above, or ``v`` occurs (bounded; case-insensitive from 3 characters) in the
  logged text of ANY earlier step's observation that is not documentation -- failed calls included, no size cap.

Slotting rule
-------------
Every argument leaf, every argument dictionary key and every static route segment of the action key is either a
slot ``<type_n>`` or a constant. The same concrete value always gets the same slot (value flow).
* ``None``, booleans and one-character strings are kept. Numbers -> ``number`` (``id`` in a path position);
  numbers below 1000 outside the path are the anonymous marker ``<number>``.
* Always slotted, by shape: e-mail -> ``email``; URL -> ``url``; ISO / written date -> ``date`` / ``datetime``;
  whitespace or > 48 chars -> ``text`` (``name`` for 2-4 capitalised words) -- except a value of <= 40 chars
  without digits that is not in the instruction and is documentation-attested (a documented multi-word enum
  value); identifier-shaped tokens (``knowledge.hygiene.identifier_tokens``) and every token with a digit -> ``id``.
* ``SELECT ... FROM`` text is a **template**: keywords, object and field names stay (schema constants); every
  quoted literal, date, identifier-shaped token and number >= 1000 in it is a slot of its own
  (``SELECT Id FROM Opportunity WHERE Name = '<name_1>'``). A bare word is a slot too when it is instance data:
  a word the task writes as a name (with a capital letter; for a lower-case query word only in the object
  position after FROM / JOIN), a slug of task words, or a whole leaf of an earlier observation -- unless the
  documentation shows it as a name of the API (below).
* Any other token (2..48 chars, no whitespace) is a **constant only if it is structural**. ATTESTATION -- structural
  means attested by evidence that is independent of the episode's own instance data:
  - *documentation for that argument*: a documentation lookup of the episode (made before or after the call:
    what the API documents does not depend on the instance) gives the value in a value position of the
    argument (``doc_names_value``: ``name: A, B`` / ``"name": "A"`` / ``name (A|B)`` -- after the argument's name, in
    the same sentence, within 200 characters; for a quoted literal of a query the "argument" is the field it is
    compared with). For a value the episode was NOT shown, it is enough that the lookup names the value and the
    argument's name. A word that merely occurs somewhere in a documentation text attests nothing. Route segments,
    argument keys and query words are attested by the documentation showing them as a NAME of the API: a route
    or operation-id segment (``/word``, ``.word``), after ``FROM``, quoted, before ``:`` / ``=``, or enumerated in
    a bracketed list of >= 3 names (``{FirstName, LastName (required), Company}``);
  - *across episodes* (``Attest``): the same (operation key, argument path, value) is documentation-attested in
    another episode of the store (a value-position attestation always counts, a mention only for an episode that
    was not shown the value), or -- for enum-shaped values only (``lower``, ``Capitalised``, ``camelCase``,
    ``UPPER_ENUM``, <= 32 chars) -- it was used in >= 2 episodes of DIFFERENT task refs that had not been shown it
    (neither their instruction nor any earlier observation, failed calls included, holds it), whose instructions
    differ and whose calls have different other argument values (``Slotter.fingerprint``); an episode that was
    shown the value needs two such OTHER episodes;
  - a value that occurs in the *instruction* is always a slot, unless it is all lower case and structural;
  - a value the episode was *shown* is a slot unless structural;
  - a value that occurs nowhere is a slot (``from: agent``) unless structural.
* Argument dictionary keys: slotted when e-mail / identifier-shaped / >= 3 digits, or when the key is a whole leaf
  of an earlier observation, occurs capitalised (exact case) in the instruction, is shaped like a proper name and
  part of a longer leaf of an earlier observation (and not a schema key of one), or is a slug of task words --
  unless structural.
* Static route segments (not ``{id}``, not a version): replaced by ``{id}`` (value appended to ``path``) when the
  segment occurs in the instruction, is a whole leaf of an earlier observation, or is a slug derived from 2..4
  consecutive words of the instruction / of an earlier observation leaf (``northwind-traders``) -- unless
  structural, and unless it is a lower-case action word of the API (``_ACTIONS``: ``archive``, ``send``) that only
  the instruction shares. A segment that occurs nowhere is API surface and stays.
* Observation keys: a key is data (path element ``*``, never listed in ``returns``) when it is identifier-shaped,
  when it occurs capitalised in the instruction and not in the documentation, when it is one of >= 2 sibling
  keys whose values are objects of similar shape (each shares half of the smaller key set with the first) and the
  siblings are not all documentation words, or when its value is a container (an object, a list of objects) and
  nothing independent says it is schema: not in the documentation, not recurring in >= 2 records at the same
  place, and not made only of words of the operation's own route (plus, for lower-case keys, generic API nouns,
  ``_GENERIC_KEYS``). Scalar-valued keys are not covered by the last rule.
* Error class of a pitfall (first upper-case word of the message): kept only when it is error vocabulary
  (``error_class_ok``) and no word of it was shown to the episode; otherwise the class is empty and the word is
  masked in the message.

Slot sources (``slots[name]["from"]``)
--------------------------------------
``instruction`` | ``{"step": i, "field": path[, "part": true]}`` (earliest earlier whole leaf, else earliest earlier
bounded substring -- ``part``) | ``documentation`` | ``composed`` (a text / name / url that was found nowhere as a
whole but contains values that were: ``mentions`` lists those slots, e-mails, URLs, dates, identifiers, numbers and
capitalised names inside it are looked up and slotted; base64 text is decoded first, ``encoding``) | ``agent``.

Dependency slice: the successful writes, plus (transitively) every read that a slot of a kept step is bound to.
All other steps are exploration and are only counted by action key. A read-only full-score episode keeps its
successful non-documentation reads. Consecutive identical steps (same key and argument shape) are one step with a
repeat count.

Consulted sources (``consulted``): the successful non-documentation READ steps before the first successful write
(all reads of a read-only episode) whose observation is text-bearing (a string leaf of >= 60 characters and >= 8
words, a 2-D ``values`` table, or plain text of >= 8 words), in order, consecutive repeats collapsed, at most 12:
operation key, argument paths, query template, kind of content, the fields that held the text. No instance text.

Decision context (``decision``, ``decision_state``; version 3, rules in ``decision.py``): the ordered reads before
the first write with the field paths and value classes they showed. ``extract`` also returns the episode's decision
case (``result["decision"]``, for failed episodes too): the pipeline groups cases by shape and induces
``applies_when`` / ``not_when`` / ``decision_ambiguous`` / ``conditional_unknown`` across episodes.

Goal (``goal``): never instruction text. ``<verb> <entity>`` per distinct write (verb from the HTTP method or the
route's action word), ``using <entities of the reads>``, ``[services]``, and at most ``GOAL_KEYWORDS`` instruction
words whose stem is a word of the experience's own operation keys / argument names (alphabetical). Hard limit: no
run of >= ``GOAL_MAX_RUN`` consecutive instruction words (keywords are dropped, then a structural fallback).

Masked keyword set (``task_keys``): hashes of the stems of the instruction's lower-case content words (names,
identifiers, numbers, dates, quoted strings masked first; words of short slotted values left out). Used by
``serving.experiences_for`` to match a later task; never rendered, and no instruction word is stored.

Signature (dedup key): env, polarity, and the sequence of write steps as (generalised action key, argument shape),
with immediately repeated blocks of up to 3 steps collapsed; argument shape = sorted (path, slot-or-constant
value). Reads, slot numbering, slot types, concrete values and repeat counts are not part of it. Read-only patterns
use their read keys instead. Negative experiences are keyed by (failing key, error code/class, fix kind, fix key,
argument-shape difference).
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import re
from collections import Counter
from typing import Any, Callable, Iterable

from swm2.knowledge.hygiene import identifier_tokens
from swm2.knowledge.retrieval import STOPWORDS, stem

VERSION = "3"
PAYLOAD_TYPE = "swm3.experience/1"
DOC_KEYS = ("search_api", "read_docs")  # documentation lookups: their observations are not world data
MAX_NEGATIVES = 4
MAX_PATTERN_STEPS = 40
MAX_CONSULTED = 12
FULL_SCORE = 1.0
GOAL_MAX_RUN = 6  # a goal never holds this many consecutive instruction words
GOAL_KEYWORDS = 4

SKIP_NO_ACTIONS = "no_successful_actions"
SKIP_FAILED_NO_ERRORS = "failed_no_errors"
SKIP_FAILED_NO_CAUSE = "failed_errors_without_fix_or_terminal_action"
SKIP_FROZEN = "frozen"
SKIP_REASONS = (SKIP_NO_ACTIONS, SKIP_FAILED_NO_ERRORS, SKIP_FAILED_NO_CAUSE, SKIP_FROZEN)

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_URL = re.compile(r"(?:https?|ftp)://\S+", re.I)
_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
          r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?")
_DATE = re.compile(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
                   rf"{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?,? \d{{4}}|\d{{1,2}} {_MONTH}\.? \d{{4}}|"
                   rf"{_MONTH}\.? \d{{1,2}}(?:st|nd|rd|th)?\b", re.I)
_QUERY = re.compile(r"^\s*select\b.+\bfrom\b", re.I | re.S)
_CONST = re.compile(r"^(?:[a-z]+|[A-Z][a-z]+|[a-z]+(?:[A-Z][a-z]+)+|[A-Z][A-Z_]*[A-Z])$")
_NAME = re.compile(r"^(?:[A-Z][\w'.&-]*)(?: (?:[A-Z][\w'.&-]*|of|and|the|&)){1,3}$")
_SLOT = re.compile(r"^<([a-z]+_\d+)>$")
_SLOT_IN = re.compile(r"<([a-z]+_\d+)>")
_VERSION = re.compile(r"^(v\d+(\.\d+)*|\d{1,2}(\.\d+)?)$")
_QUOTED = re.compile(r"'[^'\n]{1,200}'|\"[^\"\n]{1,200}\"|`[^`\n]{1,200}`")
_IDISH = re.compile(r"(?<![\w<])(?=[\w.@-]*[\d_@])(?=[\w.@-]*[A-Za-z_@])(?!v?\d{1,2}(?:\.\d+)*(?![\w.-]))"
                    r"[A-Za-z0-9][\w.@-]*[A-Za-z0-9]")
_NUM = re.compile(r"(?<![\w<])[$€£]?\d[\d,]*(?:\.\d+)?%?(?![\w>])")
_CAPWORD = re.compile(r"\b[A-Z][A-Za-z'&-]*[a-z][A-Za-z'&-]*\b|\b[A-Z]{2,}\b")
_CAPSEQ = re.compile(r"\b[A-Z][\w'&-]+(?: (?:[A-Z][\w'&-]+|of|and|&)){0,3}")
_WORD = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)*")
_B64 = re.compile(r"^[A-Za-z0-9_\-+/=\s]{40,}$")
_B1, _B2 = r"(?<![A-Za-z0-9_])", r"(?![A-Za-z0-9_])"
_STARTERS = frozenset(
    "review check find update create send use when if the for today please then make add look get our we a an i all "
    "each any once after before also note do identify determine draft reply post log schedule follow there this "
    "that these those it its you your they their compile prepare process handle run go read write set mark move "
    "close open notify email message record ensure verify confirm calculate summarize summarise generate build "
    "search list fetch pull match assign route flag remove delete cancel reschedule escalate refund respond answer "
    "with from in on at by as to of and or but not no every some only new next last first second third finally "
    "using based given according while until since because so both either neither who what which where why how "
    "can could should would may might must will shall is are was were be been being have has had here need want "
    "let s he she his her them us me my one two three four five six seven eight nine ten hi hello dear thanks thank "
    "regards best sincerely subject re".split())
# words an error message may keep: function words and the vocabulary of API errors (never a proper name)
_ERR_SAFE = frozenset(
    "a an the of for to in on at by as is are was were be been not no nor and or but with without from into this "
    "that these those it its if then than when while which what who must should cannot can could does do did has "
    "have had only also any all each every some none more less at least most one of per via already still yet "
    "get post put patch delete head options json api id ids url uri http https invalid unknown input error errors "
    "field fields value values type types object objects required missing found bad request requests unauthorized "
    "forbidden handler payload name received expected unexpected malformed parameter parameters param params "
    "argument arguments body header headers query path route method resource resources record records entity "
    "property properties key keys format failed failure fail denied permission permissions access allowed "
    "unsupported supported exists exist duplicate conflict limit exceeded rate timeout server client internal "
    "service unavailable connected account credentials configured workspace token expired syntax parse parsing "
    "empty null undefined string number integer boolean array list date time too long short large small maximum "
    "minimum max min length range out valid validation such operation endpoint status code response see use "
    "provide provided specify specified given instead either both there here was".split())
_METHOD_VERB = {"post": "create", "put": "update", "patch": "update", "delete": "delete", "get": "read",
                "head": "read", "options": "read"}
_ACTIONS = frozenset(
    "send search query archive unarchive move append batchupdate batchget batchclear clear reply forward close "
    "cancel complete publish share copy merge convert assign register invite approve reject resend void modify "
    "trash untrash import export upload download post update delete create list get add remove set join leave "
    "schedule open lookup find".split())


def sha(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def is_slot(x: Any) -> bool:
    return isinstance(x, str) and bool(_SLOT.match(x))


def bounded(hay: str, s: str, ci: bool = False) -> bool:
    """Does ``s`` occur in ``hay`` not glued to a letter, digit or underscore?"""
    if not s or (s.lower() not in hay.lower() if ci else s not in hay):
        return False
    return re.search(_B1 + re.escape(s) + _B2, hay, re.I if ci else 0) is not None


def words_of(text: str) -> list[str]:
    """Lower-case words of an identifier-ish text (camelCase, snake_case, dots and slashes split)."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", str(text or ""))
    return [w.lower() for w in re.findall(r"[A-Za-z]+", s)]


# ================================================================================================ observations
# Nouns of API envelopes and record structure: a container-valued observation key made only of these words (and of
# words of its own operation's route) is schema. Never a proper name.
_GENERIC_KEYS = frozenset(
    "data result results response responses record records item items entry entries list lists collection "
    "collections element elements row rows column columns value values match matches hit hits object objects node "
    "nodes edge edges page pages paging pagination cursor meta metadata info details detail properties property "
    "attributes attribute fields field custom settings setting config configuration options option preferences "
    "params parameters payload body header headers content contents context link links url urls error errors "
    "warning warnings status state type types id ids user users owner owners creator author organizer sender "
    "recipient recipients signer signers member members membership memberships participant participants attendee "
    "attendees invitee invitees assignee assignees profile profiles account accounts contact contacts company "
    "companies organization organizations team teams group groups channel channels message messages thread threads "
    "comment comments reply replies file files attachment attachments label labels tag tags event events start end "
    "time date reminder reminders usage counter count counts total totals updated created deleted update updates "
    "change changes choice choices default defaults template templates range ranges key keys search recording "
    "recordings part parts input output request requests resource resources entity entities permission permissions "
    "role roles scope scopes address addresses location locations name names text title description summary "
    "history version versions revision revisions parent children child source target sheet sheets tab tabs cell "
    "cells grid dimension dimensions format style styles".split())
_GENERIC_STEMS = frozenset(stem(w) for w in _GENERIC_KEYS)


def _similar(a: set[str], b: set[str]) -> bool:
    return len(a & b) * 2 >= min(len(a), len(b)) and bool(a & b)


def _is_data_map(d: dict[Any, Any], schema_ok: Callable[[str], bool]) -> bool:
    """>= 2 sibling keys whose values are objects of similar shape (each shares at least half of the smaller key set
    with the first: optional fields do not hide a map keyed by instance names) -- unless every key is a
    documentation word."""
    if len(d) < 2:
        return False
    vals = list(d.values())
    if not all(isinstance(v, dict) and v for v in vals):
        return False
    first = set(vals[0])
    if any(not _similar(first, set(v)) for v in vals[1:]):
        return False
    return not all(schema_ok(str(k)) for k in d)


def _data_key(ks: str, schema_ok: Callable[[str], bool], named: Callable[[str], bool]) -> bool:
    if identifier_tokens(ks) or _EMAIL.fullmatch(ks) or not re.match(r"^[A-Za-z_][\w .-]{0,40}$", ks) \
            or re.search(r"\d{2,}", ks):
        return True
    return ks[:1].isupper() and len(ks) >= 3 and named(ks) and not schema_ok(ks)


def _never(_: str) -> bool:
    return False


def _is_container(v: Any) -> bool:
    """An object, or a list that holds objects / lists (not a list of scalars)."""
    if isinstance(v, dict):
        return bool(v)
    return isinstance(v, list) and any(isinstance(e, (dict, list)) for e in v[:20])


def route_vocab(key: str, instruction: str = "") -> frozenset[str]:
    """Stems of the words of an action key that are API surface: method, service and the alphabetic route segments
    that the instruction does not name (also not as a slug of consecutive instruction words)."""
    method, service, segs = key_parts(key)
    if not service:
        return frozenset(stem(w) for w in words_of(key))
    out = {stem(w) for w in words_of(service)} | {stem(method)}
    for seg in segs:
        base = seg.partition(":")[0]
        if "{" in base or _VERSION.match(base) or re.search(r"\d", base) or not re.search(r"[A-Za-z]", base):
            continue
        if instruction and ((len(base) >= 3 and bounded(instruction, base, ci=True)) or slug_of(base, instruction)):
            continue
        out |= {stem(w) for w in words_of(seg)}
    return frozenset(out)


def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def slug_of(token: str, text: str) -> bool:
    """Is ``token`` a slug of 2..4 consecutive words of ``text`` (``northwind-traders`` / ``northwindTraders`` /
    ``northwindtraders`` of "Northwind Traders")? Case, separators and punctuation are ignored; >= 6 characters."""
    sq = squash(token)
    if len(sq) < 6 or not text:
        return False
    low = str(text).lower()
    if sq[:3] not in low:  # cheap rejection: the slug starts with the first word
        return False
    ws = re.findall(r"[a-z0-9]+", low)
    for n in (2, 3, 4):
        for i in range(len(ws) - n + 1):
            if ws[i][:1] == sq[:1] and "".join(ws[i:i + n]) == sq:
                return True
    return False


def container_keys(d: Any, counts: Counter[tuple[str, str]] | None = None, path: str = "") -> Counter[tuple[str, str]]:
    """(structural path, key) -> number of objects that hold ``key`` with a container value at that path (list
    elements share a path). A key that recurs is the schema of repeated records."""
    counts = counts if counts is not None else Counter()
    if isinstance(d, dict):
        for k, v in d.items():
            if _is_container(v):
                counts[(path, str(k))] += 1
            if isinstance(v, (dict, list)):
                container_keys(v, counts, f"{path}.{k}")
    elif isinstance(d, list):
        for v in d[:200]:
            if isinstance(v, (dict, list)):
                container_keys(v, counts, path + "[]")
    return counts


def container_is_data(ks: str, v: Any, vocab: frozenset[str] | None, repeated: bool,
                      schema_ok: Callable[[str], bool]) -> bool:
    """A key whose value is a container (object, list of objects) is DATA -- an instance name the records are filed
    under -- unless something independent of the instance says it is schema: the documentation names it, it recurs
    in >= 2 records at the same place, or every word of it is a word of the operation's own route or (lower-case
    keys only) a generic API noun (``_GENERIC_KEYS``). ``vocab`` None: the rule is off."""
    if vocab is None or not _is_container(v) or repeated or schema_ok(ks):
        return False
    ws = [stem(w) for w in words_of(ks)]
    if not ws:
        return True
    if all(w in vocab for w in ws):
        return False
    if ks[:1].isupper():
        return True
    return not all(w in vocab or w in _GENERIC_STEMS for w in ws)


def _walk(x: Any, path: str, out: dict[str, str], cap: int = 4000, schema_ok: Callable[[str], bool] = _never,
          named: Callable[[str], bool] = _never, vocab: frozenset[str] | None = None,
          counts: Counter[tuple[str, str]] | None = None, spath: str = "",
          schema: set[str] | None = None) -> None:
    if len(out) >= cap:
        return
    if isinstance(x, dict):
        data_map = _is_data_map(x, schema_ok)
        for k, v in x.items():
            ks = str(k)
            if data_map or _data_key(ks, schema_ok, named) or container_is_data(
                    ks, v, vocab, bool(counts) and counts[(spath, ks)] >= 2, schema_ok):
                out.setdefault(ks, (path or "") + "<key>")  # the key itself is a value the agent may have copied
                seg = "*"
            else:
                seg = ks
                if schema is not None:
                    schema.add(ks)
            _walk(v, f"{path}.{seg}" if path else seg, out, cap, schema_ok, named, vocab, counts, f"{spath}.{ks}",
                  schema)
    elif isinstance(x, list):
        for v in x[:200]:
            _walk(v, path + "[]", out, cap, schema_ok, named, vocab, counts, spath + "[]", schema)
    elif isinstance(x, bool) or x is None:
        return
    elif isinstance(x, (int, float)):
        out.setdefault(_numstr(x), path)
    elif isinstance(x, str):
        out.setdefault(x, path)
        s = x.strip()
        if s[:1] in "{[" and len(s) < 20000:  # JSON carried as a string
            try:
                d = json.loads(s)
            except ValueError:
                return
            _walk(d, path, out, cap, schema_ok, named, vocab, container_keys(d) if vocab is not None else None, "",
                  schema)


def _numstr(x: Any) -> str:
    if isinstance(x, float) and x.is_integer():
        return str(int(x))
    return str(x)


def _json(obs: str) -> tuple[bool, Any]:
    try:
        return True, json.loads(str(obs or ""))
    except ValueError:
        return False, None


def obs_values(obs: str, schema_ok: Callable[[str], bool] = _never, named: Callable[[str], bool] = _never,
               vocab: frozenset[str] | None = None, schema: set[str] | None = None) -> dict[str, str]:
    """value (as text) -> field path, for every leaf of a JSON observation (data keys are values too, their path
    element is ``*``); quoted strings and long numbers of a non-JSON (or truncated) one, with an empty path.
    ``vocab``: the route vocabulary of the operation (``route_vocab``; None: container keys are not checked).
    ``schema`` collects the keys that are schema."""
    out: dict[str, str] = {}
    s = str(obs or "")
    ok, d = _json(s)
    if ok:
        _walk(d, "", out, schema_ok=schema_ok, named=named, vocab=vocab,
              counts=container_keys(d) if vocab is not None else None, schema=schema)
        return out
    for m in re.finditer(r'"((?:[^"\\]|\\.){1,300})"\s*(:)?', s):
        if m.group(2):
            continue  # a key
        try:
            out.setdefault(json.loads('"' + m.group(1) + '"'), "")
        except ValueError:
            out.setdefault(m.group(1), "")
    for m in re.finditer(r"(?<![\w.\"])(\d{4,})(?![\w.\"])", s):
        out.setdefault(m.group(1), "")
    return out


def top_keys(obs: str, cap: int = 6, schema_ok: Callable[[str], bool] = _never,
             named: Callable[[str], bool] = _never, vocab: frozenset[str] | None = None) -> list[str]:
    ok, d = _json(obs)
    if not ok:
        return []
    counts, base = container_keys(d), ""
    if isinstance(d, list):
        d, base = (d[0] if d and isinstance(d[0], dict) else {}), "[]"
    if not isinstance(d, dict) or _is_data_map(d, schema_ok):
        return []
    return [str(k) for k, v in d.items() if re.match(r"^[A-Za-z_][A-Za-z_]{0,30}$", str(k))
            and not _data_key(str(k), schema_ok, named)
            and not container_is_data(str(k), v, vocab, counts[(base, str(k))] >= 2, schema_ok)][:cap]


# ================================================================================================ masking
def mask_text(text: str, concrete: dict[str, str] | None = None, keep: frozenset[str] = frozenset(),
              names: bool = False) -> str:
    """``text`` with e-mails, URLs, dates, quoted strings, identifier-shaped tokens and numbers replaced by typed
    markers; ``concrete`` (value -> slot type) values are replaced too. ``names=True`` also masks capitalised words
    that are not in ``keep`` (lower case) and not common sentence starters."""
    s = " ".join(str(text or "").split())
    s = _EMAIL.sub("<email>", s)
    s = _URL.sub("<url>", s)
    s = _DATETIME.sub("<date>", s)
    s = _DATE.sub("<date>", s)
    s = _QUOTED.sub("<text>", s)
    for v, typ in sorted((concrete or {}).items(), key=lambda kv: -len(kv[0])):
        if len(v) >= 3 and v in s:
            s = re.sub(r"(?<![\w<])" + re.escape(v) + r"(?![\w>])", f"<{typ}>", s)
    s = _IDISH.sub("<id>", s)
    for tok, _what in identifier_tokens(s):
        s = s.replace(tok, "<id>")
    s = _NUM.sub("<number>", s)
    if names:
        def cap(m: re.Match[str]) -> str:
            w = m.group(0)
            return w if (w.lower() in keep or w.lower() in _STARTERS) else "<name>"
        s = _CAPWORD.sub(cap, s)
    s = re.sub(r"(<[a-z]+>)(?:[\s,/&-]*\1)+", r"\1", s)
    return s.strip()


def mask_error(msg: str, concrete: dict[str, str], vocab: frozenset[str]) -> str:
    """An error message reduced to what is safe to reuse: typed markers for e-mails, URLs, dates, identifiers,
    numbers and known concrete values; a quoted token survives only when it is one word of ``vocab`` (the failing
    call's own route and argument names); every other word survives only when it is in ``_ERR_SAFE`` or ``vocab``
    -- anything else (names, lower-case instance words) becomes ``<value>``."""
    s = " ".join(str(msg or "").split())
    s = _EMAIL.sub("<email>", s)
    s = _URL.sub("<url>", s)
    s = _DATETIME.sub("<date>", s)
    s = _DATE.sub("<date>", s)

    def quoted(m: re.Match[str]) -> str:
        inner = m.group(0)[1:-1]
        return m.group(0) if (re.fullmatch(r"[A-Za-z_][\w.]*", inner) and inner.lower() in vocab
                              and not identifier_tokens(inner)) else "<text>"
    s = _QUOTED.sub(quoted, s)
    for v, typ in sorted((concrete or {}).items(), key=lambda kv: -len(kv[0])):
        if len(v) >= 3 and v in s:
            s = re.sub(r"(?<![\w<'\"`])" + re.escape(v) + r"(?![\w>'\"`])", f"<{typ}>", s)
    s = _IDISH.sub(lambda m: m.group(0) if m.group(0).lower() in vocab else "<id>", s)
    for tok, _what in identifier_tokens(s):
        s = s.replace(tok, "<id>")
    s = _NUM.sub("<number>", s)

    def word(m: re.Match[str]) -> str:
        w = m.group(0)
        if s[max(0, m.start() - 1):m.start()] == "<" and s[m.end():m.end() + 1] == ">":
            return w  # a marker
        return w if (w.lower() in _ERR_SAFE or w.lower() in vocab) else "<value>"
    s = _WORD.sub(word, s)
    s = re.sub(r"(<[a-z]+>)(?:[\s,/&-]*\1)+", r"\1", s)
    return s.strip()


MAX_TASK_KEYS = 64


def keyword_stems(text: str, exclude: Iterable[str] = ()) -> set[str]:
    """Stems of the lower-case content words of a task text: e-mails, URLs, dates, quoted strings, identifiers,
    numbers and capitalised names are masked first (``mask_text``), stop words and the words of ``exclude``
    (concrete values) dropped."""
    s = re.sub(r"<[a-z]+>", " ", mask_text(text, names=True))
    drop = {stem(w) for x in exclude for w in re.findall(r"[a-z]{3,}", str(x).lower())}
    return {stem(w) for w in re.findall(r"[a-z]{3,}", s.lower()) if w not in STOPWORDS} - drop


def task_key(word_stem: str) -> str:
    return hashlib.sha256(("swm3.task-key|" + word_stem).encode()).hexdigest()[:10]


def task_keys(text: str, exclude: Iterable[str] = ()) -> list[str]:
    """The masked keyword set of a task text: hashes of its keyword stems (``keyword_stems``), sorted, at most
    ``MAX_TASK_KEYS``. Used only to MATCH a later task against the experience (``serving.experiences_for``); a
    hash is never rendered, and no word of the instruction is stored."""
    return sorted(task_key(t) for t in keyword_stems(text, exclude))[:MAX_TASK_KEYS]


def longest_instruction_run(text: str, instruction: str) -> int:
    """Longest run of consecutive words of ``text`` that is a contiguous phrase of ``instruction`` (case-blind;
    a ``<marker>`` breaks a run)."""
    g = re.findall(r"<[a-z_0-9]+>|\w+", str(text or ""))
    inst = " " + " ".join(re.findall(r"\w+", str(instruction or ""))).lower() + " "
    best = 0
    for a in range(len(g)):
        for b in range(a + 1, len(g) + 1):
            if g[b - 1].startswith("<") or (" " + " ".join(g[a:b]).lower() + " ") not in inst:
                break
            best = max(best, b - a)
    return best


def op_phrase(key: str) -> str:
    """``post_salesforce/services/data/v61.0/sobjects/Lead`` -> ``create Lead``;
    ``post_gmail/gmail/v1/users/{id}/messages/send`` -> ``send messages``."""
    method, service, segs = key_parts(key)
    if not service:
        return " ".join(words_of(key)) or str(key)
    static = [s for s in segs if "{" not in s and not _VERSION.match(s) and re.match(r"^[A-Za-z][\w.:-]*$", s)]
    verb = _METHOD_VERB.get(method, method)
    custom = next((s.partition(":")[2] for s in reversed(segs) if ":" in s), "")
    if custom:
        obj = next((s.partition(":")[0] for s in reversed(segs) if ":" in s and "{" not in s.partition(":")[0]), "")
        obj = obj or (static[-1] if static else service)
        return f"{' '.join(words_of(custom))} {obj}".strip()
    if not static:
        return f"{verb} {service}"
    last = static[-1]
    if "." in last:  # chat.postMessage
        head, _, tail = last.partition(".")
        tw = words_of(tail)
        if tw and tw[0] in _ACTIONS:
            return " ".join([tw[0], head] + tw[1:])
        return f"{verb} {last}"
    if last.lower() in _ACTIONS and len(static) >= 2:
        return f"{last.lower()} {static[-2]}"
    return f"{verb} {last}"


def goal_of(instruction: str, write_keys: list[str], read_keys: list[str], services: list[str],
            vocab: Iterable[str]) -> str:
    """The abstract goal (module docstring): structure of the experience, plus a few attested instruction words."""
    def uniq(xs: Iterable[str]) -> list[str]:
        return list(dict.fromkeys(x for x in xs if x))
    wp = uniq(op_phrase(k) for k in write_keys)
    plain = not any(service_of(k) for k in write_keys + read_keys)  # an environment without method_service/route keys
    rp = uniq(entity_of(k) or (" ".join(words_of(k)) if plain else "") for k in read_keys)
    head = ", ".join(wp[:6]) + (f", +{len(wp) - 6} more" if len(wp) > 6 else "")
    if not wp:
        head = "look up " + ", ".join(rp[:6]) if rp else "no environment action"
    elif rp:
        head += " using " + ", ".join(rp[:4])
    tail = f" [{', '.join(services[:4])}]" if services else ""
    stems = {stem(w) for v in vocab for w in words_of(v)}
    used = {w.lower() for w in re.findall(r"[A-Za-z]+", head + tail)}
    kws = sorted({w for w in re.findall(r"[a-z]{4,}", str(instruction or "").lower())
                  if w not in STOPWORDS and w not in _STARTERS and stem(w) in stems and w not in used})[:GOAL_KEYWORDS]
    for kw in (kws, []):
        g = head + tail + (f"; about: {', '.join(kw)}" if kw else "")
        if longest_instruction_run(g, instruction) < GOAL_MAX_RUN:
            return g
    n, m = len(write_keys), len(read_keys)
    return f"{n} write operation(s), {m} read(s){tail}" if (n or m) else "no environment action"


# ================================================================================================ attestation
class Attest:
    """Structural constants attested across the episodes of a store (module docstring, slotting rule).

    An item is ``(kind, operation key or service, argument path, value)`` with kind ``arg`` | ``key`` | ``seg``.
    ``doc``: item -> ``"arg"`` (a documentation lookup of some episode names the value in a value position of that
    argument) or ``"text"`` (the documentation names the value and the argument / operation; counts only for an
    episode that was not shown the value). ``free``: item -> {task ref: fingerprint} of the episodes that used the
    value while it occurred neither in their instruction nor in ANY earlier observation (failed calls included,
    no size cap); the fingerprint is a hash of the call's other argument values, so two episodes attest a value
    only when they used it with different instance data."""

    def __init__(self) -> None:
        self.doc: dict[tuple[str, ...], str] = {}
        self.free: dict[tuple[str, ...], dict[str, str]] = {}

    def add(self, ref: str, items: dict[str, Any] | None) -> None:
        for it in (items or {}).get("doc", []):
            if len(it) < 5 or it[4] not in ("arg", "text"):
                continue  # written by an older extraction (whole-text documentation match): attests nothing
            k = tuple(it[:4])
            if it[4] == "arg" or k not in self.doc:
                self.doc[k] = it[4]
        for it in (items or {}).get("free", []):
            if len(it) < 5 or "." not in str(it[4]):
                continue  # no fingerprint (older extraction): attests nothing
            cur = self.free.setdefault(tuple(it[:4]), {})
            cur[str(ref)] = min(str(it[4]), cur.get(str(ref), str(it[4])))

    def ok(self, item: tuple[str, ...], ref: str, seen: bool, enum_like: bool = True, fp: str = "") -> bool:
        """Is ``item`` structural for an episode of task ``ref``? ``seen``: the episode was shown the value (its
        instruction or an earlier observation holds it); ``fp``: the fingerprint of its own call when not.
        Documentation: a value position of that argument (``"arg"``) always counts, a mere mention (``"text"``)
        only for a value the episode was not shown. Recurrence (enum-shaped values): two task refs -- not this one
        if it was shown the value -- whose fingerprints differ in both halves."""
        d = self.doc.get(item)
        if d == "arg" or (d and not seen):
            return True
        if not enum_like:
            return False
        by = {r: f for r, f in self.free.get(item, {}).items() if r != str(ref)}
        if not seen and "." in fp:
            by[str(ref)] = fp
        fps = sorted(by.values())
        return any(a.split(".")[0] != b.split(".")[0] and a.split(".")[-1] != b.split(".")[-1]
                   for n, a in enumerate(fps) for b in fps[n + 1:])


# ================================================================================================ slots
def _decoded(s: str) -> tuple[str, str]:
    """(text, encoding): base64 payloads (e-mail ``raw``) are decoded so that what they were composed from shows."""
    if len(s) < 40 or not _B64.match(s) or " " in s.strip():
        return s, ""
    t = re.sub(r"\s", "", s).replace("-", "+").replace("_", "/")
    try:
        b = base64.b64decode(t + "=" * (-len(t) % 4), validate=True)
        text = b.decode("utf-8")
    except (binascii.Error, ValueError):
        return s, ""
    if not text or sum(ch.isprintable() or ch in "\r\n\t" for ch in text) / len(text) < 0.95 or " " not in text:
        return s, ""
    return text, "base64"


def _fragments(body: str) -> list[tuple[str, str, str]]:
    """Candidate instance values inside a composed text: (fragment, slot type, containing name sequence or ''),
    in a fixed order, unique."""
    b = body[:6000]
    out: dict[str, str] = {}
    parent: dict[str, str] = {}
    for m in _EMAIL.finditer(b):
        out.setdefault(m.group(0), "email")
    for m in _URL.finditer(b):
        out.setdefault(m.group(0).rstrip(".,;)>\"'"), "url")
    for m in _DATETIME.finditer(b):
        out.setdefault(m.group(0), "datetime")
    for m in _DATE.finditer(b):
        out.setdefault(m.group(0), "date")
    for tok, _what in identifier_tokens(b):
        out.setdefault(tok, "id")
    for m in _IDISH.finditer(b):
        out.setdefault(m.group(0), "id")
    for m in re.finditer(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])", b):
        if sum(ch.isdigit() for ch in m.group(0)) >= 3:
            out.setdefault(m.group(0).rstrip(","), "number")
    for m in _CAPSEQ.finditer(b):
        seq = m.group(0)
        if " " in seq:
            out.setdefault(seq, "name")
        for w in seq.split(" "):
            if len(w) >= 3 and w[:1].isupper() and w.lower() not in _STARTERS and w not in out:
                out[w] = "name"
                parent[w] = seq if " " in seq else ""
    return [(f, t, parent.get(f, "")) for f, t in out.items()][:60]


_PROPER = re.compile(r"^[A-Z][a-z]+(?:[ .'-][A-Z][a-z]+)*$")  # shaped like a proper name
_SQL_WORDS = frozenset(
    "SELECT FROM WHERE AND OR NOT IN LIKE ORDER BY GROUP HAVING LIMIT OFFSET ASC DESC NULL NULLS FIRST LAST TRUE "
    "FALSE AS ON JOIN LEFT RIGHT INNER OUTER DISTINCT COUNT SUM AVG MIN MAX IS BETWEEN INCLUDES EXCLUDES TODAY "
    "YESTERDAY TOMORROW FIELDS ALL WITH USING SCOPE FOR VIEW REFERENCE UPDATE TYPEOF WHEN THEN ELSE END".split())


def logged_text(obs: str) -> str:
    """An observation as logged, plus its JSON-unescaped form when it carries escapes (``\\u00e9``, ``\\"``): what
    it SHOWED, whatever its size."""
    if "\\" not in obs:
        return obs
    try:
        return obs + "\n" + json.dumps(json.loads(obs), ensure_ascii=False)
    except ValueError:
        return obs


def written_as_name(word: str, text: str) -> bool:
    """Does ``text`` hold ``word`` (bounded, any case, >= 3 characters) written with a capital letter?"""
    if len(word) < 3 or word.lower() not in text.lower():
        return False
    return any(not m.group(0).islower() for m in re.finditer(_B1 + re.escape(word) + _B2, text, re.I))


def arg_name(path: str) -> str:
    """The argument name a path ends in (``body.labels[]`` -> ``labels``); '' for a slot key or a bare path."""
    last = re.sub(r"(?:\[\]|')+$", "", str(path)).split(".")[-1]
    last = re.sub(r"\[\]", "", last)
    return last if re.fullmatch(r"[A-Za-z_][\w-]*", last) else ""


def query_field(before: str) -> str:
    """The field a quoted literal of a query is compared with (``... WHERE StageName = `` -> ``StageName``)."""
    m = re.search(r"([A-Za-z_][\w.]*)\s*(?:=|!=|<>|<=|>=|<|>|\bLIKE\b|\b(?:NOT\s+)?IN\s*\(|\bINCLUDES\s*\()\s*"
                  r"(?:(?:'[^']*'|\"[^\"]*\")\s*,\s*)*$", before, re.I)
    return m.group(1).split(".")[-1] if m else ""


_LIST_ITEM = re.compile(r"^[\"'`]?[A-Za-z_][\w.]*[\"'`]?(?:\s*\([^()]{0,40}\))?(?:\s*:\s*[\w<>\[\]|.]+)?$")


def _enclosing_list(text: str, start: int, end: int, span: int = 600) -> str | None:
    """The content of the innermost bracket pair around ``text[start:end]`` (None: not inside one within ``span``)."""
    depth, a = 0, -1
    for i in range(start - 1, max(-1, start - span - 1), -1):
        ch = text[i]
        if ch in ")]}":
            depth += 1
        elif ch in "([{":
            if depth == 0:
                a = i
                break
            depth -= 1
    if a < 0:
        return None
    depth = 0
    for j in range(end, min(len(text), end + span)):
        ch = text[j]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            if depth == 0:
                return text[a + 1:j]
            depth -= 1
    return None


def doc_lists_name(text: str, word: str) -> bool:
    """Does a documentation text ENUMERATE ``word`` as a name: an item of a bracketed list (``{A, B (required),
    C}`` / ``[a, b, c]`` / ``(x, y, z)``) of >= 3 items, at least 4 in 5 of them single identifiers?"""
    for m in re.finditer(_B1 + re.escape(word) + _B2, text):
        inner = _enclosing_list(text, m.start(), m.end())
        if inner is None:
            continue
        items = [x.strip() for x in re.split(r",(?![^()]*\))", inner) if x.strip()]
        names = [x for x in items if _LIST_ITEM.match(x)]
        if len(items) >= 3 and len(names) * 5 >= len(items) * 4 and any(
                re.match(r"^[\"'`]?" + re.escape(word) + r"(?![\w.])", x) for x in names):
            return True
    return False


def doc_names_value(text: str, name: str, value: str) -> bool:
    """Does a documentation text name ``value`` in a value position of the argument / field ``name``
    (``name: A, B`` / ``"name": "A"`` / ``name (A|B)`` / ``name = A``): after the name, in the same sentence, within
    200 characters, with a ``:`` ``=`` ``(`` ``[`` or ``|`` in between? A value that merely occurs somewhere in a
    text that also mentions the name is not documented for it."""
    if not name or not value or value not in text:
        return False
    ev = _B1 + re.escape(value) + _B2
    for m in re.finditer(_B1 + re.escape(name) + _B2, text, re.I):
        win = re.split(r"\.\s|[\n;]", text[m.end():m.end() + 200])[0]
        v = re.search(ev, win)
        if v and re.search(r"[:=(\[|]", win[:v.start()]):
            return True
    return False


class Slotter:
    """Assigns typed slots to concrete argument values of one episode (see the module docstring)."""

    def __init__(self, instruction: str, steps: list[dict[str, Any]], attest: Attest | None = None,
                 ref: str = "") -> None:
        self.instruction = str(instruction or "")
        self.steps = steps
        self.attest = attest if attest is not None else Attest()
        self.ref = str(ref or "")
        self.by_value: dict[str, str] = {}  # concrete value -> slot name
        self.defs: dict[str, dict[str, Any]] = {}  # slot name -> {"type", "from", "mentions", ...}
        self.concrete: dict[str, str] = {}  # slot name -> concrete value (never leaves this object)
        self.n: Counter[str] = Counter()
        self.items: dict[str, set[tuple[str, ...]]] = {"doc": set(), "free": set(), "provisional": set(),
                                                       "relied": set()}
        self._docs = [(s["i"], s["obs"]) for s in steps if s["ok"] and s["key"] in DOC_KEYS]
        self._doc_all = "\n".join(t for _, t in self._docs)
        # every observation that is not documentation, failed calls included, as logged (no size cap)
        self._shown = [(s["i"], t, t.lower()) for s in steps if not (s["ok"] and s["key"] in DOC_KEYS)
                       for t in [logged_text(s["obs"])]]
        self._c_any: dict[str, int | None] = {}
        self._c_strength: dict[tuple[str, str, str], tuple[int | None, int | None]] = {}
        self._c_fp: dict[tuple[int, str], str] = {}
        self._derived: dict[str, Any] = {}  # slug -> where the words it was derived from were seen
        self._obs: dict[int, Any] = {}
        self._c_inst: dict[tuple[str, bool, bool], bool] = {}
        self._c_doc: dict[str, int | None] = {}
        self._c_whole: dict[str, tuple[int, str] | None] = {}
        self._c_part: dict[tuple[str, bool], tuple[int, str] | None] = {}
        self._gen: dict[int, tuple[str, dict[str, Any]]] = {}

    # ------------------------------------------------------------------ where a value was seen
    def schema_ok(self, key: str) -> bool:
        return bounded(self._doc_all, key)

    def named(self, key: str) -> bool:
        return bounded(self.instruction, key)

    def _o(self, i: int) -> Any:
        if i not in self._obs:
            st = self.steps[i]
            if not st["ok"] or st["key"] in DOC_KEYS:
                self._obs[i] = None
            else:
                schema: set[str] = set()
                leaves = obs_values(st["obs"], self.schema_ok, self.named, route_vocab(st["key"], self.instruction),
                                    schema)
                is_json = _json(st["obs"])[0]
                blob = "\n".join(leaves) if is_json else st["obs"]
                low: dict[str, str] = {}
                for k, p in leaves.items():
                    low.setdefault(k.lower(), p)
                sq = {squash(k): p for k, p in reversed(list(leaves.items())) if 6 <= len(k) <= 80}
                self._obs[i] = (leaves, low, blob, is_json, schema, sq)
        return self._obs[i]

    def anywhere_before(self, s: str, at: int) -> bool:
        """Does ``s`` occur (bounded; case-blind from 3 characters) in the logged text of ANY earlier observation
        that is not documentation -- failed calls and list items past the leaf cap included?"""
        if len(s) < 2:
            return False
        if s not in self._c_any:
            ci, sl = len(s) >= 3, s.lower()
            self._c_any[s] = next((i for i, text, low in self._shown
                                   if ((sl in low) if ci else (s in text)) and bounded(text, s, ci)), None)
        d = self._c_any[s]
        return d is not None and d < at

    def schema_key_before(self, ks: str, at: int) -> bool:
        """Is ``ks`` a schema key (not a data key) of an earlier successful observation?"""
        for i in range(min(at, len(self.steps))):
            o = self._o(i)
            if o is not None and ks in o[4]:
                return True
        return False

    def _slug_source(self, s: str, at: int) -> Any:
        """Where the words a slug was derived from were seen: the instruction, an earlier observation leaf, or None."""
        if slug_of(s, self.instruction):
            return "instruction"
        sq = squash(s)
        if len(sq) < 6:
            return None
        for i in range(min(at, len(self.steps))):
            o = self._o(i)
            if o is not None and sq in o[5] and s not in o[0]:
                return {"step": i, "field": o[5][sq], "part": True}
        return None

    def fingerprint(self, at: int, s: str) -> str:
        """``<hash of the other argument values of the call at step at>.<hash of the instruction>`` (the first
        half is the instruction's too when the call has no other argument): two episodes attest a value together
        only when both halves differ -- they used it with different instance data for different instructions."""
        if (at, s) not in self._c_fp:
            leaves: list[str] = []

            def walk(x: Any) -> None:
                if isinstance(x, dict):
                    for k, v in x.items():
                        leaves.append(str(k))
                        walk(v)
                elif isinstance(x, list):
                    for v in x:
                        walk(v)
                elif x is not None and not isinstance(x, bool):
                    leaves.append(_numstr(x) if isinstance(x, (int, float)) else str(x))
            st = self.steps[at]
            walk({k: v for k, v in (st.get("args") or {}).items() if k not in ("service", "method")})
            rest = sorted({x for x in leaves if x != s})
            b = sha("fp-instruction", self.instruction)[:12]
            self._c_fp[(at, s)] = (sha("fp", rest)[:12] if rest else b) + "." + b
        return self._c_fp[(at, s)]

    def doc_strength(self, s: str, at: int, name: str = "", kind: str = "arg") -> str:
        """How a documentation lookup of the episode attests ``s`` (any lookup, also one made after step ``at``:
        documentation is independent of the instance whenever it was read; only a slot's SOURCE needs an earlier
        lookup, ``doc_before``): ``"arg"`` -- in a value position of the argument
        ``name`` (``name: A, B`` / ``"name": "A"`` / ``name (A|B)``, same sentence, <= 200 characters); for a
        route segment, key or query word (``kind`` ``seg`` / ``name``): as a route / operation-id segment
        (``/word``, ``.word``), after ``FROM``, quoted, before ``:`` / ``=``, or enumerated in a bracketed list of
        names (``doc_lists_name``). ``"text"`` -- the lookup names the value and (when the argument has a
        name) the argument. ``""`` -- not at all."""
        if len(s) < 2:
            return ""
        k = (s, name, kind)
        if k not in self._c_strength:
            strong = weak = None
            es = re.escape(s)
            for i, text in self._docs:
                if s not in text or not bounded(text, s):
                    continue
                if kind == "arg":
                    named = bool(name) and bounded(text, name, ci=True)
                    if weak is None and (named or not name):
                        weak = i
                    if strong is None and named and doc_names_value(text, name, s):
                        strong = i
                else:
                    if weak is None:
                        weak = i
                    if strong is None and (re.search(
                            r"(?:[/.]|\bFROM\s+|[\"'`])" + es + r"(?![\w-])|" + _B1 + es + r"[\"'`]?\s*[:=]", text)
                            or doc_lists_name(text, s)):
                        strong = i
                if strong is not None and weak is not None:
                    break
            self._c_strength[k] = (strong, weak)
        strong, weak = self._c_strength[k]  # ``at`` plays no part: see the docstring
        return "arg" if strong is not None else ("text" if weak is not None else "")

    def in_instruction(self, s: str, numeric: bool = False, exact: bool = False) -> bool:
        k = (s, numeric, exact)
        if k not in self._c_inst:
            if numeric:
                self._c_inst[k] = len(s) >= 4 and bounded(self.instruction, s)
            else:
                self._c_inst[k] = len(s) >= 2 and bounded(self.instruction, s, ci=len(s) >= 3 and not exact)
        return self._c_inst[k]

    def doc_before(self, s: str, at: int) -> bool:
        if s not in self._c_doc:
            self._c_doc[s] = next((i for i, t in self._docs if bounded(t, s)), None) if len(s) >= 2 else None
        d = self._c_doc[s]
        return d is not None and d < at

    def _whole(self, s: str) -> tuple[int, str] | None:
        if s not in self._c_whole:
            hit = None
            for i in range(len(self.steps)):
                o = self._o(i)
                if o is None:
                    continue
                if s in o[0]:
                    hit = (i, o[0][s])
                elif len(s) >= 4 and s.lower() in o[1]:
                    hit = (i, o[1][s.lower()])
                if hit:
                    break
            self._c_whole[s] = hit
        return self._c_whole[s]

    def _part(self, s: str, exact: bool = False) -> tuple[int, str] | None:
        k = (s, exact)
        if k not in self._c_part:
            ci = len(s) >= 4 and not exact
            hit = None
            for i in range(len(self.steps)):
                o = self._o(i)
                if o is None or not bounded(o[2], s, ci):
                    continue
                path = next((p for v, p in o[0].items() if bounded(v, s, ci)), "")
                hit = (i, path)
                break
            self._c_part[k] = hit
        return self._c_part[k]

    def whole_before(self, s: str, at: int) -> bool:
        w = self._whole(s) if len(s) >= 2 else None
        return w is not None and w[0] < at

    def obs_before(self, s: str, at: int) -> bool:
        if len(s) < 2:
            return False
        if self.whole_before(s, at):
            return True
        p = self._part(s)
        return p is not None and p[0] < at

    def find(self, s: str, at: int, numeric: bool = False, exact: bool = False) -> Any:
        """Where the value came from (module docstring, slot sources)."""
        if self.in_instruction(s, numeric, exact):
            return "instruction"
        if len(s) >= (4 if numeric else 2):
            w = self._whole(s)
            if w is not None and w[0] < at:
                return {"step": w[0], "field": w[1]}
            p = self._part(s, exact)
            if p is not None and p[0] < at:
                return {"step": p[0], "field": p[1], "part": True}
            if self.doc_before(s, at):
                return "documentation"
        return "agent"

    # ------------------------------------------------------------------ structural constants
    def _note(self, kind: str, item: tuple[str, ...], at: int) -> None:
        if kind in ("provisional", "relied") or self.steps[at]["ok"]:  # a failed call attests nothing
            self.items[kind].add(item)

    def _structural(self, item: tuple[str, ...], s: str, at: int, seen: bool, enum_like: bool = True,
                    name: str = "", kind: str = "arg") -> bool:
        """Structural = attested by something independent of this episode's instance data (module docstring)."""
        strength = self.doc_strength(s, at, name, kind)
        if strength == "arg" or (strength and not seen):
            self._note("doc", item + (strength,), at)
            return True
        fp = "" if seen else self.fingerprint(at, s)
        if self.attest.ok(item, self.ref, seen, enum_like, fp):  # kept on the strength of other episodes
            self._note("relied", item + ("seen" if seen else "free", "enum" if enum_like else "token", fp), at)
            return True
        return False

    def shown(self, s: str, at: int) -> bool:
        """Was the episode shown ``s`` before step ``at`` (instruction, or any earlier observation)?"""
        return self.in_instruction(s) or self.obs_before(s, at) or self.anywhere_before(s, at)

    def _keep_token(self, s: str, at: int, ctx: tuple[str, str], name: str | None = None) -> bool:
        """Is the argument value ``s`` a structural constant here?"""
        in_path = ctx[1] == "path" or ctx[1].startswith(("path.", "path["))
        item = ("arg", ctx[0], "path" if in_path else ctx[1], s)
        enum_like = bool(_CONST.match(s)) and len(s) <= 32
        inst = self.in_instruction(s)
        seen = inst or self.obs_before(s, at) or self.anywhere_before(s, at)
        if in_path:  # a route parameter ("me", "primary"): attested like a route segment, as a NAME of the API
            ok = self._structural(item, s, at, seen, enum_like, kind="name")
        else:
            ok = self._structural(item, s, at, seen, enum_like, arg_name(ctx[1]) if name is None else name)
        if not seen and enum_like and not self.doc_before(s, at):
            self._note("free", item + (self.fingerprint(at, s),), at)
        if inst and not s.islower():
            return False
        if not ok:
            self._note("provisional", item + ("seen" if seen else "free", "enum" if enum_like else "token",
                                              "" if seen else self.fingerprint(at, s)), at)
        return ok

    def _key_is_instance(self, ks: str, at: int, ctx: tuple[str, str]) -> bool:
        if _EMAIL.fullmatch(ks) or identifier_tokens(ks) or re.search(r"\d{3,}", ks):
            return True
        if len(ks) < 3:
            return False
        seen = self.whole_before(ks, at) or (ks[:1].isupper() and self.in_instruction(ks, exact=True))
        if not seen and _PROPER.match(ks) and not self.schema_key_before(ks, at):
            p = self._part(ks, exact=True)  # part of a longer observation leaf ("Whitfield" of a full name)
            seen = p is not None and p[0] < at
        if not seen:
            src = self._slug_source(ks, at)
            if src is None:
                return False
            self._derived[ks] = src
        item = ("key", ctx[0], ctx[1], ks)
        if self._structural(item, ks, at, True, kind="name"):
            return False
        self._note("provisional", item + ("seen", "enum", ""), at)
        return True

    def _seg_is_instance(self, service: str, seg: str, at: int) -> bool:
        if len(seg) < 2 or _VERSION.match(seg) or not re.search(r"[A-Za-z]", seg):
            return False
        item = ("seg", service, "", seg)
        inst = len(seg) >= 3 and self.in_instruction(seg)
        whole = self.whole_before(seg, at)
        slug = None if (inst or whole) else self._slug_source(seg, at)
        seen = inst or whole or slug is not None
        if self._structural(item, seg, at, seen, kind="seg"):
            return False
        if not seen:
            self._note("free", item + (self.fingerprint(at, seg),), at)
            return False  # nobody showed the agent this route word: API surface
        if inst and not whole and seg.islower() and seg in _ACTIONS:
            return False  # an action word of the API that the task uses too ("archive"), not an instance
        if slug is not None:
            self._derived[seg] = slug
        self._note("provisional", item + ("seen", "enum", ""), at)
        return True

    # ------------------------------------------------------------------ typing
    def _type(self, v: Any, at: int, in_path: bool, ctx: tuple[str, str] = ("", ""),
              name: str | None = None) -> str | None:
        """Slot type, or None when the value stays a constant."""
        if isinstance(v, (int, float)):
            return "id" if in_path else "number"
        s = v.strip()
        if not s:
            return None
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", s):
            return "id" if in_path else "number"
        if _EMAIL.fullmatch(s):
            return "email"
        if _URL.match(s):
            return "url"
        if _DATETIME.fullmatch(s):
            return "datetime"
        if _DATE.fullmatch(s):
            return "date"
        if re.search(r"\s", s) or len(s) > 48:
            if len(s) <= 40 and not re.search(r"[\d\n]", s) and not identifier_tokens(s) and not self.in_instruction(s):
                item = ("arg", ctx[0], ctx[1], s)
                seen = self.obs_before(s, at) or self.anywhere_before(s, at)
                if self._structural(item, s, at, seen, False, arg_name(ctx[1]) if name is None else name):
                    return None  # a documented multi-word enum value ("Closed Won")
                self._note("provisional", item + ("seen" if seen else "free", "token", ""), at)
            return "name" if (_NAME.match(s) and len(s) <= 48) else "text"
        if identifier_tokens(s):
            return "id"
        if len(s) < 2:
            return None
        if not re.search(r"\d", s) and self._keep_token(s, at, ctx, name):  # a token with a digit is never a constant
            return None
        if _CONST.match(s) and len(s) <= 32:
            return "name" if s[:1].isupper() and not s.isupper() else "value"
        return "id" if (in_path or re.search(r"[\d_@:/#-]", s)) else "value"

    def _new(self, typ: str, key: str, at: int, numeric: bool = False, src: Any = None) -> str:
        self.n[typ] += 1
        name = f"{typ}_{self.n[typ]}"
        d: dict[str, Any] = {"type": typ, "from": src if src is not None else self.find(key, at, numeric)}
        self.by_value[key] = name
        self.defs[name] = d
        self.concrete[name] = key
        if typ in ("text", "name", "url") and d["from"] in ("agent", "documentation"):
            body, enc = _decoded(key)
            if enc:
                d["encoding"] = enc
            ment = self._mentions(body, at, name)
            if ment:
                d["mentions"] = ment
                d["from"] = "composed"
        elif typ == "datetime" and d["from"] in ("agent", "documentation") and len(key) >= 10:
            day = self.find(key[:10], at)
            if day == "instruction" or isinstance(day, dict):
                d["from"] = "instruction" if day == "instruction" else {**day, "part": True}
        return f"<{name}>"

    def _mentions(self, body: str, at: int, self_name: str) -> list[str]:
        """Slots whose values the composed text contains; instance values inside it that were not slotted yet
        (and that the instruction or an earlier observation shows, exact case) get their own slot."""
        out = [n for n, c in self.concrete.items() if n != self_name and len(c) >= 4 and c in body]
        covered = {self.concrete[n] for n in out}
        for frag, typ, seq in _fragments(body):
            if len(out) >= 8:
                break
            if seq in covered or any(frag != c and bounded(c, frag) for c in covered):
                continue  # part of a value that already has its slot
            if frag in self.by_value:
                n = self.by_value[frag]
                if n != self_name and n not in out:
                    out.append(n)
                    covered.add(frag)
                continue
            src = self.find(frag, at, exact=True)
            if src in ("agent", "documentation"):
                continue
            out.append(self._new(typ, frag, at, src=src)[1:-1])
            covered.add(frag)
        return out[:8]

    def _word_is_instance(self, t: str, at: int, obj: bool) -> bool:
        """A bare word of a query template that is instance data: a word the task writes as a NAME (with a capital
        letter: "the Northwind table"; a common noun the task writes in lower case -- "the opportunity" -- is the
        schema's word) when the query word is not lower case or stands in the object position after FROM / JOIN;
        a slug of task words; or a whole leaf of an earlier observation -- unless the documentation shows it as a
        route segment / object / quoted name."""
        if len(t) < 2 or t.upper() in _SQL_WORDS:
            return False
        seen = ((obj or not t.islower()) and written_as_name(t, self.instruction)) or self.whole_before(t, at) \
            or self._slug_source(t, at) is not None
        return seen and self.doc_strength(t, at, "", "name") != "arg"

    def _force_slot(self, t: str, at: int) -> str:
        if t in self.by_value:
            return f"<{self.by_value[t]}>"
        return self._new("name" if (t[:1].isupper() and not t.isupper()) else "value", t, at)

    def _template(self, q: str, at: int, ctx: tuple[str, str]) -> str:
        """A ``SELECT ... FROM`` text with its literals slotted and its schema words kept."""
        sub = (ctx[0], ctx[1] + "'")

        def outside(seg: str) -> str:
            def bare(m: re.Match[str]) -> str:
                t = m.group(0)
                if t[0].isdigit():
                    if "-" in t or abs(float(t)) >= 1000:
                        return str(self.leaf(t, at, False, sub))
                    return "<number>"
                if identifier_tokens(t) or re.search(r"\d", t):
                    return str(self.leaf(t, at, False, sub))
                obj = re.search(r"\b(?:from|join|update|into)\s+$", seg[:m.start()], re.I) is not None
                if any(self._word_is_instance(w, at, obj) for w in dict.fromkeys([t] + t.split("."))):
                    return self._force_slot(t, at)
                return t
            return re.sub(r"\d{4}-\d{2}-\d{2}(?:T[\d:.]+(?:Z|[+-]\d{2}:?\d{2})?)?|[A-Za-z_][\w.]*|\d+(?:\.\d+)?", bare, seg)
        out, pos = [], 0
        for m in re.finditer(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"", q):
            out.append(outside(q[pos:m.start()]))
            lit = m.group(1) if m.group(1) is not None else m.group(2)
            quote = q[m.start()]
            core = lit.strip("%")
            a = len(lit) - len(lit.lstrip("%"))
            b = len(lit) - len(lit.rstrip("%")) if core else 0
            rep = self.leaf(core, at, False, sub, name=query_field(q[:m.start()])) if core else ""
            out.append(f"{quote}{lit[:a]}{rep}{lit[len(lit) - b:] if b else ''}{quote}")
            pos = m.end()
        out.append(outside(q[pos:]))
        return " ".join("".join(out).split())

    def leaf(self, v: Any, at: int, in_path: bool = False, ctx: tuple[str, str] = ("", ""),
             name: str | None = None) -> Any:
        if v is None or isinstance(v, bool):
            return v
        if not isinstance(v, (int, float, str)):
            v = json.dumps(v, sort_keys=True, default=str)
        if isinstance(v, (int, float)) and not in_path and abs(v) < 1000:
            return "<number>"  # small numbers (page sizes, counts, flags): typed, but no identity and no flow
        key = _numstr(v) if isinstance(v, (int, float)) else v
        if key in self.by_value:
            return f"<{self.by_value[key]}>"
        if isinstance(v, str) and not in_path and len(v) <= 6000 and _QUERY.match(v):
            return self._template(v, at, ctx)
        typ = self._type(v, at, in_path, ctx, name)
        if typ is None:
            return v
        return self._new(typ, key, at, isinstance(v, (int, float)))

    def key_slot(self, ks: str, at: int) -> str:
        """A slot for an argument key / route segment that is instance data."""
        if ks in self.by_value:
            return f"<{self.by_value[ks]}>"
        if _EMAIL.fullmatch(ks):
            typ = "email"
        elif re.fullmatch(r"[A-Z][a-z]+(?:[ .-][A-Z][a-z]+)*", ks):
            typ = "name"
        else:
            typ = "id"
        return self._new(typ, ks, at, src=self._derived.get(ks))

    def param(self, v: Any, at: int, in_path: bool = False, ctx: tuple[str, str] = ("", "")) -> Any:
        if isinstance(v, dict):
            out = {}
            for k, x in v.items():
                ks = str(k)
                if self._key_is_instance(ks, at, ctx):
                    out[self.key_slot(ks, at)] = self.param(x, at, in_path, (ctx[0], ctx[1] + ".<key>"))
                else:
                    out[ks] = self.param(x, at, in_path, (ctx[0], f"{ctx[1]}.{ks}" if ctx[1] else ks))
            return out
        if isinstance(v, list):
            items, seen = [], set()
            for x in v:
                p = self.param(x, at, in_path, (ctx[0], ctx[1] + "[]"))
                sg = json.dumps(shape(p))
                if sg not in seen:
                    seen.add(sg)
                    items.append(p)
            return items[:3]
        return self.leaf(v, at, in_path, ctx)

    def generalise(self, step: dict[str, Any], at: int) -> tuple[str, dict[str, Any]]:
        """(action key with instance route segments replaced by ``{id}``, parameterized arguments)."""
        if at in self._gen:
            return self._gen[at]
        a = step.get("args") if isinstance(step.get("args"), dict) else {}
        key = str(step["key"])
        method, service, segs = key_parts(key)
        gkey, out = key, {}
        path = a.get("path")
        vals = list(path.values()) if isinstance(path, dict) else []
        rebuilt = False
        if service and (path is None or isinstance(path, dict)) and sum(s.count("{id}") for s in segs) == len(vals):
            it = iter(vals)
            gs, pv = [], []
            for seg in segs:
                if "{id}" in seg:
                    gs.append(seg)
                    pv.append(self.param(next(it), at, True, (key, "path")))
                    continue
                base, sep, verb = seg.partition(":")
                if self._seg_is_instance(service, base, at):
                    gs.append("{id}" + sep + verb)
                    pv.append(self.key_slot(base, at))
                    rebuilt = True
                else:
                    gs.append(seg)
            if rebuilt:
                gkey = f"{method}_{service}/" + "/".join(gs)
            if pv:
                out["path"] = {f"p{i}": v for i, v in enumerate(pv)} if rebuilt else dict(zip(path, pv))
            path_done = True
        else:
            path_done = False
        for k, v in a.items():
            if k in ("service", "method") or (k == "path" and path_done):  # carried by the action key
                continue
            out[str(k)] = self.param(v, at, in_path=(k == "path"), ctx=(key, str(k)))
        self._gen[at] = (gkey, out)
        return self._gen[at]

    def args(self, step: dict[str, Any], at: int) -> dict[str, Any]:
        return self.generalise(step, at)[1]

    def slots(self, p: Any) -> list[str]:
        return [n for n in slots_in(p) if n in self.defs]

    def attest_items(self) -> dict[str, list[list[str]]]:
        return {k: sorted(list(x) for x in v) for k, v in self.items.items()}


def shape(p: Any, path: str = "") -> list[list[str]]:
    """Sorted [path, "S" | "C:<json>"] of a parameterized value (slot numbering and types dropped; slots inside a
    template are anonymous)."""
    out: list[list[str]] = []
    if isinstance(p, dict):
        for k, v in p.items():
            kk = "<key>" if is_slot(k) else str(k)
            out += shape(v, f"{path}.{kk}" if path else kk)
    elif isinstance(p, list):
        for v in p:
            out += shape(v, path + "[]")
    elif is_slot(p):
        out.append([path, "S"])
    else:
        c = _SLOT_IN.sub("<S>", p) if isinstance(p, str) else p
        out.append([path, "C:" + json.dumps(c, sort_keys=True, default=str)])
    return sorted(out)


def slots_in(p: Any) -> list[str]:
    """Slot names in a parameterized value (whole-leaf slots, slot keys, and slots inside templates)."""
    out: list[str] = []
    if isinstance(p, dict):
        for k, v in p.items():
            out += slots_in(k)
            out += slots_in(v)
    elif isinstance(p, list):
        for v in p:
            out += slots_in(v)
    elif isinstance(p, str):
        out += _SLOT_IN.findall(p)
    return list(dict.fromkeys(out))


def collapse_blocks(seq: list[Any], max_len: int = 3) -> list[Any]:
    """Drop immediately repeated blocks of up to ``max_len`` items (A A A -> A; A B A B -> A B)."""
    changed = True
    while changed:
        changed = False
        for n in range(1, max_len + 1):
            out, i = [], 0
            while i < len(seq):
                if i + 2 * n <= len(seq) and seq[i:i + n] == seq[i + n:i + 2 * n]:
                    i += n
                    changed = True
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
    return seq


# ================================================================================================ routes, errors
def key_parts(key: str) -> tuple[str, str, list[str]]:
    """(method, service, route segments) of an action key; ('', '', [key]) for keys that are not method_service/route."""
    method, sep, rest = str(key).partition("_")
    if not sep or "/" not in rest:
        return "", "", [str(key)]
    service, _, route = rest.partition("/")
    return method, service, [s for s in route.split("/") if s]


def key_matches(pattern_key: str, raw_key: str) -> bool:
    """Is ``raw_key`` (a logged action key) an instance of ``pattern_key`` (``{id}`` stands for one route segment)?"""
    if pattern_key == raw_key:
        return True
    a, b = key_parts(pattern_key), key_parts(raw_key)
    if not a[1] or a[:2] != b[:2] or len(a[2]) != len(b[2]):
        return False
    for x, y in zip(a[2], b[2]):
        if x == y:
            continue
        if not x.startswith("{id}") or x[4:] != (":" + y.partition(":")[2] if ":" in y else ""):
            return False
    return True


def service_of(key: str) -> str:
    return key_parts(key)[1]


def route_tail(key: str, n: int = 2) -> str:
    method, service, segs = key_parts(key)
    if not service:
        return str(key)
    static = [s for s in segs if not _VERSION.match(s)]
    return f"{method.upper()} {service} {'/'.join(static[-n:]) or '/'}"


def entity_of(key: str) -> str:
    _, service, segs = key_parts(key)
    if not service:
        return ""
    for s in reversed(segs):
        s = s.split(":")[0]
        if s and "{" not in s and not _VERSION.match(s) and re.match(r"^[A-Za-z][A-Za-z_.-]*$", s):
            return s
    return ""


def arg_names(p: Any) -> list[str]:
    """Argument key names of a parameterized value (slot keys excluded)."""
    out: list[str] = []
    if isinstance(p, dict):
        for k, v in p.items():
            if not is_slot(k):
                out.append(str(k))
            out += arg_names(v)
    elif isinstance(p, list):
        for v in p:
            out += arg_names(v)
    return out


# words an error CLASS may be made of besides ``_ERR_SAFE`` and the failing call's own words
_CLASS_WORDS = frozenset(
    "exception precondition argument denied exhausted deleted restricted picklist session quota auth authentication "
    "authorization unauthenticated unprocessable throttled locked gone aborted cancelled canceled deadline "
    "unimplemented malformed violation constraint integrity custom entity storage api rest soql query".split())


def error_class_ok(cls: str, vocab: frozenset[str], seen: Callable[[str], bool] | None) -> bool:
    """An error class is vocabulary of the API, not an instance name: at least half of its ``_``-separated words
    are error vocabulary or words of the failing call (a one-word class must be), and no other word of it was
    shown to the episode (instruction, successful observations, arguments)."""
    parts = [x for x in cls.lower().split("_") if x]
    if not parts:
        return False
    safe = [x in _ERR_SAFE or x in vocab or x in _CLASS_WORDS for x in parts]
    if sum(safe) * 2 < len(parts) or (len(parts) == 1 and not safe[0]):
        return False
    return not any(len(x) >= 3 and not ok and seen is not None and seen(x) for x, ok in zip(parts, safe))


def error_of(obs: str, concrete: dict[str, str], vocab: frozenset[str] = frozenset(),
             instruction: str = "", seen: Callable[[str], bool] | None = None) -> dict[str, Any]:
    code, msg = None, str(obs or "")[:400]
    try:
        d = json.loads(str(obs or ""))
    except ValueError:
        d = None
    if isinstance(d, dict):
        e = d.get("error", d.get("errors", d.get("message")))
        if isinstance(e, list) and e:
            e = e[0]
        if isinstance(e, dict):
            c = e.get("code", e.get("status", e.get("errorCode")))
            code = c if isinstance(c, (int, str)) and not isinstance(c, bool) else None
            msg = str(e.get("message") or e.get("error") or json.dumps(e, sort_keys=True))[:400]
        elif e is not None:
            msg = str(e)[:400]
        if code is None and isinstance(d.get("code", d.get("status")), (int, str)):
            code = d.get("code", d.get("status"))
    else:
        m = re.search(r"\b([45]\d\d)\b", msg[:80])
        code = int(m.group(1)) if m else None
    m = re.match(r"\s*([A-Z][A-Z_]{3,})\b", msg)
    cls = m.group(1) if m else ""
    if cls and ((len(cls) >= 3 and bounded(instruction, cls, ci=True)) or not error_class_ok(cls, vocab, seen)):
        cls = ""  # a word of the task or of its data, not an error class
    if isinstance(code, str) and (len(code) > 40 or identifier_tokens(code) or not re.fullmatch(r"[A-Za-z_.]+|\d+", code)
                                  or bounded(instruction, code, ci=True)):
        code = None
    masked = mask_error(msg, concrete, vocab | ({cls.lower()} if cls else set()))[:160]
    return {"code": code, "class": cls, "message": masked}


def _static(segs: list[str]) -> list[str]:
    return [s for s in segs if "{" not in s and not _VERSION.match(s)]


def is_variant(a: str, b: str) -> str:
    """'' or how action key ``b`` is a corrected variant of ``a``."""
    if a == b:
        return "args_changed"
    ma, sa, ra = key_parts(a)
    mb, sb, rb = key_parts(b)
    if not sa or ma != mb or sa != sb:
        return ""
    x, y = set(_static(ra)), set(_static(rb))
    if x and y and len(x & y) / max(len(x), len(y)) >= 0.5:
        return "route_changed"
    return ""


# ================================================================================================ extraction
def normalise_steps(raw: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for i, t in enumerate(raw.get("transitions") or []):
        key = str(t.get("key") or t.get("action") or "")
        args = t.get("kargs") if isinstance(t.get("kargs"), dict) else (t.get("args") or {})
        if not args and isinstance(t.get("args"), dict) and t["args"] and not key_parts(key)[1] and key not in DOC_KEYS:
            args = t["args"]  # a keyer that drops the arguments of a helper tool (text to encode)
        out.append({"i": i, "id": str(t.get("id") or f"{raw.get('episode_id')}:{t.get('step', i)}"), "key": key,
                    "args": args, "ok": bool(t.get("ok")), "obs": str(t.get("observation") or ""),
                    "read": bool(t.get("read"))})
    return out


def _source(raw: dict[str, Any], transition_ids: list[str], role: str = "origin") -> dict[str, Any]:
    fb = raw.get("feedback") or {}
    return {"episode": raw["episode_id"], "feedback": fb.get("id") or f"{raw['episode_id']}:feedback",
            "ref": raw.get("ref"), "t": raw.get("t"), "score": fb.get("score"), "role": role,
            "transitions": transition_ids[:60]}


def _collapse_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for s in steps:
        if out and out[-1]["key"] == s["key"] and out[-1]["_shape"] == s["_shape"]:
            out[-1]["repeat"] += 1
            out[-1]["_ids"].append(s["_ids"][0])
            out[-1]["_src"].append(s["_src"][0])
            for y in s["yields"]:
                if y not in out[-1]["yields"]:
                    out[-1]["yields"].append(y)
        else:
            out.append(s)
    return out


def extract(raw: dict[str, Any], *, full_score: float = FULL_SCORE, attest: Attest | None = None) -> dict[str, Any]:
    """-> {"experiences": [payload, ...], "skip_reason": str | None, "polarity": ..., "stats": {...}, "attest": ...}.
    Pure function of the raw record and of ``attest`` (the structural constants the store attests; None: only the
    episode's own documentation counts). Payloads carry one source (this episode) and ``support`` 1."""
    steps = normalise_steps(raw)
    fb = raw.get("feedback") or {}
    score = float(fb.get("score") or 0.0)
    positive = score >= full_score - 1e-9
    stats = {"steps": len(steps), "ok": sum(s["ok"] for s in steps), "errors": sum(not s["ok"] for s in steps),
             "writes": sum(s["ok"] and not s["read"] for s in steps), "score": score}
    polarity = "positive" if positive else "negative"
    none: dict[str, Any] = {"doc": [], "free": [], "provisional": [], "relied": []}
    if raw.get("learn") is False:
        return {"experiences": [], "skip_reason": SKIP_FROZEN, "polarity": polarity, "stats": stats, "attest": none,
                "decision": None}
    sl = Slotter(raw.get("instruction") or "", steps, attest, str(raw.get("ref") or raw.get("episode_id") or ""))
    params = []
    for s in steps:  # in order: slot sources only look backwards
        s["gkey"], p = sl.generalise(s, s["i"])
        params.append(p)
    pitfalls, terminal = _pitfalls(raw, steps, params, sl)
    base = {"format": PAYLOAD_TYPE, "extraction_version": VERSION, "env": raw.get("env") or "",
            "scope": raw.get("scope") or ""}

    from . import decision as _decision  # noqa: PLC0415 -- decision imports this module
    case = _decision.episode_case(raw, steps, params, score, positive)

    def done(exps: list[dict[str, Any]], skip: str | None) -> dict[str, Any]:
        return {"experiences": exps, "skip_reason": skip, "polarity": polarity, "stats": stats,
                "attest": sl.attest_items(), "decision": case}
    if positive:
        if not any(s["ok"] for s in steps):
            return done([], SKIP_NO_ACTIONS)
        exp = _positive(raw, base, steps, params, sl, pitfalls, stats)
        if case is not None and not exp["read_only"]:
            case["wsig"] = exp["signature"]  # the experience the case belongs to (also when the pattern was cut)
        exp["decision"], exp["decision_state"] = _decision.public(case, exp["read_only"])
        exp.update(applies_when=[], not_when=[], decision_ambiguous=False,
                   conditional_unknown=exp["decision_state"] == "conditional_unknown", alternatives=[],
                   decision_evidence=[])
        return done([exp], None)
    if not any(not s["ok"] for s in steps):
        return done([], SKIP_FAILED_NO_ERRORS)
    exps = [_negative(raw, base, p, sl, stats) for p in pitfalls if p["fix"] is not None][:MAX_NEGATIVES]
    if terminal is not None:
        exps.append(_negative(raw, base, terminal, sl, stats))
    if not exps:
        return done([], SKIP_FAILED_NO_CAUSE)
    return done(exps, None)


def _pitfalls(raw: dict[str, Any], steps: list[dict[str, Any]], params: list[dict[str, Any]],
              sl: Slotter) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """(error records with their fix or None, deduplicated by signature; the identifiable terminal failure)."""
    concrete = {v: sl.defs[n]["type"] for v, n in sl.by_value.items()}
    instruction = str(raw.get("instruction") or "")
    out: dict[str, dict[str, Any]] = {}
    last_unfixed: dict[str, Any] | None = None
    world = "\n".join([instruction] + [t["obs"] for t in steps if t["ok"] and t["key"] not in DOC_KEYS]
                      + [json.dumps(t["args"], default=str, ensure_ascii=False) for t in steps])
    world_low = world.lower()

    def seen(w: str) -> bool:
        return w.lower() in world_low and bounded(world, w, ci=True)
    for s in steps:
        if s["ok"]:
            continue
        i = s["i"]
        vocab = frozenset(w for x in [s["gkey"]] + arg_names(params[i]) for w in words_of(x))  # shown anyway
        err = error_of(s["obs"], concrete, vocab, instruction, seen)
        fix = None
        for t in steps[i + 1:]:
            kind = is_variant(s["gkey"], t["gkey"]) if t["ok"] else ""
            if not kind:
                continue
            a, b = shape(params[i]), shape(params[t["i"]])
            pa, pb = {x[0] for x in a}, {x[0] for x in b}
            da, db = dict(map(tuple, a)), dict(map(tuple, b))
            fix = {"kind": kind, "key": t["gkey"], "args": params[t["i"]], "added": sorted(pb - pa),
                   "removed": sorted(pa - pb),
                   "changed": sorted(p for p in pa & pb if da[p] != db[p]),
                   "same_shape": a == b, "_id": t["id"]}
            break
        sig = sha(raw.get("env"), "pitfall", s["gkey"], err["code"], err["class"],
                  fix and [fix["kind"], fix["key"], fix["added"], fix["removed"], fix["changed"]])
        rec = {"key": s["gkey"], "read": s["read"], "args": params[i], "error": err, "fix": fix, "signature": sig,
               "_id": s["id"], "_i": i}
        if fix is None:
            last_unfixed = rec
        out.setdefault(sig, rec)
    terminal = None
    if last_unfixed is not None and (not last_unfixed["read"] or last_unfixed["_i"] == len(steps) - 1):
        terminal = dict(last_unfixed)
        terminal["terminal"] = True
        terminal["signature"] = sha(raw.get("env"), "terminal", terminal["key"], terminal["error"]["code"],
                                    terminal["error"]["class"], shape(terminal["args"]))
    return list(out.values()), terminal


def _public_pitfall(p: dict[str, Any]) -> dict[str, Any]:
    fix = None
    if p["fix"] is not None:
        fix = {k: v for k, v in p["fix"].items() if not k.startswith("_")}
    return {"key": p["key"], "args": p["args"], "error": p["error"], "fix": fix, "signature": p["signature"],
            **({"terminal": True} if p.get("terminal") else {})}


def _slot_table(sl: Slotter, names: list[str], index_of: dict[int, int]) -> dict[str, Any]:
    out = {}
    for n in names:
        d = dict(sl.defs[n])
        src = d["from"]
        if isinstance(src, dict):
            d["from"] = ({**src, "step": index_of[src["step"]]} if src["step"] in index_of else "earlier")
        if "mentions" in d:
            d["mentions"] = [m for m in d["mentions"] if m in names] or None
            if d["mentions"] is None:
                del d["mentions"]
                if d["from"] == "composed":
                    d["from"] = "agent"
        out[n] = d
    return out


def _closure_names(sl: Slotter, names: list[str]) -> list[str]:
    out = list(names)
    for n in out:
        for m in sl.defs[n].get("mentions", []):
            if m not in out:
                out.append(m)
    return out


_CONTENT_KINDS = (("sheet values", ("sheets", "spreadsheets", "values", "worksheets", "airtable")),
                  ("mail", ("gmail", "mail", "outlook", "threads", "inbox")),
                  ("messages", ("slack", "chat", "conversations", "channels", "comments", "sms", "teams", "discord")),
                  ("document", ("docs", "documents", "drive", "files", "pages", "notion", "confluence", "wiki",
                                "notes", "articles")),
                  ("record text", ("query", "sobjects", "records", "objects", "search")))


def _text_fields(st: dict[str, Any], sl: Slotter) -> tuple[bool, list[str]]:
    """Is the observation text-bearing, and which fields hold the text (schema paths only)?"""
    ok, d = _json(st["obs"])
    if not ok:
        return len(st["obs"].split()) >= 8, []
    fields: list[str] = []
    for v, path in obs_values(st["obs"], sl.schema_ok, sl.named, route_vocab(st["key"], sl.instruction)).items():
        if len(v) >= 60 and len(v.split()) >= 8 and path not in fields and "<key>" not in path:
            fields.append(path)
    table = False

    def walk(x: Any) -> None:
        nonlocal table
        if isinstance(x, dict):
            for k, v in x.items():
                if k == "values" and isinstance(v, list) and len(v) >= 2 and all(isinstance(r, list) for r in v) \
                        and any(isinstance(c, str) and c for r in v for c in r):
                    table = True
                walk(v)
        elif isinstance(x, list):
            for v in x[:50]:
                walk(v)
    walk(d)
    if table and "values[][]" not in fields:
        fields.insert(0, "values[][]")
    return bool(fields), fields[:3]


def _consulted(steps: list[dict[str, Any]], params: list[dict[str, Any]], sl: Slotter,
               needed: set[int]) -> tuple[list[dict[str, Any]], int]:
    first_write = next((s["i"] for s in steps if s["ok"] and not s["read"]), len(steps))
    out: list[dict[str, Any]] = []
    for s in steps[:first_write]:
        if not (s["ok"] and s["read"]) or s["key"] in DOC_KEYS:
            continue
        bearing, fields = _text_fields(s, sl)
        if not bearing:
            continue
        words = set(words_of(s["gkey"]))
        kind = next((k for k, ws in _CONTENT_KINDS if words & set(ws)), "text")
        sh = shape(params[s["i"]])
        rec: dict[str, Any] = {"key": s["gkey"], "args": [x[0] for x in sh], "content": kind, "fields": fields,
                               "repeat": 1, "in_pattern": s["i"] in needed}
        q = next((json.loads(x[1][2:]) for x in sh if x[1].startswith("C:") and isinstance(json.loads(x[1][2:]), str)
                  and _QUERY.match(json.loads(x[1][2:]))), None)
        if q:
            rec["query"] = re.sub(r"<[a-z]+_\d+>|<S>", lambda m: "<" + m.group(0)[1:-1].split("_")[0].lower() + ">"
                                  if m.group(0) != "<S>" else "<value>", q)[:240]
        if out and all(out[-1][k] == rec[k] for k in ("key", "args", "content")):
            out[-1]["repeat"] += 1
            out[-1]["in_pattern"] = out[-1]["in_pattern"] or rec["in_pattern"]
            for f in fields:
                if f not in out[-1]["fields"] and len(out[-1]["fields"]) < 3:
                    out[-1]["fields"].append(f)
        else:
            out.append(rec)
    return out[:MAX_CONSULTED], max(0, len(out) - MAX_CONSULTED)


def _task_keys(raw: dict[str, Any], sl: Slotter) -> list[str]:
    """Masked keywords of the instruction; the words of short concrete values (what became a slot) are left out."""
    return task_keys(raw.get("instruction") or "", [v for v in sl.concrete.values() if len(v.split()) <= 3])


def _positive(raw: dict[str, Any], base: dict[str, Any], steps: list[dict[str, Any]], params: list[dict[str, Any]],
              sl: Slotter, pitfalls: list[dict[str, Any]], stats: dict[str, Any]) -> dict[str, Any]:
    writes = [s["i"] for s in steps if s["ok"] and not s["read"]]
    read_only = not writes
    needed = set(writes) if writes else {s["i"] for s in steps if s["ok"] and s["key"] not in DOC_KEYS}
    if not needed:
        needed = {s["i"] for s in steps if s["ok"]}
    frontier = list(needed)
    while frontier:  # backward value-flow closure
        i = frontier.pop()
        for n in _closure_names(sl, sl.slots(params[i])):
            src = sl.defs[n]["from"]
            if isinstance(src, dict) and src["step"] not in needed:
                needed.add(src["step"])
                frontier.append(src["step"])
    yields: dict[int, list[str]] = {}
    for n, d in sl.defs.items():
        if isinstance(d["from"], dict):
            yields.setdefault(d["from"]["step"], []).append(n)
    used = set()
    for i in needed:
        used.update(_closure_names(sl, sl.slots(params[i])))
    pat = []
    for i in sorted(needed):
        s = steps[i]
        pat.append({"key": s["gkey"], "role": "read" if s["read"] else "write", "args": params[i], "repeat": 1,
                    "returns": top_keys(s["obs"], schema_ok=sl.schema_ok, named=sl.named,
                                        vocab=route_vocab(s["key"], sl.instruction)),
                    "yields": [n for n in yields.get(i, []) if n in used],
                    "_shape": shape(params[i]), "_ids": [s["id"]], "_src": [i]})
    pat = _collapse_steps(pat)
    truncated = max(0, len(pat) - MAX_PATTERN_STEPS)
    pat = pat[:MAX_PATTERN_STEPS]
    index_of = {src: n for n, p in enumerate(pat) for src in p["_src"]}
    names = [n for n in sl.defs if n in {x for p in pat for x in _closure_names(sl, sl.slots(p["args"]))}]
    sig_seq = collapse_blocks([[p["key"], p["_shape"]] for p in pat if p["role"] == "write"] if not read_only
                              else list(dict.fromkeys(p["key"] for p in pat)))
    signature = sha(base["env"], "positive", "read_only" if read_only else "writes", sig_seq)
    noise = Counter(s["gkey"] for s in steps if s["i"] not in needed and s["ok"])
    services = list(dict.fromkeys(x for x in (service_of(p["key"]) for p in pat) if x))
    entities = list(dict.fromkeys(x for x in (entity_of(p["key"]) for p in pat) if x))
    consulted, cut = _consulted(steps, params, sl, needed)
    tids = [x for p in pat for x in p["_ids"]]
    wkeys = [p["key"] for p in pat if p["role"] == "write"]
    rkeys = [p["key"] for p in pat if p["role"] == "read"] + [c["key"] for c in consulted]
    vocab = [p["key"] for p in pat] + [a for p in pat for a in arg_names(p["args"])]
    src = _source(raw, tids)
    src["pitfalls"] = [p["signature"] for p in pitfalls]
    return {**base, "polarity": "positive", "signature": signature, "read_only": read_only,
            "goal": goal_of(raw.get("instruction") or "", wkeys, list(dict.fromkeys(rkeys)), services, vocab),
            "task_keys": _task_keys(raw, sl),
            "services": services, "entities": entities,
            "pattern": [{k: v for k, v in p.items() if not k.startswith("_")} for p in pat],
            "pattern_truncated": truncated,
            "slots": _slot_table(sl, names, index_of),
            "consulted": consulted, "consulted_truncated": cut,
            "exploration": {"steps": sum(noise.values()), "keys": dict(sorted(noise.items())),
                            "failed_steps": stats["errors"]},
            "consequences": {"score": stats["score"], "success": bool((raw.get("feedback") or {}).get("success")),
                             "stopped": raw.get("stopped"), "writes": len(writes), "actions": stats["steps"]},
            "pitfalls": [_public_pitfall(p) for p in pitfalls][:8],
            "sources": [src], "support": 1}


def _negative(raw: dict[str, Any], base: dict[str, Any], p: dict[str, Any], sl: Slotter,
              stats: dict[str, Any]) -> dict[str, Any]:
    pub = _public_pitfall(p)
    pat = [{"key": p["key"], "role": "fails", "args": p["args"], "repeat": 1, "returns": [], "yields": []}]
    tids = [p["_id"]]
    if p["fix"] is not None:
        pat.append({"key": p["fix"]["key"], "role": "works", "args": p["fix"]["args"], "repeat": 1, "returns": [],
                    "yields": []})
        tids.append(p["fix"]["_id"])
    names = [n for n in sl.defs if n in {x for q in pat for x in _closure_names(sl, sl.slots(q["args"]))}]
    services = list(dict.fromkeys(x for x in (service_of(q["key"]) for q in pat) if x))
    entities = list(dict.fromkeys(x for x in (entity_of(q["key"]) for q in pat) if x))
    src = _source(raw, tids)
    src["pitfalls"] = [p["signature"]]
    return {**base, "polarity": "negative", "signature": p["signature"],
            "cause": "terminal_failure" if p.get("terminal") else "error_fix", "read_only": False,
            "goal": goal_of("", [p["key"]], [], services, []),
            "task_keys": _task_keys(raw, sl),
            "services": services, "entities": entities, "pattern": pat, "pattern_truncated": 0,
            "slots": _slot_table(sl, names, {}),
            "consulted": [], "consulted_truncated": 0,
            "exploration": {"steps": 0, "keys": {}, "failed_steps": stats["errors"]},
            "consequences": {"score": stats["score"], "success": False, "stopped": raw.get("stopped"),
                             "writes": stats["writes"], "actions": stats["steps"]},
            "pitfalls": [pub], "sources": [src], "support": 1}


def reusable_part(payload: dict[str, Any]) -> dict[str, Any]:
    """The payload without provenance: everything a later task may be shown (identifier-leak checks cover it).
    (``task_keys`` -- hashes used for matching, never rendered -- stay in it; the checks skip that field.)"""
    return {k: v for k, v in payload.items() if k not in ("sources", "contrast", "enrichment_source",
                                                           "decision_evidence")}
