"""What an entry's TEXT states, read by a deterministic parser (no model): the outcome polarity, the status codes
and numbers it names, and which predicates it negates. Used for three decisions, all of them vetoes:

* ``agreement(text, claim)``   may a machine-checkable claim stand for this text? (``agree`` / ``undetermined`` /
  ``mismatch``). A derived claim -- the outcome class read off the cited observations -- supports an entry only
  when the text states that outcome (``agree``).
* ``polarity_differs(a, b)``   two wordings must never be merged when one negates what the other states.
* ``opposed(a, b)``            two wordings state the opposite of each other (a contradiction candidate).

Rules (complete; anything not listed here is not read):

Tokens: lower-cased ``[a-z0-9]+`` runs joined by ``: _ . / -`` (so ``err:403`` and ``get_shop/orders`` are one
token each); ``n't`` is read as `` not``, ``can't`` / ``can not`` as ``cannot``.

Outcome polarity. A token is a NEGATIVE marker when its stem is in ``NEG`` (fail, error, reject, deny, refuse,
timeout, cannot, unable, unavailable, unconnected, disconnected, unauthorized, forbidden, blocked, unsupported,
invalid, broken, crash), when it starts with ``err:`` / ``error:``, or when it is a status code 400-599 in a status
position (directly after: with, status, code, http, error, err, answer*, return*, respond*). It is a POSITIVE
marker when its stem is in ``POS`` (ok, success, succeed, work, return, connected, available, respond, accept,
allowed, enabled, supported, valid) or a status code 200-299 in a status position. A negator (not, never, no, without, none, neither, nor) within the two tokens before a marker -- skipping
be / been / being / a / an / the / to / ever / yet / any -- flips it ("does not return" is negative, "never fails"
and "no error" are positive). A verb directly followed by a 400-599 status code does not count as positive
("returns 401"). The polarity of a text is the SET of marker polarities: {}, {pos}, {neg} or {pos, neg}.

Literals: the numbers in the text (identifiers and action keys removed), and its status codes.

Negated predicates: the stem of the first content token after each negator (same skip list), and the base of an
antonym word (unconnected / disconnected -> connect, unavailable -> avail, unsupported -> support, disabled ->
enabl, invalid -> valid, unauthorized -> authoriz, fails -> succeed|work). Asserted predicates: the stems of the
words that are not under a negator. Two texts are OPPOSED on a predicate when one only negates it and the other
only asserts it (a text that states both sides takes no stance), or when both state an outcome polarity and the
two sets are disjoint -- and they share at least half of the content words of the shorter one (and two).

Agreement of a claim (action key -> outcome class) with a text, first rule that applies:
  1. the outcome's literal (the part after ``value:`` / ``err:``) is a token of the text          -> agree
  2. the outcome is ``value:<number>`` and the text names numbers, none of them that one          -> mismatch
  3. the outcome is ``err:<status code>`` and the text names status codes, none of them that one  -> mismatch
  4. the text's polarity set contains the outcome's class (``err...`` negative, else positive)    -> agree
  5. the text's polarity set is not empty (so it states only the other class)                     -> mismatch
  6. otherwise (the text states no outcome)                                                       -> undetermined

What this does NOT read: who does what to whom, quantities other than literal equality, conditions ("unless",
"only when" -- recorded in ``conditional`` but not interpreted), tense, or anything that needs world knowledge.
"""
from __future__ import annotations

import dataclasses
import re
from difflib import SequenceMatcher
from functools import lru_cache

from swm2.knowledge.retrieval import STOPWORDS, stem

_TOKEN = re.compile(r"[a-z0-9]+(?:[:_./-][a-z0-9]+)*")
_NUM = re.compile(r"^\d+(?:\.\d+)?$")
NEGATORS = frozenset({"not", "never", "no", "without", "none", "neither", "nor"})
_SKIP = frozenset({"be", "been", "being", "a", "an", "the", "to", "ever", "yet", "any", "do", "does", "did", "is", "are",
                   "was", "were", "it", "always"})
NEG = frozenset({"fail", "failure", "error", "err", "reject", "deny", "deni", "denied", "refuse", "refus", "timeout",
                 "cannot", "unable", "unavailable", "unconnected", "disconnected", "unauthorized", "forbidden",
                 "blocked", "block", "unsupported", "invalid", "broken", "crash"})
POS = frozenset({"ok", "success", "successful", "successfully", "succeed", "work", "return", "connected", "connect",
                 "available", "respond", "accept", "allowed", "allow", "enabled", "enabl", "supported", "valid"})
_STATUS_LEAD = frozenset({"with", "status", "code", "http", "error", "err", "answer", "return", "respond"})
_ANTONYM = {"unconnected": "connect", "disconnected": "connect", "unavailable": "avail", "unsupported": "support",
            "disabled": "enabl", "invalid": "valid", "unauthorized": "authoriz", "unable": "abl"}
_ANTONYM_BASE = {"connect": "connect", "connected": "connect", "available": "avail", "supported": "support",
                 "enabled": "enabl", "valid": "valid", "authorized": "authoriz", "able": "abl"}
_FAIL, _SUCCEED = frozenset({"fail", "failure"}), frozenset({"succeed", "work", "success"})
CONDITIONALS = frozenset({"unless", "except", "only", "if", "when"})
# words that never change what a statement says in a fixed scope: articles and deictic fillers
FILLERS = frozenset({"a", "an", "the", "here", "currently", "also", "just"})


def tokens(text: str) -> list[str]:
    s = str(text).lower().replace("can't", "cannot").replace("can not", "cannot").replace("n't", " not")
    return _TOKEN.findall(s)


def _is_identifier(tok: str) -> bool:
    """An action key or path (``get_shop/orders``, ``shop/eu``): never read as a word or a number."""
    return "/" in tok or ("_" in tok and not tok.startswith(("err", "error")))


def _st(tok: str) -> str:
    return stem(tok)


@dataclasses.dataclass(frozen=True)
class TextClaim:
    polarity: frozenset[str]  # subset of {"pos", "neg"}
    numbers: frozenset[str]
    codes: frozenset[str]  # status codes named in a status position
    negated: frozenset[str]  # stems of negated predicates
    asserted: frozenset[str]  # stems of word tokens that are not under a negator (antonym forms excluded)
    words: frozenset[str]  # stems of all word tokens (identifiers excluded)
    literals: frozenset[str]  # every raw token and every part of a compound token
    norm: tuple[str, ...]  # normalised token sequence (fillers dropped, stems)
    conditional: bool

    def as_dict(self) -> dict:
        return {"polarity": sorted(self.polarity), "numbers": sorted(self.numbers), "codes": sorted(self.codes),
                "negated": sorted(self.negated), "conditional": self.conditional}


@lru_cache(maxsize=20000)
def read(text: str) -> TextClaim:
    toks = tokens(text)
    pol: set[str] = set()
    numbers, codes, negated, words, lits, asserted = set(), set(), set(), set(), set(), set()
    norm: list[str] = []
    cond = False

    def negator_before(i: int) -> bool:
        seen = 0
        j = i - 1
        while j >= 0 and seen < 2:
            if toks[j] in NEGATORS:
                return True
            if toks[j] not in _SKIP:
                seen += 1
            j -= 1
        return False

    for i, tok in enumerate(toks):
        lits.add(tok)
        lits.update(p for p in re.split(r"[:_./-]", tok) if p)
        if tok not in FILLERS:
            norm.append(tok if _is_identifier(tok) or _NUM.match(tok) else _st(tok))
        if _is_identifier(tok):
            continue
        if tok in CONDITIONALS:
            cond = True
        if tok.startswith(("err:", "error:")):
            pol.add("pos" if negator_before(i) else "neg")
            code = tok.split(":", 1)[1]
            if _NUM.match(code):
                codes.add(code)
            continue
        if _NUM.match(tok):
            lead = _st(toks[i - 1]) if i else ""
            n = float(tok)
            if tok.isdigit() and len(tok) == 3 and i and (toks[i - 1] in _STATUS_LEAD or lead in _STATUS_LEAD):
                if 400 <= n <= 599:
                    codes.add(tok)
                    pol.add("neg")
                    continue
                if 200 <= n <= 299:
                    codes.add(tok)
                    pol.add("pos")
                    continue
            numbers.add(format(n, "g"))
            continue
        s = _st(tok)
        words.add(s)
        if tok in NEGATORS:
            j = i + 1
            while j < len(toks) and (toks[j] in _SKIP or toks[j] in NEGATORS):
                j += 1
            if j < len(toks) and not _NUM.match(toks[j]) and not _is_identifier(toks[j]):
                negated.add(_ANTONYM_BASE.get(toks[j], _st(toks[j])))
            continue
        if tok in _ANTONYM:
            negated.add(_ANTONYM[tok])
        elif not negator_before(i):
            asserted.add(_ANTONYM_BASE.get(tok, s))
        if s in _FAIL:
            negated.update(() if negator_before(i) else ("succeed",))
        neg_m, pos_m = (tok in NEG or s in NEG), (tok in POS or s in POS)
        if pos_m and not neg_m:
            nxt = toks[i + 1] if i + 1 < len(toks) else ""
            if nxt.isdigit() and len(nxt) == 3 and 400 <= int(nxt) <= 599:
                continue  # "returns 401": the status code speaks
        if neg_m or pos_m:
            flip = negator_before(i)
            pol.add(("pos" if flip else "neg") if neg_m else ("neg" if flip else "pos"))
    return TextClaim(frozenset(pol), frozenset(numbers), frozenset(codes), frozenset(negated), frozenset(asserted),
                     frozenset(words),
                     frozenset(lits), tuple(norm), cond)


def outcome_class(outcome: str) -> str:
    return "neg" if str(outcome).lower().startswith("err") else "pos"


def agreement(text: str, outcome: str) -> str:
    """``agree`` | ``undetermined`` | ``mismatch`` (module docstring, rules 1-6)."""
    tc = read(text)
    out = str(outcome).lower()
    lit = out.split(":", 1)[1] if ":" in out else ""
    if lit and (lit in tc.literals or (_NUM.match(lit) and format(float(lit), "g") in tc.numbers | tc.codes)):
        return "agree"
    if out.startswith("value:") and _NUM.match(lit) and tc.numbers:
        return "mismatch"
    if out.startswith("err") and lit.isdigit() and len(lit) == 3 and tc.codes:
        return "mismatch"
    if outcome_class(out) in tc.polarity:
        return "agree"
    if tc.polarity:
        return "mismatch"
    return "undetermined"


def _stance_opposed(a: TextClaim, b: TextClaim) -> bool:
    """One text ONLY negates a predicate that the other ONLY asserts. A text that states both sides ("works when
    supported; an unsupported field fails") takes no stance on that predicate."""
    for x, y in ((a, b), (b, a)):
        for s in x.negated - y.negated - x.asserted:
            if s in y.asserted or (s == "succeed" and y.asserted & _SUCCEED and not y.asserted & _FAIL):
                return True
    return False


def polarity_differs(a: str, b: str) -> str:
    """Why two wordings do not state the same thing as far as polarity goes ('' when nothing says so): different
    negated predicates, or outcome polarities that are both stated and not equal."""
    ta, tb = read(a), read(b)
    if ta.negated != tb.negated:
        return f"negation differs: {sorted(ta.negated ^ tb.negated)[:3]}"
    if ta.polarity and tb.polarity and ta.polarity != tb.polarity:
        return f"outcome polarity differs: {sorted(ta.polarity)} vs {sorted(tb.polarity)}"
    return ""


def values_differ(a: str, b: str) -> bool:
    ta, tb = read(a), read(b)
    return ta.numbers != tb.numbers or ta.codes != tb.codes


def text_ratio(a: str, b: str) -> float:
    """Similarity of the normalised token sequences (1.0: identical after normalisation). Order matters: a swapped
    subject and object lowers it."""
    na, nb = read(a).norm, read(b).norm
    if na == nb:
        return 1.0
    return round(SequenceMatcher(None, na, nb, autojunk=False).ratio(), 4)


def content(tc: TextClaim) -> frozenset[str]:
    return frozenset(w for w in tc.words if len(w) >= 3 and w not in NEGATORS and w not in _SKIP and w not in STOPWORDS)


def opposed(a: str, b: str, min_overlap: float = 0.5) -> bool:
    """One wording negates a predicate the other states (or they state opposite outcome polarities), and they are
    about the same things: at least ``min_overlap`` of the content words of the shorter one occur in the other."""
    ta, tb = read(a), read(b)
    ca, cb = content(ta), content(tb)
    if not ca or not cb or len(ca & cb) < min_overlap * min(len(ca), len(cb)) or len(ca & cb) < 2:
        return False
    if _stance_opposed(ta, tb):
        return True
    return bool(ta.polarity and tb.polarity and not (ta.polarity & tb.polarity))
