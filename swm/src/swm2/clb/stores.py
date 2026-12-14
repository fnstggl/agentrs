"""The persistent state of the Continual Learning Bench adapter: small, token-bounded stores in one JSON file.

  * ``map``       -- structure of the environment, one entry per entity (written by the learner);
  * ``knowledge`` -- DURABLE facts about the environment: conventions, formats, pitfalls (written by the learner);
  * ``notes``     -- a short scratch list of notes about single requests ("this kind of request failed with that
                     approach"), oldest evicted first; they never compete with durable facts for room;
  * ``skills``    -- reusable PIECES of actions, mined mechanically (``add_verified``): a run of tokens that occurs
                     in the executed, error-free actions of at least ``MIN_USES`` different requests whose feedback
                     was positive. No model writes a skill. One test (the piece's tokens occur contiguously in an
                     action) admits a piece and counts its later applications.

Every entry carries ``t``, the stream position it was last written / verified at. An entry can be ``stale``: the
environment was observed to change after it was written (``mark_changed``) and it has not been re-observed since.
``render`` is the text the executor gets before each request. Nothing here knows any particular benchmark task.
"""
from __future__ import annotations

import json
import re
import shutil
import zlib
from pathlib import Path
from typing import Any

from swm2.knowledge.schema import approx_tokens

KINDS = ("map", "knowledge", "checks", "open", "notes", "skills", "code")
HEAD = {"map": "MAP -- structure of the environment (one entry per entity)",
        "knowledge": "KNOWLEDGE -- durable facts: conventions, formats, pitfalls",
        "checks": "CHECKS -- properties of specific entities that every action using them must respect",
        "open": "OPEN QUESTIONS -- not known yet about this environment (settle one when a request touches it and "
                "one cheap action would do it)",
        "notes": "RECENT NOTES -- about single earlier requests (newest last; not established facts)",
        "skills": "VERIFIED PIECES -- text that occurred in the actions of several earlier requests whose results "
                  "were confirmed; reuse a piece as written where it fits",
        "code": "CODE SKILLS -- files you wrote in the persistent workspace that ran and preceded a good outcome "
                "(they are still there): call or extend them instead of writing the same code again"}
_ERR = re.compile(r"\b(ERROR|Traceback|Exception)\b|<returncode>\s*-?[1-9]|\bexit (?:code|status) [1-9]")
# an error that says something about STRUCTURE: a named thing is not there / not known. A time-out, a refused
# statement or a syntax error says nothing about whether the environment changed.
_STRUCT = re.compile(r"no such|not found|unknown (?:column|table|field|key|name|attribute|option|command)|"
                     r"does(?: not|n't) exist|undefined|unrecogni[sz]ed|has no (?:column|attribute|field|member|key)|"
                     r"\b(?:KeyError|NameError|AttributeError|FileNotFoundError|ModuleNotFoundError|ImportError)\b|"
                     r"invalid (?:column|identifier|field|key)|missing (?:column|field|key|file)|not in index", re.I)
_NEG = re.compile(r"\b(incorrect|wrong|fail(ed|ure)?|timed out|time[- ]?out|exceeded|rejected|invalid|error)\b", re.I)
_POS = re.compile(r"\b(correct|success(ful(ly)?)?|passed|accepted|right|well done)\b", re.I)
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|'[^']*'|\"[^\"]*\"|\S")
KEY_CHARS = 80
MIN_USES = 2        # a piece is admitted only with this many verified requests containing it
PIECE_MIN_TOKENS = 8
PIECE_MIN_CHARS = 28
PIECE_MAX_TOKENS = 60
NOTES_MAX = 8
OPEN_MAX = 6        # open questions kept (the oldest goes first)
OPEN_CHARS = 260
OBS_KEEP = 80       # numeric observations kept per property of a MAP entity (evidence switch)
NOTE_CHARS = 320
SOFT = 1.5          # a durable write may overflow its budget up to this factor; compaction follows the session
_OPEN, _CLOSE = set("(,"), set("),;")


def norm_action(a: Any) -> str:
    """An action as comparable text: JSON with sorted keys, whitespace runs in strings collapsed, trailing ';' cut."""
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            return " ".join(a.split()).rstrip("; ")
    if isinstance(a, dict):
        return json.dumps({str(k): " ".join(str(v).split()).rstrip("; ") for k, v in sorted(a.items())},
                          ensure_ascii=False)
    return " ".join(str(a).split())


def looks_like_error(obs: str) -> bool:
    return bool(_ERR.search(str(obs)[:400]))


def structural_error(obs: str) -> bool:
    return looks_like_error(obs) and bool(_STRUCT.search(str(obs)[:1500]))


def verdict(feedback: str) -> bool | None:
    """True / False when the final feedback of a request reads as confirmed / rejected, None when it says neither."""
    head = str(feedback)[:300]
    if _NEG.search(head):
        return False
    return True if _POS.search(head) else None


def tokens_of(a: Any) -> list[str]:
    """The tokens of an action's longest string field (identifiers, numbers, quoted strings, punctuation), lower
    case; white space carries no information."""
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except ValueError:
            pass
    text = max((str(v) for v in a.values()), key=len, default="") if isinstance(a, dict) else str(a)
    return [t.lower() for t in _TOKEN.findall(text)]


def _find(piece: list[str], seq: list[str]) -> bool:
    n = len(piece)
    return any(seq[i:i + n] == piece for i in range(len(seq) - n + 1)) if n else False


def applies(piece: list[str] | str, action: Any) -> bool:
    """The piece's tokens occur contiguously in the action."""
    p = [t.lower() for t in _TOKEN.findall(piece)] if isinstance(piece, str) else list(piece)
    return _find(p, tokens_of(action))


def _trim(run: list[str]) -> list[str]:
    while run and run[0] in _CLOSE:
        run = run[1:]
    while run and run[-1] in _OPEN:
        run = run[:-1]
    return run[:PIECE_MAX_TOKENS]


def _ok_piece(run: list[str]) -> bool:
    return (len(run) >= PIECE_MIN_TOKENS and sum(len(t) for t in run) >= PIECE_MIN_CHARS
            and sum(1 for t in run if t[0].isalpha() or t[0] == "_") >= 3)


def common_runs(a: list[str], b: list[str]) -> list[list[str]]:
    """Maximal common contiguous token runs of two sequences (longest first, non-overlapping in ``a``)."""
    best: list[tuple[int, int]] = []          # (length, end index in a)
    prev = [0] * (len(b) + 1)
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] >= PIECE_MIN_TOKENS and (i == len(a) or j == len(b) or a[i] != b[j]):
                    best.append((cur[j], i))
        prev = cur
    out, used = [], [False] * len(a)
    for n, end in sorted(set(best), reverse=True):
        if any(used[end - n:end]):
            continue
        run = _trim(a[end - n:end])
        if _ok_piece(run):
            out.append(run)
            for k in range(end - n, end):
                used[k] = True
    return out


def render_piece(run: list[str]) -> str:
    s = " ".join(run)
    for a, b in ((" ,", ","), ("( ", "("), (" )", ")"), (" . ", "."), (" ;", ";")):
        s = s.replace(a, b)
    return s


class Stores:
    def __init__(self, root: Path, budgets: dict[str, int]) -> None:
        self.root = Path(root)
        self.arch: set[str] = set()     # architecture switches (swm2.clb.system: ``arch``); empty = the round-6 system
        self.budgets = {"notes": NOTES_MAX * (NOTE_CHARS // 4 + 12), "code": 1500, "checks": 900, "open": OPEN_MAX * (OPEN_CHARS // 4 + 12),
                        **{k: int(v) for k, v in budgets.items()}}
        self.state: dict[str, Any] = self._empty()
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {"format": "swm3.clb/3", "t": 0, "n_blocks": 0, "map": {}, "knowledge": {}, "checks": {}, "open": {}, "notes": {}, "skills": {},
                "code": {}, "files": {}, "outcomes": [],
                "episodes": [], "pending": [], "verified": [], "change": None, "changes": [], "retired_skills": [],
                "n_pieces": 0, "verdicts": 0, "sched": {"interval": 1}, "effort": [], "touched": {}, "recent": [], "shell": False,
                "assembler": {"versions": [], "active": None}, "presenter": {}, "final_fields": [],
                "sem": {"defs": {}, "traps": {}, "tests": [], "holds": [], "events": [], "probes": 0, "epoch": 0,
                        "changed_t": 0}}

    # ------------------------------------------------------------------ persistence
    def save(self) -> None:
        tmp = self.root / "state.json.tmp"
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1))
        tmp.replace(self.root / "state.json")

    def wipe(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state = self._empty()

    # ------------------------------------------------------------------ size
    def line(self, kind: str, key: str, e: dict[str, Any]) -> str:
        stale = " STALE (from before the environment changed; not re-observed: re-check before use)" if e.get("stale") else ""
        if kind == "skills":
            return f"- {key} [{e['uses']} requests]{stale}: {e['text']}"
        if kind == "code":
            from .codeskills import line as code_line
            return code_line(key, e)
        if kind == "notes":
            return f"- [t={e['t']}] {e['text']}{self.record_suffix(kind, e)}"
        if kind == "checks":
            return f"- {key} [t={e['t']}]{stale} (applies to: {', '.join(e.get('entities', []))}): {e['text']}"
        return f"- {key} [t={e['t']}{self.support(kind, e)}]{stale}: {e['text']}{self.evidence(kind, e)}{self.record_suffix(kind, e)}"

    # ------------------------------------------------------------------ accumulated observations of a MAP entity
    def observe(self, entity: str, sightings: str, t_now: int) -> tuple[bool, str]:
        """Record occurrences of a MAP entity: ``sightings`` = "t=12: center=45.1, width=12.9; t=14: center=45.5".
        The system keeps the numbers; ``evidence`` renders counts and statistics with the entry."""
        key = " ".join(str(entity or "").split())[:KEY_CHARS]
        e = self.state["map"].get(key)
        if e is None:
            return False, f"no MAP entry {key!r}: create it with map_set first; entries: {sorted(self.state['map'])[:40]}"
        ob = e.setdefault("obs", {"ts": [], "props": {}})
        added = 0
        for part in re.split(r"[;\n]+", str(sightings)):
            m = re.search(r"\bt\s*=\s*(\d+)", part)
            if not m:
                continue
            t = int(m.group(1))
            vals = re.findall(r"([A-Za-z_][A-Za-z0-9_ ]{0,30}?)\s*=\s*(-?\d+(?:\.\d+)?)", part[m.end():])
            if t in ob["ts"]:
                continue                     # an occurrence is counted once
            ob["ts"] = sorted(ob["ts"] + [t])[-OBS_KEEP:]
            ob["n"] = int(ob.get("n", 0)) + 1
            ob.setdefault("first", t)
            ob["first"] = min(ob["first"], t)
            for name, v in vals:
                ob["props"].setdefault(name.strip().lower(), []).append(float(v))
            for name in ob["props"]:
                del ob["props"][name][:-OBS_KEEP]
            added += 1
        if not added:
            return False, 'nothing recorded: write sightings as "t=<stream position>: name=number, name=number; t=..." (an occurrence already recorded for that t is not counted twice)'
        return True, f"recorded {added} occurrence(s); {key}:{self.evidence('map', e, t_now)}"

    def evidence(self, kind: str, e: dict[str, Any], t_now: int | None = None) -> str:
        ob = e.get("obs") if kind == "map" else None
        if not ob or not ob.get("n"):
            return ""
        if getattr(self, "table_shown", False) and t_now is None:   # the presenter's table carries it for this request
            return " || (evidence: see the EVIDENCE TABLE)"
        t_now = max(int(t_now or 0), len(self.state["episodes"]) + len(self.state["pending"]), ob["ts"][-1])
        f = lambda x: f"{x:.2f}".rstrip("0").rstrip(".")  # noqa: E731
        parts = [f"seen in {ob['n']} of the {t_now - ob['first'] + 1} requests t={ob['first']}..{t_now} (last t={ob['ts'][-1]})"]
        for name, v in ob["props"].items():
            w = sorted(v)
            med = w[len(w) // 2] if len(w) % 2 else (w[len(w) // 2 - 1] + w[len(w) // 2]) / 2
            parts.append(f"{name}: median {f(med)}, mean {f(sum(w) / len(w))}, range {f(w[0])}..{f(w[-1])} (n={len(w)})")
        return " || EVIDENCE (kept by the system): " + "; ".join(parts) + self.support_label(ob, t_now)

    # ------------------------------------------------------------------ system record against learner prose
    def rates(self, t_now: int | None = None) -> tuple[dict[str, tuple[int, int]], float | None]:
        """entity -> (occurrences, requests since first seen), and the typical rate here: the median rate of the
        entities seen three times or more (None while fewer than three such entities exist)."""
        t_now = max(int(t_now or 0), len(self.state["episodes"]) + len(self.state["pending"]))
        out, rec = {}, []
        for k, e in self.state["map"].items():
            o = e.get("obs")
            if o and o.get("n"):
                opp = max(1, max(t_now, o["ts"][-1]) - o["first"] + 1)
                out[k] = (o["n"], opp)
                if o["n"] >= 3:
                    rec.append(o["n"] / opp)
        rec.sort()
        return out, (rec[len(rec) // 2] if len(rec) >= 3 else None)

    def is_low(self, n: int, opp: int, typical: float | None) -> bool:
        return typical is not None and opp >= 5 and n / opp < typical / 5

    def mentions(self, text: str) -> list[str]:
        """The MAP entities with recorded evidence that a text talks about: by name, or by a number that falls inside
        the recorded range of a property of exactly ONE entity (a value that identifies it)."""
        found = []
        nums = [float(x) for x in re.findall(r"(?<![A-Za-z0-9_.])-?\d+(?:\.\d+)?", text)][:120]
        ranges = {k: [(min(v), max(v)) for v in e["obs"]["props"].values() if v]
                  for k, e in self.state["map"].items() if e.get("obs") and e["obs"].get("n")}
        for k in ranges:
            if re.search(r"(?<![A-Za-z0-9_])" + re.escape(k) + r"(?![A-Za-z0-9_])", text):
                found.append(k)
        for x in nums:
            hit = [k for k, rs in ranges.items() if any(lo - 1e-9 <= x <= hi + 1e-9 for lo, hi in rs)]
            if len(hit) == 1 and hit[0] not in found:
                found.append(hit[0])
        return found

    def record_suffix(self, kind: str, e: dict[str, Any]) -> str:
        """Authority switch: the system's counts for the things a KNOWLEDGE entry or note mentions, recomputed at
        every rendering."""
        if "authority" not in self.arch or kind not in ("knowledge", "notes"):
            return ""
        rates, typical = self.rates()
        ks = [k for k in self.mentions(e.get("text", "")) if k in rates][:14]
        if not ks:
            return ""
        return " [system record: " + ", ".join(
            f"{k} seen {rates[k][0]} of {rates[k][1]}" + (" LOW" if self.is_low(*rates[k], typical) else "") for k in ks) + "]"

    def support_label(self, ob: dict[str, Any], t_now: int) -> str:
        """Guard switch: how this thing's rate of occurrence compares with the things that recur here. Computed
        from the data alone (the median rate of the entities seen three times or more); information, not a decision."""
        if "guard" not in self.arch:
            return ""
        rates = []
        for e in self.state["map"].values():
            o = e.get("obs")
            if o and o.get("n", 0) >= 3:
                rates.append(o["n"] / max(1, t_now - o["first"] + 1))
        opp = t_now - ob["first"] + 1
        if len(rates) < 3 or opp < 5:
            return ""
        rates.sort()
        typical = rates[len(rates) // 2]
        if ob["n"] / opp < typical / 5:
            return (f" -- SUPPORT: far below what recurs here (the things seen repeatedly appear about once in "
                    f"{max(1, round(1 / typical))} requests; this one {ob['n']} time(s) in {opp}): by the record more "
                    "likely a one-off than a persistent thing, whatever a KNOWLEDGE entry says")
        return ""

    def support(self, kind: str, e: dict[str, Any]) -> str:
        """How well a KNOWLEDGE entry is supported by graded results that relied on it ("" when the switch is off,
        for other stores, or as long as the stream has shown no graded result at all)."""
        if "support" not in self.arch or kind != "knowledge":
            return ""
        if e.get("last") == "changed":
            return "; FROM BEFORE THE CHANGE: not confirmed since, re-check what your result takes from it"
        if not self.state.get("verdicts"):
            return ""
        ok, bad = int(e.get("ok", 0)), int(e.get("bad", 0))
        if bad and e.get("last") == "bad":
            return f"; DISPUTED: a result relying on it was rejected ({ok} confirmed before)"
        if ok:
            return f"; confirmed {ok}x" + (f", rejected {bad}x" if bad else "")
        return "; unconfirmed"

    def credit(self, keys: list[str], good: bool) -> None:
        """A graded result relied on these KNOWLEDGE entries."""
        self.state["verdicts"] = int(self.state.get("verdicts", 0)) + 1
        for k in keys:
            e = self.state["knowledge"].get(k)
            if e is not None:
                e["ok" if good else "bad"] = int(e.get("ok" if good else "bad", 0)) + 1
                e["last"] = "ok" if good else "bad"

    def add_open(self, key: str, text: str, t: int) -> str:
        op = self.state["open"]
        key = " ".join(str(key or "").split())[:KEY_CHARS]
        text = " ".join(str(text).split())[:OPEN_CHARS]
        if not key or not text:
            return ""
        op.pop(key, None)
        op[key] = {"text": text, "t": t}
        gone = []
        while len(op) > OPEN_MAX:
            gone.append(next(iter(op)))
            op.pop(gone[-1])
        return f"open question recorded ({len(op)}/{OPEN_MAX})" + (f"; dropped the oldest: {gone}" if gone else "")

    def tokens(self, kind: str, entries: dict[str, Any] | None = None) -> int:
        entries = self.state[kind] if entries is None else entries
        return sum(approx_tokens(self.line(kind, k, e)) for k, e in entries.items())

    def over(self) -> list[str]:
        return [k for k in ("map", "knowledge") if self.tokens(k) > self.budgets[k]]

    # ------------------------------------------------------------------ writes (learner tools call these)
    def put(self, kind: str, key: str, entry: dict[str, Any]) -> tuple[bool, str]:
        """Add or replace a durable entry. A write that overflows the budget (up to ``SOFT`` times it) is KEPT and
        reported as such: the caller compacts the store afterwards (``learner.compact``); nothing is dropped here."""
        key = " ".join(str(key or "").split())[:KEY_CHARS]
        if not key:
            return False, "a key / name is required"
        trial = dict(self.state[kind])
        trial[key] = entry
        tok = self.tokens(kind, trial)
        if tok > SOFT * self.budgets[kind]:
            return False, (f"not written: {kind} would take {tok} tokens, far above its budget of "
                           f"{self.budgets[kind]}. Shorten the entry or delete / merge entries first")
        replaced = key in self.state[kind]
        self.state[kind] = trial
        msg = f"{'replaced' if replaced else 'added'} ({kind}: {tok}/{self.budgets[kind]} tokens)"
        if tok > self.budgets[kind]:
            msg += (f". OVER BUDGET by {tok - self.budgets[kind]} tokens: before you finish, merge or shorten entries, "
                    "or move what concerns a single request to note_add, or it will be compacted for you")
        return True, msg

    def delete(self, kind: str, key: str) -> tuple[bool, str]:
        key = " ".join(str(key or "").split())[:KEY_CHARS]
        if key not in self.state[kind]:
            return False, f"no {kind} entry {key!r}; entries: {sorted(self.state[kind])[:40]}"
        del self.state[kind][key]
        return True, f"deleted ({kind}: {self.tokens(kind)}/{self.budgets[kind]} tokens)"

    def add_note(self, text: str, t: int) -> str:
        """Append a scratch note; the oldest go when there are more than ``NOTES_MAX``. -> what happened."""
        notes = self.state["notes"]
        text = " ".join(str(text).split())[:NOTE_CHARS]
        notes[f"n{t}_{zlib.crc32(text.encode()) % 100000}"] = {"text": text, "t": t}
        gone = []
        while len(notes) > NOTES_MAX:
            k = next(iter(notes))
            gone.append(notes.pop(k)["text"][:50])
        return f"noted ({len(notes)}/{NOTES_MAX})" + (f"; evicted the oldest: {gone}" if gone else "")

    def evict_to_budget(self, kind: str) -> list[str]:
        """Last resort after a failed compaction: drop the entries written longest ago until the store fits."""
        gone = []
        while self.tokens(kind) > self.budgets[kind] and self.state[kind]:
            k = min(self.state[kind], key=lambda x: self.state[kind][x].get("t", 0))
            del self.state[kind][k]
            gone.append(k)
        return gone

    # ------------------------------------------------------------------ change of the environment
    def mark_changed(self, t: int, evidence: str, *, everything: bool, entities: list[str] | None = None,
                     skills: list[str] | None = None) -> None:
        """The environment was observed to differ from the memory at stream position ``t``. ``everything``: all map
        entries and pieces become stale and one structure re-inspection is due (``state['change']``); otherwise only
        the named ones become stale."""
        st = self.state
        for k, e in st["map"].items():
            if everything or k in (entities or []):
                e["stale"] = True
        for k, e in st["skills"].items():
            if everything or k in (skills or []):
                e["stale"] = True
        if everything:
            st["touched"] = {}                        # every entity is unprofiled again
        if everything and "recover" in self.arch:     # quarantine: facts and checks from before the change too
            for kind in ("knowledge", "checks"):
                for e in st[kind].values():
                    e["stale"] = True
        if everything and "support" in self.arch:     # facts learned before the change are no longer confirmed
            for e in st["knowledge"].values():
                e.update(ok=0, bad=0, last="changed")
        st["changes"].append({"t": t, "evidence": evidence[:300], "everything": everything,
                              "entities": entities or [], "skills": skills or []})
        if everything:
            st["change"] = {"t": t, "evidence": evidence[:300], "inspected": False}
            if "semantic" in self.arch:               # every verified definition is re-verified by probe before use
                st["sem"]["epoch"] += 1
                st["sem"]["changed_t"] = t

    def n_stale(self) -> dict[str, int]:
        out = {k: sum(1 for e in self.state[k].values() if e.get("stale")) for k in ("map", "skills")}
        if "recover" in self.arch:     # quarantined facts keep the rebuild going until they are re-derived or deleted
            out["map"] += sum(1 for k in ("knowledge", "checks") for e in self.state[k].values() if e.get("stale"))
        return out

    # ------------------------------------------------------------------ skills: mechanical mining
    def add_verified(self, t: int, steps: list[dict[str, Any]]) -> list[str]:
        """Record the error-free actions of a request whose feedback was positive, make stale pieces they contain
        current again, and mine new pieces against the earlier verified requests. -> names of pieces admitted now."""
        st = self.state
        seqs = [tokens_of(s["action"]) for s in steps if not looks_like_error(s.get("obs", "")) and not s.get("skipped")]
        seqs = [q for q in seqs if len(q) >= PIECE_MIN_TOKENS]
        if not seqs:
            return []
        since = max([c["t"] for c in st["changes"] if c["everything"]], default=0)
        for e in st["skills"].values():           # a piece seen again in a verified request
            if any(_find(e["tokens"], q) for q in seqs) and t not in e["seen"]:
                e["seen"].append(t)
                e["uses"] = len(e["seen"])
                if e.get("stale") and t >= since:
                    e.pop("stale", None)
                    e["t"] = t
        cands: list[list[str]] = []
        for old in st["verified"]:
            if old["t"] == t or old["t"] < since:   # new pieces are mined only from requests since the last change
                continue
            for a in seqs:
                for b in old["seqs"]:
                    cands += common_runs(a, b)
        st["verified"].append({"t": t, "seqs": seqs})
        st["verified"] = st["verified"][-60:]
        new = []
        for run in sorted(cands, key=len, reverse=True):
            if any(_find(run, e["tokens"]) for e in st["skills"].values()):
                continue                              # covered by a piece that contains it
            seen = sorted({v["t"] for v in st["verified"] if v["t"] >= since and any(_find(run, q) for q in v["seqs"])})
            if len(seen) < MIN_USES:
                continue
            st["n_pieces"] += 1
            name = f"p{st['n_pieces']}"
            st["skills"][name] = {"text": render_piece(run), "tokens": run, "seen": seen, "uses": len(seen), "t": t}
            new.append(name)
        sk = st["skills"]                            # keep the most used (then longest) pieces inside the budget
        while self.tokens("skills") > self.budgets["skills"] and sk:
            k = min(sk, key=lambda x: (not sk[x].get("stale"), sk[x]["uses"], len(sk[x]["tokens"])))
            st["retired_skills"].append({"name": k, "text": sk[k]["text"], "uses": sk[k]["uses"]})
            del sk[k]
        return [n for n in new if n in sk]

    @staticmethod
    def applied(action: Any, skills: dict[str, Any]) -> list[str]:
        seq = tokens_of(action)
        return sorted(k for k, e in skills.items() if _find(e["tokens"], seq))

    # ------------------------------------------------------------------ reads
    def empty(self) -> bool:
        return not any(self.state[k] for k in KINDS) and not self.state.get("sem", {}).get("defs") \
            and not self.state.get("archive", {}).get("tests")

    def render(self) -> str:
        """The executor's memory text ("" when nothing has been learned)."""
        if self.empty():
            if {"repair", "sysprofile"} & set(self.arch):     # nothing learned yet, but the system has probed
                from .semantic import Layer
                schema = Layer(self).render()
                return ("=== MEMORY of this environment ===\n" + schema) if schema else ""
            return ""
        st = self.state
        out = [f"=== MEMORY of this environment (written from the {len(st['episodes'])} requests served so "
               "far; [t=N] = stream position of the request an entry was last written from) ==="]
        if st["changes"] and any(self.n_stale().values()):
            c = st["changes"][-1]
            out.append(f"!! The environment was observed to CHANGE at t={c['t']} ({c['evidence'][:160]}). Entries "
                       "marked STALE describe it as it was before and have not been re-observed since.")
        layer = None
        if "semantic" in self.arch:
            from .semantic import Layer
            layer = Layer(self)
            schema = layer.render()
            if schema:
                out.append(schema)
        for kind in KINDS:
            if st[kind]:
                out.append(f"## {HEAD[kind]}")
                items = list(st[kind].items())
                if kind == "map" and layer is not None:      # a raw entity with a verified view: "raw, use the view"
                    raw = layer.raw_entities()
                    out += [layer.raw_line(k) if k in raw else self.line(kind, k, e) for k, e in items]
                    continue
                if kind == "code":
                    items = [kv for kv in items if kv[1].get("status") != "retired"]
                    if not items:
                        out.pop()
                        continue
                if kind == "skills":
                    items.sort(key=lambda kv: (bool(kv[1].get("stale")), -kv[1]["uses"]))
                out += [self.line(kind, k, e) for k, e in items]
        return "\n".join(out)

    def counts(self) -> dict[str, Any]:
        return {"entries": {k: len(self.state[k]) for k in KINDS}, "tokens": {k: self.tokens(k) for k in KINDS},
                "stale": self.n_stale()}

    def export(self) -> dict[str, Any]:
        st = self.state
        return {"t": st["t"], "n_blocks": st["n_blocks"], "episodes": len(st["episodes"]), **self.counts(),
                "budgets": dict(self.budgets), "changes": st["changes"],
                **{k: st[k] for k in KINDS}, "retired_skills": st["retired_skills"], "rendered": self.render(),
                **({"sem": __import__("swm2.clb.semantic", fromlist=["Layer"]).Layer(self).export()}
                   if "semantic" in self.arch else {}),
                **({"archive": __import__("swm2.clb.archive", fromlist=["Archive"]).Archive(self).export()}
                   if "archive" in self.arch else {})}


__all__ = ["KINDS", "MIN_USES", "NOTES_MAX", "Stores", "applies", "common_runs", "looks_like_error", "norm_action",
           "render_piece", "structural_error", "tokens_of", "verdict"]
