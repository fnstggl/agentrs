"""Leak guard: no rendered item carries instance data of a source episode into another task's prompt.

``scrub`` (candidates.py) removes identifier-SHAPED tokens only. An entry written by the learner can name a record
of the one episode it came from in plain words ("<Customer> has two similarly named accounts ..."); compiled
verbatim it would put that episode's data in front of every later task. ``LeakGuard.check`` therefore scans every
rendering of a stored item (knowledge entries and experiences) against the raw records of the item's SOURCE
EPISODES (``Candidate.meta["source_episodes"]``; every recorded episode when an item names none):

* the experience leak scan ``swm2.experience.leaks.scan`` on the rendered text (its strong classes: e-mail
  address, numeric id, alphanumeric id, long hex -- tokens that occur in a source episode), and
* ``instance_name``: a capitalised token of the rendering that occurs in the VALUES of a source episode (its
  instruction, argument values, returned values), in the values of at most ``MAX_EPISODES`` recorded episodes in
  all, and that is not vocabulary -- not a word of an action key, a route or the documentation an episode read,
  not an argument / field name that recurs across episodes (a key seen in one or two episodes only can be a
  record name used as a key), and never seen in lower case in any episode (an ordinary word at the start of a
  sentence). Identifiers inside URLs are values, not vocabulary. A token that the running task's own instruction
  contains is not a leak (the executor has it).

An item that fails is rendered from its GENERALIZED fields only -- an experience plan / "check first" item as
operations and argument names (``plan_detail="abstract"``: no values, no slots), re-scanned -- or, when it has no
such form (a learner-written rule or fact is its text) or that form fails too, it is not shown: ``never`` becomes
``instance_data`` (logged as ``status:instance_data``). Nothing is written to any store; the scan is lazy (only
renderings that are about to be scored) and cached per item for the task.

The finding records hold classes and counts, never the offending value."""
from __future__ import annotations

import json
import re
from typing import Any, Iterable

MAX_EPISODES = 2   # a value token seen in more recorded episodes than this is vocabulary, not instance data
MAX_SCAN_SOURCES = 6  # raw records handed to ``leaks.scan`` per item
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:['’-][A-Za-z0-9]+)*")
_KEY = re.compile(r'"([A-Za-z_][^"\\]{0,60})"\s*:')
_MAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_TOKEN = re.compile(r"[A-Za-z0-9][\w@-]*[A-Za-z0-9]")
_SLOT = re.compile(r"<[^<>\n]{1,80}>|\{[a-z_]{1,20}\}")
_METHODS = frozenset("get post put patch delete head options".split())
_STRONG = ("email", "numeric_id", "alnum_id", "long_hex")


def _split(word: str) -> list[str]:
    """Lower-case forms of a name: the whole word and its camelCase / snake_case parts."""
    parts = re.findall(r"[A-Za-z][a-z0-9]*|[A-Z]+(?![a-z])", re.sub(r"[^A-Za-z0-9]+", " ", word))
    return [word.lower()] + [p.lower() for p in parts]


def _leaves(x: Any, values: list[str], keys: set[str]) -> None:
    if isinstance(x, dict):
        for k, v in x.items():
            keys.add(str(k))
            _leaves(v, values, keys)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _leaves(v, values, keys)
    elif isinstance(x, str):
        if x.strip()[:1] in "{[":  # a JSON document passed as a string argument (request bodies)
            try:
                _leaves(json.loads(x), values, keys)
                return
            except ValueError:
                pass
        values.append(x)
    elif x is not None and not isinstance(x, bool):
        values.append(str(x))


class LeakGuard:
    def __init__(self, raws: Iterable[dict[str, Any]], instruction: str = "") -> None:
        self.raws = {str(r.get("episode_id")): r for r in raws if r.get("episode_id")}
        self.instruction = str(instruction or "")
        self._own = {w.lower() for w in _WORD.findall(self.instruction)} | {t.lower() for t in
                                                                           _TOKEN.findall(self.instruction)}
        self._values: dict[str, set[str]] | None = None   # episode -> cased value tokens
        self._count: dict[str, int] = {}                  # cased token -> number of episodes whose values hold it
        self._lower: set[str] = set()                     # tokens seen in lower case in some episode
        self._vocab: set[str] = set(_METHODS)             # lower-case words of action keys, routes, docs and of
        #                                                   field names that recur in > MAX_EPISODES episodes
        self._worlds: dict[str, Any] = {}                 # episode -> swm2.experience.leaks.World (lazy)
        self._cache: dict[tuple[str, str], list[dict[str, str]]] = {}
        self.stats = {"scanned": 0, "failed": 0, "generalized": 0, "not_shown": 0, "scan_errors": 0}
        self.failed: dict[str, dict[str, Any]] = {}       # item id -> {"classes", "action"} (no values)

    # ------------------------------------------------------------------ index over the raw records (lazy)
    def _index(self) -> None:
        if self._values is not None:
            return
        try:
            from swm2.experience.extract import DOC_KEYS  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            DOC_KEYS = ()  # noqa: N806
        self._values = {}
        key_eps: dict[str, int] = {}
        for ep, r in self.raws.items():
            vals: list[str] = [str(r.get("instruction") or "")]
            keys: set[str] = set()
            for t in r.get("transitions") or []:
                key = str(t.get("key") or t.get("action") or "")
                for seg in re.split(r"[^A-Za-z0-9]+", key + " " + str(t.get("action") or "")):
                    self._vocab.update(_split(seg) if seg else ())
                args = t.get("args") or {}
                url = str(args.get("url") or "") if isinstance(args, dict) else ""
                vals.append(url)  # a URL is a value: its route words are in the (normalised) action key
                _leaves({k: v for k, v in args.items() if k not in ("url", "method")} if isinstance(args, dict)
                        else args, vals, keys)
                obs = str(t.get("observation") or "")
                if key in DOC_KEYS:  # documentation text is API vocabulary, not instance data
                    for w in _WORD.findall(obs):
                        self._vocab.update(_split(w))
                    continue
                for k in _KEY.findall(obs):
                    keys.add(k)
                vals.append(obs)
            for w in {x for k in keys for x in _split(k)}:
                key_eps[w] = key_eps.get(w, 0) + 1
            toks: set[str] = set()
            for v in vals:
                toks.update(_WORD.findall(v))
                toks.update(_TOKEN.findall(v))
            self._values[ep] = toks
            for tk in toks:
                self._count[tk] = self._count.get(tk, 0) + 1
                if tk.islower():
                    self._lower.add(tk)
        self._vocab.update(w for w, n in key_eps.items() if n > MAX_EPISODES or len(self.raws) <= MAX_EPISODES + 1)

    # ------------------------------------------------------------------ the scan
    def findings(self, text: str, episodes: Iterable[str] = ()) -> list[dict[str, str]]:
        """Leak findings of one rendering against its source episodes ([] = clean). Classes only."""
        self._index()
        assert self._values is not None
        known = [e for e in dict.fromkeys(str(x) for x in episodes) if e in self._values]
        srcs = known or list(self._values)   # an item that names no recorded source: every recorded episode
        if not srcs:
            return []
        key = (text, "|".join(known))
        if key in self._cache:
            return self._cache[key]
        out: list[dict[str, str]] = []
        plain = _SLOT.sub(" ", text)

        def in_source(tok: str) -> bool:
            return any(tok in self._values[e] for e in srcs)

        for tok in dict.fromkeys(_WORD.findall(plain)):
            low = tok.lower()
            if len(tok) < 3 or tok == low or low in self._vocab or low in self._lower or low in self._own:
                continue
            parts = _split(tok)[1:]
            if len(parts) > 1 and all(p in self._vocab for p in parts):
                continue  # a compound made of API words only (camelCase field / object name)
            if self._count.get(tok, 0) <= MAX_EPISODES and in_source(tok):
                out.append({"class": "instance_name", "where": "render"})
        if _MAIL.search(plain):
            out.append({"class": "email", "where": "render"})
        for tok in dict.fromkeys(_TOKEN.findall(plain)):
            if tok.lower() in self._own or tok.lower() in self._vocab:
                continue
            cls = ""
            if re.fullmatch(r"\d{3,}", tok) and not re.fullmatch(r"[1-5]\d\d", tok):
                cls = "numeric_id"
            elif len(tok) >= 4 and re.search(r"\d", tok) and re.search(r"[A-Za-z]", tok) \
                    and not re.fullmatch(r"v\d+(\.\d+)*", tok):
                cls = "long_hex" if re.fullmatch(r"[0-9a-fA-F]{16,}", tok) else "alnum_id"
            if cls and in_source(tok):
                out.append({"class": cls, "where": "render"})
        if known and len(known) <= MAX_SCAN_SOURCES:  # the experience leak scan itself, on the rendering
            # the scan does not know the running task nor the route vocabulary of the whole store: tokens the
            # task's own instruction holds, and API words, are blanked first
            rest = _TOKEN.sub(lambda m: " " if (m.group(0).lower() in self._own or m.group(0).lower()
                                                in self._vocab) else m.group(0), plain)
            try:
                out += [{"class": str(f["class"]), "where": "render"} for f in self._experience_scan(rest, known)
                        if f.get("class") in _STRONG]
            except Exception:  # noqa: BLE001 -- the scan belongs to another package; the checks above still hold
                self.stats["scan_errors"] += 1
        uniq = list({(f["class"], f["where"]): f for f in out}.values())
        self._cache[key] = uniq
        return uniq

    def _experience_scan(self, text: str, episodes: list[str]) -> list[dict[str, str]]:
        """``swm2.experience.leaks`` on a rendering: its strong-identifier check against the worlds of the source
        episodes (the same code ``leaks.scan`` runs on ``rendered``; the worlds are built once per task). Falls
        back to the public ``scan`` when the module's internals differ."""
        from swm2.experience import leaks  # noqa: PLC0415
        strong, world = getattr(leaks, "_strong", None), getattr(leaks, "World", None)
        if strong is not None and world is not None:
            try:
                for e in episodes:
                    if e not in self._worlds:
                        self._worlds[e] = world(self.raws[e])
                return list(strong(text, [self._worlds[e] for e in episodes], "render"))
            except Exception:  # noqa: BLE001 -- internals moved: use the public entry point
                pass
        return [f for f in leaks.scan({}, "", "", [self.raws[e] for e in episodes], rendered=text)
                if f.get("where") == "render"]

    # ------------------------------------------------------------------ the candidate hook
    def check(self, cand: Any, text: str, max_tokens: int) -> str:
        """``Candidate.guard``: the text to show -- unchanged, the generalized rendering, or "" (not shown)."""
        if not text:
            return text
        eps = cand.meta.get("source_episodes") or []
        if cand.meta.get("generalized_only"):
            alt = self._generalized(cand, max_tokens)
            return alt if alt and not self.findings(alt, eps) else self._refuse(cand, ["instance_data"])
        self.stats["scanned"] += 1
        found = self.findings(text, eps)
        if not found:
            return text
        classes = sorted({f["class"] for f in found})
        if cand.id not in self.failed:
            self.stats["failed"] += 1
        alt = self._generalized(cand, max_tokens)
        if alt and not self.findings(alt, eps):
            if not cand.meta.get("generalized_only"):
                self.stats["generalized"] += 1
            cand.meta["generalized_only"] = True
            cand.meta["leak"] = {"classes": classes, "action": "generalized_fields_only"}
            self.failed[cand.id] = cand.meta["leak"]
            return alt
        return self._refuse(cand, classes)

    def _refuse(self, cand: Any, classes: list[str]) -> str:
        if cand.never != "instance_data":
            self.stats["not_shown"] += 1
        cand.never = "instance_data"
        cand.meta["leak"] = {"classes": classes, "action": "not_shown"}
        self.failed[cand.id] = cand.meta["leak"]
        return ""

    @staticmethod
    def _generalized(cand: Any, max_tokens: int) -> str:
        """The item from its generalized fields only (operations and argument names); "" when it has no such
        form."""
        from .candidates import compile_check, compile_plan, scrub, show_key  # noqa: PLC0415
        p = cand.meta.get("payload")
        try:
            if cand.meta.get("decision_item") and cand.meta.get("payloads"):
                return scrub(compile_check(cand.meta["payloads"], max_tokens, detail="abstract"))
            if cand.kind == "procedure" and isinstance(p, dict) and p.get("pattern"):
                return scrub(compile_plan(p, max_tokens, detail="abstract"))
            pf = cand.meta.get("pitfall")
            if cand.kind == "pitfall" and isinstance(pf, dict) and pf.get("fix"):
                from .candidates import cut, fix_text  # noqa: PLC0415
                err = pf.get("error") or {}
                code = " ".join(str(x) for x in (err.get("code"), err.get("class")) if x not in (None, ""))
                return scrub(cut(f"If {show_key(pf.get('key', ''))} fails{' with ' + code if code else ''}: "
                                 f"{fix_text(pf)}.", min(max_tokens, 90)))
        except Exception:  # noqa: BLE001
            return ""
        return ""


__all__ = ["LeakGuard", "MAX_EPISODES"]
