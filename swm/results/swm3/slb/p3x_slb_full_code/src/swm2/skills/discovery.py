"""Stage 2, discovery: LLM-free segmentation of traces into effect units (diagnosis §4.2 stage 2, §2.5).

An **effect unit** is one successful write (2xx) made by the agent itself (not by a skill it called, not by a
read-back probe) plus the backward data-flow slice of the steps whose observations
supplied values that appear in its request (the ``literal_provenance.py`` primitive of the diagnosis, reversed).
Every value of the write request carries its *literal provenance*: the task instruction, an earlier observation
(step index), text the agent wrote in an earlier action, or text composed at the write itself.

Units are keyed by the catalogue id of the write plus the sorted top-level body fields (``unit_key``). A **family**
is a key seen in two or more traces (any outcome; L2 prefers units of successful episodes).
Whole-task candidates are unit-key sequences that recur in two or more traces. Action-key Jaccard is deliberately not
used (it pairs every AB task that reads sheets and mail; diagnosis §1.5).

The slice follows the request as the agent SENT it as well as the adapter's normalised request: an adapter may
replace a value by a label (AppWorld: an access token by ``<access_token:ACCOUNT>``), and a labelled value links the
write to the latest earlier agent step that names the account (its login).

``classify_literals`` is the over-fitting check for synthesised code: each string literal of a skill is classed by
where it FIRST occurs in the source trace(s) (step-aware: instruction, then the earlier of an observation and the
agent's own arguments) -- "observation" (instance data copied from what the agent read, also when the literal merely
contains such a fragment: holds the candidate at stage 4 when there is a single instance), "label" (a field name:
JSON key, table header or key column), "instruction", "agent-arg", "catalogue" (documented vocabulary), "syntax",
or "unseen". It ports CUAWright's
``_memorized_answer`` idea (SF/update.py:311-331, MIT) to tool traces; see NOTICE.
"""
from __future__ import annotations

import collections
import dataclasses
import json
import re
from typing import Any, Iterable

from .capture import Trace
from .dialect import extract_literals

SYNTAX_TOKENS = {"post", "get", "put", "patch", "delete", "true", "false", "none", "null", "json", "utf-8"}
# a bare field label ("Date: ", "Content-Type:", "Subject: "): one word (letters, hyphens) and a colon carries no value
# (review 3: the header name "Date: " was held as observation data because some instances' emails quote a date line)
FIELD_LABEL_RE = re.compile(r"[a-z][a-z-]*:\s?")
MIN_VALUE_LEN = 3


@dataclasses.dataclass
class ValueOrigin:
    path: str                     # where in the normalised request ("body.message.raw.to", "url[5]", "params.q")
    value: Any
    origin: str                   # "instruction" | "observation" | "agent-arg" | "agent"
    step: int | None = None


@dataclasses.dataclass
class EffectUnit:
    unit_id: str                  # "<trace_id>#<write step>"
    trace_id: str
    instance_ref: str
    write_step: int
    key: str                      # unit key: "<catalogue id>|<sorted body fields>"
    catalogue_id: str
    action_key: str
    request: dict[str, Any]       # normalised request (adapter.normalize_request)
    slice_steps: list[int]
    values: list[ValueOrigin]
    episode_success: bool
    has_readback: bool

    def ref(self) -> str:
        return f"trace:{self.unit_id}"


@dataclasses.dataclass
class Family:
    key: str
    units: list[EffectUnit]

    @property
    def traces(self) -> list[str]:
        return sorted({u.trace_id for u in self.units})

    @property
    def instances(self) -> list[str]:
        return sorted({u.instance_ref for u in self.units})


@dataclasses.dataclass
class RecurringSequence:
    keys: tuple[str, ...]
    traces: list[str]


# ----------------------------------------------------------------------------------------------- leaves
def leaves(x: Any, path: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def get_path(x: Any, path: str) -> Any:
    """Value at a leaves()-style path, or KeyError."""
    if not path:
        return x
    for tok in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        if tok.startswith("["):
            x = x[int(tok[1:-1])]
        else:
            if not isinstance(x, dict):
                raise KeyError(path)
            x = x[tok]
    return x


def _obs_json(obs: str) -> Any:
    s = obs.strip()
    if s[:1] in "{[":
        try:
            return json.loads(s)
        except ValueError:
            return None
    return None


def _significant(v: Any) -> bool:
    if isinstance(v, bool) or v is None:
        return False
    if isinstance(v, (int, float)):
        return len(str(v)) >= 2
    if isinstance(v, str):
        s = v.strip()
        return len(s) >= MIN_VALUE_LEN and s.lower() not in SYNTAX_TOKENS
    return False


def request_values(req: dict[str, Any], template_segments: set[int] | None = None) -> list[tuple[str, Any]]:
    """Significant leaves of a normalised request. URL segments count only where the catalogue template has a
    parameter (``template_segments``); with no template every segment after the host counts."""
    out = []
    segs = str(req.get("url", "")).split("/")
    for i, s in enumerate(segs):
        if i == 0:
            continue
        if (template_segments is None or i in template_segments) and _significant(s):
            out.append((f"url[{i}]", s))
    for part in ("params", "body", "args"):
        if part in req and req[part] not in (None, {}, []):
            for p, v in leaves(req[part], part):
                if _significant(v):
                    out.append((p, v))
    return out


def _occurs(value: Any, obs: str, obs_json: Any) -> bool:
    if isinstance(value, str):
        if obs_json is not None:
            for _, v in leaves(obs_json):
                if v == value or (isinstance(v, (int, float)) and str(v) == value):
                    return True
            if len(value) >= 6:
                return value in obs
            return False
        return len(value) >= 6 and value in obs
    if isinstance(value, (int, float)):
        if obs_json is not None:
            return any(v == value or (isinstance(v, str) and v == str(value)) for _, v in leaves(obs_json))
        return False
    return False


def trace_origin(value: Any, trace: Trace, before: int) -> tuple[str, int | None]:
    """Where an action value first came from, looking at steps before ``before``."""
    if isinstance(value, str) and value and value in trace.instruction:
        return "instruction", None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and re.search(
            rf"(?<!\d){re.escape(str(value))}(?!\d)", trace.instruction):
        return "instruction", None
    for st in trace.steps[:before]:
        if not st.ok:
            continue
        if _occurs(value, st.obs, _obs_json(st.obs)):
            return "observation", st.i
    for st in trace.steps[:before]:
        if isinstance(value, str) and len(value) >= 4 and value in json.dumps(st.args, ensure_ascii=False):
            return "agent-arg", st.i
    return "agent", None


def _index(trace: Trace) -> dict[int, int]:
    return {s.i: n for n, s in enumerate(trace.steps)}


def backward_slice(trace: Trace, pos: int, values: list[tuple[str, Any]], depth: int = 3) -> tuple[list[int],
                                                                                                   list[ValueOrigin]]:
    """Steps (by index i) whose observations supplied the values used at step position ``pos``, recursively."""
    origins: list[ValueOrigin] = []
    in_slice: set[int] = set()
    frontier = [(pos, values)]
    idx = _index(trace)
    for level in range(depth):
        nxt = []
        for p, vals in frontier:
            for path, v in vals:
                o, k = trace_origin(v, trace, p)
                if level == 0:
                    origins.append(ValueOrigin(path, v, o, k))
                if o in ("observation", "agent-arg") and k is not None and k not in in_slice:
                    in_slice.add(k)
                    st = trace.steps[idx[k]]
                    vs = [(pp, vv) for pp, vv in leaves(st.args, "args") if _significant(vv)]
                    if st.action == "api_fetch":
                        url = str(st.args.get("url", ""))
                        vs += [(f"url[{i}]", s) for i, s in enumerate(re.sub(r"^https?://", "", url).split("?")[0]
                                                                     .split("/")) if i > 0 and _significant(s)]
                    nxt.append((idx[k], vs))
        frontier = nxt
        if not frontier:
            break
    return sorted(in_slice), origins


# ----------------------------------------------------------------------------------------------- units
_LABEL_RE = re.compile(r"^<([A-Za-z_]+):([^<>]+)>$")


def _raw_values(st: Any) -> list[tuple[str, Any]]:
    vs = [(pp, vv) for pp, vv in leaves(st.args, "args") if _significant(vv)]
    if st.action == "api_fetch":
        url = str(st.args.get("url", ""))
        vs += [(f"url[{i}]", x) for i, x in enumerate(re.sub(r"^https?://", "", url).split("?")[0].split("/"))
               if i > 0 and _significant(x)]
    return vs


def _label_links(trace: Trace, pos: int, vals: list[tuple[str, Any]]) -> tuple[list[int], dict[str, int]]:
    """Slice steps for labelled values (``<kind:ACCOUNT>``, e.g. an AppWorld access token replaced by the account it
    authorises): the latest earlier successful agent step whose arguments name the account (the login that produced
    the token; coordinator item 4), and recursively what supplied that step's values."""
    steps: set[int] = set()
    links: dict[str, int] = {}
    for path, v in vals:
        m = _LABEL_RE.match(v) if isinstance(v, str) else None
        if not m:
            continue
        acct = m.group(2)
        cands = [acct] + ([acct.split("+", 1)[1]] if "+" in acct else [])
        for n in range(pos - 1, -1, -1):
            st = trace.steps[n]
            if not st.ok or str(st.source).startswith(("probe", "skill:")):
                continue
            txt = json.dumps(st.args, ensure_ascii=False)
            if any(c and c in txt for c in cands):
                links[path] = st.i
                steps.add(st.i)
                sub, _ = backward_slice(trace, n, _raw_values(st))
                steps |= set(sub)
                break
    return sorted(steps), links


def effect_units(trace: Trace, adapter: Any) -> list[EffectUnit]:
    """Every successful write of the trace as an effect unit."""
    cat = adapter.catalogue()
    out = []
    for pos, st in enumerate(trace.steps):
        # a unit is what the AGENT did: probe reads and writes made by a skill (source "skill:<name>") are not units
        if not st.ok or st.source.startswith(("probe", "skill:")) or not adapter.is_write(st.action, st.args):
            continue
        req = adapter.normalize_request(st.action, st.args)
        ak = adapter.action_key(st.action, st.args)
        entry = None
        tmpl_segments: set[int] | None = None
        if " " in ak:
            m, u = ak.split(" ", 1)
            ents = cat.match(m, u)
            entry = ents[0] if len(ents) == 1 else None
            if entry is not None:
                tmpl_segments = {i for i, s in enumerate(entry.url.split("/")) if s.startswith("{")}
        if entry is not None:
            cid = entry.id
        else:
            ids = cat.ground(ak) if " " not in ak else []
            cid = ids[0] if len(ids) == 1 and ids[0] in cat.by_id else ak
        body = req.get("body") if isinstance(req.get("body"), dict) else (req.get("args") or {})
        fields = sorted(body) if isinstance(body, dict) else []
        key = f"{cid}|{','.join(fields)}"
        vals = request_values(req, tmpl_segments)
        sl, origins = backward_slice(trace, pos, vals)
        # the request as the agent sent it: an adapter may have replaced a value by a label (AppWorld: an access
        # token by "<access_token:ACCOUNT>"), which no earlier observation contains
        raw_sl, _ = backward_slice(trace, pos, _raw_values(st))
        link_sl, links = _label_links(trace, pos, vals)
        origins = [ValueOrigin(o.path, o.value, "agent-arg", links[o.path]) if o.path in links and o.origin == "agent"
                   else o for o in origins]
        sl = sorted(set(sl) | set(raw_sl) | set(link_sl))
        out.append(EffectUnit(f"{trace.trace_id}#{st.i}", trace.trace_id, trace.instance_ref, st.i, key, cid, ak, req,
                              sl, origins, trace.success, adapter.has_readback(cid)))
    return out


def discover(traces: Iterable[Trace], adapter: Any) -> list[EffectUnit]:
    out: list[EffectUnit] = []
    for t in traces:
        out.extend(effect_units(t, adapter))
    return out


def families(units: Iterable[EffectUnit], min_traces: int = 2) -> list[Family]:
    by: dict[str, list[EffectUnit]] = collections.defaultdict(list)
    for u in units:
        by[u.key].append(u)
    fams = [Family(k, us) for k, us in by.items() if len({u.trace_id for u in us}) >= min_traces]
    return sorted(fams, key=lambda f: (-len(f.traces), f.key))


def recurring_sequences(units: Iterable[EffectUnit], *, min_traces: int = 2, max_n: int = 4) -> list[RecurringSequence]:
    """Unit-key n-grams (2 <= n <= max_n, consecutive in write order, repeats collapsed) present in >= min_traces
    traces: the whole-task (composite) candidates."""
    per: dict[str, list[str]] = collections.defaultdict(list)
    for u in sorted(units, key=lambda u: (u.trace_id, u.write_step)):
        seq = per[u.trace_id]
        if not seq or seq[-1] != u.key:
            seq.append(u.key)
    seen: dict[tuple[str, ...], set[str]] = collections.defaultdict(set)
    for tid, seq in per.items():
        for n in range(2, max_n + 1):
            for i in range(len(seq) - n + 1):
                seen[tuple(seq[i:i + n])].add(tid)
    out = [RecurringSequence(k, sorted(v)) for k, v in seen.items() if len(v) >= min_traces]
    return sorted(out, key=lambda r: (-len(r.traces), -len(r.keys), r.keys))


def rank_units(units: list[EffectUnit]) -> list[EffectUnit]:
    """Synthesis order: units of recurring families first (more traces), read-back-able first, successful
    episodes first; one representative per (key, trace)."""
    fam_size = collections.Counter()
    for k in {(u.key, u.trace_id) for u in units}:
        fam_size[k[0]] += 1
    seen = set()
    out = []
    for u in sorted(units, key=lambda u: (-fam_size[u.key], not u.has_readback, not u.episode_success, u.unit_id)):
        if (u.key, u.trace_id) in seen:
            continue
        seen.add((u.key, u.trace_id))
        out.append(u)
    return out


# ----------------------------------------------------------------------------------------------- literal provenance
def _label_strings(x: Any, out: set[str]) -> None:
    """Field names in an observation: JSON keys, the header row and the key column of value tables."""
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(str(k).lower())
            if k == "values" and isinstance(v, list) and v and all(isinstance(r, list) for r in v):
                for c in v[0]:
                    out.add(str(c).lower())
                if all(len(r) <= 2 for r in v):
                    for r in v[1:]:
                        if r:
                            out.add(str(r[0]).lower())
            _label_strings(v, out)
    elif isinstance(x, list):
        for v in x:
            _label_strings(v, out)


def _content_strings(x: Any, labels: set[str], out: list[str]) -> None:
    for _, v in leaves(x):
        if isinstance(v, str) and v.lower() not in labels:
            out.append(v.lower())


def _arg_strings(x: Any) -> list[str]:
    """String leaves of an action's arguments, with JSON-encoded string bodies parsed (so a newline or a quote
    the agent wrote is compared as itself, not in its escaped form)."""
    out = []
    for _, v in leaves(x):
        if isinstance(v, str):
            out.append(v)
            j = _obs_json(v)
            if j is not None:
                out.extend(str(w) for _, w in leaves(j) if isinstance(w, str))
    return out


def _norm_label(s: str) -> str:
    return re.sub(r"[\s_\-]+", " ", s.lower()).strip()


_TOKEN_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*")


def identifier_like(v: str) -> bool:
    """An identifier-shaped value (review 2 fix 7): no whitespace, >= 6 characters, and an "@" (an email, an
    account) or at least 4 digits (a phone number, an id, a date)."""
    v = v.strip()
    return len(v) >= 6 and not re.search(r"\s", v) and ("@" in v or len(re.findall(r"\d", v)) >= 4)


def instruction_identifiers(text: str) -> set[str]:
    """Identifier-shaped tokens of a task instruction (emails, phone numbers, ids), lower-cased."""
    toks = {t.strip(".,;:!?()[]{}<>\"'").lower() for t in _TOKEN_RE.findall(text or "")}
    return {t for t in toks if identifier_like(t)}


def instance_fragment(v: str) -> bool:
    """An observed string specific enough that finding it INSIDE a literal means the literal embeds instance data
    (an email, an id or number: >= 6 chars with "@" or a digit; or a phrase: >= 12 chars with a space); a single
    word is vocabulary, not instance data."""
    v = v.strip()
    return len(v) >= 6 and (bool(re.search(r"[@\d]", v)) or (len(v) >= 12 and bool(re.search(r"\s", v))))


@dataclasses.dataclass
class _StepText:
    t_arg: int
    t_obs: int
    args: str                 # lower-cased text the agent itself wrote at this step ("" for skill / probe steps)
    contents: list[str]       # lower-cased observation strings (labels removed)


def _timeline(trace: Trace, labels: set[str], search_text: list[str]) -> list[_StepText]:
    out = []
    for n, s in enumerate(trace.steps):
        agent = not str(s.source).startswith(("probe", "skill:"))
        args = ""
        if agent:
            args = " ".join([json.dumps(s.args, ensure_ascii=False).lower()] +
                            [str(v).lower() for v in _arg_strings(s.args)])
        contents: list[str] = []
        if s.action == "api_search":
            search_text.append(s.obs.lower())
        else:
            j = _obs_json(s.obs)
            if j is None:
                contents.append(s.obs.lower())
            else:
                lab: set[str] = set()
                _label_strings(j, lab)
                labels |= lab
                _content_strings(j, lab, contents)
        out.append(_StepText(2 * n, 2 * n + 1, args, contents))
    return out


def _first(tl: list[_StepText], c: str) -> tuple[int | None, int | None, list[str]]:
    """(first time the agent wrote ``c``, first time an observation showed it, the observation strings)."""
    t_arg = next((x.t_arg for x in tl if c in x.args), None)
    t_obs, where = None, []
    for x in tl:
        hits = [v for v in x.contents if c in v]
        if hits:
            t_obs, where = x.t_obs, hits
            break
    return t_arg, t_obs, where


def classify_literals(code: str, traces: Iterable[Trace], *, name: str | None = None,
                      catalogue_text: str = "", vocab: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Class of every string literal of a skill (see module docstring). Returns dicts
    {value, cls, where, context}. ``catalogue_text``: documentation the agent read (api_search results).

    Step-aware (review fix 4; coordinator item 3, AppWorld): the EARLIEST source wins. A value an observation showed
    before the agent first wrote it is "observation" even though the agent then typed it into a request (on AppWorld
    every copied value is also typed); "agent-arg" is text the agent wrote before any observation showed it. Across
    traces, observation wins. Only the agent's own actions count as agent-written (a skill's or a probe's arguments
    do not). A literal that is not itself observation data but CONTAINS an observed instance fragment (an email, id,
    number or long phrase, e.g. a recipient inside ``"To: ..."``) that the agent read before writing is "observation"
    too (``where`` names the fragment)."""
    traces = list(traces)
    vocab = {str(v).lower() for v in vocab}
    instr = " ".join(t.instruction.lower() for t in traces)
    instr_ids = set().union(*[instruction_identifiers(t.instruction) for t in traces]) if traces else set()
    labels: set[str] = set()
    search_text = [catalogue_text.lower()]
    timelines = [_timeline(t, labels, search_text) for t in traces]
    labels_n = {_norm_label(x) for x in labels}
    search_all = " ".join(search_text)

    def observed_first(c: str) -> tuple[bool, bool, list[str]]:
        """(observation came first in some trace, the agent wrote it somewhere, where)"""
        obs_first, wrote, where = False, False, []
        for tl in timelines:
            t_arg, t_obs, w = _first(tl, c)
            wrote = wrote or t_arg is not None
            if t_obs is not None and (t_arg is None or t_obs < t_arg):
                obs_first = True
                where = where or [h[:80] for h in w[:3]]
        return obs_first, wrote, where

    fragments: list[str] = sorted({v for tl in timelines for x in tl for v in x.contents
                                   if instance_fragment(v) and v not in instr and v not in labels},
                                  key=len, reverse=True)
    out = []
    for lit in extract_literals(code, name):
        if lit.context in ("message", "method", "return-key"):
            continue
        c = lit.value.lower().strip()
        where: list[str] = []
        if lit.context == "url" or "/" in c or "{" in c or c.startswith(("http", "select ")):
            # review 3 (R7): a URL (or path-like) literal is vocabulary EXCEPT for the identifier-shaped tokens in it
            # (a path segment or query value with a digit or "@"): one that an observation showed before the agent
            # wrote it, or that the instruction names, is instance data memorised in the URL
            cls, ids = "syntax", []
            for tok in dict.fromkeys(t.lower() for t in re.split(r"[/?&=#:\s]+", lit.value)):
                if len(tok) < 4 or not re.search(r"[\d@]", tok) or tok in vocab:
                    continue
                if cls == "syntax":
                    cls = "unseen"                # an id-shaped token: data unless shown otherwise
                obs_first, _, w = observed_first(tok)
                if obs_first and cls != "observation":
                    cls, where = "observation", [f"URL contains observed {tok[:60]!r}"] + w[:2]
                if tok in instr or tok in instr_ids:
                    ids.append(tok)
            out.append({"value": lit.value, "cls": cls, "where": where, "context": lit.context,
                        "instr_ids": sorted(set(ids) | {i for i in instr_ids if i in c})})
            continue
        if len(c) < 4 or c in SYNTAX_TOKENS or FIELD_LABEL_RE.fullmatch(c):
            cls = "syntax"
        elif c in instr:
            cls = "instruction"
        elif c in labels or _norm_label(c) in labels_n:
            cls = "label"
        else:
            obs_first, wrote, where = observed_first(c)
            cls = ("observation" if obs_first else "agent-arg" if wrote else
                   "catalogue" if c in search_all else "unseen")
        if cls not in ("observation", "syntax", "label"):
            # instance fragments inside the literal (review fix 4: "To: <recipient>")
            frag = [v for v in fragments if v in c and v != c]
            frag += [tok.lower() for tok in _TOKEN_RE.findall(lit.value)
                     if instance_fragment(tok) and tok.lower() not in instr and tok.lower() != c]
            for v in dict.fromkeys(frag):
                obs_first, _, w = observed_first(v)
                if obs_first:
                    cls, where = "observation", [f"contains observed {v[:60]!r}"] + w[:2]
                    break
        # review 2 fix 7: identifiers copied from the instruction (a login account, its upper-cased alias, a token
        # claim or label that contains it) are instance data whatever the class above
        ids = sorted(i for i in instr_ids if i in c)
        out.append({"value": lit.value, "cls": cls, "where": where, "context": lit.context, "instr_ids": ids})
    return out


def mine_sequences(traces: Iterable[Trace], adapter: Any, **kw: Any) -> list[Any]:
    """SWM3 (additive): recurring multi-action subsequences over normalised action signatures, with value-flow
    closure, parameterisation, a usefulness score and near-duplicate suppression (mining.mine). Effect units above
    are unchanged; ``mining.compare`` reports how the two differ on the same traces."""
    from .mining import mine
    return mine(traces, adapter, **kw)


__all__ = ["ValueOrigin", "EffectUnit", "Family", "RecurringSequence", "leaves", "get_path", "request_values",
           "mine_sequences",
           "trace_origin", "backward_slice", "effect_units", "discover", "families", "recurring_sequences",
           "rank_units", "classify_literals", "instance_fragment", "identifier_like", "instruction_identifiers"]
