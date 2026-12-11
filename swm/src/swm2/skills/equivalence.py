"""Normalised request equivalence (diagnosis §4.2 stage 7, §1.5 "key-level equivalence is blind").

A write is compared as the environment adapter normalises it (``normalize_request``: on AB ``{key, method, url,
params, body}`` with canonical JSON, Gmail ``raw`` decoded to MIME fields), then:

* every value is folded (``norm_value``: strings stripped, CRLF -> LF, numeric strings -> numbers, ints and floats
  compared as numbers). Lists are compared IN ORDER (rows and columns of a sheet, recipients in a header are
  ordered data; review fix 3: sorting them let reversed rows/columns pass). Where an adapter knows a list is a set
  (e.g. the MIME recipient lists), it canonicalises it itself;
* **generated ids are tokenised**: an id-like value (key ``id``, ``gid``, ``*_id``, ``*Id``, ``resourceName``) that
  first appears in a *write response* and nowhere earlier in the run (request or observation) is replaced, wherever
  it appears later (URL segments, body, params), by ``<gen:KEY@H#N.FIELD>``: KEY is the action key of the producing
  write, H a digest of the producing write's normalised request (with earlier generated ids already tokenised), N
  its ordinal among the run's producing writes with that same KEY and H (so only among identical requests), FIELD
  the id's key in the response. So the second run's freshly generated task gid matches the first run's, two ids
  produced by two different writes to the same endpoint stay distinct (review fix 3: swapped DM channels were
  indistinguishable with a per-endpoint token), and the token does not depend on the ORDER in which the writes ran
  (review 2 fix 3: with an ordinal per key, a skill that opened the two DMs in reverse order and swapped the
  routing passed (N2), and the honest reverse-order skill failed (N2c)).

``compare(skill_writes, reference_writes, require_all)``: pass when the skill's writes are a sub-multiset of the
reference writes (a unit skill reproduces part of an episode), and, with ``require_all``, when every reference
write is reproduced (the case's reference is exactly the unit). A skill that declares write effects and makes no
write fails. Unmatched writes get a field-level diff against the closest reference write with the same key (e.g.
``body.data.tags missing``) -- the diagnosis's #2 finding, from agent-visible requests alone.

One tolerance, reported as a flag and never silent: two writes to the same URL that differ only by boolean/null
fields that the REFERENCE sends and the skill omits, at the top level of ``body`` or ``params`` (API option flags,
e.g. Google Ads ``enablePartialFailure: true`` sent by the agent and omitted by the skill), are matched. A field the
skill adds is never tolerated (review fix 6: an added ``includeSpamTrash: true`` passed), nor is a nested one. Every
string and number must agree, and booleans present on both sides must agree. Known blind spot: a skill that omits a
semantic top-level boolean (``completed: true``) passes with a flag.

The value folding follows CUAWright's ``_norm`` (SF/update.py:56; MIT, see NOTICE), adapted to request trees.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import re
from typing import Any, Callable, Iterable

NUM_RE = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")
ID_KEY_RE = re.compile(r"^(id|gid|resourceName|resource_name|.*_id|.*Id|.*_gid)$")
MIN_GEN_LEN = 4


def norm_value(v: Any, *, ordered_lists: bool = True) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.replace("\r\n", "\n").strip()
        if NUM_RE.fullmatch(s) and len(s) < 16 and not (len(s) > 1 and s[0] == "0" and s[1].isdigit()):
            try:
                return float(s)
            except ValueError:
                return s
        return s
    if isinstance(v, dict):
        return {str(k): norm_value(x, ordered_lists=ordered_lists) for k, x in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        items = [norm_value(x, ordered_lists=ordered_lists) for x in v]
        if not ordered_lists:
            items.sort(key=lambda x: json.dumps(x, sort_keys=True, default=str))
        return items
    return str(v)


def canon(x: Any) -> str:
    return json.dumps(x, sort_keys=True, default=str, ensure_ascii=False)


def _leaves(x: Any, path: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def _id_leaves(x: Any, key: str = "", path: str = "") -> Iterable[tuple[str, str]]:
    """(path of the id field in the response, id value) for every id-like leaf."""
    if isinstance(x, dict):
        for k, v in x.items():
            p = f"{path}.{k}" if path else str(k)
            if isinstance(v, (str, int)) and not isinstance(v, bool) and ID_KEY_RE.match(str(k)):
                yield p, str(v)
            else:
                yield from _id_leaves(v, str(k), p)
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _id_leaves(v, key, f"{path}[{i}]")


def _obs_json(obs: Any) -> Any:
    for _ in range(2):
        if isinstance(obs, str):
            s = obs.strip()
            if s[:1] in "{[\"":
                try:
                    obs = json.loads(s)
                    continue
                except ValueError:
                    return None
            return None
    return obs if isinstance(obs, (dict, list)) else None


@dataclasses.dataclass
class Step:
    """One executed action as the agent saw it (from a trace or from the broker log)."""
    action: str
    args: dict[str, Any]
    ok: bool
    obs: str
    write: bool
    key: str = ""


def generated_ids(steps: list[Step], *, only: set[int] | None = None,
                  normalize: Callable[[str, dict], Any] | None = None) -> dict[str, str]:
    """Ids first seen in a successful write's response (and nowhere earlier in the run) -> token
    ``<gen:KEY@H#N.FIELD>`` (H = digest of the producing write's request, normalised by ``normalize`` -- the
    adapter's ``normalize_request`` -- when given, with the ids generated before it tokenised; N = ordinal among
    the counted producing writes with the same KEY and H). The token names the producing write by its content,
    not by its position in the run (review 2 fix 3).
    ``only``: positions (in ``steps``) of the writes whose generated ids count. An id generated by a write OUTSIDE
    the replayed slice reaches the skill as a literal argument, so it must stay literal in the reference too.

    Review 3 (R5): H leaves out top-level boolean fields (option flags ``compare`` tolerates) EXCEPT where two
    producing writes of the same run differ only by them (``closed: true`` / ``false``): those keep them, so their ids
    are told apart by content, not by creation order."""
    _, groups = _scan(steps, only, normalize, keep_bool=set(), placeholder=True)
    by_d0: dict[str, set[str]] = {}
    for j, (d0, d1) in groups.items():
        by_d0.setdefault(d0, set()).add(d1)
    keep = {j for j, (d0, _) in groups.items() if len(by_d0[d0]) > 1}
    out, _ = _scan(steps, only, normalize, keep_bool=keep, placeholder=False)
    return out


def _scan(steps: list[Step], only: set[int] | None, normalize: Callable[[str, dict], Any] | None, *,
          keep_bool: set[int], placeholder: bool) -> tuple[dict[str, str], dict[int, tuple[str, str]]]:
    seen_text = ""
    out: dict[str, str] = {}
    skip: set[str] = set()
    ordinal: dict[str, int] = {}
    views: dict[int, tuple[str, str]] = {}
    for j, s in enumerate(steps):
        req_text = canon(s.args)
        if s.write and s.ok:
            counted = only is None or j in only
            base = ""
            if counted:
                try:
                    req = normalize(s.action, s.args) if normalize is not None else s.args
                except Exception:  # noqa: BLE001 -- an unnormalisable request is hashed as sent
                    req = s.args
                tok = {v: "<gen>" for v in out} if placeholder else out
                v = norm_value(_tokenise(req, tok))
                d0 = hashlib.sha256(canon(_digest_view(v)).encode()).hexdigest()[:12]
                d1 = hashlib.sha256(canon(_digest_view(v, keep_bool=True)).encode()).hexdigest()[:12]
                views[j] = (f"{_tokenise(s.key, tok)}@{d0}", d1)
                digest = d1 if j in keep_bool else d0
                base = f"{_tokenise(s.key, out)}@{digest}"
                ordinal[base] = ordinal.get(base, 0) + 1
            res = _obs_json(s.obs)
            for path, v in _id_leaves(res) if res is not None else []:
                if len(v) >= MIN_GEN_LEN and v not in out and v not in skip and v not in seen_text \
                        and v not in req_text:
                    if counted:
                        field = re.sub(r"\[\d+\]", "[]", path)
                        out[v] = f"<gen:{base}#{ordinal[base]}.{field}>"
                    else:
                        skip.add(v)
        seen_text += "\n" + req_text + "\n" + str(s.obs)
    return out, views


def _digest_view(req: Any, *, keep_bool: bool = False) -> Any:
    """The part of a normalised request that names its generated ids: top-level null fields of ``body`` /
    ``params`` / ``args`` are left out (null = absent), and so are top-level booleans unless ``keep_bool``:
    ``compare`` tolerates the reference sending option flags the skill omits, and such a tolerated write must not
    rename the ids it produced. ``generated_ids`` keeps them where they are what tells two writes apart (R5)."""
    if not isinstance(req, dict):
        return req
    out = dict(req)
    for k in ("body", "params", "args"):
        if isinstance(out.get(k), dict):
            out[k] = {f: v for f, v in out[k].items() if not (v is None or (isinstance(v, bool) and not keep_bool))}
    return out


def _tokenise(x: Any, gen: dict[str, str]) -> Any:
    if not gen:
        return x
    order = sorted(gen, key=len, reverse=True)
    if isinstance(x, str):
        for v in order:
            if v in x:
                x = x.replace(v, gen[v])
        return x
    if isinstance(x, dict):
        return {k: _tokenise(v, gen) for k, v in x.items()}
    if isinstance(x, list):
        return [_tokenise(v, gen) for v in x]
    return x


def normalised_writes(steps: list[Step], adapter: Any, *, ordered_lists: bool = True,
                      gen: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """The successful writes of a run, normalised and with generated ids tokenised (also inside the key).
    ``gen``: a token map computed over a longer run (when only some of its writes are wanted)."""
    gen = generated_ids(steps, normalize=adapter.normalize_request) if gen is None else gen
    out = []
    for s in steps:
        if not (s.write and s.ok):
            continue
        req = adapter.normalize_request(s.action, s.args)
        req = _tokenise(req, gen)
        out.append(norm_value(req, ordered_lists=ordered_lists))
    return out


@dataclasses.dataclass
class Equivalence:
    ok: bool
    matched: int
    n_skill: int
    n_reference: int
    extra: list[dict[str, Any]]           # skill writes with no reference counterpart
    missing: list[dict[str, Any]]         # reference writes not reproduced (counted only with require_all)
    diffs: list[str]                      # field-level explanation of every extra write
    reasons: list[str]
    flags: list[str] = dataclasses.field(default_factory=list)   # matched up to option flags (reported, not failed)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "matched": self.matched, "n_skill": self.n_skill, "n_reference": self.n_reference,
                "extra": [e.get("key") for e in self.extra], "missing": [m.get("key") for m in self.missing],
                "diffs": self.diffs, "reasons": self.reasons, "flags": self.flags}


def field_diff(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    """What write ``a`` (skill) lacks / adds / changes relative to write ``b`` (reference)."""
    la = dict(_leaves({k: v for k, v in a.items() if k not in ("key", "method", "url")}))
    lb = dict(_leaves({k: v for k, v in b.items() if k not in ("key", "method", "url")}))
    out = []
    # collapse list elements to their container for readability
    for p in sorted(set(lb) - set(la)):
        out.append(f"{p} missing (reference {json.dumps(lb[p], default=str)[:80]})")
    for p in sorted(set(la) - set(lb)):
        out.append(f"{p} not in reference (skill {json.dumps(la[p], default=str)[:80]})")
    for p in sorted(set(la) & set(lb)):
        if la[p] != lb[p]:
            out.append(f"{p} differs: skill {json.dumps(la[p], default=str)[:60]} vs reference "
                       f"{json.dumps(lb[p], default=str)[:60]}")
    if a.get("url") != b.get("url"):
        out.insert(0, f"url differs: {a.get('url')} vs {b.get('url')}")
    return out


_OPTION_PATH = re.compile(r"^(body|params|args)\.[^.\[\]]+$")


def _option_only_diff(a: dict[str, Any], b: dict[str, Any]) -> list[str] | None:
    """If skill write ``a`` and reference write ``b`` differ only by boolean/null fields that the reference has and
    the skill omits, at the top level of ``body`` / ``params`` / a plain tool's ``args`` (API option flags such as ``enablePartialFailure``),
    the list of those fields; else None. A field only the skill sends is never tolerated. Boolean fields present on
    both sides must be equal; every string and number must be equal (they carry the effect's data: the same notion
    of a significant value as discovery.request_values)."""
    if a.get("key") != b.get("key") or a.get("url") != b.get("url"):
        return None
    la = dict(_leaves({k: v for k, v in a.items() if k not in ("key", "method", "url")}))
    lb = dict(_leaves({k: v for k, v in b.items() if k not in ("key", "method", "url")}))
    if set(la) - set(lb):
        return None                                # the skill sends something the reference does not
    out = []
    for p in set(lb) - set(la):
        v = lb[p]
        if not (isinstance(v, bool) or v is None) or not _OPTION_PATH.match(p):
            return None
        out.append(f"{p} (reference only: {json.dumps(v)})")
    if any(la[p] != lb[p] for p in set(la) & set(lb)):
        return None
    return sorted(out)


def compare(skill: list[dict[str, Any]], reference: list[dict[str, Any]], *, require_all: bool,
            declares_writes: bool = True) -> Equivalence:
    ref_c = collections.Counter(canon(r) for r in reference)
    sk_c = collections.Counter(canon(s) for s in skill)
    common = sk_c & ref_c
    extra_c = sk_c - common
    missing_c = ref_c - common
    by_c = {canon(x): x for x in list(skill) + list(reference)}
    extra = [by_c[c] for c in extra_c.elements()]
    missing = [by_c[c] for c in missing_c.elements()]
    # second pass: equal up to optional boolean/null flags -> matched, with a flag
    flags: list[str] = []
    matched = sum(common.values())
    still_extra = []
    for e in extra:
        hit = None
        for i, m in enumerate(missing):
            d = _option_only_diff(e, m)
            if d is not None:
                hit = i
                flags.append(f"{e.get('key')}: equal up to option flag(s) " + ", ".join(d))
                break
        if hit is None:
            still_extra.append(e)
        else:
            missing.pop(hit)
            matched += 1
    extra = still_extra
    diffs: list[str] = []
    for e in extra:
        same = [m for m in missing if m.get("key") == e.get("key")] or \
               [r for r in reference if r.get("key") == e.get("key")]
        if not same:
            diffs.append(f"{e.get('key')}: no reference write to this endpoint")
            continue
        best = min(same, key=lambda r: len(field_diff(e, r)))
        diffs.append(f"{e.get('key')}: " + "; ".join(field_diff(e, best)[:8]))
    reasons = []
    if extra:
        reasons.append(f"{len(extra)} write(s) not in the reference: " + " | ".join(diffs)[:600])
    if require_all and missing:
        reasons.append(f"{len(missing)} reference write(s) not reproduced: "
                       + ", ".join(str(m.get("key")) for m in missing)[:300])
    if declares_writes and not skill and reference:
        reasons.append("the skill declares writes but made none")
    ok = not reasons
    return Equivalence(ok, matched, len(skill), len(reference), extra,
                       missing if require_all else [], diffs, reasons, flags)


__all__ = ["norm_value", "canon", "Step", "generated_ids", "normalised_writes", "Equivalence", "field_diff",
           "compare"]
