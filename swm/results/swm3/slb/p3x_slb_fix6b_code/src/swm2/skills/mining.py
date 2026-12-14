"""SWM3: discovery by sequence mining (additive to discovery.py's effect units; re-exported there).

Deterministic, LLM-free mining of RECURRING MULTI-ACTION SUBSEQUENCES over normalised action signatures across
successful traces:

* **signature** of a step: read / write, the catalogue id (or action key) it addresses, and the sorted top-level
  field names of its request -- no values (``signature``);
* **candidates** per trace: every contiguous window of 2..``max_len`` agent steps that holds a write, and, per
  write (and per run of consecutive writes), its VALUE-FLOW CLOSURE: the write, the earlier steps whose
  observations supplied values of its request (discovery.backward_slice, transitively) and the later reads that use
  an id the write returned -- a gapped subsequence that is closed under value flow by construction;
* a **pattern** is a signature sequence with occurrences in successful traces of at least ``min_support`` DISTINCT
  TASK INSTANCES (``Trace.instance_ref``; audit round 2, SK-16: the same instance run twice -- a re-run, a retry,
  two arms of an experiment -- is ONE observation of the procedure, and its recipient / subject / body must not be
  baked in as "constants"). One trace per instance (the first by trace id) parameterises the pattern, so a
  ``const`` is a value that is equal across distinct instances and that no observation outside the pattern
  supplied; everything else is a slot (``param`` / ``flow``);
* **variable arguments**: every significant request value of every step is classed across the occurrences as a
  ``flow`` (supplied by the observation of an earlier step of the pattern), a ``const`` (the same in every
  occurrence) or a ``param`` (varies; slots that always carry the same value share one parameter). A value supplied
  by an observation OUTSIDE the pattern is a parameter with a **prerequisite** (the signature that produced it);
* **resulting state change**: the pattern's writes and, where the same read brackets a write, the response fields
  that differ after it in every occurrence;
* **cohesion**: a pattern is ``cohesive`` when value flow connects ALL its steps (a parameter shared by two steps,
  or a ``flow``): one procedure, not two unrelated ones that merely happen to be adjacent in the traces. Cohesive
  patterns rank first and absorb the looser windows around them;
* **usefulness** = frequency (supporting traces) x actions saved (length - 1) x failure-proneness of doing the
  sequence by hand (1 + the share of failed attempts among all steps, in ALL traces, that carry one of its
  signatures);
* **near-duplicate suppression**: candidates with the same writes whose signature sets overlap (Jaccard >=
  ``dup_jaccard``, or one is a subsequence of the other) and that occur in mostly the same traces collapse into
  the best one (cohesive first, then closed, then score, then length), and a non-cohesive window whose writes are
  all covered by cohesive patterns is absorbed by one of them; the absorbed ids are kept on the survivor.

``compare`` reports how this differs from effect-unit discovery on the same traces.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
from typing import Any, Iterable

from .capture import Trace, TraceStep
from .discovery import (_obs_json, _significant, backward_slice, discover, families, leaves, recurring_sequences,
                        trace_origin)


@dataclasses.dataclass
class MinedPattern:
    pattern_id: str
    sigs: tuple[str, ...]
    support: list[str]                         # trace ids (successful traces holding an occurrence)
    occurrences: list[dict[str, Any]]          # {trace_id, instance_ref, steps: [step index i]} (one per trace)
    params: list[dict[str, Any]]               # {name, slots: [[pos, path]], examples, prerequisite}
    consts: list[dict[str, Any]]               # {pos, path, value}
    flows: list[dict[str, Any]]                # {pos, path, from_pos}
    prerequisites: list[str]
    state_change: dict[str, Any]
    closed: bool
    gapped: bool
    score: float
    score_parts: dict[str, float]
    absorbed: list[str] = dataclasses.field(default_factory=list)
    cohesive: bool = False

    @property
    def n_writes(self) -> int:
        return sum(1 for s in self.sigs if s.startswith("W:"))

    def unit_ids(self) -> list[str]:
        """The effect-unit ids (``<trace id>#<write step>``) of the writes of each occurrence, source first."""
        out = []
        for occ in self.occurrences:
            out += [f"{occ['trace_id']}#{i}" for i, s in zip(occ["steps"], self.sigs) if s.startswith("W:")]
        return out

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["sigs"] = list(self.sigs)
        return d


def _agent(st: TraceStep) -> bool:
    return not str(st.source).startswith(("probe", "skill:"))


def signature(st: TraceStep, adapter: Any, cat: Any = None) -> str:
    """Normalised action signature (no values): ``R|W:<catalogue id or action key>|<sorted request fields>``."""
    cat = cat if cat is not None else adapter.catalogue()
    try:
        req = adapter.normalize_request(st.action, st.args)
        ak = adapter.action_key(st.action, st.args)
        write = bool(adapter.is_write(st.action, st.args))
    except Exception:  # noqa: BLE001 -- an unparsable request keeps its tool name
        req, ak, write = {"args": st.args}, st.action, False
    cid = ak
    if " " in ak:
        m, u = ak.split(" ", 1)
        ents = cat.match(m, u)
        if len(ents) == 1:
            cid = ents[0].id
    else:                                                      # a plain tool: its catalogue id, as in unit keys
        ids = cat.ground(ak)
        if len(ids) == 1 and ids[0] in cat.by_id:
            cid = ids[0]
    body = req.get("body") if isinstance(req.get("body"), dict) else (req.get("args") or {})
    fields = sorted(str(k) for k in body) if isinstance(body, dict) else []
    return f"{'W' if write else 'R'}:{cid}|{','.join(fields)}"


def _values(st: TraceStep) -> list[tuple[str, Any]]:
    return [(p, v) for p, v in leaves(st.args, "args") if _significant(v)]


def _closure(trace: Trace, pos: list[int], sigs: list[str]) -> list[int]:
    """Positions of the value-flow closure of the writes at ``pos``: their backward slices and the later reads that
    use a value those writes returned."""
    idx = {s.i: n for n, s in enumerate(trace.steps)}
    keep = set(pos)
    for p in pos:
        sl, _ = backward_slice(trace, p, _values(trace.steps[p]))
        keep |= {idx[i] for i in sl if i in idx and _agent(trace.steps[idx[i]]) and trace.steps[idx[i]].ok}
    for p in pos:
        j = _obs_json(trace.steps[p].obs)
        made = {str(v) for _, v in leaves(j) if _significant(v)} if j is not None else set()
        for q in range(p + 1, len(trace.steps)):
            st = trace.steps[q]
            if not (_agent(st) and st.ok) or sigs[q].startswith("W:"):
                continue
            if any(str(v) in made for _, v in _values(st)):
                keep.add(q)
    return sorted(keep)


def _candidates(trace: Trace, sigs: list[str], max_len: int) -> list[tuple[list[int], bool]]:
    """(positions, gapped) of every candidate occurrence of one trace."""
    ok = [n for n, st in enumerate(trace.steps) if _agent(st) and st.ok]
    out: dict[tuple[int, ...], bool] = {}
    for a in range(len(ok)):                                   # contiguous windows (in the agent's successful steps)
        for n in range(2, max_len + 1):
            w = ok[a:a + n]
            if len(w) == n and any(sigs[p].startswith("W:") for p in w):
                out.setdefault(tuple(w), False)
    writes = [p for p in ok if sigs[p].startswith("W:")]
    for a in range(len(writes)):                               # value-flow closures of 1..3 consecutive writes
        for b in range(a + 1, min(a + 3, len(writes)) + 1):
            c = _closure(trace, writes[a:b], sigs)
            if 2 <= len(c) <= max_len:
                gap = any(y - x > 1 for x, y in zip(c, c[1:]))
                out[tuple(c)] = out.get(tuple(c), False) or gap
    return [(list(k), v) for k, v in out.items()]


def _slots(trace: Trace, pos: list[int]) -> dict[tuple[int, str], dict[str, Any]]:
    """Every significant request value of an occurrence: where it came from."""
    idx = {s.i: n for n, s in enumerate(trace.steps)}
    out = {}
    for j, p in enumerate(pos):
        for path, v in _values(trace.steps[p]):
            origin, k = trace_origin(v, trace, p)
            src = idx.get(k) if k is not None else None
            out[(j, path)] = {"value": v, "origin": origin, "from": pos.index(src) if src in pos else None,
                              "external": src if (src is not None and src not in pos) else None}
    return out


def _state_change(traces: dict[str, Trace], occs: list[dict[str, Any]], sigs: tuple[str, ...]) -> dict[str, Any]:
    writes = [s for s in sigs if s.startswith("W:")]
    changed: set[str] | None = None
    for occ in occs:
        tr = traces[occ["trace_id"]]
        by_i = {s.i: s for s in tr.steps}
        seen: dict[str, Any] = {}
        diff: set[str] = set()
        wrote = False
        for i, sg in zip(occ["steps"], sigs):
            st = by_i[i]
            if sg.startswith("W:"):
                wrote = True
                continue
            k = sg + json.dumps(st.args, sort_keys=True, default=str)
            j = _obs_json(st.obs)
            if not isinstance(j, dict):
                continue
            if k in seen and wrote:
                diff |= {f for f in set(j) | set(seen[k]) if j.get(f) != seen[k].get(f)}
            elif not wrote:
                seen[k] = j
        changed = diff if changed is None else changed & diff
    made: set[str] | None = None
    for occ in occs:
        tr = traces[occ["trace_id"]]
        by_i = {s.i: s for s in tr.steps}
        keys: set[str] = set()
        for i, sg in zip(occ["steps"], sigs):
            j = _obs_json(by_i[i].obs) if sg.startswith("W:") else None
            if isinstance(j, dict):
                keys |= {str(k) for k in j}
        made = keys if made is None else made & keys
    return {"writes": writes, "changed_fields": sorted(changed or []), "returns": sorted(made or [])[:12]}


def _subseq(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    it = iter(b)
    return all(x in it for x in a)


def mine(traces: Iterable[Trace], adapter: Any, *, min_support: int = 2, max_len: int = 6,
         dup_jaccard: float = 0.6, suppress: bool = True, require_write: bool = True) -> list[MinedPattern]:
    """Recurring multi-action patterns over the successful traces, best first (see the module docstring)."""
    traces = list(traces)
    by_id = {t.trace_id: t for t in traces}
    cat = adapter.catalogue()
    sig_of = {t.trace_id: [signature(s, adapter, cat) for s in t.steps] for t in traces}
    attempts: collections.Counter = collections.Counter()
    failed: collections.Counter = collections.Counter()
    for t in traces:                                           # failure-proneness is counted over ALL traces
        for st, sg in zip(t.steps, sig_of[t.trace_id]):
            if _agent(st):
                attempts[sg] += 1
                failed[sg] += int(not st.ok)
    occs: dict[tuple[str, ...], dict[str, tuple[list[int], bool]]] = collections.defaultdict(dict)
    n_occ: collections.Counter = collections.Counter()
    for t in traces:
        if not t.success:
            continue
        sigs = sig_of[t.trace_id]
        for pos, gapped in _candidates(t, sigs, max_len):
            key = tuple(sigs[p] for p in pos)
            if require_write and not any(s.startswith("W:") for s in key):
                continue
            n_occ[key] += 1
            occs[key].setdefault(t.trace_id, (pos, gapped))    # the first occurrence of each trace parameterises
    out: list[MinedPattern] = []
    for key, per in occs.items():
        # SK-16: support is counted in DISTINCT INSTANCES; one trace per instance carries the occurrence
        first: dict[str, str] = {}
        for tid in sorted(per):
            first.setdefault(str(by_id[tid].instance_ref or tid), tid)
        if len(first) < min_support:
            continue
        tids = sorted(first.values())
        slot_maps = [_slots(by_id[t], per[t][0]) for t in tids]
        common = set(slot_maps[0])
        for m in slot_maps[1:]:
            common &= set(m)
        params: dict[str, dict[str, Any]] = {}
        consts, flows, prereq = [], [], set()
        closed = True
        for slot in sorted(common):
            xs = [m[slot] for m in slot_maps]
            if all(x["from"] is not None for x in xs) and len({x["from"] for x in xs}) == 1:
                flows.append({"pos": slot[0], "path": slot[1], "from_pos": xs[0]["from"]})
                continue
            vals = [json.dumps(x["value"], sort_keys=True, default=str) for x in xs]
            ext = [x["external"] for x in xs]
            if len(set(vals)) == 1 and not any(e is not None for e in ext):
                consts.append({"pos": slot[0], "path": slot[1], "value": xs[0]["value"]})
                continue
            vec = json.dumps(vals)
            p = params.setdefault(vec, {"name": "", "slots": [], "examples": [x["value"] for x in xs][:3],
                                        "prerequisite": ""})
            p["slots"].append([slot[0], slot[1]])
            if all(e is not None for e in ext):
                closed = False
                srcs = {sig_of[t][e] for t, e in zip(tids, ext)}
                if len(srcs) == 1:
                    p["prerequisite"] = f"value read from {next(iter(srcs))}"
                    prereq.add(p["prerequisite"])
        used: collections.Counter = collections.Counter()
        plist = []
        for p in params.values():
            base = p["slots"][0][1].split(".")[-1].split("[")[0] or "value"
            used[base] += 1
            p["name"] = base if used[base] == 1 else f"{base}_{used[base]}"
            plist.append(p)
        if key[0].startswith("R:"):
            prereq.add(f"{key[0].split('|')[0][2:]} must answer (the pattern starts with this read)")
        comp = list(range(len(key)))                          # union-find over the steps, joined by value flow

        def find(x: int) -> int:
            while comp[x] != x:
                x = comp[x]
            return x
        for p in plist:
            for a, _ in p["slots"][1:]:
                comp[find(a)] = find(p["slots"][0][0])
        for f in flows:
            comp[find(f["pos"])] = find(f["from_pos"])
        cohesive = len({find(i) for i in range(len(key))}) == 1
        freq = len(tids)
        saved = len(key) - 1
        att = sum(attempts[s] for s in set(key))
        prone = 1.0 + (sum(failed[s] for s in set(key)) / att if att else 0.0)
        out.append(MinedPattern(
            "mp-" + hashlib.sha256(json.dumps(key).encode()).hexdigest()[:12], key, tids,
            [{"trace_id": t, "instance_ref": by_id[t].instance_ref,
              "steps": [by_id[t].steps[p].i for p in per[t][0]]} for t in tids],
            plist, consts, flows, sorted(prereq), {}, closed, any(per[t][1] for t in tids),
            round(freq * saved * prone, 4), {"frequency": freq, "actions_saved": saved,
                                             "failure_proneness": round(prone, 4),
                                             "occurrences": n_occ[key], "traces": len(per)}, cohesive=cohesive))
    for m in out:
        m.state_change = _state_change(by_id, m.occurrences, m.sigs)
    out.sort(key=_rank)
    return collapse(out, dup_jaccard) if suppress else out


def _rank(m: MinedPattern) -> tuple:
    return (-int(m.cohesive), -m.score, -int(m.closed), -len(m.sigs), m.sigs)


def _shape(sigs: tuple[str, ...]) -> tuple[tuple[str, frozenset[str]], ...]:
    """(read/write + operation, request field names) of each step of a signature sequence."""
    out = []
    for s in sigs:
        op, _, fields = s.partition("|")
        out.append((op, frozenset(f for f in fields.split(",") if f)))
    return tuple(out)


def field_variants(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    """Audit round 2 (SK-17): the SAME procedure with and without optional request fields -- the same operations in
    the same order, and at every step the field names of one are a subset of the other's."""
    sa, sb = _shape(a), _shape(b)
    return a != b and len(sa) == len(sb) and all(x[0] == y[0] and (x[1] <= y[1] or y[1] <= x[1])
                                                 for x, y in zip(sa, sb))


def collapse(patterns: list[MinedPattern], dup_jaccard: float = 0.6) -> list[MinedPattern]:
    """Near-duplicate suppression: same writes, overlapping signatures and supporting traces -> the best one; and
    optional-field variants of one procedure (``field_variants``) -> one candidate, whatever traces they occur in
    (the variants never share a trace step, so trace overlap cannot be asked of them)."""
    ranked = sorted(patterns, key=lambda m: (-int(m.cohesive), -int(m.closed), -m.score, -len(m.sigs), m.sigs))
    kept: list[MinedPattern] = []
    for m in ranked:
        w = sorted(s for s in m.sigs if s.startswith("W:"))
        dup = None
        for k in kept:
            if field_variants(m.sigs, k.sigs):
                dup = k
                break
            if sorted(s for s in k.sigs if s.startswith("W:")) != w:
                continue
            a, b = set(m.sigs), set(k.sigs)
            ta, tb = set(m.support), set(k.support)
            near = len(a & b) / len(a | b) >= dup_jaccard or _subseq(m.sigs, k.sigs) or _subseq(k.sigs, m.sigs)
            if near and len(ta & tb) / len(ta | tb) >= 0.5:
                dup = k
                break
        if dup is None and not m.cohesive:
            # a window that only adds steps unrelated by value flow to writes that cohesive patterns already cover
            # (two procedures that happen to be adjacent, a write and a stray read) is absorbed by the cohesive
            # pattern of its last write that shares its traces
            covered = {s for k in kept if k.cohesive for s in k.sigs if s.startswith("W:")}
            if w and set(w) <= covered:
                ta = set(m.support)
                dup = next((k for k in kept if k.cohesive and w[-1] in k.sigs
                            and len(ta & set(k.support)) / len(ta | set(k.support)) >= 0.5), None) or \
                    next((k for k in kept if k.cohesive and set(k.sigs) & set(w)
                          and len(ta & set(k.support)) / len(ta | set(k.support)) >= 0.5), None)
        if dup is None:
            kept.append(m)
        else:
            dup.absorbed = sorted(set(dup.absorbed) | {m.pattern_id} | set(m.absorbed))
            if field_variants(m.sigs, dup.sigs):
                opt = sorted({f"{i}:{f}" for i, (x, y) in enumerate(zip(_shape(m.sigs), _shape(dup.sigs)))
                              for f in x[1] ^ y[1]})
                dup.score_parts = {**dup.score_parts, "optional_fields": opt,
                                   "variant_support": sorted(set(dup.score_parts.get("variant_support", []))
                                                             | set(m.support))}
    return sorted(kept, key=_rank)


def compare(traces: Iterable[Trace], adapter: Any, *, min_support: int = 2, max_len: int = 6) -> dict[str, Any]:
    """Effect-unit discovery vs sequence mining on the same traces (numbers only)."""
    traces = list(traces)
    units = discover(traces, adapter)
    fams = families(units, min_traces=min_support)
    seqs = recurring_sequences(units, min_traces=min_support)
    raw = mine(traces, adapter, min_support=min_support, max_len=max_len, suppress=False)
    kept = collapse(list(raw))
    fam_keys = {f.key.split("|")[0] for f in fams}
    mined_writes = {s.split("|")[0][2:] for m in kept for s in m.sigs if s.startswith("W:")}
    return {
        "traces": len(traces), "successful_traces": sum(1 for t in traces if t.success),
        "effect_units": {"units": len(units), "unit_keys": len({u.key for u in units}),
                         "families_min_support": len(fams),
                         "recurring_unit_key_sequences": len(seqs),
                         "mean_slice_len": round(sum(len(u.slice_steps) + 1 for u in units) / len(units), 2)
                         if units else 0.0},
        "mining": {"patterns_before_suppression": len(raw), "patterns_after_suppression": len(kept),
                   "collapsed": len(raw) - len(kept),
                   "multi_write": sum(1 for m in kept if m.n_writes > 1),
                   "single_write_with_reads": sum(1 for m in kept if m.n_writes == 1),
                   "cohesive": sum(1 for m in kept if m.cohesive),
                   "closed": sum(1 for m in kept if m.closed), "gapped": sum(1 for m in kept if m.gapped),
                   "with_parameters": sum(1 for m in kept if m.params),
                   "with_prerequisites": sum(1 for m in kept if m.prerequisites),
                   "mean_len": round(sum(len(m.sigs) for m in kept) / len(kept), 2) if kept else 0.0,
                   "top": [{"id": m.pattern_id, "sigs": [s[:70] for s in m.sigs], "support": len(m.support),
                            "score": m.score, "params": len(m.params)} for m in kept[:5]]},
        "overlap": {"family_write_ids": len(fam_keys), "covered_by_a_mined_pattern": len(fam_keys & mined_writes),
                    "mined_write_ids_without_family": len(mined_writes - fam_keys)},
    }


__all__ = ["MinedPattern", "signature", "mine", "collapse", "compare", "field_variants"]
