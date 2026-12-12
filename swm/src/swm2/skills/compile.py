"""SWM3 thick skills: DETERMINISTIC compilation of whole units of work from repeated experience (no LLM).

Two kinds of skill are compiled from the captured traces of real task instances; both are plain interpreter-dialect
code produced by a template from a declarative, JSON ``spec`` (``render(spec)``), and both go through the WHOLE
admission ladder like any other candidate (static gate, L1, rules, contract rung, L2 on >= 2 other real instances):

* GATHER (read-only) -- ``mine_gather``: the lookups an agent makes again and again for one kind of request. A
  ``root`` read whose arguments come from the task text (its parameters); ``flow`` reads whose arguments are fields
  of an earlier read's answer (``get_account_details(account_id = case.account_id)``), each guarded by the presence
  of that field, so ONE skill serves every sub-kind of the request; and ``const`` reads whose arguments are the same
  literals in several instances (a documentation section), attached to the root field whose presence they go with.
  The skill performs all of them and returns ``{slot: what that read answered}``. It contains no write.
* ACT (writing) -- ``mine_act``: the mechanical part of a decision write. EVERY request field of the write is a
  parameter chosen by the agent (the decision's reason / code included: no policy logic and no instance literal is
  inside the skill); the skill reads the object, makes the write, reads it back and checks that the read changed.
  The values a categorical parameter may take are the ones seen in the real instances the skill is validated on;
  they are a precondition of its CONTRACT (``ParamIn``), not code.

Provenance. A compiled record carries ``Provenance(kind="compiled", transform=<compiler id>)`` and its spec in
``meta["compiled"]``; ``SkillLibrary.verify_provenance`` accepts it only if ``render(spec)`` IS the record's code (the
code of a compiled skill is a function of its spec, nothing else can be in it), the spec validates (``check_spec``:
for a gather spec, no operation outside the reads it lists) and the record names the real trace steps it was mined
from. Nothing here admits anything: admission is the ladder's.
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from typing import Any, Iterable

from .capture import Trace, TraceStep
from .discovery import _obs_json
from .envs import _canon

GATHER = "gather/1"
ACT = "act/1"
_IDENT = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_PY = {"str": "str", "int": "int", "float": "float", "bool": "bool"}
MAX_CONST_READS = 6
MAX_FLOW_READS = 8


def spec_digest(spec: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:16]


def obs_digest(obs: Any) -> str:
    """Digest of an observation / returned value as data (JSON text and its parsed form digest alike)."""
    return hashlib.sha256(json.dumps(_canon(obs), sort_keys=True, default=str).encode()).hexdigest()[:20]


def request_id(op: str, args: dict[str, Any]) -> str:
    return op + " " + json.dumps(_canon(dict(args or {})), sort_keys=True, default=str)


def _ptype(v: Any) -> str | None:
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    return None


def _agent(st: TraceStep) -> bool:
    return not str(st.source).startswith(("probe", "skill:"))


def _read_ops(adapter: Any) -> set[str]:
    """Plain tools the agent-visible catalogue lists as reads."""
    out = set()
    for e in adapter.catalogue().entries:
        if str(e.id).startswith("tool:") and e.is_read:
            name = str(e.id).split(":", 1)[1]
            try:
                if not adapter.is_write(name, {}):
                    out.add(name)
            except Exception:  # noqa: BLE001 -- an adapter that needs arguments to tell: not a plain read
                continue
    return out


def _slot(op: str) -> str:
    m = re.fullmatch(r"(?:get|find|read|fetch|lookup|list|search)_(.+?)(?:_details|_info|_record)?", op)
    return m.group(1) if m else op


def _lit(v: Any) -> str:
    return json.dumps(v, ensure_ascii=True) if isinstance(v, str) else repr(v)


# ====================================================================================================== rendering
def check_spec(spec: Any) -> list[str]:
    """Why a spec may not be compiled ([] = it may). Structural only: names are identifiers, values are scalars."""
    errs: list[str] = []
    if not isinstance(spec, dict) or spec.get("kind") not in ("gather", "act"):
        return ["not a gather / act spec"]
    if not _IDENT.match(str(spec.get("name") or "")):
        errs.append("bad skill name")
    params = spec.get("params") or []
    for p in params:
        if not _IDENT.match(str(p.get("name") or "")) or p.get("type") not in _PY:
            errs.append(f"bad parameter {p!r}")
    names = {p["name"] for p in params if isinstance(p, dict) and p.get("name")}

    def args_ok(args: Any, where: str, froms: set[str]) -> None:
        if not isinstance(args, dict) or not all(_IDENT.match(str(k)) for k in args):
            errs.append(f"{where}: bad arguments")
            return
        for k, a in args.items():
            if not isinstance(a, dict) or len(a) != 1 and set(a) != {"from", "field"}:
                errs.append(f"{where}.{k}: bad source")
            elif "param" in a and a["param"] not in names:
                errs.append(f"{where}.{k}: unknown parameter {a['param']!r}")
            elif "from" in a and (a["from"] not in froms or not _IDENT.match(str(a.get("field") or ""))):
                errs.append(f"{where}.{k}: unknown source read")
            elif "const" in a and _ptype(a["const"]) is None:
                errs.append(f"{where}.{k}: a constant must be a scalar")

    if spec["kind"] == "gather":
        root = spec.get("root") or {}
        if not _IDENT.match(str(root.get("op") or "")):
            errs.append("bad root operation")
        args_ok(root.get("args"), "root", set())
        if not all("param" in a for a in (root.get("args") or {}).values() if isinstance(a, dict)):
            errs.append("root arguments must be parameters")
        ids = {"r0"}
        for r in spec.get("reads") or []:
            if not _IDENT.match(str(r.get("op") or "")) or not _IDENT.match(str(r.get("id") or "")):
                errs.append(f"bad read {r!r}")
                continue
            args_ok(r.get("args"), r["id"], set(ids))
            if not any("from" in a for a in (r.get("args") or {}).values() if isinstance(a, dict)):
                errs.append(f"{r['id']}: a flow read needs a value from an earlier read")
            ids.add(r["id"])
        for c in spec.get("consts") or []:
            if not _IDENT.match(str(c.get("op") or "")):
                errs.append(f"bad constant read {c!r}")
            args_ok(c.get("args"), "const", set())
            if not all("const" in a for a in (c.get("args") or {}).values() if isinstance(a, dict)):
                errs.append("a constant read has constant arguments only")
            if not _guard_ok(c.get("guard")):
                errs.append("bad guard")
        slots = [str((spec.get("root") or {}).get("slot"))] + [str(r.get("slot")) for r in spec.get("reads") or []] \
            + [str(c.get("slot")) for c in spec.get("consts") or []]
        if len(set(slots)) != len(slots) or not all(s and "\n" not in s and '"' not in s and "\\" not in s
                                                    for s in slots):
            errs.append("slots must be distinct plain strings")
    else:
        if not _IDENT.match(str(spec.get("op") or "")):
            errs.append("bad write operation")
        args_ok(spec.get("args"), "write", set())
        if not all("param" in a for a in (spec.get("args") or {}).values() if isinstance(a, dict)):
            errs.append("every field of the write is a parameter")
        rd = spec.get("reader")
        if rd is not None:
            if not isinstance(rd, dict) or not _IDENT.match(str(rd.get("op") or "")):
                errs.append("bad read-back operation")
            else:
                args_ok(rd.get("args"), "reader", set())
    return errs


def _guard_ok(g: Any) -> bool:
    """None (always) | {"has": field} (the root answer has it) | {"eq": [field, value]} (it has this value)."""
    if g is None:
        return True
    if not isinstance(g, dict) or len(g) != 1:
        return False
    if "has" in g:
        return bool(_IDENT.match(str(g["has"])))
    if "eq" in g:
        e = g["eq"]
        return isinstance(e, list) and len(e) == 2 and bool(_IDENT.match(str(e[0]))) and \
            isinstance(e[1], (str, bool, int)) and not (isinstance(e[1], str) and ("\n" in e[1] or len(e[1]) > 60))
    return False


def _guard_code(g: dict[str, Any], var: str) -> str:
    if "has" in g:
        return f"{var}.get({_lit(g['has'])}) is not None"
    return f"{var}.get({_lit(g['eq'][0])}) == {_lit(g['eq'][1])}"


def _guard_holds(g: Any, j: Any) -> bool:
    if g is None:
        return True
    if not isinstance(j, dict):
        return False
    if "has" in g:
        return j.get(g["has"]) is not None
    v = j.get(g["eq"][0])
    return v == g["eq"][1] and type(v) is type(g["eq"][1])


def _gkey(g: Any) -> str:
    return json.dumps(g, sort_keys=True)


def ops_of(spec: dict[str, Any]) -> dict[str, list[str]]:
    """{"reads": [...], "writes": [...]} -- every operation the compiled code can call."""
    if spec.get("kind") == "gather":
        ops = [spec["root"]["op"]] + [r["op"] for r in spec.get("reads") or []] + \
              [c["op"] for c in spec.get("consts") or []]
        return {"reads": list(dict.fromkeys(ops)), "writes": []}
    rd = spec.get("reader")
    return {"reads": [rd["op"]] if rd else [], "writes": [spec["op"]]}


def _kw(args: dict[str, Any], var: dict[str, str]) -> str:
    out = []
    for k, a in args.items():
        if "param" in a:
            out.append(f"{k}={a['param']}")
        elif "const" in a:
            out.append(f"{k}={_lit(a['const'])}")
        else:
            out.append(f"{k}={var[a['from']]}[{_lit(a['field'])}]")
    return ", ".join(out)


def render_gather(spec: dict[str, Any]) -> str:
    errs = check_spec(spec)
    if errs or spec.get("kind") != "gather":
        raise ValueError("gather spec: " + "; ".join(errs or ["wrong kind"]))
    params = ", ".join(f"{p['name']}: {_PY[p['type']]}" for p in spec["params"])
    reads = list(spec.get("reads") or [])
    consts = list(spec.get("consts") or [])
    lines = [f"def {spec['name']}({params}) -> dict:", f"    \"\"\"{doc_of(spec)}\"\"\"", "    out = {}",
             f"    r0 = call({_lit(spec['root']['op'])}, {_kw(spec['root']['args'], {})})",
             f"    out[{_lit(spec['root']['slot'])}] = r0"]
    var = {"r0": "r0"}

    def emit(parent: str, ind: str) -> None:
        kids = [r for r in reads if _parent(r) == parent]
        guards = [c for c in consts if c.get("guard") is not None] if parent == "r0" else []
        if not kids and not guards:
            return
        lines.append(f"{ind}if isinstance({var[parent]}, dict):")
        for r in kids:
            var[r["id"]] = r["id"]
            froms = [a for a in r["args"].values() if "from" in a]
            cond = " and ".join(f"{var[a['from']]}.get({_lit(a['field'])}) is not None" for a in froms)
            lines.append(f"{ind}    if {cond}:")
            lines.append(f"{ind}        {r['id']} = call({_lit(r['op'])}, {_kw(r['args'], var)})")
            lines.append(f"{ind}        out[{_lit(r['slot'])}] = {r['id']}")
            emit(r["id"], ind + "        ")
        for gk in dict.fromkeys(_gkey(c["guard"]) for c in guards):
            g = json.loads(gk)
            lines.append(f"{ind}    if {_guard_code(g, var[parent])}:")
            for c in guards:
                if _gkey(c["guard"]) == gk:
                    lines.append(f"{ind}        out[{_lit(c['slot'])}] = call({_lit(c['op'])}, {_kw(c['args'], {})})")

    emit("r0", "    ")
    for c in consts:
        if c.get("guard") is None:
            lines.append(f"    out[{_lit(c['slot'])}] = call({_lit(c['op'])}, {_kw(c['args'], {})})")
    lines.append("    return out")
    return "\n".join(lines) + "\n"


def _parent(r: dict[str, Any]) -> str:
    """The read whose block a flow read is emitted in: the LAST of its sources in declaration order."""
    froms = [a["from"] for a in r["args"].values() if "from" in a]
    return sorted(froms, key=lambda x: (len(x), x))[-1]


def render_act(spec: dict[str, Any]) -> str:
    errs = check_spec(spec)
    if errs or spec.get("kind") != "act":
        raise ValueError("act spec: " + "; ".join(errs or ["wrong kind"]))
    params = ", ".join(f"{p['name']}: {_PY[p['type']]}" for p in spec["params"])
    rd = spec.get("reader")
    lines = [f"def {spec['name']}({params}) -> dict:", f"    \"\"\"{doc_of(spec)}\"\"\""]
    if rd:
        lines.append(f"    before = call({_lit(rd['op'])}, {_kw(rd['args'], {})})")
    lines.append(f"    result = call({_lit(spec['op'])}, {_kw(spec['args'], {})})")
    if rd:
        lines += [f"    after = call({_lit(rd['op'])}, {_kw(rd['args'], {})})",
                  f"    check(after != before, \"the write is visible through {rd['op']}\")",
                  "    return {\"done\": " + _lit(spec["op"]) + ", \"result\": result, \"after\": after}"]
    else:
        lines.append("    return {\"done\": " + _lit(spec["op"]) + ", \"result\": result}")
    return "\n".join(lines) + "\n"


def doc_of(spec: dict[str, Any]) -> str:
    """One line, generated: no quote, no backslash (it is the docstring of the rendered code)."""
    if spec.get("kind") == "gather":
        flows = list(dict.fromkeys(r["op"] for r in spec.get("reads") or []))
        consts = [c["slot"] for c in spec.get("consts") or []]
        n = 1 + len(spec.get("reads") or []) + len(consts)
        txt = (f"Gathers what this kind of request needs in one call (read-only, up to {n} lookups): "
               f"{spec['root']['op']}" + (", then " + ", ".join(flows) + " for the ids it names" if flows else "")
               + ("; and " + ", ".join(consts) if consts else "") + ". Returns each answer under its own key.")
    else:
        rd = spec.get("reader")
        txt = (f"Performs: {spec['op']}. Makes the {spec['op']} call with the arguments you choose"
               + (f", reads the object back through {rd['op']} and verifies that it changed" if rd else "") + ".")
    return txt.replace('"', "'").replace("\\", "/")


COMPILERS = {GATHER: render_gather, ACT: render_act}


def render(compiler: str, spec: dict[str, Any]) -> str:
    if compiler not in COMPILERS:
        raise ValueError(f"unknown compiler {compiler!r}")
    return COMPILERS[compiler](spec)


# ====================================================================================================== gather mining
def _agent_reads(trace: Trace, read_ops: set[str]) -> list[TraceStep]:
    return [s for s in trace.steps if _agent(s) and s.ok and s.action in read_ops and isinstance(s.args, dict)]


def _first_write(trace: Trace, adapter: Any) -> int:
    for n, s in enumerate(trace.steps):
        try:
            if not str(s.source).startswith("probe") and adapter.is_write(s.action, s.args):
                return n
        except Exception:  # noqa: BLE001
            continue
    return len(trace.steps)


def _in_text(v: Any, text: str) -> bool:
    if isinstance(v, bool) or v is None:
        return False
    if isinstance(v, str):
        return len(v) >= 2 and v in text
    return re.search(rf"(?<!\d){re.escape(str(v))}(?!\d)", text) is not None


def _vkey(op: str, k: str, v: Any) -> str:
    return f"{op}|{k}|{json.dumps(v, sort_keys=True, default=str)}"


def _recurring(traces: list[Trace], read_ops: set[str]) -> set[str]:
    """Read-argument values that the agent sent in two or more DISTINCT instances: never a task parameter, even
    when the word also occurs in the task text (a documentation name)."""
    seen: dict[str, set[str]] = collections.defaultdict(set)
    for t in traces:
        for s in _agent_reads(t, read_ops):
            for k, v in s.args.items():
                if _ptype(v) is not None:
                    seen[_vkey(s.action, str(k), v)].add(str(t.instance_ref or t.trace_id))
    return {k for k, refs in seen.items() if len(refs) >= 2}


def _map_op(smap: Any, op: str) -> dict[str, Any] | None:
    return (smap["operations"].get(op) if smap is not None else None) or None


def _map_entity(smap: Any, op: str) -> str:
    o = _map_op(smap, op)
    return str(((smap["resources"].get(o["resource"]) or {}).get("entity") or "")) if o else ""


def map_flow_support(smap: Any, producer: str, field: str, consumer: str, arg: str) -> int:
    """How often the structural map has seen ``producer``'s answer field ``field`` supply ``consumer``'s argument
    ``arg``: producer-specific value-flow counts (``params[arg].flows[<entity>.<field>][producer]``) plus observed
    relation edges ``<producer's entity>.<field> -> <consumer's entity>`` (the same value on both sides). 0 = the
    map holds no such edge (it tracks id-like values only, so 0 is not evidence against the flow)."""
    o = _map_op(smap, consumer)
    if o is None or _map_op(smap, producer) is None:
        return 0
    n = 0
    for key in (f"arg.{arg}", arg, f"query.{arg}", f"body.{arg}"):
        p = (o.get("params") or {}).get(key)
        if not p:
            continue
        for y, fl in (p.get("flows") or {}).items():
            if y.rsplit(".", 1)[-1] == field:
                n += int(fl.get(producer, 0))
    src, dst = _map_entity(smap, producer), _map_entity(smap, consumer)
    for r in (smap["relations"] or {}).values():
        if src and r["src"] == src and r["field"] == field and r["dst"] == dst and smap.relation_status(r) == "observed":
            n += int(r["ev"]["n_for"])
    return n


def map_feeds(smap: Any, op: str) -> int:
    """How many value-flow / relation edges the map holds OUT of a read: its answers were seen supplying another
    operation's argument, or a field of its records was seen to be another entity's id. 0 = a leaf as far as the map
    knows."""
    if _map_op(smap, op) is None:
        return 0
    n = sum(int(fl.get(op, 0)) for o in smap["operations"].values() for p in (o.get("params") or {}).values()
            for fl in (p.get("flows") or {}).values())
    ent = _map_entity(smap, op)
    n += sum(int(r["ev"]["n_for"]) for r in smap["relations"].values()
             if ent and r["src"] == ent and smap.relation_status(r) == "observed")
    return n


DROP_MIN_WITHOUT = 3   # like instances that went without a lookup before it may be left out of a gather skill


def _sources(trace: Trace, read_ops: set[str], adapter: Any, recurring: set[str] = frozenset(), smap: Any = None,
             map_log: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Every successful agent read of the trace before its first write: where each argument came from --
    {"op", "args", "src": {arg: ("param",) | ("flow", op, field) | ("const", value)}, "obs"}. A value is a
    parameter when the task text holds it and it is not one the agent sends in several instances (``recurring``);
    else a flow when an earlier read answered it; else a constant."""
    out: list[dict[str, Any]] = []
    stop = _first_write(trace, adapter)
    for n, st in enumerate(trace.steps[:stop]):
        # a read made for the agent by an admitted procedure it called (source "skill:<name>") is a lookup of this
        # instance too -- so a later, thicker version can still be mined once the first one is in use -- but it is
        # not the agent's OWN action: new reads are only ever taken from own ones (``own``)
        if str(st.source).startswith("probe") or not (st.ok and st.action in read_ops and isinstance(st.args, dict)):
            continue
        if not all(_IDENT.match(str(k)) and _ptype(v) is not None for k, v in st.args.items()):
            continue
        src: dict[str, tuple] = {}
        for k, v in st.args.items():
            got = None
            cands: list[tuple[str, str]] = []
            for prev in out:                                            # the earliest read that answered this value:
                j = prev["json"]                                        # a flow, even when the task text has it too
                if isinstance(j, dict) and not (prev["op"] == st.action and prev["args"] == st.args):
                    f = next((f for f, x in j.items() if _IDENT.match(str(f)) and _ptype(x) is not None
                              and not isinstance(x, bool) and x == v and type(x) is type(v)), None)
                    if f is not None and (isinstance(v, str) and len(v) >= 2 or not isinstance(v, str)):
                        if smap is None:
                            got = ("flow", prev["op"], f)
                            break
                        if (prev["op"], f) not in cands:
                            cands.append((prev["op"], f))
            if cands:
                # map-informed (skills_map_compile): among the earlier reads that answered this value, the source
                # is the one the MAP has seen feeding this argument most often (value-flow / relation edges over
                # every episode, not this trace's order); with no edge for any of them, the earliest as before
                sup = [map_flow_support(smap, a, f, st.action, str(k)) for a, f in cands]
                best = max(range(len(cands)), key=lambda i: (sup[i], -i))
                got = ("flow", cands[best][0], cands[best][1])
                if map_log is not None:
                    map_log.append({"op": st.action, "arg": str(k), "from": cands[best][0], "field": cands[best][1],
                                    "map_support": sup[best], "candidates": len(cands),
                                    "rebound": best != 0, "trace": trace.trace_id})
            if got is None and _in_text(v, trace.instruction) and _vkey(st.action, str(k), v) not in recurring:
                got = ("param",)
            src[k] = got or ("const", v)
        out.append({"op": st.action, "args": dict(st.args), "src": src, "obs": st.obs, "json": _obs_json(st.obs),
                    "i": st.i, "own": _agent(st)})
    return out


def _tid(read: dict[str, Any]) -> str:
    """Template id of a read: the operation and where each argument comes from (no instance value)."""
    parts = []
    for k in sorted(read["src"]):
        s = read["src"][k]
        parts.append(f"{k}<-" + ("$" if s[0] == "param" else f"{s[1]}.{s[2]}" if s[0] == "flow"
                                 else "=" + json.dumps(s[1], sort_keys=True)))
    return read["op"] + "(" + ",".join(parts) + ")"


def mine_gather(traces: Iterable[Trace], adapter: Any, *, min_support: int = 2, const_share: float = 0.5,
                const_precision: float = 0.8, smap: Any = None) -> list[dict[str, Any]]:
    """Gather specs of the recurring lookup sequences, best first: [{"spec", "instances": {ref: trace id},
    "support": {template id: n instances}, "root_op"}]. Support is counted in DISTINCT task instances; constant reads
    are taken from the successful episodes only (what was consulted when the task worked).

    ``smap`` (a structural map; ``SWMConfig.skills_map_compile``): map-informed compilation. (1) Where several
    earlier reads answered the value of an argument, the flow source is the one the map's value-flow / relation
    edges support most (``map_flow_support``), not the earliest in one trace. (2) A LEAF lookup -- nothing in the
    skill reads from it, and the map holds no edge out of it (``map_feeds`` == 0) -- is left out when at least
    ``DROP_MIN_WITHOUT`` instances of this unit in which it COULD have been made (its source field was answered)
    went without it and scored no worse than those with it: the map and the outcomes agree that this kind of
    request does not need it. A lookup that belongs to one sub-kind of the request (guarded by a field the other
    sub-kinds do not have) is never dropped on the strength of those other sub-kinds. The skill then simply does not make that call;
    it reports nothing about it (every slot it returns is a read it made in this run). Everything else -- support
    in distinct instances, the exact-reproduction pruning, the ladder -- is unchanged, and each result carries
    ``"map"``: what the map decided ({"flows": [...], "dropped": [...]})."""
    read_ops = _read_ops(adapter)
    if not read_ops:
        return []
    map_log: list[dict[str, Any]] | None = [] if smap is not None else None
    per: dict[str, dict[str, Any]] = {}                                  # instance -> its first trace's reads
    traces = list(traces)
    recurring = _recurring(traces, read_ops)
    for t in sorted(traces, key=lambda t: t.trace_id):
        ref = str(t.instance_ref or t.trace_id)
        if ref in per:
            continue
        rs = _sources(t, read_ops, adapter, recurring, smap, map_log)
        if rs:
            per[ref] = {"trace": t, "reads": rs}
    roots: dict[str, set[str]] = collections.defaultdict(set)
    for ref, d in per.items():
        for r in d["reads"]:
            if r["src"] and all(s[0] == "param" for s in r["src"].values()):
                roots[_tid(r)].add(ref)
    out = []
    for root_tid, refs in sorted(roots.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(refs) < min_support:
            continue
        spec = _gather_spec(root_tid, sorted(refs), per, min_support, const_share, const_precision, smap)
        if spec is not None:
            if smap is not None:
                mine = {r["op"] for r in spec["spec"]["reads"]}
                spec["map"]["flows"] = [x for x in (map_log or []) if x["op"] in mine][:40]
            out.append(spec)
    out.sort(key=lambda g: (-(1 + len(g["spec"].get("reads") or []) + len(g["spec"].get("consts") or []))
                            * len(g["instances"]), g["spec"]["name"]))
    # one gather skill per unit of work: a lookup that a bigger gather skill already makes as one of its flow reads
    # is not a procedure of its own
    kept: list[dict[str, Any]] = []
    for g in out:
        if not any(g["root_op"] in {r["op"] for r in k["spec"]["reads"]} for k in kept):
            kept.append(g)
    return kept


def _map_drops(spec: dict[str, Any], refs: list[str], per: dict[str, dict[str, Any]], smap: Any
               ) -> list[dict[str, Any]]:
    """Leaf lookups of a gather spec that the map and the outcomes show this unit does not need (see
    ``mine_gather``). A lookup an instance got through a procedure it called counts as made there."""
    out = []
    parents = {a["from"] for r in spec["reads"] for a in r["args"].values() if "from" in a}
    for x in [r for r in spec["reads"] if r["id"] not in parents] + list(spec["consts"]):
        if map_feeds(smap, x["op"]) > 0:
            continue
        # only instances in which the skill WOULD make this lookup count (its source field was answered / its
        # guard holds): a lookup of another sub-kind of the request (no such field there) was not "gone without"
        could = [ref for ref in refs if x["_tid"] in _fires(spec, per[ref]["reads"])]
        has = [ref for ref in could if any(_tid(r) == x["_tid"] for r in per[ref]["reads"])]
        wo = [ref for ref in could if ref not in has and not any(r["op"] == x["op"] for r in per[ref]["reads"])]
        if len(wo) < DROP_MIN_WITHOUT or not has:
            continue
        rate = lambda rs: sum(1 for ref in rs if per[ref]["trace"].success) / len(rs)  # noqa: E731
        if rate(wo) + 1e-9 >= rate(has):
            out.append({"op": x["op"], "tid": x["_tid"], "kind": "flow" if x in spec["reads"] else "const",
                        "n_with": len(has), "ok_with": round(rate(has), 3), "n_without": len(wo),
                        "ok_without": round(rate(wo), 3), "map_edges_out": 0,
                        "reason": "the map holds no value-flow edge out of this lookup, and the instances that "
                                  "went without it scored no worse"})
    return out


def _gather_spec(root_tid: str, refs: list[str], per: dict[str, dict[str, Any]], min_support: int,
                 const_share: float, const_precision: float, smap: Any = None) -> dict[str, Any] | None:
    sample = next(r for r in per[refs[0]]["reads"] if _tid(r) == root_tid)
    root_op = sample["op"]
    ptypes: dict[str, str] = {}
    for ref in refs:
        r = next(x for x in per[ref]["reads"] if _tid(x) == root_tid)
        for k, v in r["args"].items():
            t = _ptype(v)
            if ptypes.setdefault(k, t) != t:
                return None
    # ---- flow reads reachable from the root, with support in distinct instances
    included: dict[str, dict[str, Any]] = {}                             # template id -> read description
    ops_in = {root_op: "r0"}
    support: dict[str, int] = {root_tid: len(refs)}
    changed = True
    while changed and len(included) < MAX_FLOW_READS:
        changed = False
        cand: dict[str, set[str]] = collections.defaultdict(set)
        shape: dict[str, dict[str, Any]] = {}
        for ref in refs:
            for r in per[ref]["reads"]:
                tid = _tid(r)
                if tid == root_tid or tid in included or r["op"] in ops_in or not r["own"]:
                    continue
                srcs = list(r["src"].values())
                if not any(s[0] == "flow" for s in srcs) or any(s[0] == "param" for s in srcs):
                    continue
                if all(s[0] != "flow" or s[1] in ops_in for s in srcs):
                    cand[tid].add(ref)
                    shape[tid] = r
        for tid in sorted(cand, key=lambda x: (-len(cand[x]), x)):
            if len(cand[tid]) < min_support or shape[tid]["op"] in ops_in or len(included) >= MAX_FLOW_READS:
                continue
            rid = f"r{len(included) + 1}"
            r = shape[tid]
            included[tid] = {"id": rid, "op": r["op"], "slot": _slot(r["op"]),
                             "args": {k: ({"from": ops_in[s[1]], "field": s[2]} if s[0] == "flow"
                                          else {"const": s[1]}) for k, s in sorted(r["src"].items())}}
            ops_in[r["op"]] = rid
            support[tid] = len(cand[tid])
            changed = True
    # ---- constant reads (successful episodes), each attached to the root field it goes with (or to none)
    ok_refs = [ref for ref in refs if per[ref]["trace"].success]
    root_json = {ref: next(x for x in per[ref]["reads"] if _tid(x) == root_tid)["json"] for ref in refs}
    keys_all = [set(j) if isinstance(j, dict) else set() for j in root_json.values()]
    partial = sorted(k for k in set().union(*keys_all) if _IDENT.match(str(k))
                     and not all(k in ks for ks in keys_all)) if keys_all else []
    guards: list[Any] = [None] + [{"has": k} for k in partial]
    for k in sorted(set().union(*keys_all)) if keys_all else []:        # values of a categorical root field
        vals = [j.get(k) for j in root_json.values() if isinstance(j, dict)]
        if _IDENT.match(str(k)) and len(vals) == len(refs) and categorical(vals) and \
                all(isinstance(v, str) for v in vals) and len(set(vals)) <= 8:
            guards += [{"eq": [k, v]} for v in sorted(set(vals))]
    creads: dict[str, set[str]] = collections.defaultdict(set)
    cshape: dict[str, dict[str, Any]] = {}
    for ref in ok_refs:
        for r in per[ref]["reads"]:
            if r["own"] and r["src"] and all(s[0] == "const" for s in r["src"].values()) and r["op"] not in ops_in:
                creads[_tid(r)].add(ref)
                cshape[_tid(r)] = r
    # the instances a constant read COULD have been made by hand in: successful ones where no procedure made it
    by_skill = {ref: {_tid(r) for r in per[ref]["reads"] if not r["own"]} for ref in ok_refs}
    consts = []
    for tid in sorted(creads, key=lambda x: (-len(creads[x]), x)):
        n_c = len(creads[tid])
        if n_c < min_support:
            continue
        best: tuple[float, Any] | None = None
        for g in guards:
            pool = [ref for ref in ok_refs if _guard_holds(g, root_json[ref]) and tid not in by_skill[ref]]
            both = [ref for ref in pool if ref in creads[tid]]
            if not pool or len(both) < min_support or len(both) / n_c < const_precision:
                continue
            recall = len(both) / len(pool)
            if best is None or recall > best[0] + 1e-9:
                best = (recall, g)
        if best is None or best[0] < const_share:
            continue
        r = cshape[tid]
        consts.append({"op": r["op"], "args": {k: {"const": v} for k, v in sorted(r["args"].items())},
                       "slot": r["op"] + ":" + "/".join(str(r["args"][k]) for k in sorted(r["args"])),
                       "guard": best[1], "_tid": tid, "_recall": round(best[0], 3)})
        support[tid] = n_c
    consts = sorted(consts, key=lambda c: (-c["_recall"], c["slot"]))[:MAX_CONST_READS]
    slots: collections.Counter = collections.Counter()
    root_slot = _slot(root_op)
    slots[root_slot] += 1
    reads = []
    for tid, r in included.items():
        slots[r["slot"]] += 1
        if slots[r["slot"]] > 1:
            r = {**r, "slot": f"{r['slot']}_{slots[r['slot']]}"}
        reads.append({**r, "_tid": tid})
    name = "gather_" + re.sub(r"[^a-z0-9_]+", "_", root_slot.lower()).strip("_")[:40]
    spec = {"kind": "gather", "name": name,
            "params": [{"name": k, "type": ptypes[k]} for k in sorted(ptypes)],
            "root": {"op": root_op, "args": {k: {"param": k} for k in sorted(ptypes)}, "slot": root_slot},
            "reads": reads, "consts": consts}
    dropped: list[dict[str, Any]] = []
    if smap is not None:   # map-informed: leaf lookups this unit does not need are not part of the skill
        dropped = _map_drops(spec, refs, per, smap)
        gone_t = {d["tid"] for d in dropped}
        spec["reads"] = [r for r in spec["reads"] if r["_tid"] not in gone_t]
        spec["consts"] = [c for c in spec["consts"] if c["_tid"] not in gone_t]
    # ---- keep only what >= min_support + 1 real instances reproduce exactly (the L1 source and two others), and
    #      what at least two of them exercise; least supported first to go
    while True:
        exact = [ref for ref in refs if exact_on(spec, per[ref]["trace"], per[ref]["reads"])]
        used: collections.Counter = collections.Counter()
        for ref in exact:
            for tid in _fires(spec, per[ref]["reads"]):
                used[tid] += 1
        weak = [x for x in spec["consts"] + spec["reads"] if used[x["_tid"]] < min_support]
        if len(exact) >= min_support + 1 and not weak:
            break
        drop = weak[0] if weak else (spec["consts"][-1] if spec["consts"] else None)
        if drop is None:
            if len(exact) >= min_support + 1:
                break
            return None
        if drop in spec["consts"]:
            spec["consts"] = [c for c in spec["consts"] if c is not drop]
        else:
            gone = {drop["id"]}
            grew = True
            while grew:                                                  # and whatever read from it
                grew = False
                for r in spec["reads"]:
                    if r["id"] not in gone and any(a.get("from") in gone for a in r["args"].values()):
                        gone.add(r["id"])
                        grew = True
            spec["reads"] = [r for r in spec["reads"] if r["id"] not in gone]
    exact_refs = [ref for ref in refs if exact_on(spec, per[ref]["trace"], per[ref]["reads"])]
    clean = {**spec, "reads": [{k: v for k, v in r.items() if not k.startswith("_")} for r in spec["reads"]],
             "consts": [{k: v for k, v in c.items() if not k.startswith("_")} for c in spec["consts"]]}
    return {"spec": clean, "root_op": root_op, "root_tid": root_tid,
            **({"map": {"dropped": dropped, "flows": []}} if smap is not None else {}),
            "instances": {ref: per[ref]["trace"].trace_id for ref in refs},
            "exact": exact_refs, "support": {k: support.get(k, 0) for k in
                                             [root_tid] + [r["_tid"] for r in spec["reads"]]
                                             + [c["_tid"] for c in spec["consts"]]},
            "root_args": {ref: dict(next(x for x in per[ref]["reads"] if _tid(x) == root_tid)["args"])
                          for ref in refs}}


def predicted_requests(spec: dict[str, Any], reads: list[dict[str, Any]]) -> tuple[list[str], list[str]] | None:
    """(request ids the skill would issue on this instance, template ids that fire), from the trace's own
    observations; None when the trace does not show what a needed read answers."""
    root = next((r for r in reads if r["op"] == spec["root"]["op"] and r["src"]
                 and all(s[0] == "param" for s in r["src"].values())), None)
    if root is None:
        return None
    answers = {"r0": root["json"]}
    reqs = [request_id(root["op"], root["args"])]
    fired = []
    for r in spec.get("reads") or []:
        args, ok = {}, True
        for k, a in r["args"].items():
            if "const" in a:
                args[k] = a["const"]
                continue
            j = answers.get(a["from"])
            if not isinstance(j, dict) or j.get(a["field"]) is None:
                ok = False
                break
            args[k] = j[a["field"]]
        if not ok:
            continue
        rid = request_id(r["op"], args)
        reqs.append(rid)
        fired.append(r.get("_tid") or r["id"])
        seen = next((x for x in reads if request_id(x["op"], x["args"]) == rid), None)
        if seen is None:
            answers[r["id"]] = None                                      # the agent did not make this lookup here
        else:
            answers[r["id"]] = seen["json"]
    for c in spec.get("consts") or []:
        if _guard_holds(c.get("guard"), answers["r0"]):
            reqs.append(request_id(c["op"], {k: a["const"] for k, a in c["args"].items()}))
            fired.append(c.get("_tid") or c["slot"])
    return reqs, fired


def _fires(spec: dict[str, Any], reads: list[dict[str, Any]]) -> list[str]:
    got = predicted_requests(spec, reads)
    return got[1] if got is not None else []


def exact_on(spec: dict[str, Any], trace: Trace, reads: list[dict[str, Any]]) -> bool:
    """Would the skill's requests on this instance be exactly lookups the agent made there, and cover every lookup
    the agent made with the skill's root / flow operations?"""
    got = predicted_requests(spec, reads)
    if got is None:
        return False
    mine = set(got[0])
    theirs = {request_id(r["op"], r["args"]) for r in reads}
    core_ops = {spec["root"]["op"]} | {r["op"] for r in spec.get("reads") or []}
    core = {request_id(r["op"], r["args"]) for r in reads if r["op"] in core_ops}
    return mine <= theirs and core <= mine


def expected_reads(trace: Trace, adapter: Any, spec: dict[str, Any]) -> list[dict[str, Any]]:
    """What the replay path compares a read-only skill with on this instance: every successful lookup of the
    episode -- the agent's own and those made for it by a procedure it called; never a probe -- as {"op", "args",
    "sha" of the observation, "core": one of the skill's root / flow operations}."""
    read_ops = _read_ops(adapter)
    core_ops = {spec["root"]["op"]} | {r["op"] for r in spec.get("reads") or []}
    out, seen = [], set()
    for s in trace.steps:                       # the agent's own reads and those a procedure it called made for it
        if str(s.source).startswith("probe") or not (s.ok and s.action in read_ops and isinstance(s.args, dict)):
            continue
        rid = request_id(s.action, s.args)
        if rid in seen:
            continue
        seen.add(rid)
        out.append({"op": s.action, "args": _canon(dict(s.args)), "sha": obs_digest(s.obs),
                    "core": s.action in core_ops, "step": s.i})
    return out


def gather_contract(spec: dict[str, Any], sample_json: Any) -> dict[str, Any]:
    """The postconditions proposed for a gather skill: its root read answered (with a field every instance showed).
    Non-vacuous by construction: not TRUE before the skill's first read. The ladder admits or rejects them."""
    path = ""
    if isinstance(sample_json, dict):
        arg = next(iter(spec["root"]["args"]), "")
        path = arg if arg in sample_json else next((k for k in sample_json if _IDENT.match(str(k))), "")
    return {"post": [{"pred": "ResponseHas", "op": spec["root"]["op"], "path": path}]}


# ====================================================================================================== act mining
def categorical(values: list[Any]) -> bool:
    """Is a request field with these per-instance values a categorical choice (a reason / code / flag) rather than
    instance data? Short scalar values of which at least one recurs in two instances, fewer distinct values than
    instances."""
    vals = [v for v in values if v is not None]
    if len(vals) < 2 or not all(isinstance(v, (str, bool, int)) for v in vals):
        return False
    if any(isinstance(v, str) and (len(v) > 40 or " " in v.strip() or re.search(r"\d", v)) for v in vals):
        return False
    c = collections.Counter(json.dumps(v) for v in vals)
    return len(c) < len(vals) and max(c.values()) >= 2


def subfamily(unit: Any, units: list[Any], traces: dict[str, Trace] | None = None) -> str:
    """Decision 1: the sub-family of a unit inside its unit key -- the values of its CATEGORICAL request fields
    (``categorical`` across the key's distinct instances, and not copied from the unit's own task text or earlier
    observations). "" when the key has none."""
    same = [u for u in units if u.key == unit.key]
    first: dict[str, Any] = {}
    for u in sorted(same, key=lambda u: u.unit_id):
        first.setdefault(u.instance_ref, u)
    fields: dict[str, list[Any]] = collections.defaultdict(list)
    for u in first.values():
        body = _body(u.request)
        for k, v in body.items():
            fields[k].append(v if _ptype(v) is not None else None)
    parts = []
    body = _body(unit.request)
    for k in sorted(fields):
        vals = fields[k]
        if len(vals) != len(first) or not categorical(vals) or k not in body:
            continue
        if traces is not None:
            copied = 0
            for u in first.values():
                t = traces.get(u.trace_id)
                v = _body(u.request).get(k)
                if t is not None and isinstance(v, str) and (v in t.instruction or any(
                        s.ok and v in str(s.obs) for s in t.steps if s.i < u.write_step)):
                    copied += 1
            if copied * 2 > len(first):
                continue                                                 # mostly read off the instance: not a choice
        parts.append(f"{k}={json.dumps(body[k])}")
    return ";".join(parts)


def _body(req: dict[str, Any]) -> dict[str, Any]:
    b = req.get("body") if isinstance(req.get("body"), dict) else req.get("args")
    return dict(b) if isinstance(b, dict) else {}


def mine_act(units: Iterable[Any], traces: dict[str, Trace], adapter: Any, *, min_support: int = 2
             ) -> list[dict[str, Any]]:
    """Act specs, one per unit key of a plain-tool write with an agent-visible read-back, seen in >= min_support
    distinct instances: [{"spec", "key", "units": [unit ids, source first], "enums": {param: [values]}}]."""
    by: dict[str, list[Any]] = collections.defaultdict(list)
    for u in units:
        by[u.key].append(u)
    out = []
    for key, us in sorted(by.items()):
        first: dict[str, Any] = {}
        for u in sorted(us, key=lambda u: (not u.episode_success, u.unit_id)):
            first.setdefault(u.instance_ref, u)
        us1 = list(first.values())
        if len(us1) < min_support or " " in us1[0].action_key or not us1[0].has_readback:
            continue
        op = us1[0].action_key
        bodies = [_body(u.request) for u in us1]
        names = sorted(bodies[0])
        if not names or any(sorted(b) != names for b in bodies) or not all(_IDENT.match(k) for k in names):
            continue
        types = {}
        bad = False
        for k in names:
            ts = {_ptype(b[k]) for b in bodies}
            if len(ts) != 1 or None in ts:
                bad = True
                break
            types[k] = ts.pop()
        if bad:
            continue
        src = us1[0]
        st = next((s for s in traces[src.trace_id].steps if s.i == src.write_step), None)
        if st is None:
            continue
        reader = None
        try:
            probes = adapter.readback_probes(st.action, st.args, st.obs)
        except Exception:  # noqa: BLE001
            probes = []
        if probes and isinstance(probes[0].args, dict):
            p = probes[0]
            rargs = {}
            for rk, rv in p.args.items():
                m = next((k for k in names if bodies[0][k] == rv and type(bodies[0][k]) is type(rv)), None)
                if m is None or not _IDENT.match(str(rk)):
                    rargs = None
                    break
                rargs[rk] = {"param": m}
            if rargs:
                reader = {"op": p.action, "args": rargs}
        if reader is None:
            continue                                                     # without a read-back it could only advise
        enums = {k: sorted({b[k] for b in bodies}, key=str) for k in names
                 if types[k] in ("str", "bool", "int") and categorical([b[k] for b in bodies])}
        spec = {"kind": "act", "name": "act_" + re.sub(r"[^a-z0-9_]+", "_", op.lower()).strip("_")[:40], "op": op,
                "params": [{"name": k, "type": types[k]} for k in names],
                "args": {k: {"param": k} for k in names}, "reader": reader}
        out.append({"spec": spec, "key": key, "units": [u.unit_id for u in us1], "enums": enums,
                    "n_instances": len(us1)})
    return out


def act_contract(enums: dict[str, list[Any]]) -> dict[str, Any]:
    """The preconditions proposed for an act skill: each categorical parameter is one of the values of the real
    instances it is validated on (the ladder keeps a proposal only if TRUE on every passing case and falsifiable)."""
    return {"pre": [{"pred": "ParamIn", "name": k, "values": [{"lit": v} for v in vs]}
                    for k, vs in sorted(enums.items()) if vs]}


__all__ = ["GATHER", "ACT", "COMPILERS", "render", "render_gather", "render_act", "check_spec", "ops_of", "doc_of",
           "spec_digest", "obs_digest", "request_id", "mine_gather", "mine_act", "expected_reads", "exact_on",
           "predicted_requests", "gather_contract", "act_contract", "categorical", "subfamily"]
