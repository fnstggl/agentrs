"""The stateful side of systematic exploration (``explore``): the block learner's state gets ``st["xp"]`` --
the tools' view, per request type the regions derived from the decision table, the rules written from
exploration wins (ids ``X<n>`` in the rulebook, ``source = "explore"``), the trial log and the learner's
rankings -- and the decision-time guard ``XGuard`` that

  * holds a decision until the lookups the regions / rules of the type test were made: the hold names the exact
    calls; when the executor repeats its decision the system makes the lookups itself and judges again;
  * when a SUPPORTED rule covers the gathered facts computes the decision and carries it out itself (serving and
    test) -- the model decides only uncovered cases;
  * in SERVING only, for a request in an unsolved region with a next candidate, makes that candidate the decision
    (one trial per request), except when the request states the decision itself or a supported rule covers it.

Multi-part requests: each part is located in the regions of the type a part would be on its own; the graded
multi-part cases give per-part rows where the combination rule makes the inference sound (``part_rows``); one
part at a time is explored with the other parts decided by supported rules.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Callable

from swm2.runtime.loop import BasePlugin

from . import analysis as an_
from . import explore as ex
from . import rulecheck as rc

MIN_BIND = 1             # full scores of its own a rule needs before the system acts on it
MAX_HOLDS = 2
NOT_PASS = "__not_pass__"
SCOPE_BY_SIGNATURE = False   # True: a region's eliminations hold only for requests with the same enumerated facts
OWN_FAILS_MAX = 3            # failures in a region after which the executor's own decision is eliminated there


def xp_of(st: dict[str, Any]) -> dict[str, Any] | None:
    return st.get("xp")


def enable(st: dict[str, Any]) -> dict[str, Any]:
    return st.setdefault("xp", {"models": {}, "trials": [], "rank": {}, "ids": {}, "seq": 0, "skip": {},
                                "pending": None, "acted": []})


def note_tools(st: dict[str, Any], schemas: list[dict[str, Any]], is_read: Callable[[str, dict[str, Any]], bool]
               ) -> None:
    xp = enable(st)
    if not xp.get("tv"):
        xp["tv"] = ex.tools_view(schemas, is_read)


# ================================================================================================ table
def _codes(st: dict[str, Any], cases: list[dict[str, Any]] | None = None) -> list[str]:
    xp = st["xp"]
    if cases is not None or "codes" not in xp:
        fields = {k.rsplit(".", 1)[-1] for c in (cases or []) for k in c["facts"]}
        xp["codes"] = ex.code_list(st.get("doc_codes"), xp.get("tv") or {}, fields)
    return xp["codes"]


def annotate(st: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    """Every case carries the generic features of its request text as facts (``explore.REQ_FIELDS``)."""
    xp = st.get("xp")
    if not xp or not xp.get("tv"):
        return
    intent = bool((st.get("kind_spec") or {}).get("intent"))
    codes = list(xp.get("codes") or []) + [v for vs in (xp.get("used") or {}).values() for v in vs]
    common = set(xp.get("common") or [])
    for c in cases:
        c["facts"].update(ex.request_features(c.get("text") or " ".join(c.get("words") or []), xp["tv"], codes,
                                              intent_typed=intent, common=common))


def _derived(st: dict[str, Any], kind: str) -> list[str]:
    return list(((st["xp"].get("models") or {}).get(kind) or {}).get("derived") or [])


def _space(st: dict[str, Any]) -> list[str]:
    xp = st["xp"]
    return ex.space(xp.get("tv") or {}, list(xp.get("codes") or []), xp.get("used") or {})


def _label_out(leaf: dict[str, Any] | None, model: dict[str, Any] | None = None,
               feats: dict[str, Any] | None = None) -> tuple[str, dict[str, Any]] | None:
    """The decision a region gives when the system may act on it: a leaf with MIN_BIND full scores of one
    decision and no failure of it -- or, where nothing separates its failures yet, a request that does not share
    the enumerated facts of any of them (given ``model`` and ``feats``)."""
    if leaf is None or not leaf.get("label") or leaf["support"] < MIN_BIND:
        return None
    if not leaf.get("clean") and (model is None or feats is None or leaf["label"] not in leaf["tried"]
                                  or leaf["tried"][leaf["label"]] >= leaf["support"]
                                  or ex.failed_for(leaf, model, feats, leaf["label"])):
        return None
    return ex.parse_key(leaf["label"])


def _view(st: dict[str, Any], kind: str) -> dict[str, Any] | None:
    from . import block as b  # noqa: PLC0415
    return b.view_of(st, kind)


def _parts(st: dict[str, Any], case: dict[str, Any], view: dict[str, Any]) -> list[dict[str, Any]]:
    from . import block as b  # noqa: PLC0415
    parts, _ = b.parts_of_case(st, case, view)
    pk = view["pk"]
    known = set(((st["xp"].get("models") or {}).get(pk) or {}).get("names") or [])
    for p in parts:   # a part's own field under the name the single request uses (``requested`` ~ ``requested_limit``)
        for k in list(p["member"]):
            if k in known or not isinstance(k, str):
                continue
            m = [f for f in known if f not in p["member"] and (f.startswith(k + "_") or k.startswith(f + "_"))]
            if len(m) == 1:
                p["facts"][m[0]] = p["member"][k]
        for f in ex.REQ_FIELDS:
            if f in case["facts"]:
                p["facts"][f] = case["facts"][f]
        own = {k for k in p["member"] if known and k not in known}   # the part's index and other keys no single
        p["feats"] = {k: v for k, v in ex.feats_of(p["facts"], _derived(st, pk)).items() if k not in own}  # request has
    return parts


def _inv_actions(combo: dict[str, Any]) -> dict[str, str]:
    return {str(v): k for k, v in (combo.get("item_actions") or {}).items()}


def part_rows(st: dict[str, Any], case: dict[str, Any], view: dict[str, Any], combo: dict[str, Any]
              ) -> list[dict[str, Any]]:
    """Rows about single PARTS that a graded multi-part case gives, where the combination rule makes the inference
    sound (deterministic grading): a full score confirms what the call says about each part it speaks of; a failed
    call says which part's decision is wrong only when every other part is decided by a supported rule."""
    xp = st["xp"]
    tv = xp.get("tv") or {}
    parts = _parts(st, case, view)
    model = (xp.get("models") or {}).get(view["pk"])
    outs = [_label_out(ex.locate(model, p["feats"]), model, p["feats"]) for p in parts]
    full = float(case["score"]) >= 1.0
    calls = case.get("calls") or []
    rows: list[dict[str, Any]] = []

    def add(i: int, key: str, ok: bool) -> None:
        rows.append({"id": f"{case['id']}#p{parts[i]['n']}", "t": int(case["t"]), "feats": parts[i]["feats"],
                     "dec": key, "full": ok, "virtual": True})
    da = combo["decision_action"]
    call = next((c for c in calls if c[0] == da), None)
    if combo["mode"] == "first_pass":
        pd = ex.dkey(combo["pass_decision"], {}, tv)
        is_pass = lambda o: o is not None and o[0] == combo["pass_decision"]  # noqa: E731
        if call is not None:
            ia = combo["index_arg"]
            k = next((i for i, p in enumerate(parts) if rc._same(p["member"].get(ia, p["n"]), call[1].get(ia))), None)  # noqa: SLF001
            if k is None:
                return rows
            if full:
                add(k, pd, True)
                for i in range(k):
                    add(i, pd, False)
            else:
                before = outs[:k]
                if all(o is not None and not is_pass(o) for o in before) and outs[k] is None:
                    add(k, pd, False)
                elif is_pass(outs[k]):
                    unk = [i for i in range(k) if outs[i] is None]
                    if len(unk) == 1 and not any(is_pass(o) for o in before):
                        add(unk[0], pd, True)
        elif calls and combo.get("fallback") == "part1" and parts:
            key = ex.dkey(calls[0][0], {a: v for a, v in calls[0][1].items() if rc._scalar(v)}, tv)  # noqa: SLF001
            if calls[0][0] not in (tv.get("decision") or {}) or key == pd:
                return rows
            if full:
                add(0, key, True)
                for i in range(len(parts)):
                    add(i, pd, False)
            elif outs[0] is None and all(o is not None and not is_pass(o) for o in outs[1:]):
                add(0, key, False)
        return rows
    if call is None:
        return rows
    inv, ik, ak = _inv_actions(combo), combo["index_arg"], combo.get("action_key") or "action"
    items = call[1].get(combo["list_arg"])
    items = items if isinstance(items, list) else []
    sub: list[str | None] = []
    for p in parts:
        it = next((x for x in items if isinstance(x, dict) and rc._same(x.get(ik), p["member"].get(ik, p["n"]))), None)  # noqa: SLF001
        tool = inv.get(str((it or {}).get(ak)))
        sub.append(ex.dkey(tool, {a: v for a, v in it.items() if a not in (ik, ak)}, tv) if it and tool else None)
    if any(s is None for s in sub):
        return rows
    if full:
        for i, s in enumerate(sub):
            add(i, s, True)
    else:
        off = [i for i, s in enumerate(sub) if outs[i] is None or rc.call_text(*outs[i]) != s]
        if len(off) == 1 and outs[off[0]] is None:
            add(off[0], sub[off[0]], False)
    return rows


def _usable_combo(st: dict[str, Any], kind: str) -> dict[str, Any] | None:
    c = (st.get("combos") or {}).get(kind)
    return c if c and c.get("status") != "contradicted" else None


def _mech_combo(st: dict[str, Any], kind: str, cases: list[dict[str, Any]], view: dict[str, Any]) -> None:
    """A combination rule read off the recorded multi-part decisions (``block.combo_candidate``), installed when
    the type has none that stands and the check does not contradict it. The system owns it like its rules."""
    from . import block as b  # noqa: PLC0415
    cur = (st.get("combos") or {}).get(kind)
    if cur and cur.get("status") != "contradicted" and cur.get("source") != "explore":
        return
    rows = b.combo_rows(st, kind, cases, view)
    pk_cases = [c for c in cases if c["facts"].get(rc.KIND_FIELD) == view["pk"]]
    cand = b.combo_candidate(rows, pk_cases, view) if rows else None
    if cand is None:
        return
    if cand["mode"] == "each":   # the action word of every decision tool, formed like the ones already seen
        tv = st["xp"].get("tv") or {}
        known = cand.get("item_actions") or {}
        if known and all(v == k.split("_")[0] for k, v in known.items()):
            for t in tv.get("decision") or {}:
                if t != cand["decision_action"] and (tv["decision"][t]["choice"] or tv["decision"][t]["required"]) \
                        and not any(a in tv["decision"][t]["required"] for a in tv["decision"][t]["index"]):
                    known.setdefault(t, t.split("_")[0])
            cand["item_actions"] = known
    res = rc.combo_check(cand, rows)
    if res["status"] == "contradicted":
        return
    same = cur and all(cur.get(k) == v for k, v in cand.items())
    if same:
        return
    st["xp"]["seq"] = int(st["xp"].get("seq", 0)) + 1
    st.setdefault("combos", {})[kind] = {
        **cand, "id": (cur or {}).get("id") if cur and cur.get("source") == "explore" else f"XC{st['xp']['seq']}",
        "member": view["member"], "part_kind": view["pk"], "unit": view["unit"], "note": "", "source": "explore",
        "status": res["status"], "n_support": len(res["support"]), "n_matched": len(res["matched"]),
        "contradicted_by": []}
    st["version"] = int(st.get("version", 0)) + 1


def update(st: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    """Re-derive everything from the table (called after every graded case, cases already typed): regions per
    type, the rules of solved regions, part rows of multi-part cases, the mechanical combination rules; and
    settle the pending trial with the score of the case that carried it."""
    from . import block as b  # noqa: PLC0415
    xp = st.get("xp")
    if not xp or not xp.get("tv"):
        return
    tv = xp["tv"]
    _codes(st, cases)
    xp["used"] = ex.used_values(cases, tv)
    xp["common"] = sorted(ex.common_stems(cases))
    annotate(st, cases)
    sp = _space(st)
    kinds = b.by_kind(cases)
    multi = {k for k in kinds if (st.get("part_kinds") or {}).get(k)}
    src: dict[str, list[str]] = {}
    for c in cases:   # which lookup answers a field, and with which argument
        for tool, args, flat in c.get("lk") or []:
            if len(args) == 1:
                for f in flat:
                    src.setdefault(f, [tool, next(iter(args))])
    xp["lookups"] = src
    stems = ({w[:5] for _, line in st.get("doc_lines") or [] for w in re.findall(r"[a-z]{4,}", line.lower())}
             if st.get("doc_lines") else None)
    old = xp.get("models") or {}
    models: dict[str, Any] = {}
    extra: dict[str, list[dict[str, Any]]] = {}
    for rnd in (0, 1):
        for kind, cs in kinds.items():
            if kind in multi:
                continue
            derived = an_.derived_fields(cs)
            rows = [r for c in cs if (r := ex.row_of(c, tv, derived)) is not None] + extra.get(kind, [])
            m = ex.derive(rows, len(sp), stems)
            if os.environ.get("XP_DEBUG"):
                by = {r["id"]: r for r in rows}
                for lf in m["leaves"]:
                    if not lf["clean"]:
                        lf["dbg"] = [[by[i]["dec"], by[i]["full"], by[i].get("virtual", False),
                                      {k: v for k, v in by[i]["feats"].items() if k in os.environ["XP_DEBUG"].split(",")}]
                                     for i in lf["ids"]]
            m["derived"] = derived
            m["names"] = sorted({k for r in rows[-40:] for k in r["feats"]})
            m["full"] = sorted({r["dec"] for r in rows if r["full"]})
            models[kind] = m
        xp["models"] = {**old, **models}
        if rnd == 1 or not multi:
            break
        extra = {}
        for kind in multi:
            view = _view(st, kind)
            if not view:
                continue
            _mech_combo(st, kind, cases, view)
            combo = _usable_combo(st, kind)
            if not combo:
                continue
            for c in kinds[kind]:
                try:
                    extra.setdefault(view["pk"], []).extend(part_rows(st, c, view, combo))
                except Exception:  # noqa: BLE001 -- an odd call shape costs its part rows, never the table
                    continue
    xp["models"] = models
    xp["space_n"] = len(sp)
    sync_rules(st, models)
    _settle_trial(st, cases)


def sync_rules(st: dict[str, Any], models: dict[str, Any]) -> None:
    """The rules of the solved regions in the rulebook (``source = explore``): written at the first full score
    (tentative, acted on at once), settled by the machine check like any rule."""
    xp = st["xp"]
    rules = st.setdefault("rules", {})
    keep: set[str] = set()
    for kind, m in models.items():
        for lf in m["leaves"]:
            out = _label_out(lf)
            if out is None:
                continue
            when = [{"field": rc.KIND_FIELD, "op": "=", "value": kind}] + lf["when"]
            key = json.dumps([when, lf["label"], lf.get("since", 0)], sort_keys=True, default=str)
            rid = xp["ids"].get(key)
            if rid is None:
                xp["seq"] = int(xp.get("seq", 0)) + 1
                rid = xp["ids"][key] = f"{ex.RULE_PREFIX}{xp['seq']}"
            keep.add(rid)
            won = next((t for t in reversed(xp.get("trials") or []) if t.get("score", 0) >= 1.0
                        and t.get("id") in lf["ids"]), None)
            if rid not in rules:
                rules[rid] = {"id": rid, "when": when, "decision_action": out[0], "decision_args": dict(out[1]),
                              "applies_to": ex.region_key(kind, lf), "not_when": "", "source": "explore",
                              "rule": ("found by systematic trials" + (f" ({won['source']})" if won else "")),
                              "status": "tentative", "n_support": lf["support"], "valid_from": int(lf.get("since") or 0),
                              "evidence": lf["ids"][-6:], "contradicted_by": [], "erased": [], "n_erased": 0}
                st["version"] = int(st.get("version", 0)) + 1
            rules[rid]["n_support"] = lf["support"]
    for rid in [r for r, x in rules.items() if x.get("source") == "explore" and r not in keep]:
        del rules[rid]
        st["version"] = int(st.get("version", 0)) + 1


def _settle_trial(st: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    xp = st["xp"]
    pend, xp["pending"] = xp.get("pending"), None
    if not pend or not cases:
        return
    new = cases[-1]
    took = ex.case_key(new, xp.get("tv"))
    if pend.get("call") is not None:
        taken = any(rc._call_agrees(c, pend["call"][0], pend["call"][1]) for c in new.get("calls") or [])  # noqa: SLF001
    else:
        taken = took == pend.get("cand")
    rec = {**{k: pend.get(k) for k in ("mode", "kind", "region", "cand", "source", "part")}, "id": new["id"],
           "t": new["t"], "taken": bool(taken), "took": took, "score": float(new["score"])}
    if pend.get("dissent") and taken:
        ds = xp.setdefault("dissent", {"n": 0, "won": 0})
        ds["n"], ds["won"] = int(ds["n"]) + 1, int(ds["won"]) + int(float(new["score"]) >= 1.0)
    if pend.get("mode") == "trial":
        xp.setdefault("trials", []).append(rec)
        if not taken:
            sk = xp.setdefault("skip", {}).setdefault(pend["region"], {})
            sk[pend["cand"]] = int(sk.get(pend["cand"], 0)) + 1
    else:
        xp.setdefault("acted", []).append(rec)
        del xp["acted"][:-400]
    st["last_explore"] = ({"suggested": pend.get("cand"), "taken": bool(taken), "took": took,
                           "score": float(new["score"]), "source": pend.get("source"), "region": pend.get("region")}
                          if pend.get("mode") == "trial" else None)


# ================================================================================================ decision time
def _skip(st: dict[str, Any], region: str) -> set[str]:
    return {k for k, n in ((st["xp"].get("skip") or {}).get(region) or {}).items() if n >= 1}


def _elsewhere(st: dict[str, Any], kind: str) -> list[str]:
    n: dict[str, int] = {}
    for k, m in (st["xp"].get("models") or {}).items():
        if k != kind:
            for lf in m["leaves"]:
                if lf["label"]:
                    n[lf["label"]] = n.get(lf["label"], 0) + lf["support"]
    return sorted(n, key=lambda k: (-n[k], k))


def next_candidate(st: dict[str, Any], kind: str, leaf: dict[str, Any] | None, model: dict[str, Any] | None,
                   feats: dict[str, Any] | None = None) -> tuple[str, str, str] | None:
    """(region key, decision, source) of the next trial in an unsolved region; None when it is solved or its plan
    is empty. A type without any graded case is one region without conditions."""
    model = model or {"leaves": [], "fields": []}
    leaf = leaf or {"path": [], "when": [], "label": None, "tried": {}, "support": 0, "clean": True, "ids": []}
    if leaf.get("label") and leaf.get("clean"):
        return None
    region = ex.region_key(kind, leaf)
    tried = dict(leaf["tried"])
    if SCOPE_BY_SIGNATURE and feats is not None and model.get("enum"):   # only what failed on requests with these
        tried = ex.tried_for(leaf, model, feats)                             # enumerated facts
        region += " | " + ", ".join(f"{f}={feats[f]}" for f in model["enum"] if f in feats)
    if leaf.get("label") and not leaf.get("clean"):   # full scores and failures of one decision that nothing separates
        tried[leaf["label"]] = 1
    p = ex.plan({**leaf, "tried": tried}, model, _space(st), doc_lines=st.get("doc_lines") or [],
                ranking=((st["xp"].get("rank") or {}).get(ex.region_key(kind, leaf)) or {}).get("order"),
                elsewhere=_elsewhere(st, kind), skip=_skip(st, region), kind=kind,
                other_kinds=[k for k in (st["xp"].get("models") or {}) if k != kind])
    return (region, p[0][0], p[0][1]) if p else None


def open_regions(st: dict[str, Any], kind: str | None) -> list[dict[str, Any]]:
    """The unsolved regions of a request type as the learner is shown them (one per tree leaf; the trials inside
    are scoped further by the enumerated facts of the request at hand)."""
    xp = st.get("xp") or {}
    model = (xp.get("models") or {}).get(kind or "")
    if not model:
        return []
    out = []
    for lf in model["leaves"]:
        if lf.get("label") and lf.get("clean"):
            continue
        region = ex.region_key(kind, lf)
        tried = dict(lf["tried"])
        if lf.get("label"):
            tried[lf["label"]] = 1
        rank = ((xp.get("rank") or {}).get(region) or {}).get("order")
        p = ex.plan({**lf, "tried": tried}, model, _space(st), doc_lines=st.get("doc_lines") or [], ranking=rank,
                    elsewhere=_elsewhere(st, kind), kind=kind,
                    other_kinds=[k for k in (xp.get("models") or {}) if k != kind])
        out.append({"region": region, "n": lf["n"], "tried": sorted(tried), "untried": [k for k, _ in p],
                    "ranked": rank})
    return out


def missing_lookups(st: dict[str, Any], kind: str, facts: dict[str, Any], *, by: dict[str, Any] | None = None,
                    lookups: dict[str, list[str]] | None = None, done: set[str] | None = None) -> list[list[Any]]:
    """The lookups still to make before a request (or a part, ``by`` = its own fields) can be judged: for every
    field the regions of the type test or a live rule of the type conditions on, that is not among the facts and
    that a known lookup answers from a value at hand -- [tool, {argument: value}], once each."""
    xp = st["xp"]
    need = set(((xp.get("models") or {}).get(kind) or {}).get("fields") or [])
    need |= {c["field"] for r in (st.get("rules") or {}).values() if r.get("status") in ("settled", "tentative")
             and any(x["field"] == rc.KIND_FIELD and x["value"] == kind for x in r.get("when") or [])
             for c in r.get("when") or [] if c["field"] != rc.KIND_FIELD}
    base = {p.strip() for f in need for p in re.split(r"(?<=.)[+-]", f.rsplit(".", 1)[-1])} - set(ex.REQ_FIELDS)
    src = {**(xp.get("lookups") or {}), **(lookups or {})}
    out: list[list[Any]] = []
    for f in sorted(base):
        if f in facts or f not in src:
            continue
        tool, arg = src[f]
        val = (by or {}).get(arg, facts.get(arg) if by is None else None)
        call = [tool, {arg: val}]
        if val is not None and call not in out and json.dumps(call, sort_keys=True, default=str) not in (done or ()):
            out.append(call)
    return out


def _own_ids(case: dict[str, Any], tool: str, tv: dict[str, Any]) -> dict[str, Any] | None:
    """The object arguments of a decision call that the lookups of this request identify (``case_id``); None when
    a required argument is neither a choice nor such an id (the model has to fill it in)."""
    d = (tv.get("decision") or {}).get(tool)
    if d is None:
        return None
    own: dict[str, Any] = {}
    for _, args, _flat in case.get("lk") or []:
        for k, v in args.items():
            own.setdefault(k, v)
    out = {}
    for a in d["required"]:
        if a in d["choice"] or a in d["index"]:
            continue
        if a not in own:
            return None
        out[a] = own[a]
    return out


def decide(st: dict[str, Any], case: dict[str, Any], *, serving: bool, fill_default: bool = False,
           done: set[str] | None = None, proposed: str | None = None) -> dict[str, Any] | None:
    """What the system does with the decision of the request at hand (``case``: its facts so far, typed and
    annotated). -> None (the model decides) or {"mode": "lookups", "calls"} | {"mode": "stated"} |
    {"mode": "rule" | "trial", "cand": decision key, "call": [tool, args] or None (the model fills the object
    arguments in), "region", "source", "rule"}."""
    from . import block as b  # noqa: PLC0415
    xp = st.get("xp")
    if not xp or not xp.get("tv"):
        return None
    tv = xp["tv"]
    kind = str(case["facts"].get(rc.KIND_FIELD) or "any")
    stated = case["facts"].get(ex.REQ_DECISION, ex.NONE) != ex.NONE
    view = _view(st, kind) if st.get("part_kinds") else None
    if view and (case.get("parts") or {}).get(view["member"]):
        return _decide_parts(st, case, kind, view, serving=serving and not stated, fill_default=fill_default,
                             done=done)
    model = (xp.get("models") or {}).get(kind)
    todo = missing_lookups(st, kind, case["facts"], done=done)
    if todo:
        return {"mode": "lookups", "calls": todo, "kind": kind}
    feats = ex.feats_of(case["facts"], (model or {}).get("derived") or [])
    leaf = ex.locate(model, feats)
    out = _label_out(leaf, model, feats)
    if out is not None and leaf["label"] not in _space(st):
        out = None   # (a full score of something that is no decision of the space, e.g. a plain closing call)
    learned = b.live_rule(st, case)     # a rule of the learner's that binds here (settled, or a full score of its own)
    if learned is not None and (out is None or int(learned.get("n_support") or 0) > leaf["support"]):
        cand = rc.call_text(learned["decision_action"], learned.get("decision_args"))
        return _act(case, tv, "rule", kind, cand, "learner", rule=learned["id"])
    own_ok = (serving and proposed is not None and leaf is not None and proposed in _space(st)
              and not ex.failed_for(leaf, model, feats, proposed)
              and int(leaf["tried"].get(proposed, 0)) < OWN_FAILS_MAX)
    if out is not None and own_ok and proposed != leaf["label"] and not stated:
        # serving: a rule does not overrule a decision of the executor that has not failed in this situation -- the
        # disagreement is the experiment (its outcome is kept: ``xp["dissent"]``)
        return {"mode": "trial", "kind": kind, "cand": proposed, "source": "model", "rule": None,
                "region": ex.region_key(kind, leaf), "tool": ex.parse_key(proposed)[0],
                "args": ex.parse_key(proposed)[1], "call": None, "own": True,
                "dissent": leaf["support"] >= rc.MIN_SUPPORT}
    if out is not None and not serving and proposed is not None and proposed != leaf["label"] \
            and proposed in _space(st) and proposed not in leaf["tried"] and not stated:
        # test: against a decision that never failed in this region, a rule with one full score does not decide;
        # one with more does unless, in serving, such disagreements were mostly won by the executor
        ds = xp.get("dissent") or {}
        if leaf["support"] < rc.MIN_SUPPORT or int(ds.get("won", 0)) > int(ds.get("n", 0)) - int(ds.get("won", 0)):
            return None
    if out is not None:
        rid = xp["ids"].get(json.dumps([[{"field": rc.KIND_FIELD, "op": "=", "value": kind}] + leaf["when"],
                                        leaf["label"], leaf.get("since", 0)], sort_keys=True, default=str))
        return _act(case, tv, "rule", kind, leaf["label"], "explore", rule=rid, region=ex.region_key(kind, leaf))
    if stated:
        return {"mode": "stated", "kind": kind}
    if not serving or model is None and not xp.get("models"):
        return None
    if leaf is None:   # nothing of this type failed in this situation yet: the documents decide
        return None
    if not (model or {}).get("full") and leaf["n"] < OWN_FAILS_MAX:
        return None   # no full score in the whole type to delimit a region against, and hardly any failure yet
    if own_ok:   # the executor's own decision has not failed on a request like this one: it is the trial
        return {"mode": "trial", "kind": kind, "cand": proposed, "source": "model", "rule": None,
                "region": ex.region_key(kind, leaf), "tool": ex.parse_key(proposed)[0],
                "args": ex.parse_key(proposed)[1], "call": None, "own": True}
    nxt = next_candidate(st, kind, leaf, model, feats)
    if nxt is None:
        return None
    return _act(case, tv, "trial", kind, nxt[1], nxt[2], region=nxt[0])


def _act(case: dict[str, Any], tv: dict[str, Any], mode: str, kind: str, cand: str, source: str, *,
         rule: str | None = None, region: str | None = None) -> dict[str, Any] | None:
    tool, args = ex.parse_key(cand)
    d = (tv.get("decision") or {}).get(tool)
    if d is None or any(a in d["choice"] and a not in args for a in d["required"]):
        return None   # not a complete decision of the schema (a required choice is missing)
    own = _own_ids(case, tool, tv)
    return {"mode": mode, "kind": kind, "cand": cand, "source": source, "rule": rule, "region": region,
            "tool": tool, "args": args, "call": [tool, {**own, **args}] if own is not None else None}


def _decide_parts(st: dict[str, Any], case: dict[str, Any], kind: str, view: dict[str, Any], *, serving: bool,
                  fill_default: bool, done: set[str] | None) -> dict[str, Any] | None:
    xp = st["xp"]
    tv = xp["tv"]
    pk = view["pk"]
    parts = _parts(st, case, view)
    todo: list[list[Any]] = []
    for p in parts:
        for c in missing_lookups(st, pk, p["facts"], by=p["member"],
                                 lookups={f: v for f, v in (view.get("lookups") or {}).items()}, done=done):
            if c not in todo:
                todo.append(c)
    if todo:
        return {"mode": "lookups", "calls": todo[:8], "kind": kind}
    combo = _usable_combo(st, kind)
    if not combo:
        return None
    model = (xp.get("models") or {}).get(pk)
    leaves = [ex.locate(model, p["feats"]) for p in parts]
    outs: list[Any] = [_label_out(lf, model, p["feats"]) for lf, p in zip(leaves, parts)]
    mode, cand, source, region, part = "rule", None, "explore", None, None
    unknown = [i for i, o in enumerate(outs) if o is None]
    pd = combo.get("pass_decision")
    if combo["mode"] == "first_pass":   # parts after the first passing one do not matter
        first = next((i for i, o in enumerate(outs) if o is not None and o[0] == pd), len(outs))
        unknown = [i for i in unknown if i < first]
    if unknown:
        if not serving:
            return None
        u = unknown[0]
        if len(unknown) > 1 and not fill_default:
            return None
        nxt = next_candidate(st, pk, leaves[u], model, parts[u]["feats"]) if leaves[u] is not None else None
        if nxt is None:
            return None
        region, cand, source = nxt
        mode, part = "trial", parts[u]["n"]
        pkey = ex.dkey(pd, {}, tv) if pd else None
        if combo["mode"] == "first_pass" and pkey and u > 0 and pkey in leaves[u]["tried"]:
            outs[u] = (NOT_PASS, {})   # known not to pass; which other decision is right does not matter here
            mode, cand, source, region = "rule", None, "explore", None
        else:
            if combo["mode"] == "first_pass" and pkey and pkey not in leaves[u]["tried"] \
                    and pkey not in _skip(st, region):
                cand, source = pkey, "nearest"   # whether this part passes is what a ranked request can test
            outs[u] = ex.parse_key(cand)
        default = max(((lf["support"], lf["label"]) for lf in (model or {}).get("leaves") or [] if lf["label"]),
                      default=(0, None))[1]
        for i in unknown[1:]:
            if default is None:
                return None
            outs[i] = ex.parse_key(default)
    call, det = rc.combo_predict(combo, parts, outs)
    if not det or call is None:
        return None
    own = _own_ids(case, call[0], tv) or {}
    return {"mode": mode, "kind": kind, "cand": cand or rc.call_text(call[0], {k: v for k, v in call[1].items()
                                                                               if rc._scalar(v)}),  # noqa: SLF001
            "source": source, "rule": combo["id"], "region": region, "part": part, "tool": call[0],
            "args": call[1], "call": [call[0], {**own, **call[1]}], "composite": True}


# ================================================================================================ the guard
def _steps(ctx: Any, is_read: Callable[[str, dict[str, Any]], bool]) -> list[dict[str, Any]]:
    return [{"action": x.action, "args": dict(x.args or {}), "ok": bool(x.ok), "obs": str(x.observation),
             "read": bool(is_read(x.action, dict(x.args or {})))} for x in ctx.transitions]


def _shown(call: list[Any]) -> str:
    return f"{call[0]}({json.dumps(call[1], ensure_ascii=False, default=str)})"


def make_xguard(st: dict[str, Any], *, is_read: Callable[[str, dict[str, Any]], bool], instruction: str,
                trace: dict[str, Any] | None = None, serving: bool = False, fill_default: bool = False
                ) -> Callable[[Any, str, dict[str, Any]], str | None]:
    """The decision-time guard with systematic exploration (see the module text). It is called with the decision
    call the executor (or a compiled act skill) is about to make; a returned text means that call was NOT made."""
    from . import block as b  # noqa: PLC0415
    trace = trace if trace is not None else {}
    state: dict[str, Any] = {"holds": 0, "held_lookups": False, "done": False, "vetoes": 0}

    def guard(ctx: Any, action: str, args: dict[str, Any]) -> str | None:
        steps = _steps(ctx, is_read)
        if state["done"] or any(x["ok"] and not x["read"] for x in steps):
            return None   # the decision of this request was made; what follows is its closing call
        for _ in range(3):
            steps = _steps(ctx, is_read)
            case = b._now_case(st, steps, instruction, action, args)  # noqa: SLF001
            done = {json.dumps([x["action"], x["args"]], sort_keys=True, default=str) for x in steps if x["read"]}
            d = decide(st, case, serving=serving, fill_default=fill_default, done=done,
                       proposed=ex.dkey(action, {k: v for k, v in (args or {}).items() if rc._scalar(v)},  # noqa: SLF001
                                        st["xp"].get("tv")))
            if d is None or d["mode"] != "lookups":
                break
            calls = d["calls"]
            if not state["held_lookups"]:
                state["held_lookups"] = True
                trace.setdefault("lookup_holds", []).append([_shown(c) for c in calls])
                return ("Not executed (nothing was written): the learned rules for this kind of request depend on "
                        "facts not looked up yet. Make exactly these calls first: "
                        + "; ".join(_shown(c) for c in calls) + ". Then decide again.")
            for c in calls:   # the executor decided again without them: the system looks them up itself
                ctx.execute(c[0], dict(c[1]), source="system:lookup")
                trace.setdefault("system_lookups", []).append(_shown(c))
        else:
            d = None
        if d is not None and d["mode"] == "stated":
            trace["stated"] = True
        if d is None or d["mode"] in ("stated", "lookups"):
            return None
        took = [action, dict(args or {})]
        agrees = (rc._call_agrees(took, d["call"][0], {k: v for k, v in d["call"][1].items()}) if d.get("composite")  # noqa: SLF001
                  else rc._call_agrees(took, d["tool"], d["args"]))  # noqa: SLF001
        info = {k: d.get(k) for k in ("mode", "kind", "cand", "source", "rule", "region", "part", "dissent")}
        pend = {**info, "call": d["call"] if d.get("composite") else None}
        if agrees:
            st["xp"]["pending"] = pend
            trace.setdefault("agreed", []).append(info)
            state["done"] = True
            return None
        if d.get("composite") and d["mode"] == "rule":
            # a multi-part decision computed from the parts' rules against a different one of the executor: in
            # serving the executor's is the experiment (its outcome is kept); at test the rules decide unless such
            # disagreements were mostly won by the executor
            ds = st["xp"].get("dissent") or {}
            if serving:
                st["xp"]["pending"] = {**info, "mode": "trial", "source": "model", "dissent": True, "call": took,
                                       "cand": rc.call_text(action, {k: v for k, v in (args or {}).items()
                                                                     if rc._scalar(v)})}  # noqa: SLF001
                trace.setdefault("dissent", []).append(info)
                state["done"] = True
                return None
            if int(ds.get("won", 0)) > int(ds.get("n", 0)) - int(ds.get("won", 0)):
                trace.setdefault("dissent", []).append(info)
                return None
        why = (f"the learned rule [{d['rule']}] covers the facts of this request" if d["mode"] == "rule" else
               "this request is in a situation in which every decision made so far scored 0, and this is the next "
               "decision to try there")
        if d["call"] is not None:   # the system carries the decision out itself
            ok, obs = ctx.execute(d["call"][0], dict(d["call"][1]), source="system:decision")
            trace.setdefault("fired", []).append({**info, "want": d["cand"], "executed": bool(ok)})
            if ok:
                st["xp"]["pending"] = pend
                state["done"] = True
                return (f"Your call was not executed: {why}, so the system made the decision itself: "
                        f"{_shown(d['call'])} -> {str(obs)[:300]}. The decision of this request is made; do not make "
                        "another one -- close the request now.")
            if d["mode"] == "trial" and d.get("region"):
                sk = st["xp"].setdefault("skip", {}).setdefault(d["region"], {})
                sk[d["cand"]] = int(sk.get(d["cand"], 0)) + 1
            return None
        state["vetoes"] += 1
        if state["vetoes"] > MAX_HOLDS:
            return None
        st["xp"]["pending"] = pend
        trace.setdefault("fired", []).append({**info, "want": d["cand"], "executed": None})
        return (f"Not executed (nothing was written): {why}. Make this decision instead: {d['cand']} (fill in the "
                "ids of this request). Do not repeat the call you just made.")
    return guard


class XGuard(BasePlugin):
    """``make_xguard`` on the agent's own decision calls, plus, after the first lookup that tells the request
    type, the rules and notes of THAT type (and of its parts' type) -- the per-request briefing, with the token
    budget applied to it."""

    name = "rules_guard"

    def __init__(self, guard: Callable[[Any, str, dict[str, Any]], str | None],
                 is_read: Callable[[str, dict[str, Any]], bool], st: dict[str, Any], *, instruction: str,
                 budget_tokens: int, serving: bool, trace: dict[str, Any] | None = None,
                 parts: Callable[[Any], str | None] | None = None) -> None:
        self.guard, self.is_read, self.st, self.parts = guard, is_read, st, parts
        self.instruction, self.budget, self.serving = instruction, int(budget_tokens), bool(serving)
        self.trace = trace if trace is not None else {}
        self._briefed: str | None = None

    def veto(self, ctx: Any, action: str, args: dict[str, Any]) -> str | None:
        return None if self.is_read(action, dict(args or {})) else self.guard(ctx, action, dict(args or {}))

    def after_action(self, ctx: Any, tr: Any) -> str | None:
        from . import block as b  # noqa: PLC0415
        if tr.source != "llm" and not str(tr.source).startswith("skill"):
            return None
        if not self.is_read(tr.action, dict(tr.args or {})):
            return None
        notes = []
        try:
            if self._briefed is None and self.st.get("kind_spec"):
                steps = _steps(ctx, self.is_read)
                case = b._now_case(self.st, steps, self.instruction)  # noqa: SLF001
                kind = str(case["facts"].get(rc.KIND_FIELD) or "")
                if kind and kind not in ("other", "any") and "?" not in kind:
                    self._briefed = kind
                    text = b.render_kind(self.st, kind, self.budget, serving=self.serving)
                    if text:
                        notes.append(text)
                        self.trace["kind_brief"] = {"kind": kind, "tokens": b.approx_tokens(text)}
            if self.parts is not None:
                p = self.parts(ctx)
                if p:
                    notes.append(p)
        except Exception:  # noqa: BLE001 -- the briefing is advice; an error costs the note, not the task
            pass
        return "\n".join(notes) or None


__all__ = ["XGuard", "annotate", "decide", "enable", "make_xguard", "missing_lookups", "next_candidate", "note_tools", "open_regions",
           "part_rows", "sync_rules", "update", "xp_of"]
