"""Deterministic induction of a decision policy from (observed features, decision taken, score) rows.

Per request kind the learner keeps EVERY row -- full score and lower score alike -- and induces

* ``rules``  an ordered decision list ``if <condition> -> <decision>``: for each decision that earned full score
  (rarest first), the simplest conditions that cover its full-score rows and none of the full-score rows of another
  decision (sequential covering; conditions are conjunctions of at most two predicates);
* ``default`` the decision with the most full-score rows (it applies when no rule does);
* ``avoid``  for each decision that scored below full, the conditions that cover those rows and none of its own
  full-score rows: "in this situation this decision does not score". This is the contrast use of lower-score
  episodes: a 0 says the choice was wrong there, not what is right.

``advise`` walks the list for a running request: the first rule whose condition holds gives the decision unless an
``avoid`` region of that decision holds too, in which case the walk goes on; when every decision the list offers is
vetoed the situation is UNSETTLED (what failed there is known, what scores is not): the hypothesise-and-test agenda.

Predicates (machine-evaluable; ``holds``): ``{"f": feature, "op": "eq", "v": value}``, ``{"op": "gt" | "le",
"thr": t, "lo": a, "hi": b, "named": bool}`` (the evidence brackets the threshold in [a, b); ``named``: a number a
document the agent read names lies in the bracket and is used), ``{"op": "between", "lo": a, "hi": b}``.
A predicate over a feature the request has not looked up yet is UNKNOWN (None).

Ranking of candidate conditions (Occam): more target rows covered, then more "soft" rows (lower-score rows of other
decisions: a situation in which something else failed is probably the same hidden situation), then lower cost --
enumerated fields before numeric thresholds before recurring identifiers before values seen once; one predicate
before two. Pure functions; no I/O.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any, Iterable

MAX_RULES_PER_DECISION = 4
MAX_ENUM = 8             # distinct values up to which a string field counts as enumerated
MAX_PAIR_SEEDS = 14
MAX_ALTS = 2
MIN_CONTRAST = 3         # contrast rows with a numeric field before a threshold on it is induced
PRIOR_PENALTY = 1.0      # rows a predicate over a field outside the plausible set must explain in addition
MAX_ORDERED = 4          # decisions up to which every order of the list is tried
MIN_VALUE = 1.5         # evidence a condition needs (rows; see ``cover``)
PAIR_PENALTY = 1.0      # rows a two-predicate condition must explain beyond a one-predicate one
RANK_ENUM, RANK_NUM, RANK_ID, RANK_ONCE = 0.0, 1.0, 2.0, 3.0


def is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def holds(p: dict[str, Any], feats: dict[str, Any]) -> bool | None:
    if p["f"] not in feats:
        return None
    x = feats[p["f"]]
    op = p["op"]
    if op == "eq":
        return x == p["v"] and isinstance(x, bool) == isinstance(p["v"], bool)
    if op == "in":
        return x in p["v"]
    if not is_num(x):
        return False
    if op == "gt":
        return x > p["thr"]
    if op == "le":
        return x <= p["thr"]
    if op == "between":
        return p["lo"] < x <= p["hi"]
    raise ValueError(f"unknown predicate op {op!r}")


def conj(when: list[dict[str, Any]], feats: dict[str, Any]) -> bool | None:
    """True / False / None (unknown: nothing false, something not looked up yet)."""
    unknown = False
    for p in when:
        h = holds(p, feats)
        if h is False:
            return False
        if h is None:
            unknown = True
    return None if unknown else True


def matches(when: list[dict[str, Any]], row: dict[str, Any]) -> bool:
    return conj(when, row["feats"]) is True


class Stats:
    """Value statistics of the rows of one kind (which fields are enumerated, which values recur)."""

    def __init__(self, rows: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> None:
        self.counts: dict[str, dict[Any, int]] = {}
        for r in rows:
            for f, v in r["feats"].items():
                if not is_num(v):
                    c = self.counts.setdefault(f, {})
                    c[v] = c.get(v, 0) + 1
        for f, v in (extra or {}).items():   # the running request's own values count as an occurrence
            if not is_num(v):
                c = self.counts.setdefault(f, {})
                c[v] = c.get(v, 0) + 1

    def rank(self, p: dict[str, Any]) -> float:
        if p["op"] in ("gt", "le"):
            return RANK_NUM
        if p["op"] == "between":
            return RANK_NUM + 0.75
        c = self.counts.get(p["f"], {})
        if c.get(p["v"], 0) <= 1:   # seen once: usable only when the field's other values do recur (an entity)
            return RANK_ID + 0.5 if any(n >= 2 for n in c.values()) and len(c) > MAX_ENUM else RANK_ONCE
        return RANK_ENUM if (len(c) <= MAX_ENUM or isinstance(p["v"], bool) or p["v"] is None) else RANK_ID


def _snap(lo: float, hi: float, named: Iterable[float]) -> tuple[float, bool]:
    """A threshold t with lo <= t < hi: a named number in the bracket, else the midpoint."""
    inside = sorted(n for n in named if lo <= n < hi)
    if inside:
        return inside[0], True
    return round((lo + hi) / 2.0, 4), False


def _num_preds(f: str, T: list[dict[str, Any]], X: list[dict[str, Any]], named: Iterable[float],
               band: bool) -> list[dict[str, Any]]:
    xs = [r["feats"][f] for r in X if is_num(r["feats"].get(f))]
    ts = [r["feats"][f] for r in T if is_num(r["feats"].get(f))]
    if len(xs) < MIN_CONTRAST or not ts:   # a threshold needs something on its other side
        return []
    out = []
    hi_x, lo_x = max(xs), min(xs)
    above = [t for t in ts if t > hi_x]
    if above:
        thr, nm = _snap(hi_x, min(above), named)
        out.append({"f": f, "op": "gt", "thr": thr, "lo": hi_x, "hi": min(above), "named": nm})
    below = [t for t in ts if t < lo_x]
    if below:
        thr, nm = _snap(max(below), lo_x, named)
        out.append({"f": f, "op": "le", "thr": thr, "lo": max(below), "hi": lo_x, "named": nm})
    if band and not above and not below:
        a, b = min(ts), max(ts)
        if not any(a <= x <= b for x in xs):
            out.append({"f": f, "op": "between", "lo": round((max(x for x in xs if x < a) + a) / 2.0, 4),
                        "hi": round((b + min(x for x in xs if x > b)) / 2.0, 4)})
    return out


def candidates(T: list[dict[str, Any]], X: list[dict[str, Any]], named: Iterable[float] = (), *,
               band: bool = False) -> list[list[dict[str, Any]]]:
    """Conjunctions (<= 2 predicates) that hold on at least one row of T and on no row of X."""
    named = list(named)
    feats = sorted({f for r in T for f in r["feats"]})
    out: list[list[dict[str, Any]]] = []
    seeds: list[tuple[int, dict[str, Any]]] = []
    for f in feats:
        vals: dict[Any, int] = {}
        numeric = False
        for r in T:
            if f in r["feats"]:
                v = r["feats"][f]
                if is_num(v):
                    numeric = True
                else:
                    vals[v] = vals.get(v, 0) + 1
        for v, n in sorted(vals.items(), key=lambda kv: (-kv[1], json.dumps(kv[0], default=str))):
            p = {"f": f, "op": "eq", "v": v}
            if not any(r["feats"].get(f, _MISSING) == v for r in X):
                out.append([p])
            else:
                seeds.append((n, p))
        if numeric:
            out += [[p] for p in _num_preds(f, T, X, named, band)]
    seeds.sort(key=lambda s: (-s[0], s[1]["f"], json.dumps(s[1]["v"], default=str)))
    for _, p in seeds[:MAX_PAIR_SEEDS]:
        T2 = [r for r in T if holds(p, r["feats"]) is True]
        X2 = [r for r in X if holds(p, r["feats"]) is True]
        for g in feats:
            if g == p["f"]:
                continue
            seen: set[Any] = set()
            numeric = False
            for r in T2:
                if g in r["feats"]:
                    w = r["feats"][g]
                    if is_num(w):
                        numeric = True
                    elif w not in seen:
                        seen.add(w)
                        if not any(r2["feats"].get(g, _MISSING) == w for r2 in X2):
                            out.append([p, {"f": g, "op": "eq", "v": w}])
            if numeric:
                out += [[p, q] for q in _num_preds(g, T2, X2, named, band)]
    return out


_MISSING = object()


def _key(when: list[dict[str, Any]]) -> str:
    return json.dumps(sorted(({"f": p["f"], "op": p["op"], "v": p.get("v")} for p in when),
                             key=lambda d: json.dumps(d, sort_keys=True, default=str)), sort_keys=True, default=str)


def cover(T: list[dict[str, Any]], X: list[dict[str, Any]],
          soft: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = (), *,
          named: Iterable[float] = (), stats: Stats | None = None, max_rules: int = MAX_RULES_PER_DECISION,
          band: bool = False, once: bool = False, soft_weight: float = 0.5,
          pair_penalty: float = PAIR_PENALTY, min_rows: int = 1,
          prior: Any = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sequential covering of T against X. -> (regions ``{when, rows (episodes of T covered), soft, alts}``, the
    rows of T left uncovered). ``once=False`` forbids predicates over values seen only once (they cannot recur)."""
    stats = stats or Stats(list(T) + list(X) + [r for g in soft for part in g for r in part])
    remaining = list(T)
    out: list[dict[str, Any]] = []
    if T and not X:   # nothing to contrast with: the whole kind
        return [{"when": [], "rows": [r["episode"] for r in T], "soft": 0, "alts": []}], []
    while remaining and len(out) < max_rules:
        scored = []
        for c in candidates(remaining, X, named, band=band):
            ranks = [stats.rank(p) for p in c]
            if not once and any(r >= RANK_ONCE for r in ranks):
                continue
            cov = [r for r in remaining if matches(c, r)]
            if not cov:
                continue
            # soft evidence: rows in which ANOTHER decision scored below full count only when the condition
            # holds on none of that decision's full-score rows ("everything tried in this situation failed")
            sc = sum(n for n in (sum(1 for r in fails if matches(c, r)) for fails, passes in soft
                                 if not any(matches(c, r) for r in passes)))
            cost = sum(ranks) + 0.5 * (len(c) - 1)
            # a conjunction of two is one of far more hypotheses than a single predicate: it has to explain
            # more rows to be believed (``pair_penalty`` rows); a hypothesis worth nothing is not made
            value = len(cov) + soft_weight * sc - (pair_penalty if len(c) > 1 else 0.0)
            # one row alone supports no condition: it needs a second row, or a row in which another decision
            # failed in the same situation
            if prior is not None and not all(prior(p) for p in c):
                continue   # only predicates the plausibility filter admits (``PolicyStore.plausible``)
            ents = getattr(prior, "entities", ())
            ev = len(cov) + (sc if all(p["f"] in ents for p in c) else 0)   # soft rows count for an entity only
            if value < MIN_VALUE or ev < min_rows + (1 if len(c) > 1 and min_rows > 1 else 0):
                continue
            scored.append((-value, len(c), cost, _key(c), c, cov, sc))
        if not scored:
            break
        scored.sort(key=lambda s: s[:4])
        _, _, _, _, best, cov, sc = scored[0]
        alts = []
        for s in scored[1:]:
            if len(alts) >= MAX_ALTS:
                break
            if len(s[5]) == len(cov) and {p["f"] for p in s[4]} != {p["f"] for p in best}:
                alts.append(s[4])
        out.append({"when": best, "rows": [r["episode"] for r in cov], "soft": sc, "alts": alts})
        gone = {id(r) for r in cov}
        remaining = [r for r in remaining if id(r) not in gone]
    return out, remaining


def rule_id(scope: str, kind: str, decision: str, when: list[dict[str, Any]]) -> str:
    return "pr-" + hashlib.sha256(json.dumps([scope, kind, decision, _key(when)]).encode()).hexdigest()[:12]


def induce_kind(rows: list[dict[str, Any]], *, scope: str = "", kind: str = "",
                named: Iterable[float] = (), prior: Any = None) -> dict[str, Any]:
    """The decision table of one kind from its (non-stale) rows ``{episode, t, feats, decision, score, full}``."""
    named = sorted(set(named))
    rows = sorted(rows, key=lambda r: (r.get("t") or 0, str(r.get("episode"))))
    stats = Stats(rows)
    P: dict[str, list[dict[str, Any]]] = {}
    F: dict[str, list[dict[str, Any]]] = {}
    trials: list[dict[str, Any]] = []
    for r in rows:
        if not r["full"] and r.get("trial"):
            trials.append(r)   # a failed trial in an unsettled situation: a fact about that situation only
            continue           # (``failed_here``), never the seed of a region of its own
        (P if r["full"] else F).setdefault(r["decision"], []).append(r)
    decisions = sorted(set(P) | set(F))
    counts = {d: {"full": len(P.get(d, [])), "below": len(F.get(d, []))} for d in decisions}
    default = max(P, key=lambda d: (len(P[d]), -decisions.index(d))) if P else None
    order = sorted((d for d in P if d != default), key=lambda d: (len(P[d]), d))
    def build(seq: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
        rules: list[dict[str, Any]] = []
        conflicts: list[str] = []
        claimed: set[int] = set()
        for d in seq:
            T = [r for r in P[d] if id(r) not in claimed]
            X = [r for d2 in P if d2 != d for r in P[d2] if id(r) not in claimed]
            soft = [(F[d2], P.get(d2, [])) for d2 in F if d2 != d]
            regs, left = cover(T, X, soft, named=named, stats=stats, prior=prior)
            own = [r for r in F.get(d, []) if id(r) not in claimed]
            if own and regs:   # tighter when it costs nothing: conditions that also exclude d's own lower-score rows
                regs2, left2 = cover(T, X + own, soft, named=named, stats=stats, prior=prior)
                if len(regs2) <= len(regs) and len(left2) <= len(left):
                    regs, left = regs2, left2
            conflicts += [r["episode"] for r in left]
            for g in regs:
                below = sum(1 for r in F.get(d, []) if matches(g["when"], r))
                rules.append({"id": rule_id(scope, kind, d, g["when"]), "when": g["when"], "decision": d,
                              "support": {"full": len(g["rows"]), "below": below}, "evidence": g["rows"][-12:],
                              "alts": g["alts"]})
                claimed |= {id(r) for r in rows if matches(g["when"], r)}
        return rules, conflicts

    # the order of the list matters (an earlier rule claims its rows): rarest decision first, and -- when there are
    # few decisions -- every order is tried and the shortest consistent list wins
    seqs = [order] if len(order) > MAX_ORDERED else [list(p) for p in itertools.permutations(order)]
    best = None
    for i, seq in enumerate(seqs):
        rs, cf = build(seq)
        key = (len(cf), sum(len(g["when"]) for g in rs), len(rs), 0 if seq == order else 1, i)
        if best is None or key < best[0]:
            best = (key, rs, cf)
    rules, conflicts = (best[1], list(best[2])) if best else ([], [])
    avoid: list[dict[str, Any]] = []
    for d in sorted(F):
        soft = [(F[d2], P.get(d2, [])) for d2 in F if d2 != d]
        if not P.get(d):
            # never scored full in this kind (a trial, or what the documents prescribe and the grader rejects):
            # where does it fail? Contrast with every request some other decision solved. Only a condition with
            # evidence becomes a region -- never "always": a wrong guess in one situation must not rule the
            # decision out in another. What is left is "what also failed here" of its situation (``failed_here``).
            solved = [r for d2 in P for r in P[d2]]
            regs, _ = cover(F[d], solved, soft, named=named, stats=stats, soft_weight=1.0, min_rows=2,
                            prior=prior) if solved else ([], [])
            regs = [g for g in regs if g["when"]]
            left = []
        else:
            # a region "this decision does not score here" needs two of its own failures
            regs, left = cover(F[d], P[d], soft, named=named, stats=stats, soft_weight=1.0, min_rows=2, prior=prior)
        for g in regs:
            avoid.append({"id": rule_id(scope, kind, "!" + d, g["when"]), "when": g["when"], "decision": d,
                          "n": len(g["rows"]), "evidence": g["rows"][-12:], "alts": g["alts"],
                          "last_t": max((r.get("t") or 0) for r in F[d] if r["episode"] in set(g["rows"]))})
        for r in left:   # a failure no condition explains yet is still remembered for exactly its own values
            conflicts.append(r["episode"])
    avoid.sort(key=lambda a: (-a["n"], a["id"]))
    table = {"scope": scope, "kind": kind, "n": len(rows), "decisions": counts, "default": default,
             "default_id": rule_id(scope, kind, default, []) if default else None,
             "rules": rules, "avoid": avoid, "conflicts": sorted(set(conflicts)), "named": named,
             "features": sorted({p["f"] for g in rules + avoid for p in g["when"]}),
             "prior": bool(prior)}
    table["confidence"] = confidence(table)
    by_ep = {r["episode"]: r for r in rows}
    for a in avoid:   # which of the decision's own rules the failures happened under (a veto corrects a rule only
        # where it was seen to fail; a failure elsewhere is a fact about that other situation)
        a["inside"] = [g["id"] for g in rules if g["decision"] == a["decision"]
                       and any(matches(g["when"], by_ep[e]) for e in a["evidence"])]
    for a in avoid:   # what the list gives where this decision is vetoed (None: unsettled, or it depends)
        got = {(x["state"], x.get("decision")) for x in (advise(table, by_ep[e]["feats"]) for e in a["evidence"])}
        a["then"] = next(iter(got))[1] if len(got) == 1 and next(iter(got))[0] == "advice" else None
    return table


def confidence(table: dict[str, Any]) -> float:
    """Share of the kind's rows the table explains: full-score rows it would advise the same decision for, and
    lower-score rows it would not."""
    n = table["n"]
    return round(1.0 - len(table.get("conflicts") or []) / n, 4) if n else 0.0


def advise(table: dict[str, Any] | None, feats: dict[str, Any]) -> dict[str, Any]:
    """Walk the decision list for the features looked up so far.

    -> ``{"state": "pending", "needs": [features]}`` while a predicate that could change the outcome is unknown;
       ``{"state": "advice", "decision", "rule" (id or None for the default), "when", "support", "vetoed": [...]}``;
       ``{"state": "unsettled", "vetoed": [{decision, when, n}], ...}`` when every decision the list offers is known
       to score below full here; ``{"state": "none"}`` without a table or without any evidence."""
    if not table or not table.get("n"):
        return {"state": "none"}
    vetoed: list[dict[str, Any]] = []
    needs: list[str] = []

    unless: list[dict[str, Any]] = []

    def veto(d: str, rule: str | None) -> bool:
        """Is d, as proposed by ``rule`` (None: the default), known to score below full for these features? A
        region that needs a lookup not made yet does not block the advice: it is reported in ``unless`` (and the
        advice changes when the lookup happens)."""
        hit = False
        for a in table["avoid"]:
            if a["decision"] != d or (rule is not None and rule not in (a.get("inside") or [])):
                continue
            h = conj(a["when"], feats)
            if h is True:
                if not any(v["id"] == a["id"] for v in vetoed):
                    vetoed.append({"id": a["id"], "decision": d, "when": a["when"], "n": a["n"]})
                hit = True
            elif h is None and not any(u["id"] == a["id"] for u in unless):
                unless.append({"id": a["id"], "decision": d, "when": a["when"], "n": a["n"]})
        return hit

    def known(decision: str) -> list[dict[str, Any]]:
        """The vetoes that applied, plus what else is known to score below full for these features."""
        out = list(vetoed)
        for a in table["avoid"]:
            if a["decision"] != decision and conj(a["when"], feats) is True and not any(v["id"] == a["id"] for v in out):
                out.append({"id": a["id"], "decision": a["decision"], "when": a["when"], "n": a["n"]})
        return out

    for r in table["rules"]:
        h = conj(r["when"], feats)
        if h is False:
            continue
        if h is None:
            needs.extend(p["f"] for p in r["when"] if p["f"] not in feats)
            return {"state": "pending", "needs": sorted(set(needs))}
        if not veto(r["decision"], r["id"]):
            return {"state": "advice", "decision": r["decision"], "rule": r["id"], "when": r["when"],
                    "support": r["support"], "vetoed": known(r["decision"]),
                    "unless": [u for u in unless if u["decision"] == r["decision"]]}
    d = table.get("default")
    if d is not None and not veto(d, None):
        return {"state": "advice", "decision": d, "rule": None, "when": [], "id": table.get("default_id"),
                "support": table["decisions"][d], "vetoed": known(d),
                "unless": [u for u in unless if u["decision"] == d]}
    if not vetoed:
        return {"state": "none"}
    return {"state": "unsettled", "vetoed": vetoed}


def failed_here(rows: list[dict[str, Any]], vetoed: list[dict[str, Any]]) -> dict[str, int]:
    """Every decision that scored below full in the situation the vetoes describe (their best-evidenced
    condition), with counts: the vetoed decisions plus the trials made there."""
    out = {v["decision"]: int(v["n"]) for v in vetoed}
    main = max((v for v in vetoed if v["when"]), key=lambda v: (v["n"], v["id"]), default=None)
    if main is not None:
        for r in rows:
            if not r["full"] and r["decision"] not in out and matches(main["when"], r):
                out[r["decision"]] = sum(1 for q in rows if not q["full"] and q["decision"] == r["decision"]
                                         and matches(main["when"], q))
    return out


def fit(table: dict[str, Any], rows: list[dict[str, Any]], extra: dict[str, Any] | None = None) -> int:
    """Rows the table (optionally with ``extra`` = ``{when, decision}`` tried first) gets wrong: a full-score row
    for which it advises another decision, or a lower-score row for which it advises that very decision."""
    bad = 0
    for r in rows:
        if extra is not None and matches(extra["when"], r):
            d = extra["decision"]
        else:
            a = advise(table, r["feats"])
            d = a.get("decision") if a["state"] == "advice" else None
        if r["full"] and d is not None and d != r["decision"]:
            bad += 1
        elif not r["full"] and d == r["decision"]:
            bad += 1
    return bad


__all__ = ["Stats", "advise", "failed_here", "candidates", "confidence", "conj", "cover", "fit", "holds", "induce_kind", "is_num",
           "matches", "rule_id"]
