"""Counterfactual repair search (round 8): a finite, mechanically generated space of READINGS of the data, searched
with probe queries when a graded result was rejected and the feedback stated the correct value.

A reading is a SHADOW of one raw entity: the entity under its own name with one thing changed (a field replaced by a
look-alike field, rescaled by a power of ten, a non-positive value treated as missing, the entity replaced by a
look-alike entity) -- or a literal of the action replaced by a neighbouring one. The rejected request's final
action is re-run unchanged under each reading; a reading under which it gives the stated value explains the
rejection. Because a reading is a definition of the entity, a winning one is directly a canonical-view version.
Generic: the space is built from the action's identifiers and a profile of the entities (field names and types);
nothing here knows a benchmark schema. SQL (SQLite) only: a shadow is a CTE named like the entity over ``main.<entity>``.
"""
from __future__ import annotations

import re
from typing import Any

from .semantic import SqlInterface, empty_state, same_value, sql_idents, sql_tokens

NUMERIC = ("int", "real", "num", "dec", "float", "doub")


def _num(t: str) -> bool:
    return any(x in (t or "").lower() for x in NUMERIC)


def lookalike_fields(f: str, fields: dict[str, str]) -> list[str]:
    """Other fields of the entity whose name shares a stem with ``f`` (a prefix of 3+ characters, or one contains the other)."""
    out = []
    for g in fields:
        if g == f:
            continue
        a, b = f.lower(), g.lower()
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        if k >= 3 or a in b or b in a:
            out.append(g)
    return out


def lookalike_entities(e: str, schema: dict[str, dict[str, str]]) -> list[str]:
    """Entities whose name differs from ``e`` only in digits, or that share at least half of its fields and a 4+ prefix."""
    out = []
    stem = re.sub(r"\d+", "#", e.lower())
    for o, fl in schema.items():
        if o == e:
            continue
        share = len(set(fl) & set(schema[e])) / max(1, len(schema[e]))
        if re.sub(r"\d+", "#", o.lower()) == stem or (share >= 0.5 and o.lower()[:4] == e.lower()[:4]):
            out.append(o)
    return out


def _shadow(e: str, fields: dict[str, str], repl: dict[str, str], where: str = "") -> str:
    cols = ", ".join(f"{repl[f]} AS {f}" if f in repl else f for f in fields)
    return f"SELECT {cols} FROM main.{e}" + (f" WHERE {where}" if where else "")


def join_keys(action: str) -> set[str]:
    """Fields compared for equality with another identifier (join keys): rescaling or filtering them is no reading
    of a quantity, and it makes the action slow (no index)."""
    toks = [(k, t) for k, t in sql_tokens(action)]
    out: set[str] = set()
    for i, (k, t) in enumerate(toks):
        if k == "op" and t == "=" and 0 < i < len(toks) - 1 and toks[i - 1][0] == "id":
            j = i + 1
            while j + 2 < len(toks) and toks[j][0] == "id" and toks[j + 1][1] == ".":
                j += 2
            if toks[j][0] == "id" and toks[j][1].lower() not in ("select", "case", "null", "true", "false", "cast", "date", "datetime", "strftime", "lower", "upper"):
                out |= {toks[i - 1][1].lower(), toks[j][1].lower()}
    return out


def _v(kind: str, what: str, entity: str, field: str, shadow: dict[str, str] | None, **kw: Any) -> dict[str, Any]:
    return {"kind": kind, "what": what, "entity": entity, "field": field, "shadow": shadow, **kw}


def variants(action: str, schema: dict[str, dict[str, str]], limit: int = 200,
             profile: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Readings to try, most frequent and cheapest kinds first (look-alike field, only-positive rows, field + rescale,
    rescale, then the rest). Each: {"kind", "what", "entity", "field", "shadow": {entity: sql} | None, "action": text
    (changed only for literal variants), "expr": the reading as an expression over the entity's raw fields (None when
    it is not a field-level definition), "canon": a name for that expression, "other", "k", "where"}.
    ``schema``: entity -> {field: declared type}; ``profile``: entity -> {"fields": {field: stats}} (optional; adds
    temporal decodings for fields the profile found to be time-like)."""
    ids = sql_idents(action)
    low = {e.lower(): e for e in schema}
    ents = [low[i] for i in sorted(ids) if i in low]
    out: list[dict[str, Any]] = []
    tiers: list[list[dict[str, Any]]] = [[] for _ in range(9)]

    def sname(k: float) -> str:
        return ("x%d" % round(k)) if k >= 1 else ("div%d" % round(1 / k))
    keys = join_keys(action)
    for e in ents:
        fl = schema[e]
        used = [f for f in fl if f.lower() in ids]
        for f in used:
            if f.lower() in keys:                                    # a join key: only its look-alike is a reading
                for g in lookalike_fields(f, fl):
                    tiers[4].append(_v("field", f"{e}.{f} <- {e}.{g}", e, f, {e: _shadow(e, fl, {f: g})}, other=g, expr=g,
                                       canon=f"{f}_from_{g}"))
                continue
            for g in lookalike_fields(f, fl):                        # a look-alike field carries the quantity
                tiers[0].append(_v("field", f"{e}.{f} <- {e}.{g}", e, f, {e: _shadow(e, fl, {f: g})}, other=g, expr=g,
                                   canon=f"{f}_from_{g}"))
                if _num(fl[f]) or _num(fl[g]):
                    for k in (100.0, 0.01, 1000.0, 0.001):
                        tiers[2 if k in (100.0, 0.01) else 5].append(_v(
                            "field+scale", f"{e}.{f} <- {e}.{g} * {k}", e, f, {e: _shadow(e, fl, {f: f"({g} * {k})"})},
                            other=g, k=k, expr=f"({g} * {k})", canon=f"{f}_from_{g}_{sname(k)}"))
                    tiers[7].append(_v("field+present", f"{e}.{f} <- {e}.{g}, only rows with {g} > 0", e, f,     # two edits
                                       {e: _shadow(e, fl, {f: g}, f"{g} > 0")}, other=g, where=f"{g} > 0"))
            if _num(fl[f]):
                tiers[1].append(_v("present", f"{e}: only rows with {f} > 0", e, f, {e: _shadow(e, fl, {}, f"{f} > 0")},
                                   where=f"{f} > 0"))
                for k in (0.01, 100.0, 0.001, 1000.0):               # another unit
                    tiers[3 if k in (0.01, 100.0) else 5].append(_v(
                        "scale", f"{e}.{f} * {k}", e, f, {e: _shadow(e, fl, {f: f"({f} * {k})"})}, k=k,
                        expr=f"({f} * {k})", canon=f"{f}_{sname(k)}"))
                    if k in (0.01, 100.0):                           # two edits: another unit, and non-positive is no value
                        tiers[7].append(_v("scale+present", f"{e}.{f} * {k}, only rows with {f} > 0", e, f,
                                           {e: _shadow(e, fl, {f: f"({f} * {k})"}, f"{f} > 0")}, k=k, where=f"{f} > 0"))
                tiers[4].append(_v("missing", f"{e}.{f}: non-positive is missing", e, f,
                                   {e: _shadow(e, fl, {f: f"(CASE WHEN {f} > 0 THEN {f} END)"})},
                                   expr=f"(CASE WHEN {f} > 0 THEN {f} END)", canon=f"{f}_pos"))
            enc = set(((profile or {}).get(e, {}).get("fields", {}).get(f) or {}).get("enc", []))
            dec = []                                                 # alternative temporal decodings
            if "epoch_s" in enc:
                dec.append(("epoch seconds as ISO text", f"(CASE WHEN typeof({f}) IN ('integer', 'real') THEN datetime({f}, 'unixepoch') ELSE {f} END)"))
            if "epoch_ms" in enc:
                dec.append(("epoch milliseconds as ISO text", f"(CASE WHEN typeof({f}) IN ('integer', 'real') THEN datetime({f} / 1000, 'unixepoch') ELSE {f} END)"))
            if "text_date" in enc:
                for nm, (a1, a2) in (("month first", (1, 4)), ("day first", (4, 1))):
                    dec.append((f"slash / dot dates as ISO text ({nm})",
                                f"(CASE WHEN typeof({f}) = 'text' AND {f} GLOB '[0-9][0-9]?[0-9][0-9]?[0-9][0-9][0-9][0-9]*' THEN "
                                f"substr({f}, 7, 4) || '-' || substr({f}, {a1}, 2) || '-' || substr({f}, {a2}, 2) || substr({f}, 11) ELSE {f} END)"))
            for nm, ex in dec:
                tiers[4].append(_v("temporal", f"{e}.{f}: {nm}", e, f, {e: _shadow(e, fl, {f: ex})}, expr=ex, canon=f"{f}_iso"))
        for o in lookalike_entities(e, schema):                       # the look-alike entity is the one meant
            if o.lower() not in ids and set(used) <= set(schema[o]):
                tiers[6].append(_v("entity", f"{e} <- {o}", e, "", {e: f"SELECT * FROM main.{o}"}, other=o, fields=used))
                if used:                                              # ... or both together (the rows are split over them)
                    cols = ", ".join(used)
                    tiers[6].append(_v("union", f"{e} <- {e} and {o} together", e, "",
                                       {e: f"SELECT {cols} FROM main.{e} UNION ALL SELECT {cols} FROM main.{o}"}, other=o, fields=used))
    spans = [m.span() for m in re.finditer(r"""'(?:[^']|'')*'|(?<![\w.])\d+(?:\.\d+)?(?![\w.])""", action)]
    for a, b in spans:                                                # a neighbouring literal
        lit = action[a:b]
        alts: list[str] = []
        if lit[0] != "'" and "." not in lit and len(lit) <= 2:
            alts = [str(int(lit) + 1)] + ([str(int(lit) - 1)] if int(lit) > 0 else [])
        elif lit.lower() in ("'true'", "'false'", "'yes'", "'no'", "'y'", "'n'"):
            alts = ["1" if lit.lower() in ("'true'", "'yes'", "'y'") else "0"]
        elif lit in ("0", "1"):
            alts = ["'true'" if lit == "1" else "'false'"]
        for alt in alts:
            tiers[8 if lit[0] != "'" else 4].append(_v("literal", f"literal {lit} -> {alt}", "", "", None,
                                                       action=action[:a] + alt + action[b:], other=alt))
    seen = set()
    for tier in tiers:
        for v in tier:
            if v["what"] not in seen:
                seen.add(v["what"])
                v.setdefault("action", action)
                for k in ("expr", "canon", "other", "k", "where"):
                    v.setdefault(k, None)
                out.append(v)
    return out[:limit]


# ---------------------------------------------------------------------------------------------- probes (one action each)
SEP = " ;; "
REL = 0.005              # a reading reproduces the stated value when a cell of its first row agrees this closely
BATCH = 12               # readings per probe action
TIME_S = 5.0             # ... fewer when the rejected action itself was slow (the batch runs it once per reading)
SAMPLE = 20000           # rows per entity read by a profile probe
PROFILE_ENTS = 6         # entities per profile probe (the touched one, its look-alikes, then others not yet profiled)
PROFILE_FIELDS = 60      # fields per entity in a profile probe
_STATED = re.compile(r"(?:correct|expected|right|true)\s+(?:answer|value|result)(?:\s+(?:was|is))?\s*[:=]\s*(.+)", re.I)
_ISO = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*"
_OTHER = "[0-9][0-9]?[0-9][0-9]?[0-9][0-9][0-9][0-9]*"
SCHEMA_SQL = ("SELECT m.name AS k, group_concat(p.name || ':' || p.type, ' ;; ') AS v FROM sqlite_master m, "
              "pragma_table_info(m.name) p WHERE m.type = 'table' AND m.name NOT LIKE 'sqlite_%' GROUP BY m.name")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,60}$")
STATS = ("nn", "nd", "types", "avg", "min", "max", "nonpos", "iso", "tdate", "eps", "epms", "vals")


def batch_size(dt: float, batch: int = 0) -> int:
    """Readings per probe from the seconds the rejected action took (net of the harness's own time per action): the
    probe runs the action once per reading and must stay under the environment's time limit."""
    b = batch or BATCH
    return max(2, min(b, int(TIME_S / max(0.02, dt))))


def stated_value(feedback: str) -> str | None:
    """The value a rejection states as the right one (None when the feedback states none)."""
    m = _STATED.search(str(feedback or ""))
    v = m.group(1).strip().splitlines()[0].strip() if m and m.group(1).strip() else ""
    return v or None


def gist(request: str, n: int = 110) -> str:
    """The first substantial line of a request (what it asks), shortened."""
    for ln in str(request or "").splitlines():
        if len(ln.strip()) >= 40:
            return " ".join(ln.split())[:n]
    return " ".join(str(request or "").split())[:n]


def parse_table(obs: str, max_rows: int = 60) -> tuple[list[str], list[list[str]]] | None:
    """Column names and rows of a result rendered as a text table (None when it is not one)."""
    lines = str(obs).splitlines()
    for i in range(1, len(lines)):
        if lines[i] and set(lines[i]) <= set("-+") and "-" in lines[i]:
            cols = [c.strip() for c in lines[i - 1].split(" | ")]
            if lines[i].count("+") != len(cols) - 1:
                continue
            rows = []
            for ln in lines[i + 1:i + 1 + max_rows]:
                r = [c.strip() for c in ln.split(" | ")]
                if len(r) != len(cols):
                    break
                rows.append(r)
            return cols, rows
    return None


def kv_lines(obs: str) -> dict[str, str]:
    out = {}
    for ln in str(obs).splitlines():
        a, sep, b = ln.partition(" | ")
        if sep and a.strip() and not set(ln) <= set("-+ |"):
            out[a.strip()] = b.strip()
    out.pop("k", None)
    return out


def batch_sql(iface: SqlInterface, items: list[dict[str, Any]], cols: list[str], views: list[tuple[str, str]]) -> tuple[str, list[str]]:
    """ONE action that runs the rejected action under every reading and returns the first row of each, packed."""
    cols = [c for c in cols if c and '"' not in c]
    pack = " || ' ;; ' || ".join(f'coalesce(CAST("{c}" AS TEXT), \'NULL\')' for c in cols) if cols else "*"
    parts, ids = [], []
    for i, v in enumerate(items):
        inner = iface.apply(v["action"].strip().rstrip(";").strip(), sorted((v["shadow"] or {}).items()) + list(views))[0]
        parts.append(f"SELECT 'r{i}' AS k, (SELECT {pack} FROM ({inner}) LIMIT 1) AS v")
        ids.append(f"r{i}")
    return " UNION ALL ".join(parts), ids


def read_batch(obs: str, ids: list[str]) -> tuple[dict[str, list[str]], str]:
    if re.search(r"\bERROR\b", str(obs)[:400]):
        return {}, " ".join(str(obs).split())[-300:]
    kv = kv_lines(obs)
    return {i: kv[i].split(SEP.strip()) if SEP.strip() in kv[i] else [kv[i]] for i in ids if i in kv}, ""


def hit(cells: list[str], want: str, rel: float = REL) -> bool:
    return any(same_value(c.strip(), want, rel=rel) for c in cells if c.strip() not in ("NULL", ""))


def prune(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reproducing readings without those that only repeat a simpler one that also reproduces: a two-edit reading
    whose single-edit part is a hit, and "only positive rows" where "non-positive is missing" is a hit for the field."""
    def has(kind: str, h: dict[str, Any], keys: tuple[str, ...]) -> bool:
        return any(x["kind"] == kind and all(x.get(k) == h.get(k) for k in keys) for x in hits)
    out = []
    for h in hits:
        if h["kind"] == "field+present" and has("field", h, ("entity", "field", "other")):
            continue
        if h["kind"] == "scale+present" and has("scale", h, ("entity", "field", "k")):
            continue
        if h["kind"] == "present" and has("missing", h, ("entity", "field")):
            continue
        out.append(h)
    return out


def parse_schema(obs: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for e, v in kv_lines(obs).items():
        if not _NAME.match(e):
            continue
        fl = {}
        for part in v.split(SEP.strip()):
            f, _, t = part.strip().partition(":")
            if _NAME.match(f.strip()):
                fl[f.strip()] = t.strip()
        if fl:
            out[e] = fl
    return out


def profile_sql(ents: list[str], schema: dict[str, dict[str, str]]) -> str:
    """ONE action that profiles a sample of each entity: per field the non-null and distinct counts, storage types,
    numeric mean / range / non-positive count, how many values look like ISO dates, other text dates, epoch seconds
    or milliseconds, and the values themselves when there are at most six."""
    parts = []
    for e in ents:
        fs = []
        for f in list(schema[e])[:PROFILE_FIELDS]:
            num = f"CASE WHEN typeof({f}) IN ('integer', 'real') THEN {f} END"
            st = [f"count({f})", f"count(DISTINCT {f})", f"group_concat(DISTINCT typeof({f}))", f"round(avg({num}), 4)",
                  f"min({num})", f"max({num})", f"sum({num} <= 0)", f"sum(typeof({f}) = 'text' AND {f} GLOB '{_ISO}')",
                  f"sum(typeof({f}) = 'text' AND {f} NOT GLOB '{_ISO}' AND {f} GLOB '{_OTHER}')",
                  f"sum({num} BETWEEN 600000000 AND 2500000000)", f"sum({num} BETWEEN 600000000000 AND 2500000000000)",
                  f"CASE WHEN count(DISTINCT {f}) <= 6 THEN group_concat(DISTINCT replace(replace(substr({f}, 1, 14), ',', ' '), '^', ' ')) END"]
            fs.append(" || '^' || ".join(f"coalesce(CAST({x} AS TEXT), '')" for x in st))
        body = " || ' ;; ' || ".join(fs)
        parts.append(f"SELECT '{e}' AS k, (SELECT count(*) || ' ;; ' || {body} FROM (SELECT * FROM {e} LIMIT {SAMPLE})) AS v")
    return " UNION ALL ".join(parts)


def _f(x: str) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_profile(obs: str, ents: list[str], schema: dict[str, dict[str, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    kv = kv_lines(obs)
    for e in ents:
        parts = [x.strip() for x in kv.get(e, "").split(SEP.strip())]
        if len(parts) != len(list(schema[e])[:PROFILE_FIELDS]) + 1:
            continue
        fields = {}
        for f, cell in zip(schema[e], parts[1:]):
            d = dict(zip(STATS, (cell.split("^") + [""] * len(STATS))[:len(STATS)]))
            nn = _f(d["nn"]) or 0.0
            enc = [k for k, key in (("iso", "iso"), ("text_date", "tdate"), ("epoch_s", "eps"), ("epoch_ms", "epms"))
                   if nn and (_f(d[key]) or 0.0) >= max(1.0, 0.02 * nn)]
            fields[f] = {"nn": int(nn), "nd": int(_f(d["nd"]) or 0), "types": sorted(t for t in d["types"].split(",") if t and t != "null"),
                         "avg": _f(d["avg"]), "min": _f(d["min"]), "max": _f(d["max"]), "nonpos": int(_f(d["nonpos"]) or 0),
                         "enc": enc, "vals": sorted(v.strip() for v in d["vals"].split(",") if v.strip())[:6] if d["vals"] else []}
        out[e] = {"n": int(_f(parts[0]) or 0), "fields": fields}
    return out


def _pow10(r: float) -> int | None:
    """k when r is within 15% of 10**k for a k in -4..4 except 0."""
    import math
    if r <= 0:
        return None
    k = round(math.log10(r))
    return k if k != 0 and abs(k) <= 4 and abs(r / 10 ** k - 1) <= 0.15 else None


def candidates(profile: dict[str, Any], schema: dict[str, dict[str, str]], limit: int = 12) -> list[dict[str, Any]]:
    """Candidate traps the profile shows before any failure: look-alike fields of one entity that hold the same
    quantity at different scales (or simply differ), a field stored in several types / temporal encodings, a
    numeric field with a minority of non-positive values, and a field of the same name in look-alike entities whose
    scale, storage type, temporal encoding or set of values differs."""
    out: list[dict[str, Any]] = []
    done = set()
    for e, p in profile.items():
        fl = p["fields"]
        for f, a in fl.items():
            for g in lookalike_fields(f, {x: "" for x in fl}):
                b = fl[g]
                if (g, f) in done or not a["nn"] or not b["nn"] or a["avg"] is None or b["avg"] is None or not b["avg"]:
                    continue
                done.add((f, g))
                k = _pow10(abs(a["avg"] / b["avg"])) if a["avg"] else None
                if k is not None:
                    out.append({"entity": e, "fields": [f, g], "kind": "scale",
                                "text": f"{f} and {g} look like one quantity at different scales (means {a['avg']:g} and {b['avg']:g}, about 1:{10 ** -k:g})"})
                elif abs(a["avg"] - b["avg"]) > 1e-9 * max(1.0, abs(b["avg"])) and 0.2 < abs(a["avg"] / b["avg"]) < 5:
                    out.append({"entity": e, "fields": [f, g], "kind": "lookalike",
                                "text": f"{f} and {g} are look-alike fields with different values (means {a['avg']:g} and {b['avg']:g}; non-null {a['nn']} and {b['nn']} of {p['n']})"})
            if len(a["types"]) > 1 or len(a["enc"]) > 1:
                out.append({"entity": e, "fields": [f], "kind": "encoding",
                            "text": f"{f} is stored inconsistently (types {'/'.join(a['types'])}" + (f"; time encodings {'/'.join(a['enc'])}" if a["enc"] else "") + ")"})
            elif a["enc"] and a["enc"] != ["iso"]:
                out.append({"entity": e, "fields": [f], "kind": "encoding", "text": f"{f} holds times as {a['enc'][0]}, not ISO text"})
            if a["avg"] is not None and a["avg"] > 0 and a["nd"] > 6 and 0 < a["nonpos"] <= 0.5 * a["nn"]:
                out.append({"entity": e, "fields": [f], "kind": "nonpositive",
                            "text": f"{f} is non-positive in {a['nonpos']} of {a['nn']} sampled rows (possibly 'no value')"})
        for o in lookalike_entities(e, schema):
            if o not in profile or (o, e) in done:
                continue
            done.add((e, o))
            pair: list[tuple[str, str]] = []
            for f, a in fl.items():
                b = profile[o]["fields"].get(f)
                if not b or not a["nn"] or not b["nn"]:
                    continue
                diff = []
                if a["avg"] and b["avg"] and _pow10(abs(a["avg"] / b["avg"])) is not None:
                    diff.append(f"scale (means {a['avg']:g} vs {b['avg']:g})")
                if a["types"] != b["types"]:
                    diff.append(f"storage type ({'/'.join(a['types'])} vs {'/'.join(b['types'])})")
                if a["enc"] != b["enc"]:
                    diff.append(f"time encoding ({'/'.join(a['enc']) or 'none'} vs {'/'.join(b['enc']) or 'none'})")
                if a["vals"] and b["vals"] and a["vals"] != b["vals"] and max(a["nd"], b["nd"]) <= 6:
                    diff.append(f"values ({', '.join(a['vals'])} vs {', '.join(b['vals'])})")
                if diff:
                    pair.append((f, "; ".join(diff)))
            if pair:                                 # one entry per pair of look-alike entities
                out.append({"entity": e, "fields": [f for f, _ in pair], "other": o, "kind": "across",
                            "text": (f"look-alike of {o}, but the same field differs: " + " | ".join(f"{f}: {d}" for f, d in pair))[:420]})
    rank = {"across": 0, "scale": 1, "encoding": 2, "lookalike": 3, "nonpositive": 4}
    out.sort(key=lambda c: rank[c["kind"]])
    return out[:limit]


# ---------------------------------------------------------------------------------------------- mis-read answers
def _norm(x: str) -> str:
    return re.sub(r"[\s,$%€£'\"]", "", str(x)).lower().rstrip(".")


def classify_misread(ans: str, want: str, cols: list[str], rows: list[list[str]]) -> str | None:
    """The stated value was IN the supporting result and the answer was still rejected: how was it read off wrongly?
    None when the stated value is not in the result."""
    where = [(i, j) for i, r in enumerate(rows) for j, c in enumerate(r) if c != "NULL" and same_value(c, want, rel=REL)]
    if not where or (weak(want) and sum(len(r) for r in rows) > 6):   # a small whole number stands in any larger result
        return None
    fa, fw = _f(_norm(ans)), _f(_norm(want))
    if _norm(ans) == _norm(want) or (fa is not None and fw is not None and (
            abs(fa - fw) <= 0.011 * abs(fw) or round(fa) == fw or any(round(fa, d) == fw for d in (1, 2, 3)))):
        return "format"                      # the right number or text in a form the grader does not take
    mine = [(i, j) for i, r in enumerate(rows) for j, c in enumerate(r) if c != "NULL" and same_value(c, ans)]
    if not mine:
        return "not_in_result"               # the answer is no value of the supporting result (computed or carried over)
    if any(i == wi for i, _ in mine for wi, _ in where):
        return "wrong_column"
    if any(j == wj for _, j in mine for _, wj in where):
        return "wrong_row"
    return "wrong_cell"


def misread_risk(cls: str, ans: str, cols: list[str], rows: list[list[str]], fmt: dict[str, Any] | None = None) -> bool:
    """Is the mis-read of class ``cls`` about to recur for this answer and this supporting result?"""
    if not rows:
        return False
    cells = [c for r in rows for c in r if c != "NULL"]
    inres = any(same_value(c, ans) for c in cells)
    if cls == "not_in_result":
        return not inres
    if cls in ("wrong_row", "wrong_column", "wrong_cell"):
        fa = _f(_norm(ans)) is not None
        like = [c for c in cells if (_f(_norm(c)) is not None) == fa]
        if cls == "wrong_row":
            return inres and len(rows) > 1
        return inres and len(like) > 1 and len(rows[0]) > 1
    if cls == "format":
        fa = _f(_norm(ans))
        if fa is None or not fmt:
            return False
        dec = len(str(ans).strip().partition(".")[2]) if "." in str(ans) else 0
        return (fmt.get("decorated") and _norm(ans) != str(ans).strip().lower()) or (
            fmt.get("dec") is not None and dec > int(fmt["dec"]) and fmt.get("rounding", False))
    return False


def goes_through(r: dict[str, Any], text: str) -> bool:
    """Does an action read the data the way reading ``r`` says (by its identifiers and literals; no grammar)?"""
    ids = sql_idents(text)
    low = re.sub(r"\s+", " ", str(text).lower())
    f, o, kind = str(r.get("field") or "").lower(), str(r.get("other") or "").lower(), r.get("kind", "")
    if r.get("canon") and str(r["canon"]).lower() in ids:
        return True
    pos = bool(f) and bool(re.search(rf"\b{re.escape(f)}\b\s*(?:>|!=|<>)\s*0\b|nullif\(\s*{re.escape(f)}\s*,\s*0", low))
    k = r.get("k")
    scaled = k is not None and any(abs(x - k) < 1e-9 * max(1.0, k) or abs(x - 1.0 / k) < 1e-9 * max(1.0, 1.0 / k)
                                   for x in (_f(m) for m in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?![\w.])", low)) if x is not None)
    if kind == "field":
        return o in ids
    if kind in ("entity", "union"):
        return o in ids
    if kind == "scale":
        return f in ids and scaled
    if kind == "field+scale":
        return o in ids and scaled
    if kind in ("missing", "present"):
        return pos
    if kind == "field+present":
        return o in ids and bool(re.search(rf"\b{re.escape(o)}\b\s*(?:>|!=|<>)\s*0\b", low))
    if kind == "scale+present":
        return scaled and pos
    if kind == "temporal":
        return f in ids and bool({"datetime", "strftime", "date", "unixepoch", "substr"} & ids)
    if kind == "literal":
        return bool(o) and o in low
    return False


def describe(r: dict[str, Any]) -> str:
    e, f, o, k = r.get("entity"), r.get("field"), r.get("other"), r.get("k")
    kind = r.get("kind")
    if kind == "field":
        return f"{e}.{o} in place of {e}.{f}"
    if kind == "field+scale":
        return f"{e}.{o} * {k:g} in place of {e}.{f}"
    if kind == "scale":
        return f"{e}.{f} * {k:g} (another unit)"
    if kind == "missing":
        return f"{e}.{f} with non-positive values treated as missing"
    if kind == "present":
        return f"only the rows of {e} with {f} > 0"
    if kind == "field+present":
        return f"{e}.{o} in place of {e}.{f}, only rows with {o} > 0"
    if kind == "scale+present":
        return f"{e}.{f} * {k:g}, only rows with {f} > 0"
    if kind == "entity":
        return f"{o} in place of {e}"
    if kind == "union":
        return f"{e} and {o} together in place of {e} alone"
    return str(r.get("what"))


def weak(want: str) -> bool:
    """A stated value so small that readings reproduce it by coincidence (a small whole number)."""
    v = _f(_norm(want))
    return v is not None and v == int(v) and abs(v) < 10


# ---------------------------------------------------------------------------------------------- live repair
def empty_rep() -> dict[str, Any]:
    return {"schema": {}, "schema_epoch": -1, "profile": {}, "cands": [], "jobs": [], "hyps": [], "misreads": [],
            "log": [], "probes": {"schema": 0, "profile": 0, "repair": 0}, "holds": []}


_KEEP = ("kind", "what", "entity", "field", "other", "k", "where", "expr", "canon", "fields")


class Repair:
    """The system's own search for the reading of the data that a rejection's stated value supports, the profile it
    keeps of the entities, and the record of answers that were read off wrongly (``stores.state['sem']['rep']``).
    Switches: ``repair`` (search, mis-read record and hold), ``sysprofile`` (profile and candidate traps)."""

    def __init__(self, stores: Any, iface: SqlInterface | None = None) -> None:
        self.stores = stores
        self.iface = iface or SqlInterface()
        self.sem: dict[str, Any] = stores.state.setdefault("sem", empty_state())
        self.s: dict[str, Any] = self.sem.setdefault("rep", empty_rep())
        self.arch = getattr(stores, "arch", set())

    # ------------------------------------------------------------------ what to probe next
    def _views(self) -> list[tuple[str, str]]:
        out = []
        for n, d in self.sem["defs"].items():
            x = next((y for y in d["versions"] if y["v"] == d.get("active")), None)
            if x is not None:
                out.append((n, x["sql"]))
        return sorted(out)

    def next_probe(self, t: int, touched: set[str], new_request: bool) -> dict[str, Any] | None:
        s = self.s
        if s["schema_epoch"] < self.sem["epoch"]:
            return {"kind": "schema", "sql": SCHEMA_SQL}
        if "repair" in self.arch and new_request:
            job = next((j for j in s["jobs"] if j["status"] == "queued"), None)
            if job is not None:
                vs = variants(job["q"], s["schema"], profile=s["profile"])
                if job.get("drop"):
                    vs = [v for v in vs if not any(d in sql_idents(" ".join((v["shadow"] or {}).values()) + " " + v["action"]) for d in job["drop"])]
                n = batch_size(float(job.get("dt") or 0.1))
                items = vs[job.get("done", 0):job.get("done", 0) + n]
                if not items:
                    self._close(job, "unrepaired", "no reading to try: the final action names no profiled entity" if not vs
                                else "no reading in the space reproduces the stated value", t)
                    return self.next_probe(t, touched, new_request)
                if job.get("requeue"):                 # control: the old action must still run in the changed environment
                    items = [_v("control", "unchanged", "", "", None, action=job["q"])] + items[:n - 1]
                sql, ids = batch_sql(self.iface, items, job.get("cols") or [], self._views())
                return {"kind": "repair", "sql": sql, "ids": ids, "job": job["t"], "items": [{k: v.get(k) for k in _KEEP} for v in items]}
        if "sysprofile" in self.arch:
            low = {e.lower(): e for e in s["schema"]}
            ents = [low[x] for x in sorted(touched) if x in low and low[x] not in s["profile"]]
            if ents:
                for e in list(ents):
                    ents += [o for o in lookalike_entities(e, s["schema"]) if o not in s["profile"] and o not in ents]
                ents += [o for o in s["schema"] if o not in s["profile"] and o not in ents]   # the probe is paid for: fill it
                ents = ents[:PROFILE_ENTS]
                return {"kind": "profile", "sql": profile_sql(ents, s["schema"]), "ents": ents}
        return None

    # ------------------------------------------------------------------ probe results
    def probe_result(self, tok: dict[str, Any], obs: str, t: int) -> str:
        s = self.s
        s["probes"][tok["kind"]] = s["probes"].get(tok["kind"], 0) + 1
        bad = bool(re.search(r"\bERROR\b", str(obs)[:400]))
        if tok["kind"] == "schema":
            s["schema_epoch"] = self.sem["epoch"]
            if bad:
                return "schema probe failed"
            new = parse_schema(obs)
            if s["schema"] and new != s["schema"]:     # the environment changed: profiles and open hypotheses are of the old one
                s["profile"], s["cands"] = {}, []
                for h in s["hyps"]:
                    if h["status"] == "open":
                        h["status"] = "stale"
                for j in s["jobs"]:
                    if j["status"] == "queued" and not j.get("requeue"):
                        self._close(j, "unrepaired", "the environment changed before the search ran", t)
            s["schema"] = new
            return f"schema read ({len(new)} entities)"
        if tok["kind"] == "profile":
            if bad:
                for e in tok["ents"]:
                    s["profile"][e] = {"n": 0, "fields": {}}
                return "profile probe failed"
            got = parse_profile(obs, tok["ents"], s["schema"])
            for e in tok["ents"]:
                s["profile"][e] = got.get(e, {"n": 0, "fields": {}})
            s["cands"] = candidates(s["profile"], s["schema"])
            return f"profiled {', '.join(tok['ents'])}"
        job = next((j for j in s["jobs"] if j["t"] == tok["job"]), None)
        if job is None:
            return ""
        job["probes"] = job.get("probes", 0) + 1
        vals, err = read_batch(obs, tok["ids"])
        items = tok["items"]
        if err:
            m = re.search(r"no such (?:table|column):\s*([\w.]+)", err)
            ident = m.group(1).split(".")[-1].lower() if m else ""
            if job.get("requeue") or not ident or job["probes"] >= 2 or ident in sql_idents(job["q"]):
                self._close(job, "unrepaired", "the rejected action no longer runs" if job.get("requeue") else
                            ("the probe timed out" if "timeout" in err else "the probe failed"), t)
            else:
                job["drop"] = job.get("drop", []) + [ident]
            return f"repair probe for t={job['t']} failed"
        hits = prune([it for i, it in zip(tok["ids"], items) if it["kind"] != "control" and i in vals and hit(vals[i], job["want"])])
        job["done"] = job.get("done", 0) + len(items)
        job["tried"] = job.get("tried", 0) + len([it for it in items if it["kind"] != "control"])
        if not hits:
            self._close(job, "unrepaired", "no reading in the space reproduces the stated value", t)
            return f"no reading reproduces the stated value of t={job['t']}"
        return self._settle(job, hits, t)

    def _close(self, job: dict[str, Any], status: str, why: str, t: int, **kw: Any) -> None:
        job.update(status=status, why=why, closed_t=t)
        self.s["log"].append({"t": job["t"], "class": status, "why": why, "probes": job.get("probes", 0), "tried": job.get("tried", 0),
                              "stage": self.sem["epoch"], **kw})
        self.s["jobs"] = [j for j in self.s["jobs"] if j["status"] == "queued"][-3:]

    def _settle(self, job: dict[str, Any], hits: list[dict[str, Any]], t: int) -> str:
        s = self.s
        again = [(h, r) for h in s["hyps"] if h["status"] == "open" for r in h["readings"] if r["alive"]
                 for x in hits if x["what"] == r["what"]]
        if again:                                   # an open hypothesis reproduced a second rejection's stated value
            h, r = again[0]
            h["status"] = "confirmed"
            self._adopt(r, job, t, also=h["t"])
            self._close(job, "repaired", "an open hypothesis reproduced a second stated value", t, kind=r["kind"], what=r["what"])
            return f"reading confirmed by a second rejection: {describe(r)}"
        if len(hits) == 1 and not weak(job["want"]):
            self._adopt(hits[0], job, t)
            self._close(job, "repaired", "one reading reproduces the stated value", t, kind=hits[0]["kind"], what=hits[0]["what"])
            return f"reading found for the rejected result of t={job['t']}: {describe(hits[0])}"
        s["hyps"] = (s["hyps"] + [{"t": job["t"], "request": job["request"], "want": job["want"], "status": "open", "job": dict(job),
                                   "readings": [{**x, "alive": True, "uses": []} for x in hits[:6]]}])[-8:]
        self._close(job, "competing", f"{len(hits)} readings reproduce the stated value" if len(hits) > 1 else
                    "one reading reproduces a stated value too small to trust", t, kinds=[x["kind"] for x in hits[:6]])
        return f"{len(hits)} competing reading(s) for the rejected result of t={job['t']} kept as hypotheses"

    def _adopt(self, r: dict[str, Any], job: dict[str, Any], t: int, also: int | None = None) -> None:
        """A reading becomes a system-owned trap entry and, when it is a definition of a field, a view version."""
        sem, e, f = self.sem, r.get("entity") or "", r.get("field") or ""
        prov = f"t={job['t']}" + (f" and t={also}" if also else "")
        text = (f"requests like \"{job['request']}\" ({prov}): an answer read as the final action wrote it was rejected; "
                f"the stated value is reproduced with {describe(r)}.")
        s = self.s
        s.setdefault("readings", []).append({"t": job["t"], "found_t": t, "text": text, **{k: r.get(k) for k in _KEEP},
                                             "status": "active", "uses": [], "stage": sem["epoch"]})
        s["readings"] = s["readings"][-12:]
        if not e or e not in s["schema"]:
            return
        flds = [x for x in ([f] if f else list(r.get("fields") or [])) if x in s["schema"][e]][:6]
        if flds:
            key = f"r{job['t']}_{e}"[:40]
            sem["traps"][key] = {"entity": e, "fields": flds, "text": text, "status": "verified", "t": t, "verified_t": t,
                                 "check": f"SELECT count(*) >= 0 FROM (SELECT {', '.join(flds)} FROM {e} LIMIT 1)",
                                 "epoch": sem["epoch"], "origin": "repair", "reading": {k: r.get(k) for k in _KEEP}}
        if not r.get("expr") or not f:
            return
        name = f"v_{e}_fix"[:40]
        d = sem["defs"].setdefault(name, {"active": None, "versions": []})
        old = next((x for x in d["versions"] if x["v"] == d.get("active")), None)
        if old is not None and old.get("origin") != "repair":
            return                                   # a learner's view owns that name: the trap entry stands alone
        canon = dict((old or {}).get("canon") or {})
        cname = str(r["canon"])[:56]
        while cname in s["schema"][e]:
            cname += "_r"
        canon[f] = {"name": cname, "expr": r["expr"], "meaning": f"{describe(r)}; found by the system from the rejection at {prov}"[:140],
                    "kind": r["kind"]}
        sql = "SELECT *, " + ", ".join(f"{c['expr']} AS {c['name']}" for c in canon.values()) + f" FROM {e}"
        fields = [{"name": x, "meaning": "", "replaces": []} for x in s["schema"][e]] + [
            {"name": c["name"], "meaning": c["meaning"], "replaces": [raw]} for raw, c in canon.items()]
        v = 1 + max([x["v"] for x in d["versions"]], default=0)
        if old is not None:
            old.update(status="superseded", ended_t=t)
        d["versions"] = (d["versions"] + [{
            "v": v, "base": e, "sql": sql, "fields": fields, "checks": [], "fixes": [], "note": text[:200], "t": t,
            "status": "verified", "verified_t": t, "epoch": sem["epoch"], "prev": None, "uses": [], "result": {"t": t},
            "origin": "repair", "canon": canon,
            "jobs": ((old or {}).get("jobs") or [])[-2:] + [{k: job.get(k) for k in ("t", "request", "q", "want", "cols", "dt")}]}])[-6:]
        d["active"] = v
        sem["events"] = (sem["events"] + [{"t": t, "text": f"{name} version {v} made by the SYSTEM from the rejection at {prov}: {describe(r)}"}])[-30:]

    # ------------------------------------------------------------------ graded requests
    def graded(self, t: int, request: str, steps: list[dict[str, Any]], final_value: str, verdict: bool | None, feedback: str) -> dict[str, Any]:
        """Called once per graded request: elimination of open hypotheses by the reading the final action went
        through; provenance of adopted readings; for a rejection, the mis-read record or a queued search."""
        s, row = self.s, {}
        dts = [float(st["dt"]) for st in steps if st.get("dt") is not None and not st.get("system")]
        if dts:                                      # the fastest action seen so far: what the harness itself takes
            s["dt_min"] = min(dts + ([float(s["dt_min"])] if s.get("dt_min") is not None else []))
        last = None
        for st in steps:
            if st.get("system") or st.get("skipped") or re.search(r"\bERROR\b", str(st.get("obs", ""))[:400]):
                continue
            if self.iface.action_text(st["action"]):
                last = st
        q = self.iface.action_text(last["action"])[1] if last else ""       # type: ignore[index]
        if verdict is None:
            return row
        ids = sql_idents(q)
        if q:
            for h in s["hyps"]:
                if h["status"] != "open":
                    continue
                went = [r for r in h["readings"] if r["alive"] and goes_through(r, q)
                        and (not r.get("entity") or r["entity"].lower() in ids or str(r.get("other") or "").lower() in ids)]
                for r in went:
                    r["uses"].append([t, bool(verdict)])
                if verdict and len(went) == 1:
                    h["status"] = "confirmed"
                    self._adopt(went[0], h["job"], t, also=t)
                    s["log"].append({"t": h["t"], "class": "hypothesis_confirmed", "by": t, "kind": went[0]["kind"], "stage": self.sem["epoch"]})
                elif not verdict:
                    for r in went:
                        r["alive"] = False
                    alive = [r for r in h["readings"] if r["alive"]]
                    if went and len(alive) == 1 and not weak(h["want"]):
                        h["status"] = "confirmed"
                        self._adopt(alive[0], h["job"], t)
                        s["log"].append({"t": h["t"], "class": "hypothesis_last_standing", "by": t, "kind": alive[0]["kind"], "stage": self.sem["epoch"]})
                    elif not alive:
                        h["status"] = "eliminated"
                        s["log"].append({"t": h["t"], "class": "hypothesis_eliminated", "by": t, "stage": self.sem["epoch"]})
            for r in s.get("readings", []):
                if r["status"] == "active" and goes_through(r, q) and (not r.get("entity") or r["entity"].lower() in ids
                                                                         or str(r.get("canon") or "").lower() in ids):
                    r["uses"].append([t, bool(verdict)])
            # a system-made view with no predecessor is withdrawn when graded results through it are mostly rejections
            for n, d in self.sem["defs"].items():
                x = next((y for y in d["versions"] if y["v"] == d.get("active")), None)
                if x is None or x.get("origin") != "repair":
                    continue
                u = [b for _, b in x["uses"]]
                if u.count(False) >= 2 and u.count(True) < u.count(False):
                    x.update(status="rolled_back", ended_t=t)
                    d["active"] = None
                    for k, tr in self.sem["traps"].items():
                        if tr.get("origin") == "repair" and tr["entity"] == x["base"]:
                            tr.update(status="failed", why="graded results through this reading were rejected", failed_t=t)
                    for r in s.get("readings", []):
                        if r.get("entity") == x["base"] and r.get("expr"):
                            r["status"] = "withdrawn"
                    s["log"].append({"t": t, "class": "reading_withdrawn", "view": n, "confirmed": u.count(True), "rejected": u.count(False), "stage": self.sem["epoch"]})
                    row["withdrawn"] = n
        if verdict or "repair" not in self.arch:
            return row
        want = stated_value(feedback)
        if want is None:
            s["log"].append({"t": t, "class": "unrepaired", "why": "the feedback states no value", "stage": self.sem["epoch"]})
            return {**row, "class": "unrepaired"}
        if last is None:
            s["log"].append({"t": t, "class": "unrepaired", "why": "no successful action stands behind the result", "stage": self.sem["epoch"]})
            return {**row, "class": "unrepaired"}
        tab = parse_table(str(last.get("obs", "")))
        cols, rows = tab if tab else ([], [])
        cls = classify_misread(final_value, want, cols, rows) if rows else None
        if cls is not None:
            dec = len(want.partition(".")[2]) if _f(want) is not None else None
            adec = len(str(final_value).strip().partition(".")[2])
            s["misreads"] = (s["misreads"] + [{"t": t, "class": cls, "dec": dec, "rounding": bool(dec is not None and adec > dec),
                                               "decorated": bool(_f(_norm(final_value)) is not None and _f(str(final_value).strip()) is None)}])[-20:]
            s["log"].append({"t": t, "class": "misread", "misread": cls, "stage": self.sem["epoch"]})
            return {**row, "class": "misread", "misread": cls}
        s["jobs"] = [j for j in s["jobs"] if j["status"] == "queued"][-2:] + [{
            "t": t, "request": gist(request), "q": q, "want": want, "cols": cols, "ans": str(final_value)[:60],
            "dt": max(0.02, float(last.get("dt") or 0.1) - float(s.get("dt_min") or 0.0)), "status": "queued",
            "views": dict(last.get("views") or {})}]
        return {**row, "class": "queued"}

    def misread_hold(self, steps: list[dict[str, Any]], final_value: str, held: set[str]) -> tuple[str, str] | None:
        """A final result that is about to repeat a way of reading a result off wrongly that was already rejected
        -> (key, message), once per request and class."""
        s = self.s
        if "repair" not in self.arch or not s["misreads"]:
            return None
        last = None
        for st in steps:
            if st.get("system") or st.get("skipped") or re.search(r"\bERROR\b", str(st.get("obs", ""))[:400]):
                continue
            if self.iface.action_text(st["action"]):
                last = st
        tab = parse_table(str(last.get("obs", ""))) if last else None
        if not tab or not tab[1]:
            return None
        seen: dict[str, dict[str, Any]] = {}
        for m in s["misreads"]:
            seen[m["class"]] = m
        msg = {"not_in_result": "this result is not one of the values the last action returned",
               "wrong_row": "the last action returned several rows and the result takes one of them",
               "wrong_column": "the last action returned several values per row and the result takes one of them",
               "wrong_cell": "the last action returned several values and the result takes one of them",
               "format": "this result is written with more decimals or symbols than the corrected one was"}
        for cls, m in seen.items():
            if cls not in HOLD_CLASSES or f"misread:{cls}" in held:
                continue
            if misread_risk(cls, final_value, tab[0], tab[1], m):
                return (f"misread:{cls}",
                        f"HELD, not submitted yet: at t={m['t']} a result was rejected although the stated value stood in the "
                        f"result of the last action (it was read off wrongly: {cls.replace('_', ' ')}). The same may be happening "
                        f"now: {msg[cls]}. Check which value the request asks for and the form it asks for (rounding, unit, "
                        "bare value). If the result is right as it is, send the same final result again and it is submitted.")
        return None

    def trap_resolved(self, tr: dict[str, Any], steps: list[dict[str, Any]]) -> bool:
        """A system-made trap does not hold a result whose actions already read the data the way its reading says."""
        r = tr.get("reading")
        if not r:
            return False
        return any(goes_through(r, at[1]) for st in steps if not st.get("system")
                   for at in [self.iface.action_text(st["action"])] if at)

    def on_withdrawn(self, name: str, x: dict[str, Any], t: int) -> None:
        """A system-made view failed re-verification after a change: its searches are run once more against the
        environment as it is now (at most two per change)."""
        if x.get("origin") != "repair" or "repair" not in self.arch:
            return
        n = sum(1 for j in self.s["jobs"] if j.get("requeue") and j["status"] == "queued")
        for j in (x.get("jobs") or [])[-max(0, 2 - n):]:
            self.s["jobs"].append({**j, "status": "queued", "requeue": True, "probes": 0, "done": 0})
        for r in self.s.get("readings", []):
            if r.get("entity") == x.get("base") and r["status"] == "active":
                r["status"] = "broken"

    # ------------------------------------------------------------------ texts
    def render(self, learner: bool = False) -> str:
        s, out = self.s, []
        low = {r.get("entity") for r in s.get("readings", []) if r["status"] == "active"}
        act = [r for r in s.get("readings", []) if r["status"] == "active"]
        if act:
            out.append("## READINGS THE SYSTEM FOUND (each reproduces, by a probe against the live environment, the value a rejection stated)")
            out += [f"- {r['text']}" + (f" Use {r['canon']} of v_{r['entity']}_fix." if r.get("expr") and f"v_{r['entity']}_fix" in self.sem["defs"]
                                        and self.sem["defs"][f"v_{r['entity']}_fix"].get("active") else "")
                    + (f" [graded since: {sum(1 for _, b in r['uses'] if b)} confirmed, {sum(1 for _, b in r['uses'] if not b)} rejected]" if r["uses"] else "")
                    for r in act[-6:]]
        hy = [h for h in s["hyps"] if h["status"] == "open"]
        ca = [c for c in s["cands"] if c["entity"] not in low or learner]
        if hy or ca:
            out.append("## OPEN HYPOTHESES (the system's; NOT confirmed by a graded result -- check the one that matters for the request)")
            for h in hy[-3:]:
                out.append(f"- requests like \"{h['request']}\" (t={h['t']}, rejected): the stated value is reproduced by EITHER "
                           + " OR ".join(f"({chr(97 + i)}) {describe(r)}" for i, r in enumerate(x for x in h["readings"] if x["alive"])))
            out += [f"- {c['entity']}: {c['text']}" for c in ca[:10]]
        if learner:
            if s["misreads"]:
                cnt: dict[str, int] = {}
                for m in s["misreads"]:
                    cnt[m["class"]] = cnt.get(m["class"], 0) + 1
                out.append("  Rejected results whose stated value stood in the last action's result (read off wrongly): "
                           + ", ".join(f"{k.replace('_', ' ')} x{v}" for k, v in sorted(cnt.items())))
            un = [x for x in s["log"] if x["class"] == "unrepaired"][-4:]
            if un:
                out.append("  Rejections the system's search could not explain (yours to work out): " + "; ".join(f"t={x['t']} ({x['why']})" for x in un))
        return "\n".join(out)

    def export(self) -> dict[str, Any]:
        s = self.s
        return {"log": s["log"], "probes": s["probes"], "misreads": s["misreads"], "candidates": [{k: c[k] for k in ("entity", "kind")} for c in s["cands"]],
                "hyps": [{"t": h["t"], "status": h["status"], "readings": [{"kind": r["kind"], "alive": r["alive"], "uses": r["uses"]} for r in h["readings"]]} for h in s["hyps"]],
                "readings": [{k: r.get(k) for k in ("t", "found_t", "kind", "status", "uses", "stage")} for r in s.get("readings", [])],
                "entities_profiled": len(s["profile"]), "holds": s["holds"]}


HOLD_CLASSES = {"not_in_result", "format"}     # mis-read classes whose recurrence is held (set from the offline check)


__all__ = ["Repair", "batch_sql", "candidates", "classify_misread", "goes_through", "lookalike_entities", "lookalike_fields",
           "misread_risk", "parse_profile", "parse_schema", "parse_table", "profile_sql", "read_batch", "stated_value", "variants"]
