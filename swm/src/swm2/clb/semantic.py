"""Learned semantic layer and enforcement at the point of action (switch ``semantic``).

Knowledge about units, formats, encodings and look-alikes is moved out of the executor's prompt and into the action
interface, where it applies itself:

  * the learner PROPOSES named derived definitions over the raw environment (``view_set``) and trap entries
    (``trap_set``); it never activates anything;
  * the SYSTEM verifies every proposal against the live environment with probe actions it issues itself through the
    task's own action channel (no side door: a probe is an ordinary action of the request it runs in and costs what
    an action costs), keeps versions with their provenance (which graded requests used them and how they were
    graded), rolls a version back when its graded use is worse than its predecessor's, protects verified entries
    from deletion, and re-verifies everything mechanically after an observed change (only what fails goes back to
    the learner);
  * verified definitions are made available to every executor action that names them, and an action that reads a
    raw field for which a verified canonical field exists is HELD ONCE with a precise message.

The mechanism is written against ``ActionInterface`` (what an action reads, how definitions are applied to an action,
how a batch of machine-checkable properties becomes one probe action and how its result is read). ``SqlInterface`` is
the one implementation: definitions are views supplied as a CTE prelude, properties are scalar queries. References are
found with a CONSERVATIVE TOKENIZER (comments and string literals removed, identifiers compared case-insensitively;
no SQL grammar): an action "reads entity.field" when both identifiers occur in it. That over-approximates (a hold may
fire on a look-alike's field of the same name in a join) and never needs a schema. Nothing in this module knows a
benchmark task, schema or trap.
"""
from __future__ import annotations

import re
from typing import Any

MAX_DEFS = 12            # definitions kept (versions of one name count once)
SQL_CHARS = 1800         # per definition
MAX_PROBES = 3           # system probe actions per request (1 batch + singles); the rest waits for the next request
TESTS_KEEP = 14          # graded final actions kept for replay under a new definition
HOLDS_KEEP = 200
_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{1,40}$")
_FLD = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,60}$")
_TOK = re.compile(r"""--[^\n]*|/\*.*?\*/|'(?:[^']|'')*'|"(?:[^"]|"")*"|`[^`]*`|\[[^\]]*\]|[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|\S""", re.S)
_ERR = re.compile(r"\bERROR\b")


# ---------------------------------------------------------------------------------------------- tokenizer
def sql_tokens(sql: str) -> list[tuple[str, str]]:
    """(kind, text) with kind in id / str / num / op; comments dropped; quoted identifiers count as identifiers."""
    out = []
    for m in _TOK.finditer(str(sql)):
        t = m.group(0)
        if t.startswith("--") or t.startswith("/*"):
            continue
        if t[0] == "'":
            out.append(("str", t))
        elif t[0] in '"`[':
            out.append(("id", t[1:-1]))
        elif t[0].isalpha() or t[0] == "_":
            out.append(("id", t))
        elif t[0].isdigit():
            out.append(("num", t))
        else:
            out.append(("op", t))
    return out


def sql_idents(sql: str) -> set[str]:
    return {t.lower() for k, t in sql_tokens(sql) if k == "id"}


def same_value(a: Any, b: Any, rel: float = 1e-3) -> bool:
    """Two rendered values agree: equal as text (case-insensitive), or numerically within ``rel`` / half a unit of
    the last decimal the shorter one shows."""
    sa, sb = str(a).strip().strip("'\""), str(b).strip().strip("'\"")
    if sa.lower() == sb.lower():
        return True
    try:
        fa, fb = float(sa), float(sb)
    except ValueError:
        return False
    dec = min(len(sa.partition(".")[2]), len(sb.partition(".")[2]))
    return abs(fa - fb) <= max(rel * abs(fb), 0.5 * 10 ** (-dec) + 1e-12)


def truthy(v: Any) -> bool:
    s = str(v).strip().lower()
    if s in ("true", "t", "yes"):
        return True
    try:
        return float(s) != 0.0
    except ValueError:
        return False


# ---------------------------------------------------------------------------------------------- abstract interface
class ActionInterface:
    """What the system has to know about how a task is acted on, for the layer to work. One subclass per kind of
    action interface (SQL here; for an interface of commands or of structured calls the same store would hold
    wrappers with pre- and post-conditions, see RESULTS)."""
    kind = "abstract"

    def action_text(self, action: dict[str, Any]) -> tuple[str, str] | None:
        """(field, text) of an environment action this interface understands; None for anything else."""
        raise NotImplementedError

    def reads(self, text: str) -> set[str]:
        """The identifiers (lower case) an action reads."""
        raise NotImplementedError

    def apply(self, text: str, defs: list[tuple[str, str]]) -> tuple[str, list[str]]:
        """The action with the definitions it names made available -> (action text, names used)."""
        raise NotImplementedError

    def probe(self, defs: list[tuple[str, str]], checks: list[tuple[str, str]]) -> str:
        """ONE action that evaluates every check (id, expression) with the definitions available."""
        raise NotImplementedError

    def read_probe(self, obs: str, ids: list[str]) -> tuple[dict[str, str | None], str]:
        """-> (id -> value, error text) from the observation of a probe action."""
        raise NotImplementedError


class SqlInterface(ActionInterface):
    kind = "sql"
    _HEAD = re.compile(r"^\s*(?:\(\s*)*(select|with)\b", re.I)

    def action_text(self, action: dict[str, Any]) -> tuple[str, str] | None:
        for k, v in action.items():
            if isinstance(v, str) and self._HEAD.match(v):
                return k, v
        return None

    def reads(self, text: str) -> set[str]:
        return sql_idents(text)

    def _closure(self, ids: set[str], defs: list[tuple[str, str]]) -> list[tuple[str, str]]:
        need, table = [], dict((n.lower(), (n, s)) for n, s in defs)
        todo = [n for n in table if n in ids]
        seen: set[str] = set()
        while todo:
            n = todo.pop()
            if n in seen:
                continue
            seen.add(n)
            need.append(n)
            todo += [m for m in table if m in sql_idents(table[n][1]) and m not in seen]
        # dependencies first: a definition that names another one comes after it
        order: list[str] = []

        def visit(n: str, path: tuple[str, ...] = ()) -> None:
            if n in order or n in path:
                return
            for m in table:
                if m != n and m in need and m in sql_idents(table[n][1]):
                    visit(m, path + (n,))
            order.append(n)
        for n in sorted(need):
            visit(n)
        return [table[n] for n in order]

    def apply(self, text: str, defs: list[tuple[str, str]]) -> tuple[str, list[str]]:
        if not defs or not self._HEAD.match(text):
            return text, []
        toks = sql_tokens(text)
        ids = {t.lower() for k, t in toks if k == "id"}
        own = set()                      # names the action defines itself (its own CTEs shadow ours)
        for i, (k, t) in enumerate(toks[:-2]):
            if k == "id" and toks[i + 1][1].lower() == "as" and toks[i + 2][1] == "(":
                own.add(t.lower())
        need = self._closure(ids - own, [(n, s) for n, s in defs if n.lower() not in own])
        if not need:
            return text, []
        pre = ", ".join(f"{n} AS ({s})" for n, s in need)
        body = text.strip()
        m = re.match(r"^\s*with\s+(recursive\s+)?", body, re.I)
        if m:
            return f"WITH {m.group(1) or ''}{pre}, {body[m.end():]}", [n for n, _ in need]
        return f"WITH {pre} {body}", [n for n, _ in need]

    def probe(self, defs: list[tuple[str, str]], checks: list[tuple[str, str]]) -> str:
        body = " UNION ALL ".join(f"SELECT '{i}' AS k, ({e}) AS v" for i, e in checks)
        need = self._closure(sql_idents(body), defs)
        return (("WITH " + ", ".join(f"{n} AS ({s})" for n, s in need) + " ") if need else "") + body

    def read_probe(self, obs: str, ids: list[str]) -> tuple[dict[str, str | None], str]:
        if _ERR.search(obs[:400]):
            return {}, " ".join(obs.split())[-300:]
        out: dict[str, str | None] = {}
        for ln in obs.splitlines():
            a, sep, b = ln.partition(" | ")
            if sep and a.strip() in ids:
                out[a.strip()] = None if b.strip() == "NULL" else b.strip()
        return out, ("" if out else "the probe returned no rows")

    @staticmethod
    def first_row(obs: str) -> tuple[list[str], list[str]] | None:
        """Column names and the first data row of a result rendered as a text table (None when it is not one)."""
        lines = obs.splitlines()
        for i in range(1, len(lines) - 1):
            if lines[i] and set(lines[i]) <= set("-+") and i + 1 < len(lines):
                cols = [c.strip() for c in lines[i - 1].split(" | ")]
                row = [c.strip() for c in lines[i + 1].split(" | ")]
                if len(cols) == len(row) and lines[i].count("+") == len(cols) - 1:
                    return cols, row
        return None

    def scalar_of(self, text: str, col: str) -> str:
        return f'SELECT "{col}" FROM ({text.strip().rstrip(";").strip()}) LIMIT 1'


# ---------------------------------------------------------------------------------------------- the layer
def empty_state() -> dict[str, Any]:
    return {"defs": {}, "traps": {}, "tests": [], "holds": [], "events": [], "probes": 0, "epoch": 0,
            "changed_t": 0}


def parse_fields(text: str) -> tuple[list[dict[str, Any]], str]:
    """"name = meaning [replaces a, e.b]" per line or ';' -> ([{name, meaning, replaces}], error)."""
    out = []
    for part in re.split(r"[;\n]+", str(text or "")):
        part = part.strip().lstrip("-").strip()
        if not part:
            continue
        rep: list[str] = []
        m = re.search(r"\[\s*replaces\s+([^\]]+)\]", part, re.I)
        if m:
            rep = [x.strip().strip("`\"'") for x in m.group(1).split(",") if x.strip()]
            part = (part[:m.start()] + part[m.end():]).strip()
        name, _, meaning = part.partition("=")
        name = name.strip().strip("`\"'")
        if not _FLD.match(name or " "):
            name2, _, meaning2 = part.partition(":")
            if not _FLD.match(name2.strip() or " "):
                return [], f"cannot read the field line {part[:60]!r}: write '<field> = <meaning> [replaces <raw field>, ...]'"
            name, meaning = name2.strip(), meaning2
        if any(name.lower() == r.split(".")[-1].lower() for r in rep):
            return [], (f"the canonical field {name!r} has the same name as the raw field it replaces: give it a "
                        "name of its own that says what it now is (a unit, a format), so that the raw field and the "
                        "canonical one cannot be confused")
        out.append({"name": name, "meaning": " ".join(meaning.split())[:140], "replaces": rep[:6]})
    return (out, "") if out else ([], "list the fields the view exposes")


def parse_checks(text: str) -> list[str]:
    out = []
    for part in re.split(r"\n+|;\s*(?=select\b|\()", str(text or ""), flags=re.I):
        part = part.strip().rstrip(";").strip()
        m = re.match(r"^[A-Za-z_][A-Za-z0-9_]*\s*:\s*(?=\(?\s*select\b)", part, re.I)   # "field: SELECT ..."
        if m:
            part = part[m.end():]
        if re.match(r"^\(?\s*select\b", part, re.I):
            out.append(part[:500])
    return out[:8]


class Layer:
    """The definitions, traps, graded tests and holds of one environment (``stores.state['sem']``) and the rules
    the system applies to them."""

    def __init__(self, stores: Any, iface: ActionInterface | None = None) -> None:
        self.stores = stores
        self.iface = iface or SqlInterface()
        self.s: dict[str, Any] = stores.state.setdefault("sem", empty_state())

    # ------------------------------------------------------------------ small reads
    def version(self, name: str, v: int | None) -> dict[str, Any] | None:
        d = self.s["defs"].get(name)
        return next((x for x in d["versions"] if x["v"] == v), None) if d and v is not None else None

    def active(self) -> list[tuple[str, dict[str, Any]]]:
        out = []
        for n, d in self.s["defs"].items():
            x = self.version(n, d.get("active"))
            if x is not None:
                out.append((n, x))
        return out

    def active_sql(self, override: dict[str, dict[str, Any]] | None = None) -> list[tuple[str, str]]:
        table = {n: x["sql"] for n, x in self.active()}
        table.update({n: x["sql"] for n, x in (override or {}).items()})
        return sorted(table.items())

    def hidden(self) -> list[tuple[str, str, str, str]]:
        """(raw entity, raw field, view, canonical field) for every active verified definition."""
        out = []
        for n, x in self.active():
            for f in x["fields"]:
                for r in f.get("replaces", []):
                    ent, _, fld = r.rpartition(".")
                    ent = ent or x.get("base", "")
                    if ent and fld:
                        out.append((ent.lower(), fld.lower(), n, f["name"]))
        return out

    def raw_entities(self) -> dict[str, list[str]]:
        """raw entity -> the active views over it (its base, or an entity a canonical field replaces a field of)."""
        out: dict[str, list[str]] = {}
        for n, x in self.active():
            ents = {x.get("base", "")} | {r.rpartition(".")[0] for f in x["fields"] for r in f.get("replaces", [])}
            for e in ents:
                if e:
                    out.setdefault(e, []).append(n)
        return out

    def _event(self, t: int, text: str) -> None:
        self.s["events"] = (self.s["events"] + [{"t": t, "text": text[:400]}])[-30:]

    # ------------------------------------------------------------------ learner proposals
    def propose_view(self, a: dict[str, Any], t: int) -> tuple[bool, str]:
        name = str(a.get("name") or "").strip()
        base = str(a.get("base") or "").strip().strip("`\"'")
        sql = " ".join(str(a.get("sql") or "").split()).rstrip(";").strip()
        if not _KEY.match(name) or not name.lower().startswith("v_"):
            return False, "name: an identifier that starts with v_"
        if not re.match(r"^(select|with)\b", sql, re.I) or len(sql) > SQL_CHARS:
            return False, f"sql: one SELECT statement of at most {SQL_CHARS} characters (the body of the view)"
        if name.lower() in sql_idents(sql):
            return False, "the view's sql names the view itself"
        if base and base.lower() not in sql_idents(sql):
            return False, f"base {base!r} does not occur in the sql; leave base empty if the view is not one row per row of one entity"
        fields, err = parse_fields(a.get("fields") or "")
        if err:
            return False, err
        d = self.s["defs"].get(name)
        if d is None and len(self.s["defs"]) >= MAX_DEFS:
            return False, f"at most {MAX_DEFS} definitions; replace or delete one"
        fixes = []
        for m in re.finditer(r"t\s*=\s*(\d+)\s*[:=]\s*([^;\n]+)", str(a.get("fixes") or "")):
            tt, val = int(m.group(1)), m.group(2).strip().strip("'\"")
            test = next((x for x in self.s["tests"] if x["t"] == tt), None)
            if test is None:
                return False, (f"fixes: no replayable result for t={tt} (replayable: "
                               f"{[x['t'] for x in self.s['tests']]})")
            if val.lower() not in test.get("fb", "").lower():
                return False, f"fixes: the value {val!r} does not occur in the feedback of t={tt}; state the value the feedback gave"
            if name.lower() not in sql_idents(test["q"]):
                return False, f"fixes: the final action of t={tt} did not use {name}; nothing to replay"
            fixes.append({"t": tt, "expect": val})
        d = self.s["defs"].setdefault(name, {"active": None, "versions": []})
        v = 1 + max([x["v"] for x in d["versions"]], default=0)
        d["versions"] = [x for x in d["versions"] if x["status"] != "proposed"]     # one open proposal per name
        d["versions"].append({"v": v, "base": base, "sql": sql, "fields": fields, "checks": parse_checks(a.get("checks") or ""),
                              "fixes": fixes[:2], "note": " ".join(str(a.get("note") or "").split())[:200],
                              "t": t, "status": "proposed", "uses": [], "result": {}})
        d["versions"] = d["versions"][-6:]
        return True, (f"{name} version {v} recorded as PROPOSED. The system verifies it against the live environment "
                      "before the next request (it executes; " + ("its row count equals " + base + "'s; " if base else "")
                      + f"each listed field exists; {len(parse_checks(a.get('checks') or ''))} stated check(s) return 1"
                      + ("; the replays you claimed reproduce the stated values" if fixes else "")
                      + ") and only then shows it to the agent. You will see the outcome in the next session.")

    def delete_view(self, name: str, t: int) -> tuple[bool, str]:
        d = self.s["defs"].get(str(name or "").strip())
        if d is None:
            return False, f"no definition {name!r}; definitions: {sorted(self.s['defs'])}"
        x = self.version(name, d.get("active"))
        if x is not None:
            return False, (f"{name} version {x['v']} was verified by the system at t={x.get('verified_t')} and its probe "
                           "still holds: a verified definition is not deleted on request. Propose a better version "
                           "(view_set under the same name; it replaces this one when it passes verification), or "
                           "leave it. It is withdrawn by the system when its probe fails.")
        del self.s["defs"][name]
        return True, "deleted (it had no verified version)"

    def propose_trap(self, a: dict[str, Any], t: int) -> tuple[bool, str]:
        key = "_".join(str(a.get("key") or "").split())[:40]
        ent = str(a.get("entity") or "").strip().strip("`\"'")
        flds = [x.strip().strip("`\"'") for x in str(a.get("fields") or "").split(",") if x.strip()][:6]
        text = " ".join(str(a.get("text") or "").split())[:300]
        chk = parse_checks(a.get("check") or "")
        if not key or not ent or not flds or not text or not chk:
            return False, "key, entity, fields (comma separated), text and check (one SELECT that returns 1 while the trap is real) are all required"
        old = self.s["traps"].get(key)
        if old and old["status"] == "verified" and (old["entity"], old["fields"]) != (ent, flds):
            return False, f"trap {key} is verified for {old['entity']}.{old['fields']}; use another key for another field"
        if len(self.s["traps"]) >= MAX_DEFS and key not in self.s["traps"]:
            return False, f"at most {MAX_DEFS} traps"
        self.s["traps"][key] = {"entity": ent, "fields": flds, "text": text, "check": chk[0], "status": "proposed", "t": t,
                                "prev": old if old and old["status"] == "verified" else None}
        return True, f"trap {key} recorded as PROPOSED; the system runs its check before the next request and only then uses it"

    def delete_trap(self, key: str, t: int) -> tuple[bool, str]:
        tr = self.s["traps"].get(str(key or "").strip())
        if tr is None:
            return False, f"no trap {key!r}; traps: {sorted(self.s['traps'])}"
        if tr["status"] == "verified":
            return False, (f"trap {key} was verified by the system at t={tr.get('verified_t')}: it is withdrawn when its "
                           "check stops returning 1, not on request. If a canonical field now resolves it, the "
                           "definition's 'replaces' covers it and the trap no longer fires for actions through the view.")
        del self.s["traps"][key]
        return True, "deleted (it was not verified)"

    # ------------------------------------------------------------------ verification by probe
    def on_change(self, t: int) -> None:
        """The environment was observed to change: every verified entry is re-verified mechanically before use."""
        self.s["epoch"] += 1
        self.s["changed_t"] = t

    def suspect(self, names: list[str], t: int, why: str) -> None:
        if names:
            self.s["epoch"] += 1
            self._event(t, f"an action through {sorted(names)} failed ({why[:120]}); the verified entries are being re-verified")

    def targets(self) -> list[tuple[str, str, int]]:
        out: list[tuple[str, str, int]] = []
        for n, d in self.s["defs"].items():
            for x in d["versions"]:
                if x["status"] == "proposed" or (x["v"] == d.get("active") and x.get("epoch", 0) < self.s["epoch"]):
                    out.append(("view", n, x["v"]))
        for k, tr in self.s["traps"].items():
            if tr["status"] == "proposed" or (tr["status"] == "verified" and tr.get("epoch", 0) < self.s["epoch"]):
                out.append(("trap", k, 0))
        return out

    def checks_for(self, tg: tuple[str, str, int], replays: bool = True) -> list[tuple[str, str]]:
        kind, n, v = tg
        if kind == "trap":
            return [(f"T.{n}", self.s["traps"][n]["check"])]
        x = self.version(n, v)
        assert x is not None
        cs = [(f"{n}.rows", f"SELECT count(*) FROM {n}")]
        if x.get("base"):
            cs.append((f"{n}.base", f"SELECT count(*) FROM {x['base']}"))
        cs.append((f"{n}.fields", "SELECT " + " || ',' || ".join(f"count({f['name']})" for f in x["fields"]) + f" FROM {n}"))
        raw: dict[str, list[str]] = {}
        for f in x["fields"]:
            for r in f.get("replaces", []):
                ent, _, fld = r.rpartition(".")
                raw.setdefault(ent or x.get("base", ""), []).append(fld)
        for j, (ent, flds) in enumerate(sorted(raw.items())):
            if ent:
                cs.append((f"{n}.raw{j}", "SELECT " + " || ',' || ".join(f"count({f})" for f in flds) + f" FROM {ent}"))
        cs += [(f"{n}.c{i}", c) for i, c in enumerate(x.get("checks", []))]
        if replays and x["status"] == "proposed":
            sqlif = self.iface
            for fx in x.get("fixes", []):
                test = next((y for y in self.s["tests"] if y["t"] == fx["t"]), None)
                if test and hasattr(sqlif, "scalar_of"):
                    cs.append((f"{n}.fix{fx['t']}", sqlif.scalar_of(test["q"], test["col"])))
            if self.s["defs"][n].get("active") is not None and hasattr(sqlif, "scalar_of"):
                reg = [y for y in self.s["tests"] if y["ok"] and y["t"] > self.s["changed_t"]
                       and n.lower() in sql_idents(y["q"])][-2:]
                cs += [(f"{n}.reg{y['t']}", sqlif.scalar_of(y["q"], y["col"])) for y in reg]
        return cs

    def probe_for(self, tgs: list[tuple[str, str, int]], replays: bool = True) -> tuple[str, list[str]]:
        over = {n: self.version(n, v) for k, n, v in tgs if k == "view"}
        checks = [c for tg in tgs for c in self.checks_for(tg, replays)]
        return self.iface.probe(self.active_sql(over), checks), [i for i, _ in checks]   # type: ignore[arg-type]

    def settle(self, tg: tuple[str, str, int], vals: dict[str, str | None], err: str, t: int) -> str:
        """Decide one target from its probe values (``err``: the probe itself failed) -> what happened, one line."""
        kind, n, v = tg
        if kind == "trap":
            tr = self.s["traps"][n]
            ok = not err and truthy(vals.get(f"T.{n}"))
            was = tr["status"]
            if ok:
                tr.update(status="verified", verified_t=t, epoch=self.s["epoch"])
                tr.pop("prev", None)
                return f"trap {n}: verified"
            why = err or f"its check returned {vals.get(f'T.{n}')!r}, not 1"
            if was == "verified":
                tr.update(status="failed", why=why[:200], failed_t=t)
                self._event(t, f"trap {n} FAILED re-verification ({why[:160]}): withdrawn")
                return f"trap {n}: failed re-verification, withdrawn"
            prev = tr.get("prev")
            if prev:
                self.s["traps"][n] = prev
            else:
                tr.update(status="failed", why=why[:200], failed_t=t)
            self._event(t, f"trap {n} was NOT verified ({why[:160]})")
            return f"trap {n}: not verified"
        d, x = self.s["defs"][n], self.version(n, v)
        assert x is not None
        res: dict[str, Any] = {"t": t}
        why = ""
        if err:
            why = "its probe failed: " + err[:220]
        else:
            rows, base = vals.get(f"{n}.rows"), vals.get(f"{n}.base")
            res.update(rows=rows, base_rows=base)
            counts = str(vals.get(f"{n}.fields") or "").split(",")
            res["nonnull"] = {f["name"]: c for f, c in zip(x["fields"], counts)}
            if rows is None or not truthy(rows):
                why = "it returns no rows"
            elif x.get("base") and rows != base:
                why = f"it claims one row per row of {x['base']} but returns {rows} rows against {base}"
            elif len(counts) != len(x["fields"]):
                why = "the field counts could not be read"
            else:
                dead = [f["name"] for f, c in zip(x["fields"], counts) if f.get("replaces") and not truthy(c)]
                bad = [i for i, _ in enumerate(x.get("checks", [])) if not truthy(vals.get(f"{n}.c{i}"))]
                if dead:
                    why = f"the canonical field(s) {dead} are NULL in every row"
                elif bad:
                    why = "; ".join(f"check {i + 1} returned {vals.get(f'{n}.c{i}')!r}, not 1: {x['checks'][i][:120]}" for i in bad)
            fixed = False
            if not why and x["status"] == "proposed":
                for fx in x.get("fixes", []):
                    got = vals.get(f"{n}.fix{fx['t']}", "(not run)")
                    fx["got"] = got
                    if got != "(not run)" and same_value(got, fx["expect"], rel=0.01):
                        fixed = True
                    else:
                        why = (f"it does not reproduce the value it claims to fix: the final action of t={fx['t']} "
                               f"gives {got!r} under it, the feedback said {fx['expect']!r}")
                if not why and not fixed:
                    for k, got in vals.items():
                        if k.startswith(f"{n}.reg"):
                            test = next((y for y in self.s["tests"] if f"{n}.reg{y['t']}" == k), None)
                            if test and not same_value(got, test["got"]):
                                why = (f"it contradicts a result the feedback CONFIRMED: the final action of t={test['t']} "
                                       f"gave {test['got']!r} (confirmed) and gives {got!r} under this version. A verified "
                                       "definition is replaced only by one that keeps the confirmed results, or that "
                                       "reproduces a value the feedback corrected (fixes)")
        x["result"] = res
        if not why:
            was_active = d.get("active")
            if x["status"] == "proposed":
                old = self.version(n, was_active)
                if old is not None and old is not x:
                    old.update(status="superseded", ended_t=t)
                x.update(status="verified", verified_t=t, epoch=self.s["epoch"], prev=was_active if was_active != v else x.get("prev"))
                d["active"] = v
                self._event(t, f"{n} version {v} VERIFIED and active (rows {res.get('rows')}; non-null per field {res.get('nonnull')})")
                return f"{n} v{v}: verified, active"
            x.update(verified_t=t, epoch=self.s["epoch"])
            return f"{n} v{v}: re-verified"
        res["why"] = why[:400]
        if x["status"] == "proposed":
            x["status"] = "failed"
            self._event(t, f"{n} version {v} was NOT verified and is not used: {why[:300]}")
            return f"{n} v{v}: not verified"
        x.update(status="failed", ended_t=t)
        d["active"] = None
        if x.get("origin") == "repair":
            from .repair import Repair
            Repair(self.stores, self.iface).on_withdrawn(n, x, t)   # type: ignore[arg-type]
        self._event(t, f"{n} version {v} FAILED re-verification and is withdrawn ({why[:240]}): rebuild it from what the "
                       "environment shows now")
        return f"{n} v{v}: failed re-verification, withdrawn"

    # ------------------------------------------------------------------ holds
    def raw_hits(self, ids: set[str]) -> list[tuple[str, str, str, str]]:
        """(raw entity, raw field, view, a canonical field) for every replaced raw field the identifiers read without
        naming ANY of the canonical fields that replace it."""
        groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
        for ent, fld, view, canon in self.hidden():
            groups.setdefault((ent, fld), []).append((view, canon))
        out = []
        for (ent, fld), vc in sorted(groups.items()):
            if fld in ids and (ent in ids or any(v.lower() in ids for v, _ in vc)) and not any(c.lower() in ids for _, c in vc):
                out.append((ent, fld, vc[0][0], ", ".join(c for _, c in vc)))
        return out

    def query_hold(self, text: str, held: set[str]) -> tuple[list[str], str] | None:
        """An action that reads raw fields for which verified canonical fields exist -> (keys, message)."""
        hits = [h for h in self.raw_hits(self.iface.reads(text)) if f"{h[0]}.{h[1]}" not in held]
        if not hits:
            return None
        names = dict(self.active())

        def one(h: tuple[str, str, str, str]) -> str:
            meaning = "; ".join(f"{f['name']}: {f['meaning']}" for f in names[h[2]]["fields"]
                                if f["name"] in h[3].split(", ") and f.get("meaning"))
            return f"{h[0]}.{h[1]} -> {h[2]}.{h[3]}" + (f" ({meaning})" if meaning else "")
        if all(names[h[2]].get("origin") == "repair" for h in hits):   # the system's own reading, from one rejection
            return ([f"{h[0]}.{h[1]}" for h in hits],
                    "HELD, not carried out: this action reads " + ", ".join(f"{h[0]}.{h[1]}" for h in hits[:4]) + ". A result "
                    "read from it was rejected before, and the system reproduced the value the feedback stated with another "
                    "reading: " + " | ".join(one(h) for h in hits[:4]) + ". If this request asks for the same quantity as "
                    "that one did, write the action against the view with the canonical field. If it asks for what the raw "
                    "field itself holds, send the same action again and it is carried out.")
        return ([f"{h[0]}.{h[1]}" for h in hits],
                "HELD, not carried out: this action reads raw field(s) for which a verified canonical field exists: "
                + " | ".join(one(h) for h in hits[:4]) + ". The raw field is the one known to mislead here (unit, format, "
                "encoding or completeness); the canonical field already has the normal form. Write the action against "
                "the view with the canonical field and do not convert or decode again. If this request really needs "
                "the raw field itself, send the same action again and it is carried out.")

    def answer_hold(self, steps: list[dict[str, Any]], held: set[str]) -> tuple[str, str] | None:
        """A final result whose supporting actions read an entity.field carrying a verified trap entry that no
        canonical field resolves -> (key, message)."""
        ids: set[str] = set()
        for s in steps:
            if s.get("system") or s.get("skipped") or _ERR.search(str(s.get("obs", ""))[:400]):
                continue
            at = self.iface.action_text(s["action"])
            if at:
                ids |= self.iface.reads(at[1])
        if not ids:
            return None
        for k, tr in self.s["traps"].items():
            if tr["status"] != "verified" or f"trap:{k}" in held:
                continue
            if tr.get("reading"):                # a system-made trap: silent when the actions already read it that way
                from .repair import Repair
                if Repair(self.stores, self.iface).trap_resolved(tr, steps):   # type: ignore[arg-type]
                    continue
            f = next((f for f in tr["fields"] if f.lower() in ids), None)
            resolved = f is not None and any(e == tr["entity"].lower() and r == f.lower() for e, r, _, _ in self.hidden())
            if f and tr["entity"].lower() in ids and not resolved:   # a resolved trap is the query hold's business
                return (f"trap:{k}",
                        f"HELD, not submitted yet: the actions behind this result read {tr['entity']}.{f}, which carries "
                        f"a trap the system verified against the live environment: {tr['text']} If the result already "
                        "respects it, send the same final result again and it is submitted. Otherwise correct the "
                        "action first.")
        return None

    def bypassed(self, steps: list[dict[str, Any]]) -> list[str]:
        """The verified entries the LAST successful action of a request went around (knowledge-action gap)."""
        last = None
        for s in steps:
            if s.get("system") or s.get("skipped") or _ERR.search(str(s.get("obs", ""))[:400]):
                continue
            at = self.iface.action_text(s["action"])
            if at:
                last = at[1]
        if last is None:
            return []
        return [f"{e}.{f}" for e, f, _, _ in self.raw_hits(self.iface.reads(last))]

    def log_hold(self, t: int, kind: str, key: str) -> dict[str, Any]:
        h = {"t": t, "kind": kind, "key": key, "outcome": "open", "verdict": None}
        self.s["holds"] = (self.s["holds"] + [h])[-HOLDS_KEEP:]
        return self.s["holds"][-1]

    # ------------------------------------------------------------------ graded outcomes
    def record(self, t: int, steps: list[dict[str, Any]], final_value: str, verdict: bool | None, feedback: str) -> list[str]:
        """Provenance of the versions this request used; the replayable test it leaves; rollback. -> messages."""
        msgs = []
        for h in self.s["holds"]:
            if h["t"] == t:
                h["verdict"] = verdict
        used: dict[str, int] = {}
        last = None
        for s in steps:
            if s.get("system") or s.get("skipped") or _ERR.search(str(s.get("obs", ""))[:400]):
                continue
            for n, v in (s.get("views") or {}).items():
                used[n] = v
            at = self.iface.action_text(s["action"])
            if at:
                last = s
        if verdict is not None:
            for n, v in used.items():
                x = self.version(n, v)
                if x is not None:
                    x["uses"] = (x["uses"] + [[t, bool(verdict)]])[-40:]
            if last is not None and hasattr(self.iface, "first_row"):
                fr = self.iface.first_row(str(last.get("obs", "")))     # type: ignore[attr-defined]
                if fr:
                    col = next((c for c, cell in zip(*fr) if same_value(cell, final_value)), None)
                    if col and '"' not in col:
                        self.s["tests"] = (self.s["tests"] + [{
                            "t": t, "q": self.iface.action_text(last["action"])[1], "col": col, "got": final_value,   # type: ignore[index]
                            "ok": bool(verdict), "fb": " ".join(feedback.split())[:300],
                            "views": dict(last.get("views") or {})}])[-TESTS_KEEP:]
            for n, v in used.items():
                d, x = self.s["defs"][n], self.version(n, v)
                if x is None or d.get("active") != v or x.get("prev") is None:
                    continue
                p = self.version(n, x["prev"])
                if p is None or len(p["uses"]) < 2:
                    continue
                cu, pu = [u[1] for u in x["uses"]], [u[1] for u in p["uses"]]
                if len(cu) >= 2 and cu.count(False) >= 2 and sum(cu) / len(cu) < sum(pu) / len(pu):
                    x.update(status="rolled_back", ended_t=t)
                    d["active"] = None
                    p["status"] = "proposed"       # the earlier version comes back only through verification
                    p["fixes"] = []
                    m = (f"{n} version {v} ROLLED BACK: results that used it were confirmed {sum(cu)} of {len(cu)} times, "
                         f"against {sum(pu)} of {len(pu)} for version {p['v']}, which is being re-verified and comes back if it passes")
                    self._event(t, m)
                    msgs.append(m)
        return msgs

    # ------------------------------------------------------------------ texts
    def render(self) -> str:
        """The canonical layer as the executor's schema ("" when nothing is verified)."""
        act = self.active()
        traps = {k: tr for k, tr in self.s["traps"].items() if tr["status"] == "verified" and tr.get("origin") != "repair"}
        rep = ""
        if {"repair", "sysprofile"} & set(getattr(self.stores, "arch", set())):
            from .repair import Repair
            rep = Repair(self.stores, self.iface).render()   # type: ignore[arg-type]
        if not act and not traps:
            return rep
        out = []
        if act:
            out.append("## SCHEMA -- CANONICAL VIEWS (verified by the system against the live environment; name them in "
                       "your actions like entities and the system supplies their definitions)")
            for n, x in act:
                fs = ", ".join(f["name"] + (f" [{f['meaning']}]" if f.get("meaning") else "") for f in x["fields"])
                rows = (x.get("result") or {}).get("rows")
                out.append(f"- {n} ({'one row per row of ' + x['base'] if x.get('base') else 'derived'}"
                           + (f"; {rows} rows" if rows else "") + f"; verified t={x.get('verified_t')}): {fs}")
        if traps:
            out.append("## VERIFIED TRAPS (checked by the system against the live environment)")
            out += [f"- {tr['entity']}.{'/'.join(tr['fields'])}: {tr['text']}" for tr in traps.values()]
        if rep:
            out.append(rep)
        return "\n".join(out)

    def raw_line(self, entity: str) -> str:
        views = self.raw_entities().get(entity)
        if not views:
            return ""
        hid = sorted({f for e, f, _, _ in self.hidden() if e == entity.lower()})
        return (f"- {entity}: RAW -- use the view {', '.join(sorted(views))}"
                + (f" (raw field(s) {', '.join(hid)} are replaced there by canonical fields)" if hid else ""))

    def status_text(self) -> str:
        """What the learner is shown about the layer: every definition with its verification result and provenance,
        the traps, the system's events since the stream began (newest last), the replayable results and the holds."""
        s = self.s
        out = ["CANONICAL LAYER (kept and verified by the system; you propose with view_set / trap_set):"]
        if not s["defs"] and not s["traps"]:
            out.append("  (nothing proposed yet)")
        for n, d in s["defs"].items():
            for x in d["versions"]:
                if x["status"] in ("superseded",) and x["v"] != d.get("active"):
                    continue
                u = [b for _, b in x["uses"]]
                r = x.get("result") or {}
                out.append(f"  {n} v{x['v']} [{'ACTIVE, ' if d.get('active') == x['v'] else ''}{x['status']}"
                           + (f", verified t={x.get('verified_t')}" if x.get("verified_t") else "") + "]"
                           + (f" base {x['base']}" if x.get("base") else "")
                           + (f"; graded results through it: {sum(u)} confirmed, {len(u) - sum(u)} rejected"
                              + (f" (rejected at t={[t for t, b in x['uses'] if not b]})" if len(u) - sum(u) else "") if u else "")
                           + (f"; rows {r.get('rows')}, non-null per field {r.get('nonnull')}" if r.get("rows") else "")
                           + (f"; NOT USED BECAUSE: {r['why']}" if r.get("why") else "")
                           + f"\n      sql: {x['sql']}\n      fields: "
                           + "; ".join(f"{f['name']} = {f['meaning']}" + (f" [replaces {', '.join(f['replaces'])}]" if f.get("replaces") else "") for f in x["fields"])
                           + ("\n      checks: " + " ;; ".join(x["checks"]) if x.get("checks") else ""))
        for k, tr in s["traps"].items():
            out.append(f"  trap {k} [{tr['status']}] {tr['entity']}.{'/'.join(tr['fields'])}: {tr['text']} (check: {tr['check'][:160]})"
                       + (f" NOT USED BECAUSE: {tr['why']}" if tr.get("why") and tr["status"] == "failed" else ""))
        if s["events"]:
            out.append("  System events (newest last): " + " | ".join(f"t={e['t']}: {e['text']}" for e in s["events"][-8:]))
        if s["tests"]:
            out.append("  Replayable results (final actions the system can re-run under a new version; name one in "
                       "'fixes' as t=<t>: <value the feedback gave>): "
                       + ", ".join(f"t={x['t']} {'confirmed' if x['ok'] else 'REJECTED'} ({x['got']})"
                                   + (f" via {'/'.join(x['views'])}" if x.get("views") else "") for x in s["tests"][-8:]))
        if {"repair", "sysprofile"} & set(getattr(self.stores, "arch", set())):
            from .repair import Repair
            rep = Repair(self.stores, self.iface).render(learner=True)   # type: ignore[arg-type]
            if rep:
                out.append(rep)
        cov = self.coverage_text() if "cover" in getattr(self.stores, "arch", set()) else ""
        if cov:
            out.append(cov)
        hs = s["holds"][-40:]
        if hs:
            ch, rp = sum(1 for h in hs if h["outcome"] == "changed"), sum(1 for h in hs if h["outcome"] == "repeated")
            out.append(f"  Holds (an action that read a replaced raw field was held once): {len(hs)} recent; the agent "
                       f"changed its action {ch} times, repeated it {rp} times"
                       + ("; repeated on: " + ", ".join(sorted({h['key'] for h in hs if h['outcome'] == 'repeated'})[:6]) if rp else ""))
        return "\n".join(out)

    def uncovered(self, text: str) -> list[str]:
        """entity.field pairs a prose entry talks about (a MAP entity it names, and identifiers of that entity's MAP
        entry that it also names) for which no definition -- verified or proposed -- offers a canonical field."""
        ids = sql_idents(text)
        ents = {k.lower(): e for k, e in self.stores.state["map"].items()}
        have = set()
        for n, d in self.s["defs"].items():
            for x in d["versions"]:
                if x["status"] in ("verified", "proposed"):
                    for f in x["fields"]:
                        for r in f.get("replaces", []):
                            e, _, fl = r.rpartition(".")
                            have.add(((e or x.get("base", "")).lower(), fl.lower()))
        common = {"select", "from", "where", "and", "the", "not", "null", "integer", "text", "real", "count", "distinct"}
        out = []
        for k, e in ents.items():
            if k in ids:
                flds = (sql_idents(e.get("text", "")) & ids) - set(ents) - common
                out += [f"{k}.{f}" for f in sorted(flds) if (k, f) not in have and len(f) > 1]
        return out[:8]

    def coverage_text(self) -> str:
        rows = []
        for key, e in self.stores.state["knowledge"].items():
            u = self.uncovered(e.get("text", ""))
            if u:
                rows.append(f"{key}: {', '.join(u[:5])}")
        if not rows:
            return ""
        return ("  KNOWLEDGE entries that state facts about raw fields NO definition covers (if the fact is a unit, "
                "format, encoding, 'missing' value, completeness or look-alike difference, it belongs in a view): "
                + " | ".join(rows[:10]))

    def export(self) -> dict[str, Any]:
        s = self.s
        return {"defs": {n: {"active": d.get("active"),
                             "versions": [{k: x.get(k) for k in ("v", "status", "t", "verified_t", "ended_t", "base", "fields", "uses", "sql", "result")}
                                          for x in d["versions"]]} for n, d in s["defs"].items()},
                "traps": s["traps"], "holds": s["holds"], "events": s["events"], "probes": s["probes"],
                "tests": [{k: x[k] for k in ("t", "ok", "views")} for x in s["tests"]],
                **({"rep": __import__("swm2.clb.repair", fromlist=["Repair"]).Repair(self.stores, self.iface).export()} if "rep" in s else {})}


EXECUTOR_RULE = """- SCHEMA (in MEMORY, when present) lists CANONICAL VIEWS: named definitions over the raw environment that the
  system verified against the live environment and supplies automatically to every action that names them. Their
  fields are already in normal form -- the unit, format or encoding is the one stated with the field. Write your
  actions against the views, by name, exactly as you would against an entity, and use the fields as listed: do not
  convert, decode or clean again what a canonical field already gives, and do not read a raw field that a view
  replaces (an action that does is held back once). A view is not a stored entity: metadata commands do not show it;
  its fields are the ones listed. Entities marked RAW are reached through their view.
"""

LEARNER_NOTE = """
The CANONICAL LAYER (view_set, view_del, trap_set, trap_del):
- A fact about a unit, a format, an encoding, a value that stands for "missing", or a difference between look-alike
  entities does not reliably change what the agent does while it is only text in KNOWLEDGE. Wherever such a fact can
  be written as a DEFINITION, write it as one: a view over the raw entity that exposes its fields in normal form, so
  that an action written against the view is right without the agent having to remember the fact. The environment
  here is queried with SQL (SQLite dialect): a view is one SELECT.
- view_set(name, base, sql, fields, checks, fixes, note):
  name   = v_<what it is>; base = the raw entity it is one-row-per-row over ("" for a view that combines entities);
  sql    = the SELECT. Keep every row of the base (no WHERE). Pass the unproblematic fields through under their own
           names; give every normalised field a NEW name that says what it is (unit / format in the name), and do
           not pass the raw field it replaces through under its old name;
  fields = EVERY field the view exposes, one per line: "<field> = <meaning, unit, format, encoding>" and, for a
           normalised one, "[replaces <raw field>, <raw field>]" -- the raw fields an action must no longer read
           (of the base; "<entity>.<field>" for another entity). The agent is shown exactly this list as the schema;
  checks = machine-checkable properties, one SELECT per line, each returning 1 when the property holds on the live
           data (ranges, ratios between the raw and the canonical field, formats, the set of distinct values, the
           share of rows that are non-NULL). State at least one per normalised field; state what would be FALSE if
           your reading of the raw field were wrong;
  fixes  = optional: "t=<t>: <value>" when a listed replayable result at t was REJECTED and you claim this version
           makes that same final action give the value the feedback stated. The system re-runs it and refuses the
           version if it does not; use it to test which of two readings of the data is right;
  note   = one line: what the version changes and on what evidence.
- What to normalise (whatever the material shows; examples of the kind, not of this environment): a quantity stored
  in another unit or scale than requests ask for; a time stored as a number or in mixed formats -> ISO text
  ('YYYY-MM-DD ...') plus its parts where requests ask for them, NULL where the raw value is impossible; a flag
  stored as text in one entity and as a number in its look-alike -> 0/1 in both; a value that stands for "missing"
  (0, '', a placeholder) -> NULL; of two fields that carry the same thing, the one that is complete and current.
  Give look-alike entities views with the SAME canonical field names and encodings, so that one action shape is
  right for all of them.
- The system, not you, decides what is used: it runs every proposal against the live environment before the next
  request (it must execute, keep the base's row count, expose every listed field, pass its checks and not break
  results the feedback confirmed) and shows the agent only verified versions. It records which graded results went
  through each version and rolls a version back when it does worse than its predecessor. A verified definition
  cannot be deleted, only replaced by a version that passes. After a change of the environment the system
  re-verifies everything itself; you are shown only what failed and rebuild only that.
- Every verification costs the agent one action in a later request. So propose the views of all look-alike
  entities TOGETHER in one session as soon as the material shows their fields, not one per session, and do not
  propose a new version of a verified view for a cosmetic change.
- The CANONICAL LAYER section of the material shows the outcome of every proposal (with the reason when one was not
  used: correct and propose again), the graded results per version, and where the agent went around a view. When a
  result that went THROUGH a view was rejected, the definition is the first suspect: work out which reading of the
  raw data gives the value the feedback stated and propose a new version with 'fixes'.
- Once a view is verified, the raw entity's MAP entry is shown to the agent only as "RAW, use the view": put what the
  agent needs to know about a field into the view's field list. Do not repeat in KNOWLEDGE what a view now does.
- trap_set(key, entity, fields, text, check): for a pitfall of entity.fields that NO definition can remove (the
  field is incomplete or biased, a look-alike holds something else): the fact in one sentence with what to do, and
  one SELECT that returns 1 while it is true. The system verifies it and then holds a final result once when the
  actions behind it read that field."""

EXECUTOR_RULE_REPAIR = """- READINGS THE SYSTEM FOUND (in MEMORY, when present): after a rejected result the system itself searched for the
  way of reading the data under which that request's final action gives the value the feedback stated, and found
  it by running the action against the live environment. A reading is evidence about what requests of that kind
  mean (which of two look-alike fields, which unit, which rows count): apply it to requests of the same kind.
  OPEN HYPOTHESES are NOT confirmed: several readings fit one rejection, or the system's own profile of an entity
  shows something that often misleads (look-alike fields at different scales, mixed encodings, values that may
  stand for "missing", look-alike entities that encode a field differently). When a request touches one, decide
  deliberately which reading the request asks for. Do not spend an action only to re-check what an entry states.
"""

LEARNER_NOTE_REPAIR = """
The SYSTEM'S OWN SEARCH (shown inside the CANONICAL LAYER section): after a rejection that states the right value
the system re-runs the request's final action under a fixed set of alternative readings of the data (a look-alike
field, another unit, non-positive as missing, a look-alike entity, a neighbouring literal) and keeps the reading that
reproduces the stated value: as a view version named v_<entity>_fix with the rejected request as provenance when
exactly one reading fits, as OPEN HYPOTHESES when several do. It also profiles each entity once and lists what the
profile suggests. These entries are the system's: do not copy them into KNOWLEDGE. Your part is what the search
cannot do: the rejections it lists as unexplained, and stating in KNOWLEDGE WHICH KIND OF REQUEST a found reading
applies to when several requests have shown it."""

__all__ = ["ActionInterface", "EXECUTOR_RULE", "EXECUTOR_RULE_REPAIR", "LEARNER_NOTE", "LEARNER_NOTE_REPAIR", "Layer", "MAX_PROBES", "SqlInterface", "empty_state",
           "same_value", "sql_idents", "sql_tokens", "truthy"]
