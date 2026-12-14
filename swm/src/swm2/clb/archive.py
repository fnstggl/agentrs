"""Experience as a test suite; knowledge as a verified solution archive (round 9; switch ``arch=archive``).

THE SUITE. Every graded request is a test: (what was asked, the correct value) -- the value the feedback stated
when the result was rejected, the accepted result otherwise. Lossless, kept for the whole run, marked with its stage
(the number of change notices seen before it).

THE ARTEFACT. For every test the system tries to hold a query whose result IS the correct value: one row, one
column. A confirmed request contributes the executor's own final query (checked against the result it was shown: no
extra action). For a rejected request a solver (a model call) proposes candidate queries; the SYSTEM runs them in the
live environment as ONE batched probe action at the start of a later request, compares each result with the stated
value and returns the mismatch (what the candidate returned, or its error) to the solver: counterexample-guided,
``ROUNDS`` rounds of up to ``CANDS`` candidates. A test with a reproducing query is SOLVED. The solver never decides
what is verified.

USING IT. For a new request the most similar solved tests of the current stage are shown with their verified
queries and values (worked examples, not advice). The executor's final query must return exactly the result (one
cell); the system submits that cell (``scalar_of`` / ``agrees``).

CHANGE. After a change notice the structure is read again (one probe); verified queries that name something that no
longer exists are broken without being run, the rest is re-run by batched probe. What still reproduces its value
stays solved (and its value counts as confirmed after the change); what does not becomes an open test CARRIED over
with a value that was confirmed BEFORE the change: the solver may re-derive it on the new structure (a query that
reproduces the old value shows how the old reading translates), but such a solution is labelled as carried and is
never used to answer for the executor.

Generic: this module knows queries as text, results as rendered tables, and values; no entity, field or request of
any benchmark is named.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

from .repair import SCHEMA_SQL, parse_schema, parse_table, stated_value
from .semantic import sql_idents, sql_tokens

ROUNDS = 3            # solver rounds per open test
FIRST_ROUNDS = 1      # rounds whose candidates may start a probe of their own
CANDS = 3             # candidate queries per test and round
BATCH_S = 6.0         # seconds a batched probe may be expected to take (the environment's limit is 10)
BATCH_MAX = 9         # queries per probe
EX_K = 10             # worked examples shown to the executor (offline: the reading of a wrong answer is fully covered by 4 examples in 19%, by the whole archive in 31%)
OPEN_MAX = 6          # open tests sent to the solver in one call
CARRY_MAX = 8         # carried tests the solver is asked to re-derive after a change
HOLD_CELLS = 8        # a final result after a last result of more cells than this is held once (offline: the value was
                      # read off wrongly after 3% of last results of 2-3 cells, 7% of 4-8, 10% of 9-20, 22% of larger ones)
SMALL = 12            # a whole number up to this is weak evidence when reproduced (many queries return it)
_HEAD = re.compile(r"^\s*(select|with)\b", re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z']{2,}|\d+(?:\.\d+)?")
_NUM = re.compile(r"^-?\d+(?:\.\d+)?$")
_STOP = set("the and for are was were with that this from have has had not you your may will can any all its into "
            "what which how many much whose who does did each per than then them they their there been being use "
            "used using when where must should query queries question answer result results value values".split())


# ------------------------------------------------------------------------------------------------ values
def _f(x: str) -> float | None:
    s = str(x).strip().strip("'\"").replace(",", "")
    if s.endswith("%"):
        s = s[:-1]
    if s.startswith("$"):
        s = s[1:]
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def agrees(got: Any, want: Any) -> bool:
    """``got`` (a cell of a result) IS the value ``want`` (as stated / accepted): the same text, or the same number
    to the precision ``want`` is written in (a whole number must be matched exactly)."""
    sg, sw = str(got).strip().strip("'\""), str(want).strip().strip("'\"")
    if not sg or sg == "NULL":
        return False
    if sg.lower() == sw.lower():
        return True
    fg, fw = _f(sg), _f(sw)
    if fg is None or fw is None:
        return False
    dec = len(sw.replace(",", "").rstrip("%").partition(".")[2])
    return abs(fg - fw) <= 0.5 * 10 ** (-dec) * 1.02 + 1e-9 * abs(fw)


def same(a: Any, b: Any) -> bool:
    """The same text, or the same number (written differently)."""
    sa, sb = str(a).strip().strip("'\""), str(b).strip().strip("'\"")
    if sa.lower() == sb.lower():
        return True
    fa, fb = _f(sa), _f(sb)
    return fa is not None and fb is not None and abs(fa - fb) <= 1e-9 * max(1.0, abs(fb))


def weak(want: Any) -> bool:
    f = _f(str(want))
    return f is not None and f == int(f) and abs(f) <= SMALL


def scalar_of(obs: str) -> str | None:
    """The single cell of a rendered result (None when the result is not exactly one row and one column)."""
    tb = parse_table(obs, max_rows=3)
    if tb is None or len(tb[0]) != 1 or len(tb[1]) != 1:
        return None
    return tb[1][0][0]


def own_solution(sql: str, obs: str, value: str) -> tuple[str, bool] | None:
    """The query that returns exactly ``value``, from a confirmed request's own final query and the result it was
    shown: the query itself when its result is that one cell; else the cell of the result that holds the value,
    selected by column and row (``derived``). None when the value does not stand in the result."""
    tb = parse_table(obs)
    if tb is None or not tb[1] or not sql:
        return None
    cols, rows = tb
    if len(cols) == 1 and len(rows) == 1:
        return (sql, False) if agrees(rows[0][0], value) else None
    if len(set(cols)) != len(cols) or len(rows) >= 50:
        return None
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if agrees(cell, value) and '"' not in cols[c] and cols[c]:
                return f'SELECT "{cols[c]}" FROM ({sql}) LIMIT 1' + (f" OFFSET {r}" if r else ""), True
    return None


def cells_of(obs: str) -> tuple[int, int, list[str]]:
    tb = parse_table(obs)
    if tb is None:
        return 0, 0, []
    return len(tb[1]), len(tb[0]), [c for r in tb[1] for c in r]


# ------------------------------------------------------------------------------------------------ requests
def question_of(request: str, others: list[str]) -> str:
    """What THIS request asks: its substantial lines that no other request contains (requests repeat their frame)."""
    seen: set[str] = set()
    for o in others:
        seen |= {ln.strip() for ln in str(o).splitlines()}
    lines = [ln.strip() for ln in str(request).splitlines() if len(ln.strip()) >= 25]
    own = [ln for ln in lines if ln not in seen]
    if not own or not others:
        own = lines[:1]
    return " ".join(" ".join(own).split())[:700]


def words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(str(text)) if w.lower() not in _STOP}


def rank(question: str, tests: list[dict[str, Any]], corpus: list[dict[str, Any]] | None = None) -> list[tuple[float, dict[str, Any]]]:
    """Tests ordered by similarity of what they asked to ``question`` (idf-weighted shared words, cosine)."""
    corpus = corpus or tests
    df: dict[str, int] = {}
    for t in corpus:
        for w in words(t["q"]):
            df[w] = df.get(w, 0) + 1
    n = len(corpus) + 1

    def idf(w: str) -> float:
        return math.log((n + 1) / (df.get(w, 0) + 1)) + 0.1
    qw = words(question)
    qn = math.sqrt(sum(idf(w) ** 2 for w in qw)) or 1.0
    out = []
    for t in tests:
        tw = words(t["q"])
        tn = math.sqrt(sum(idf(w) ** 2 for w in tw)) or 1.0
        out.append((sum(idf(w) ** 2 for w in qw & tw) / (qn * tn), t))
    out.sort(key=lambda x: (-x[0], -x[1]["t"]))
    return out


# ------------------------------------------------------------------------------------------------ candidates
def clean_sql(sql: Any) -> str:
    return str(sql or "").strip().rstrip(";").strip()


def lint(sql: str, value: str, question: str, schema: dict[str, dict[str, str]] | None = None) -> str:
    """Why a candidate is refused without being run ("" = it may be run). A candidate must COMPUTE the value from
    the data: it reads an entity, and it does not contain the value it is to reproduce."""
    s = clean_sql(sql)
    if not _HEAD.match(s):
        return "not a single SELECT / WITH query"
    toks = sql_tokens(s)
    if any(t == ";" for _, t in toks):
        return "more than one statement"
    low = [t.lower() for k, t in toks if k == "id"]
    if "from" not in low:
        return "the query reads no entity"
    if len(s) > 2400:
        return "the query is too long"
    fw = _f(value)
    qnums = {_f(x) for x in re.findall(r"\d+(?:\.\d+)?", question)}
    for k, t in toks:
        if k != "id" and _NUM.match(t) and fw is not None and not weak(value):
            if _f(t) == fw and fw not in qnums:
                return "the query contains the value it is to reproduce"
        if t[:1] == "'" and fw is None and t.strip("'").strip().lower() == str(value).strip().lower() \
                and str(value).strip().lower() not in question.lower():
            return "the query contains the value it is to reproduce"
    if schema:
        ents = {e.lower() for e in schema}
        own = {toks[i][1].lower() for i in range(len(toks) - 2)
               if toks[i][0] == "id" and toks[i + 1][1].lower() == "as" and toks[i + 2][1] == "("}
        for i in range(len(toks) - 1):
            if toks[i][1].lower() in ("from", "join") and toks[i + 1][0] == "id":
                name = toks[i + 1][1].lower()
                if name not in ents and name not in own and name != "select":
                    return f"no such entity: {toks[i + 1][1]}"
    return ""


def batch_sql(items: list[tuple[str, str]]) -> str:
    """ONE query that runs every (id, query) and returns per id the first value and the number of rows. A query
    that returns more than one column makes the batch fail with an error that names its id."""
    ctes = ", ".join(f"{i}(v) AS ({clean_sql(q)})" for i, q in items)
    body = " UNION ALL ".join(f"SELECT '{i}' AS k, (SELECT COUNT(*) FROM {i}) AS n, "
                              f"coalesce((SELECT CAST(v AS TEXT) FROM {i} LIMIT 1), 'NULL') AS v" for i, _ in items)
    return f"WITH {ctes} {body}"


def read_batch(obs: str, ids: list[str]) -> tuple[dict[str, tuple[int, str]], str]:
    """id -> (rows, first value) from the result of ``batch_sql``; or the error."""
    if re.search(r"\bERROR\b", str(obs)[:400]) or "(no results)" in str(obs)[:400]:
        return {}, " ".join(str(obs).split())[-300:]
    out: dict[str, tuple[int, str]] = {}
    for ln in str(obs).splitlines():
        parts = [p.strip() for p in ln.split(" | ", 2)]
        if len(parts) == 3 and parts[0] in ids:
            try:
                out[parts[0]] = (int(parts[1]), parts[2])
            except ValueError:
                continue
    return out, ("" if out else "the probe returned nothing readable")


def culprits(err: str, items: list[tuple[str, str]]) -> list[str]:
    """The ids a batch error points at: the id it names, else the queries that contain the identifier it names."""
    low = err.lower()
    named = [i for i, _ in items if re.search(r"(?<![a-z0-9_])" + re.escape(i.lower()) + r"(?![a-z0-9_])", low)]
    if named:
        return named
    m = re.search(r"no such (?:table|column|function):\s*([\w.]+)", err)
    if m:
        ident = m.group(1).split(".")[-1].lower()
        return [i for i, q in items if ident in sql_idents(q)]
    return []


def verdict_of(rows: int, value: str, want: str) -> tuple[bool, str]:
    """(reproduces, what to tell the solver)."""
    if rows == 1 and agrees(value, want):
        return True, f"returned {value}: reproduces the value"
    if rows != 1:
        return False, f"returned {rows} rows (first value {value}); it must return exactly one row"
    hint = ""
    a, b = _f(value), _f(want)
    if a is not None and b not in (None, 0.0) and a != 0:
        r = a / b
        p = round(math.log10(abs(r))) if r > 0 else None
        if p and abs(r / 10 ** p - 1) < 0.02:
            hint = f" -- off by a factor of 10^{p}: a unit / scale"
        elif 0.5 < r < 2:
            hint = f" -- {abs(r - 1):.1%} {'too high' if r > 1 else 'too low'}: rows wrongly included or excluded, or a neighbouring definition"
    return False, f"returned {value}, the correct value is {want}{hint}"


# ------------------------------------------------------------------------------------------------ solver
SOLVER = """You keep the VERIFIED SOLUTION ARCHIVE of an agent that answers requests about ONE persistent data environment
through query actions. Every past request is a test with a known correct value. For each OPEN TEST below, write a
query whose result IS that value: exactly one row and one column, already in the form the request asks for (rounded
as asked). The system runs your queries in the live environment, compares, and shows you what each one returned;
only a query that reproduces the value enters the archive, where it serves as a worked example for later requests.

How to work:
- The agent's own final query did NOT give the correct value. Name the alternative readings and test them: a
  look-alike field or entity; the unit or scale of a value (the same quantity may be stored differently in
  look-alike entities); how dates, times and flags are encoded; missing, zero, negative, placeholder or duplicate
  entries that the request's meaning excludes; the exact definition of a term (which field means it); inclusive or
  exclusive boundaries; what is counted (rows or distinct things); the rounding.
- Use the evidence: the results the agent saw; the distance between a returned value and the correct one (a power of
  ten is a unit; a few percent is a filter or a definition; a count that is a little off is duplicates or missing
  entries); what earlier attempts returned; and the VERIFIED SOLUTIONS, whose conventions are known to be right in
  this environment -- reuse them.
- The query must COMPUTE the value from the data by the meaning of the request. Never write the correct value, or a
  constant chosen to hit it, into the query; such a query is refused or, worse, teaches something false.
- Give up to {cands} candidates per test that differ in their READING (not in layout), the most likely first. Each
  one complete and self-contained (one SELECT, CTEs allowed), with one output column.
- A CARRIED test was solved before the environment changed; its old query no longer works or no longer gives its
  value. Rewrite it for the current STRUCTURE so that it gives the same value (names may have changed, and so may
  units, scales and encodings).

Reply with ONE JSON object and nothing else:
{{"candidates": [{{"test": <id>, "reading": "<what this candidate assumes, a few words>", "sql": "<query>"}}, ...]}}"""


def schema_text(schema: dict[str, dict[str, str]]) -> str:
    return "\n".join(f"- {e}({', '.join(f'{c} {t}'.strip() for c, t in f.items())})" for e, f in sorted(schema.items()))


def _steps_text(steps: list[dict[str, Any]], rows: int = 8, chars: int = 900) -> str:
    out = []
    for s in steps:
        act = s.get("action") or {}
        text = max((str(v) for v in act.values()), key=len, default="")
        obs = "\n".join(str(s.get("obs", "")).splitlines()[:rows + 4])[:chars]
        out.append(f"  action: {' '.join(text.split())[:1200]}\n  result: " + obs.replace("\n", "\n    "))
    return "\n".join(out)


def test_text(t: dict[str, Any]) -> str:
    head = f"TEST {t['id']}{' (CARRIED from before the change)' if t.get('carried') else ''}\nrequest: {t['q']}\ncorrect value: {t['value']}"
    if t.get("carried"):
        head += f"\nquery that gave this value before the change: {t.get('old_sql', '')}\nnow: {t.get('broke', '')}"
    elif t.get("steps"):
        head += f"\nwhat the agent did (its final result {t.get('answer', '')!r} was rejected):\n{_steps_text(t['steps'])}"
    if t.get("tries"):
        head += "\nyour earlier candidates:\n" + "\n".join(f"  - {x['sql']}\n    -> {x['got']}" for x in t["tries"][-6:])
    return head


def example_text(t: dict[str, Any]) -> str:
    tag = "re-derived after the change; value confirmed before it" if t.get("carried") else (
        "the agent's own query, confirmed" if t.get("source") == "accepted" else "found by the system; reproduces the stated value")
    return f"- request: {t['q']}\n  query: {t['sql']}\n  value: {t['value']}   ({tag})"


def solver_material(structure: str, examples: list[dict[str, Any]], tests: list[dict[str, Any]]) -> str:
    parts = []
    if structure:
        parts.append("STRUCTURE (current):\n" + structure)
    if examples:
        parts.append("VERIFIED SOLUTIONS (each query returns exactly its value in the current environment):\n"
                     + "\n".join(example_text(e) for e in examples))
    parts.append("OPEN TESTS:\n\n" + "\n\n".join(test_text(t) for t in tests))
    return "\n\n".join(parts)


def parse_candidates(text: str, ids: set[int]) -> dict[int, list[dict[str, str]]]:
    from swm.llm import extract_json
    try:
        obj = extract_json(text)
    except Exception:  # noqa: BLE001
        return {}
    out: dict[int, list[dict[str, str]]] = {}
    for c in (obj.get("candidates") if isinstance(obj, dict) else None) or []:
        try:
            i = int(c.get("test"))
        except (TypeError, ValueError, AttributeError):
            continue
        sql = clean_sql(c.get("sql"))
        if i in ids and sql and len(out.get(i, [])) < CANDS and sql not in [x["sql"] for x in out.get(i, [])]:
            out.setdefault(i, []).append({"sql": sql, "reading": " ".join(str(c.get("reading", "")).split())[:120]})
    return out


def solve_call(llm: Any, structure: str, examples: list[dict[str, Any]], tests: list[dict[str, Any]],
               max_tokens: int = 6000) -> tuple[dict[int, list[dict[str, str]]], Any]:
    msgs = [{"role": "system", "content": SOLVER.format(cands=CANDS)},
            {"role": "user", "content": solver_material(structure, examples, tests)}]
    res = llm.chat(msgs, purpose="solve", max_tokens=max_tokens, json_mode=True, meta={"tests": [t["id"] for t in tests]})
    return parse_candidates(res.text, {t["id"] for t in tests}), res.usage


# ------------------------------------------------------------------------------------------------ the archive (live)
EXECUTOR_RULE = """- WORKED EXAMPLES (with the request, when present) are earlier requests of this environment with a query that the
  system VERIFIED: run here, it returned exactly the confirmed value. They are the most reliable thing you are
  shown. Where an example reads the same entities or fields as this request needs, read them the SAME way (the same
  field among look-alikes, the same unit conversion, the same decoding, the same exclusions) and build your query
  by editing the closest example. An example marked "re-derived" reproduces a value from before a change.
- Make the query that produces the final result return EXACTLY the result: one row, one column, computed and
  rounded in the query as the request asks; the system then submits that cell and the query becomes a worked
  example. Do the whole computation in ONE such query whenever the examples and MEMORY already tell you how to read
  the data. Do not add a query only for this when a small result already shows the value unambiguously; but never
  read a final result off a listing of many rows or values: there, one more query that returns only the result is
  worth its cost.
"""
SCALAR_HOLD = ("Not submitted yet: your last query returned {shape}, and the final result must be read off by the "
               "system, not by eye. Send ONE query that returns exactly the result -- one row, one column, computed "
               "and rounded as the request asks -- and then the final result. (If the result cannot be the output of "
               "one query, send the same final result again.)")
DIFF_HOLD = ("Not submitted yet: your last query returned the single value {cell}, but your final result is {ans}. "
             "The final result must be exactly what your last query returns. If {cell} is the result, send it; "
             "otherwise send the ONE query that returns the result, then the final result.")
DUP_NOTE = ("NOTE: this request reads the same as an earlier one of the current stage of this environment (worked "
            "example 1), whose value {cell} was confirmed in this stage. If the two requests really ask the same "
            "thing, give {cell} as the final result without further actions.")


def empty_state() -> dict[str, Any]:
    return {"tests": [], "stage": 0, "schema": {}, "schema_stage": -1, "pending": [], "recheck": [], "log": [],
            "n": {"probes": 0, "probe_errors": 0, "solver_calls": 0, "schema_probes": 0, "recheck_probes": 0,
                  "solve_probes": 0, "dup_probes": 0}}


class Archive:
    """The live archive over ``stores.state['archive']``. The adapter (``system.py``) feeds it graded requests and
    probe results; it decides which probe comes next, what the solver is asked and what the executor is shown."""

    def __init__(self, stores: Any) -> None:
        self.stores = stores
        self.s = stores.state.setdefault("archive", empty_state())

    # -- suite
    def tests(self, status: str | None = None, stage: int | None = None) -> list[dict[str, Any]]:
        return [t for t in self.s["tests"] if (status is None or t["status"] == status) and (stage is None or t["stage"] == stage)]

    def solved_now(self) -> list[dict[str, Any]]:
        """Solved tests whose query is verified in the CURRENT stage."""
        return [t for t in self.s["tests"] if t["status"] == "solved" and t.get("vstage") == self.s["stage"]]

    def add(self, t: int, question: str, steps: list[dict[str, Any]], answer: str, verdict: bool | None, feedback: str,
            dts: list[float] | None = None) -> dict[str, Any] | None:
        """A graded request becomes a test."""
        if verdict is None:
            return None
        value = answer if verdict else stated_value(feedback)
        if not value:
            return None
        ok = [s for s in steps if _HEAD.match(max((str(v) for v in s["action"].values()), key=len, default=""))
              and not re.search(r"\bERROR\b", str(s.get("obs", ""))[:300])]
        last = ok[-1] if ok else None
        sql = clean_sql(max((str(v) for v in last["action"].values()), key=len)) if last else ""
        test = {"id": t, "t": t, "stage": self.s["stage"], "q": question, "value": str(value).strip(),
                "source": "accepted" if verdict else "stated", "status": "open", "sql": None, "tries": [], "rounds": 0,
                "answer": str(answer)[:80], "dt": float(last.get("dt", 0.5)) if last else 0.5}
        if verdict:
            own = own_solution(sql, last.get("obs", ""), value) if last else None
            if own is not None:
                test.update(status="solved", sql=own[0], vstage=self.s["stage"], scalar=not own[1], derived=own[1])
            else:   # confirmed, but its final query does not return exactly the value: kept as a test, shown to nobody
                test.update(status="closed", why="confirmed without a query that returns exactly the value", exec_sql=sql)
        else:
            test["steps"] = [{"action": s["action"], "obs": str(s.get("obs", ""))[:1500]} for s in ok[-4:]]
            test["exec_sql"] = sql
        self.s["tests"].append(test)
        return test

    # -- change
    def on_change(self) -> None:
        self.s["stage"] += 1
        self.s["pending"] = []
        for t in self.s["tests"]:
            if t["status"] == "open":
                t.update(status="closed", why="open when the environment changed")
        self.s["recheck"] = [t["id"] for t in self.s["tests"] if t["status"] == "solved"]

    def _by_id(self, i: int) -> dict[str, Any]:
        return next(t for t in self.s["tests"] if t["id"] == i)

    def _carry(self, t: dict[str, Any], why: str) -> None:
        n_carried = sum(1 for x in self.s["tests"] if x.get("carried") and x["stage_carried"] == self.s["stage"])
        t.update(old_sql=t["sql"], sql=None, broke=why[:200], tries=[], rounds=0)
        if n_carried < CARRY_MAX:
            t.update(status="open", carried=True, stage_carried=self.s["stage"])
        else:
            t.update(status="closed", why="broken by the change; not re-derived (limit)")

    # -- probes
    def next_probe(self, done: list[str]) -> dict[str, Any] | None:
        """The next probe action of this request (None = none), given the kinds already issued in it: the structure
        after a change; re-runs of verified queries after a change (two batches per request); one batch of pending
        candidates."""
        s = self.s
        if s["schema_stage"] < s["stage"]:               # once per stage: the structure, read by the system
            if "schema" in done:
                return None
            s["n"]["schema_probes"] += 1
            return {"kind": "schema", "sql": SCHEMA_SQL}
        if s["recheck"] and done.count("recheck") < 2:
            items, budget = [], BATCH_S
            for i in list(s["recheck"]):
                t = self._by_id(i)
                dt = max(0.05, t.get("dt", 0.5))
                if len(items) >= BATCH_MAX or (items and budget - dt < 0):
                    break
                budget -= dt
                items.append((f"a{i}", t["sql"]))
            s["n"]["recheck_probes"] += 1
            return {"kind": "recheck", "sql": batch_sql(items), "items": items}
        # candidates of a first round start a probe; those of later rounds ride along with the next one (no probe of
        # their own: offline, later rounds solve a third as many tests per probe as the first)
        if "solve" not in done and not s["recheck"] and any(p.get("round", 1) <= FIRST_ROUNDS for p in s["pending"]):
            items, budget = [], BATCH_S
            for p in sorted(s["pending"], key=lambda p: p.get("round", 1)):
                dt = max(0.05, self._by_id(p["test"]).get("dt", 0.5))
                if len(items) >= BATCH_MAX or (items and budget - dt < 0):
                    break
                budget -= dt
                items.append((p["id"], p["sql"]))
            s["n"]["solve_probes"] += 1
            return {"kind": "solve", "sql": batch_sql(items), "items": items}
        return None

    def after_schema(self) -> None:
        """Verified queries that name an identifier the current structure no longer has are broken without a run."""
        s = self.s
        known = {e.lower() for e in s["schema"]} | {c.lower() for f in s["schema"].values() for c in f}
        old = {x.lower() for x in s.get("schema_before", [])}
        gone = old - known
        for i in list(s["recheck"]):
            t = self._by_id(i)
            hit = sorted(gone & sql_idents(t["sql"]))
            if hit:
                s["recheck"].remove(i)
                self._carry(t, "it names what no longer exists: " + ", ".join(hit[:6]))

    def probe_result(self, tok: dict[str, Any], obs: str) -> str:
        s = self.s
        s["n"]["probes"] += 1
        if tok["kind"] == "schema":
            sch = parse_schema(obs)
            if sch:
                s["schema_before"] = sorted({e for e in s["schema"]} | {c for f in s["schema"].values() for c in f})
                s["schema"], s["schema_stage"] = sch, s["stage"]
                self.after_schema()
                return f"structure read: {len(sch)} entities"
            return "the structure could not be read"
        items = tok["items"]
        ids = [i for i, _ in items]
        vals, err = read_batch(obs, ids)
        if err:
            s["n"]["probe_errors"] += 1
            if "timeout" in err.lower() and len(items) > 1:
                for i in ids:                     # too much for one action: the same queries again, in smaller batches
                    tid = int(i[1:]) if tok["kind"] == "recheck" else next((p["test"] for p in s["pending"] if p["id"] == i), None)
                    if tid is not None:
                        self._by_id(tid)["dt"] = max(1.0, 2 * self._by_id(tid).get("dt", 0.5))
                return "probe timed out; split"
            bad = culprits(err, items) or ids[:1]  # an error that names nothing: the first goes, the rest is run again
            for i in bad:
                self._settle(tok["kind"], i, None, " ".join(err.split())[-220:])
            return f"probe failed for {len(bad)} of {len(items)}"
        for i in ids:
            self._settle(tok["kind"], i, vals.get(i), "")
        return f"{tok['kind']}: {len(ids)} run"

    def _settle(self, kind: str, pid: str, val: tuple[int, str] | None, err: str) -> None:
        s = self.s
        if kind == "recheck":
            i = int(pid[1:])
            if i in s["recheck"]:
                s["recheck"].remove(i)
            t = self._by_id(i)
            if val is not None and val[0] == 1 and agrees(val[1], t["value"]):
                t["vstage"] = s["stage"]            # still reproduces its value: confirmed after the change
                t["survived"] = True
            else:
                self._carry(t, err or f"it now returns {val[1] if val else 'nothing'} ({val[0] if val else 0} rows)")
            return
        p = next((x for x in s["pending"] if x["id"] == pid), None)
        if p is None:
            return
        s["pending"].remove(p)
        t = self._by_id(p["test"])
        if t["status"] != "open":
            return
        if val is None:
            got, ok = "ERROR: " + (err or "no result"), False
        else:
            ok, got = verdict_of(val[0], val[1], t["value"])
        t["tries"].append({"sql": p["sql"], "got": got, "reading": p.get("reading", "")})
        if ok:
            t.update(status="solved", sql=p["sql"], vstage=s["stage"], scalar=True, weak=weak(t["value"]), reading=p.get("reading", ""))
            t.pop("steps", None)
            s["pending"] = [x for x in s["pending"] if x["test"] != t["id"]]
        elif t["rounds"] >= ROUNDS and not any(x["test"] == t["id"] for x in s["pending"]):
            t.update(status="closed", why="no candidate reproduced the value")
            t.pop("steps", None)

    # -- solver
    def to_solve(self) -> list[dict[str, Any]]:
        s = self.s
        waiting = {p["test"] for p in s["pending"]}
        if s["stage"] > 0 and (s["schema_stage"] < s["stage"] or s["recheck"]):
            return []                                    # the change is not settled yet
        return [t for t in s["tests"] if t["status"] == "open" and t["id"] not in waiting and t["rounds"] < ROUNDS][:OPEN_MAX]

    def structure(self) -> str:
        if self.s["schema"] and self.s["schema_stage"] == self.s["stage"]:
            return schema_text(self.s["schema"])
        m = self.stores.state.get("map", {})
        return "\n".join(f"- {k}: {e.get('text', '')}" for k, e in m.items() if not e.get("stale"))[:6000]

    def solve(self, llm: Any) -> list[Any]:
        """One solver call for the open tests without pending candidates; its candidates wait for the next probe."""
        todo = self.to_solve()
        if not todo:
            return []
        solved = self.solved_now()
        ex: list[dict[str, Any]] = []
        for t in todo:
            for _, e in rank(t["q"], solved, self.s["tests"])[:3]:
                if e not in ex:
                    ex.append(e)
        try:
            cands, usage = solve_call(llm, self.structure(), ex[:8], todo)
        except Exception as e:  # noqa: BLE001 -- the archive is optional: the run goes on
            self.s["log"].append(f"solver error: {type(e).__name__}")
            if type(e).__name__ == "BudgetExceeded":
                raise
            return []
        self.s["n"]["solver_calls"] += 1
        sch = self.s["schema"] if self.s["schema_stage"] == self.s["stage"] else None
        for t in todo:
            t["rounds"] += 1
            for k, c in enumerate(cands.get(t["id"], [])):
                why = lint(c["sql"], t["value"], t["q"], sch)
                if c["sql"] in [x["sql"] for x in t["tries"]]:
                    continue
                if why:
                    t["tries"].append({"sql": c["sql"], "got": "REFUSED: " + why, "reading": c["reading"]})
                    continue
                self.s["pending"].append({"id": f"c{t['id']}r{t['rounds']}k{k}", "test": t["id"], "round": t["rounds"], **c})
            if t["rounds"] >= ROUNDS and not any(x["test"] == t["id"] for x in self.s["pending"]):
                t.update(status="closed", why="no candidate reproduced the value")
        return [usage]

    # -- use
    def examples(self, question: str, k: int = EX_K) -> list[tuple[float, dict[str, Any]]]:
        return rank(question, self.solved_now(), self.s["tests"])[:k]

    def render_examples(self, question: str, k: int = EX_K) -> tuple[str, list[int]]:
        ex = [(sc, t) for sc, t in self.examples(question, k) if sc > 0.02]
        if not ex:
            return "", []
        return ("WORKED EXAMPLES (earlier requests of this environment, most similar first; each query was run by "
                "the system here and returned exactly the confirmed value):\n" + "\n".join(example_text(t) for _, t in ex)), [t["id"] for _, t in ex]

    def duplicate(self, question: str) -> dict[str, Any] | None:
        """A solved test of the current stage, with a value confirmed in it, that asks the same thing in the same
        words (numbers included)."""
        qw = words(question)
        for sc, t in self.examples(question, 1):
            tw = words(t["q"])
            if sc >= 0.9 and len(qw ^ tw) <= 1 and not t.get("carried") and not t.get("weak") \
                    and re.findall(r"\d+(?:\.\d+)?", question) == re.findall(r"\d+(?:\.\d+)?", t["q"]):
                return t
        return None

    def export(self) -> dict[str, Any]:
        ts = self.s["tests"]
        by = lambda f: sum(1 for t in ts if f(t))  # noqa: E731
        return {"tests": len(ts), "accepted": by(lambda t: t["source"] == "accepted"), "stated": by(lambda t: t["source"] == "stated"),
                "solved_own_query": by(lambda t: t["status"] == "solved" and t["source"] == "accepted" and not t.get("carried")),
                "solved_own_query_derived": by(lambda t: t["status"] == "solved" and t.get("derived") and not t.get("carried")),
                "confirmed_not_scalar": by(lambda t: t["source"] == "accepted" and t["status"] == "closed" and "exactly" in t.get("why", "")),
                "solved_by_solver": by(lambda t: t["status"] == "solved" and t["source"] == "stated" and not t.get("carried")),
                "solved_by_solver_weak": by(lambda t: t["status"] == "solved" and t["source"] == "stated" and t.get("weak") and not t.get("carried")),
                "unsolved_stated": by(lambda t: t["source"] == "stated" and t["status"] != "solved" and not t.get("carried")),
                "survived_change": by(lambda t: t.get("survived")), "carried": by(lambda t: t.get("carried")),
                "carried_resolved": by(lambda t: t.get("carried") and t["status"] == "solved"),
                "rounds_used": sum(t["rounds"] for t in ts), "candidates_run": sum(len(t["tries"]) for t in ts),
                "counts": dict(self.s["n"]), "log": self.s["log"][-20:]}


__all__ = ["Archive", "agrees", "batch_sql", "culprits", "lint", "question_of", "rank", "read_batch", "scalar_of",
           "solve_call", "verdict_of", "weak"]
