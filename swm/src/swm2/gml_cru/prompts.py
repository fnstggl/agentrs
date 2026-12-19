"""Prompt texts of GML-CRU. Every arm gets the SAME text; an agent with a schema library gets one extra section
(``library_section``) whose framing is identical for the experienced library and the irrelevant-source control."""
from __future__ import annotations

import re

from .sandbox import HELPER_DOC

MODEL_SYSTEM = f"""You are an experimental scientist studying an unfamiliar facility through its public controls. Each tick \
the facility runs at the current lever settings and reports its gauge readings, revenue and cost. A hidden mechanism \
connects levers to gauges and money: effects may be immediate or delayed, linear or not, conditional on other \
quantities, accumulating over time; there is noise and there may be hidden drivers. Lever and gauge names are \
meaningless labels.

Your job: write a PREDICTIVE MODEL as a Python program with exactly this interface:

def fit(history):
    # history: list of past tick records, oldest first. Return params (any Python object) or None.
def predict(history, settings, params):
    # Predict the NEXT tick (the one right after history[-1]), which runs at `settings` ({{lever: value}}).
    # Return {{target: float}} for EVERY target: each gauge name, "revenue" and "cost".

A tick record is {{"t": int, "settings": {{lever: value}}, "readings": {{gauge: value}}, "revenue": float, "cost": float}}; \
"settings" are the lever values in force during that tick.

How the model is scored (prospectively, before each tick is observed): at every tick, params = fit(history so far), \
then predict(history so far, that tick's settings, params). The error of a target is |prediction - actual| / (std of \
that target), averaged over targets. Persistence (predicting the last observed value) is the baseline to beat: lever \
settings are often held for a few ticks, so a good model adds no error when nothing changes and anticipates what a \
change of settings does (at once and in later ticks).

Rules: pure Python only; the only import allowed is `import math` (no numpy). {HELPER_DOC}
fit must finish within 1 second on 40 ticks, predict within 0.1 second. Handle short histories (e.g. fall back to \
persist(history)). No randomness. A call that raises counts as persistence for that tick.

Answer with at most a few sentences of reasoning about the mechanism, then the COMPLETE program in a single \
```python block."""

CONSOLIDATE_SYSTEM = f"""You maintain a library of MECHANISM SCHEMAS: abstract, reusable descriptions of causal mechanisms, \
each an executable program that can be fitted to ANY facility of this kind (other lever and gauge names, other numbers \
of levers and gauges). A schema is not the solution of one facility: it is expressed in ROLES (for example "a lever \
whose effect on a gauge appears only after a delay", "a gate: a lever acts on a gauge only while another quantity is \
above a threshold", "a stock: a gauge accumulates an inflow set by a lever and drains at a rate"), and its fit() \
discovers from the data which levers / gauges play which role and the parameters (lags, thresholds, gains, rates).

Interface (the same as a predictive model, so a schema can be used as one, or inside one):

def fit(history):
    # -> params, or None when the mechanism is not present in this data
def predict(history, settings, params):
    # -> {{target: float}} for every target (use persist(history) for targets the mechanism does not explain;
    #    params may be None: then return persist(history))

A tick record is {{"t": int, "settings": {{lever: value}}, "readings": {{gauge: value}}, "revenue": float, "cost": float}}.

Rules: pure Python, the only import allowed is `import math`. {HELPER_DOC}
NO lever or gauge names and NO numbers specific to one facility in the code: read names from SPEC / LEVERS / GAUGES / \
TARGETS and fit everything else from history. fit must finish within 1 second on 40 ticks, predict within 0.1 second; \
never raise.

Admission test (run by the lab, not by you): on the facility you just studied AND on another facility of the same kind \
that the schema has never seen, it is scored like a model over the last 40% of the ticks -- before each tick it is \
fitted on all earlier ticks and predicts that tick -- and its error must be lower than persistence's (ratio < 1). On a \
new facility, effects that the data do not support make predictions worse than persistence: bind roles and fit \
parameters only where the data show them, and fall back to persistence otherwise.

Answer format (exactly):
NAME: <snake_case name>
ROLES: <one paragraph: the roles, how they are related, and the parameters fit() estimates>
```python
<the complete schema program>
```"""


def fmt(x: float) -> str:
    x = float(x)
    if x == int(x) and abs(x) < 1e7:
        return str(int(x))
    return f"{x:.4g}"


def facility_text(spec: dict) -> str:
    lv = "; ".join(f"{l['name']}: {fmt(l['min'])}..{fmt(l['max'])}, default {fmt(l['default'])}"
                   + (", integer" if l["integer"] else "") for l in spec["levers"])
    return (f"Brief: {spec['brief']}\nLevers ({len(spec['levers'])}): {lv}\n"
            f"Gauges ({len(spec['gauges'])}): {', '.join(spec['gauges'])}\n"
            f"Targets to predict: {', '.join(spec['targets'])}")


def data_table(spec: dict, hist: list[dict]) -> str:
    lev = [l["name"] for l in spec["levers"]]
    gau = list(spec["gauges"])
    head = "t | " + " ".join(lev) + " | " + " ".join(gau) + " | revenue cost"
    rows = [head]
    for r in hist:
        rows.append(f"{r['t']} | " + " ".join(fmt(r["settings"][k]) for k in lev) + " | "
                    + " ".join(fmt(r["readings"][g]) for g in gau) + f" | {fmt(r['revenue'])} {fmt(r['cost'])}")
    return "\n".join(rows)


def perf_text(perf: dict) -> str:
    """Agent-side prospective performance of the current model on the latest block."""
    if not perf:
        return ""
    lines = [f"Prospective performance on ticks {perf['from']}..{perf['to'] - 1} (fitted on all earlier ticks, "
             f"predicted before observing): mean normalised error {perf['model']:.3f} vs persistence "
             f"{perf['persist']:.3f} (ratio {perf['ratio']:.2f}; below 1 beats persistence)."]
    per = ", ".join(f"{k} {a:.2f}/{b:.2f}" for k, (a, b) in perf["per_target"].items())
    lines.append(f"Per target (model/persistence): {per}")
    if perf.get("errors"):
        lines.append(f"{perf['errors']} of {perf['to'] - perf['from']} predictions failed and counted as "
                     f"persistence; first error: {perf['first_error']}")
    return "\n".join(lines)


def library_section(shown: list[dict], n_lib: int, m: int, n: int) -> str:
    """``shown``: [{"id", "name", "roles", "code", "ratio", "evidence"}] (best grounded first)."""
    if not shown:
        return ""
    parts = [f"MECHANISM SCHEMAS FROM YOUR EARLIER EXPERIENCE\nThese are abstract mechanisms you discovered and "
             f"verified on earlier, different facilities (other lever and gauge names). Their roles are bound and "
             f"their parameters re-fitted by their own fit() on whatever history you pass, so they can apply here "
             f"with other levers, gauges, lags, thresholds and gains. Your library holds {n_lib}; the "
             f"{len(shown)} that fit this facility's data best are shown. Each is callable inside your program:\n"
             f"  <ID>_fit(history) -> params or None (None: the mechanism does not fit this data)\n"
             f"  <ID>_predict(history, settings, params) -> {{target: value}}\n"
             f"Grounding on this facility so far (predicting ticks {m}..{n - 1}, each after fitting on all earlier "
             f"ticks): error ratio vs persistence (below 1 beats persistence)."]
    for s in shown:
        r = "did not run" if s.get("ratio") is None else f"{s['ratio']:.2f}"
        parts.append(f"[{s['id']}] {s['name']} -- grounding ratio here: {r}; {s.get('evidence', '')}\n"
                     f"Roles: {s['roles']}\n```python\n{s['code'].rstrip()}\n```")
    parts.append("You may call these schemas (e.g. use one schema's prediction for the targets it explains), compose "
                 "them, adapt their code, or ignore them.")
    return "\n\n".join(parts)


def model_user(spec: dict, hist: list[dict], call: int, n_calls: int, program: str | None, perf: dict | None,
               rejected: str | None, library: str) -> str:
    n = len(hist)
    parts = [f"FACILITY\n{facility_text(spec)}", f"DATA: ticks 0..{n - 1}\n{data_table(spec, hist)}"]
    if program:
        parts.append(f"YOUR CURRENT MODEL\n```python\n{program.rstrip()}\n```\n{perf_text(perf or {})}")
    else:
        parts.append("YOUR CURRENT MODEL: none yet (persistence is used).")
    if rejected:
        parts.append(f"Your previous proposal was rejected and the model above was kept: {rejected}")
    if library:
        parts.append(library)
    parts.append(f"TASK: write an improved predictive model for this facility (modelling round {call} of {n_calls}; "
                 f"more ticks will be observed after this round).")
    return "\n\n".join(parts)


def consolidate_user(spec: dict, hist: list[dict], program: str, perf: dict, lib_summary: list[dict],
                     feedback: str | None = None, written_at: int | None = None) -> str:
    when = "" if written_at is None else f" (written after tick {written_at - 1})"
    parts = [f"You studied a facility for {len(hist)} ticks.\nFACILITY\n{facility_text(spec)}",
             f"DATA\n{data_table(spec, hist)}",
             f"YOUR LATEST VERIFIED PREDICTIVE MODEL OF THIS FACILITY{when}\n```python\n{program.rstrip()}\n```\n"
             f"{perf_text(perf)}"]
    if lib_summary:
        parts.append("YOUR LIBRARY ALREADY HOLDS:\n" + "\n".join(f"[{s['id']}] {s['name']}: {s['roles']}"
                                                                 for s in lib_summary))
    else:
        parts.append("YOUR LIBRARY IS EMPTY.")
    if feedback:
        parts.append(f"Your previous schema for this facility was NOT admitted: {feedback}\nWrite a corrected or "
                     f"different schema.")
    parts.append("TASK: abstract ONE new mechanism schema capturing the most useful mechanism you found in this "
                 "facility (if it is already in your library, a more general or complementary one).")
    return "\n\n".join(parts)


_BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)


def extract_program(text: str) -> str | None:
    """The last fenced code block that defines both fit and predict."""
    for code in reversed(_BLOCK.findall(text or "")):
        if re.search(r"^def fit\(", code, re.M) and re.search(r"^def predict\(", code, re.M):
            return code.strip() + "\n"
    return None


def parse_schema(text: str) -> dict | None:
    code = extract_program(text)
    if code is None:
        return None
    m = re.search(r"NAME:\s*([A-Za-z0-9_\- ]{2,60})", text or "")
    name = re.sub(r"[^a-z0-9_]+", "_", (m.group(1).strip().lower() if m else "schema"))[:40].strip("_") or "schema"
    r = re.search(r"ROLES:\s*(.+?)(?:\n```|\Z)", text or "", re.S)
    roles = " ".join((r.group(1) if r else "").split())[:1200]
    return {"name": name, "roles": roles, "code": code}


__all__ = ["MODEL_SYSTEM", "CONSOLIDATE_SYSTEM", "facility_text", "data_table", "perf_text", "library_section",
           "model_user", "consolidate_user", "extract_program", "parse_schema", "fmt"]
