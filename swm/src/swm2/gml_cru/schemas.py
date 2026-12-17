"""Mechanism schemas: abstract, executable, re-fittable descriptions of causal mechanisms, their admission test,
their grounding on a new world, and consolidation from a finished training world.

A schema has the same interface as a predictive model (``fit(history) -> params | None``,
``predict(history, settings, params) -> {target: float}``) and is written in ROLES: ``fit`` binds the roles (which
lever / gauge plays which role) and fits the parameters (lags, thresholds, gains, rates) on the data it is given, so
one schema can apply to worlds with other names, other numbers of levers and gauges, other parameters.

Admission (sandbox only, no model call): scored PROSPECTIVELY like a model on the last ``1 - FRAC`` of a world's
ticks -- before each tick it is fitted on all earlier ticks and predicts that tick -- its error ratio vs persistence
must be < ``ADMIT`` on the world it was abstracted from AND on a sibling world of the same family it has never seen
(leave-one-world-out). (Amendment 2: version 1 fitted once on the first 60% and required <= 0.95; nothing passed.)

Grounding (before every model call of an episode, data so far only): the same prospective scoring on the last third
of the ticks so far; rank by error ratio vs persistence. Evidence and a transfer record are kept per schema; a K-checkpoint
(``Library.upto(K)``) holds only what existed, and only the evidence gathered, after the first K training worlds.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import metrics as M
from . import prompts as PR
from .sandbox import first_error, run_job

FRAC = 0.6
ADMIT = 1.0             # strictly better than persistence
MAX_FAIL = 0.5          # a schema whose predictions fail on more than this share of ticks is not admitted
CONSOLIDATE_ATTEMPTS = 3


@dataclass
class Schema:
    id: str
    name: str
    roles: str
    code: str
    origin: str                      # world id it was abstracted from (bookkeeping; never shown to the agent)
    added_after: int                 # exists from the K-checkpoint K = added_after on
    evidence: dict = field(default_factory=dict)
    transfers: list = field(default_factory=list)    # [{"world_index": k, "ratio": r}] grounding on later worlds


class Library:
    def __init__(self, kind: str, schemas: list[Schema] | None = None, log: list[dict] | None = None):
        self.kind = kind
        self.schemas: list[Schema] = list(schemas or [])
        self.log: list[dict] = list(log or [])

    def __len__(self) -> int:
        return len(self.schemas)

    def next_id(self) -> str:
        return f"M{len(self.schemas) + 1:02d}"

    def upto(self, k: int) -> "Library":
        out = []
        for s in self.schemas:
            if s.added_after <= k:
                c = Schema(**{**asdict(s), "transfers": [t for t in s.transfers if t["world_index"] <= k]})
                out.append(c)
        return Library(self.kind, out)

    def entries(self) -> list[tuple[str, str]]:
        return [(s.id, s.code) for s in self.schemas]

    def get(self, sid: str) -> Schema:
        return next(s for s in self.schemas if s.id == sid)

    def to_dict(self) -> dict:
        return {"format": "gml_cru.library/1", "kind": self.kind, "schemas": [asdict(s) for s in self.schemas],
                "log": self.log}

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1))
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path) -> "Library":
        d = json.loads(Path(path).read_text())
        return cls(d["kind"], [Schema(**s) for s in d["schemas"]], d.get("log", []))


def evidence_text(s: Schema) -> str:
    ev = s.evidence
    t = f"verified on its origin facility (ratio {ev.get('origin_ratio', float('nan')):.2f}) and an unseen " \
        f"facility of the same kind ({ev.get('sibling_ratio', float('nan')):.2f})"
    rs = [x["ratio"] for x in s.transfers if x.get("ratio") is not None]
    if rs:
        t += f"; grounded on {len(rs)} later facilities, mean ratio {sum(rs) / len(rs):.2f}"
    return t


# ====================================================================== prospective scoring of one program
def prospective(code: str, spec: dict, hist: list[dict], start: int,
                library: list[tuple[str, str]] | None = None) -> dict:
    """Ticks start..n-1, each predicted after fitting on all earlier ticks. Scales: std over ``hist`` (public)."""
    n = len(hist)
    res = run_job([code], spec, {"main": hist}, [{"op": "preq", "hist": "main", "from": start, "to": n}], library)[0]
    return _score(res, spec, hist, start)


def _score(res: dict, spec: dict, hist: list[dict], fit_n: int) -> dict:
    n = len(hist)
    if res.get("load") or not res.get("ops"):
        return {"ok": False, "error": res.get("load") or "no result", "ratio": None, "fail_share": 1.0}
    op = res["ops"][0]
    sc = M.scales(hist, spec["targets"])
    ticks = list(range(fit_n, n))
    m, b, r = M.heldout_ratio(op, hist, ticks, sc)
    fails = sum(1 for x in op if "err" in x)
    return {"ok": True, "model": m, "persist": b, "ratio": r, "fail_share": fails / max(1, len(op)),
            "error": first_error(res)}


def verify(code: str, worlds: list[tuple[str, dict, list[dict]]], frac: float = FRAC, thr: float = ADMIT) -> dict:
    """``worlds``: [(label, spec, history)] -- origin first, then the unseen sibling(s). Admitted iff every world
    gives a prospective ratio < thr with at most MAX_FAIL of the predictions failing."""
    out = {"admitted": True, "per_world": {}}
    for label, spec, hist in worlds:
        start = int(len(hist) * frac)
        s = prospective(code, spec, hist, start)
        out["per_world"][label] = {k: s.get(k) for k in ("ratio", "model", "persist", "fail_share", "error")}
        if not s["ok"] or s["ratio"] is None or s["ratio"] >= thr or s["fail_share"] > MAX_FAIL:
            out["admitted"] = False
    return out


def ground(lib: Library, spec: dict, hist: list[dict]) -> dict:
    """Rank every schema of the library on the data so far (agent-side: public data only)."""
    n = len(hist)
    m = max(2, int(math.ceil(2 * n / 3)))
    if not lib.schemas or n - m < 1:
        return {"m": m, "n": n, "ranking": []}
    res = run_job([s.code for s in lib.schemas], spec, {"main": hist},
                  [{"op": "preq", "hist": "main", "from": m, "to": n}])
    rows = []
    for s, r in zip(lib.schemas, res):
        sc = _score(r, spec, hist, m)
        rows.append({"id": s.id, "ratio": sc["ratio"], "fail_share": sc["fail_share"]})
    key = {s.id: i for i, s in enumerate(lib.schemas)}
    rows.sort(key=lambda x: (x["ratio"] if x["ratio"] is not None else math.inf, key[x["id"]]))
    return {"m": m, "n": n, "ranking": rows}


def shown_entries(lib: Library, grounding: dict, top: int) -> list[dict]:
    out = []
    for row in grounding["ranking"][:top]:
        s = lib.get(row["id"])
        out.append({"id": s.id, "name": s.name, "roles": s.roles, "code": s.code, "ratio": row["ratio"],
                    "evidence": evidence_text(s)})
    return out


# ====================================================================== consolidation
_NAME_HINT = re.compile(r"\b[a-z]{2}\d{2}\b")


def hardcoded_names(code: str, spec: dict) -> list[str]:
    """World-specific lever / gauge names written into a schema's code (a schema must bind roles from data)."""
    names = [lv["name"] for lv in spec["levers"]] + list(spec["gauges"])
    return sorted({n for n in names if re.search(rf"['\"]{re.escape(n)}['\"]", code)})


def consolidate(llm: Any, lib: Library, spec: dict, hist: list[dict], program: str, perf: dict, origin: str,
                world_index: int, sibling: tuple[str, dict, list[dict]], *, purpose: str = "consolidate",
                written_at: int | None = None,
                attempts: int = CONSOLIDATE_ATTEMPTS, max_tokens: int = 8000) -> dict:
    """Ask for ONE new schema (at most ``attempts`` calls), verify it, admit it. Returns a record with the calls and
    the admitted schema id (or None)."""
    rec: dict = {"origin": origin, "world_index": world_index, "calls": [], "admitted": None}
    summary = [{"id": s.id, "name": s.name, "roles": s.roles} for s in lib.schemas]
    feedback = None
    for a in range(attempts):
        msgs = [{"role": "system", "content": PR.CONSOLIDATE_SYSTEM},
                {"role": "user", "content": PR.consolidate_user(spec, hist, program, perf, summary, feedback,
                                                                written_at)}]
        res = llm.chat(msgs, purpose=f"{purpose}_{a + 1}", max_tokens=max_tokens)
        call = {"attempt": a + 1, "usd": float(res.usage.cost_usd), "prompt_tokens": int(res.usage.prompt_tokens),
                "completion_tokens": int(res.usage.completion_tokens)}
        rec["calls"].append(call)
        parsed = PR.parse_schema(res.text)
        if parsed is not None:
            call.update({"name": parsed["name"], "roles": parsed["roles"], "code": parsed["code"]})
        if parsed is None:
            call["verdict"] = "no schema program in the reply"
            feedback = "your reply had no ```python block defining fit and predict"
            continue
        bad = hardcoded_names(parsed["code"], spec)
        if bad:
            call["verdict"] = f"hard-coded names {bad}"
            feedback = f"the code hard-codes this facility's names {bad}; bind roles from the data instead"
            continue
        v = verify(parsed["code"], [("origin", spec, hist), sibling])
        call["verify"] = v
        call["name"] = parsed["name"]
        if v["admitted"]:
            s = Schema(lib.next_id(), parsed["name"], parsed["roles"], parsed["code"], origin, world_index,
                       {"origin_ratio": v["per_world"]["origin"]["ratio"],
                        "sibling_ratio": v["per_world"][sibling[0]]["ratio"]})
            lib.schemas.append(s)
            call["verdict"] = "admitted"
            rec["admitted"] = s.id
            break
        pw = v["per_world"]
        feedback = "; ".join(f"on the {k} facility: ratio {x['ratio'] if x['ratio'] is None else round(x['ratio'], 3)}"
                             f" (needs < {ADMIT}), {round(100 * (x['fail_share'] or 0))}% of predictions failed"
                             + (f", first error: {x['error']}" if x.get("error") else "") for k, x in pw.items())
        call["verdict"] = "rejected"
    lib.log.append(rec)
    return rec


def length_matched(lib: Library, n: int, kind: str = "ctrl_matched") -> Library:
    """A library of exactly min(n, available) schemas (PREREG amendment 3): ``lib``'s admitted schemas first, in order,
    then, if short, its best NON-admitted complete proposals from the consolidation log, ranked by the larger of their
    origin and sibling prospective ratios (lowest first); their evidence is kept as measured (``admitted`` False)."""
    chosen = list(lib.schemas[:n])
    if len(chosen) < n:
        props = []
        for entry in lib.log:
            for c in entry.get("calls", []):
                v = c.get("verify")
                if c.get("verdict") != "rejected" or not v or not c.get("code"):
                    continue
                rs = [x.get("ratio") for x in v["per_world"].values()]
                if any(r is None for r in rs):
                    continue
                props.append((max(rs), entry["world_index"], c["attempt"], c, v, entry["origin"]))
        props.sort(key=lambda p: (p[0], p[1], p[2]))
        for _, k, _, c, v, origin in props[:n - len(chosen)]:
            ratios = list(v["per_world"].values())
            chosen.append(Schema(f"M{len(chosen) + 1:02d}", c.get("name") or "schema", c.get("roles") or "",
                                 c["code"], origin, k, {"origin_ratio": ratios[0]["ratio"],
                                                        "sibling_ratio": ratios[-1]["ratio"], "admitted": False}))
    return Library(kind, chosen)


__all__ = ["Schema", "Library", "evidence_text", "prospective", "verify", "ground", "shown_entries", "consolidate",
           "hardcoded_names", "length_matched", "FRAC", "ADMIT"]
