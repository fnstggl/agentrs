"""The GML-CRU agent: one episode in one facility.

The agent observes a facility tick by tick under the fixed exploration design and maintains a PREDICTIVE MODEL, a
Python program ``fit(history)`` / ``predict(history, settings, params)`` written by the language model. The model is
re-fitted on all data before every tick and predicts that tick before it is observed (prequential). The language model
is called at fixed ticks (``calls``); each call sees the data so far, the current model and its prospective errors on
the latest block, and (experienced agent only) the 3 library schemas that fit the data so far best, callable as
``<ID>_fit`` / ``<ID>_predict``. It returns the next model. Everything else is identical for every arm.

What the agent can read: the public spec (``Facility.spec``) and the public tick records up to now
(``Facility.observed``). It never reads truth(), StepResult.info, the evaluator or the probe trajectory.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from . import metrics as M
from . import prompts as PR
from .llm import is_budget_error
from .sandbox import first_error, run_job
from .schemas import Library, ground, shown_entries

PERSIST = "def fit(history):\n    return None\n\n\ndef predict(history, settings, params):\n    return persist(history)\n"


@dataclass
class EpisodeConfig:
    ticks: int = 36
    calls: tuple[int, ...] = (6, 12, 20, 28)
    show_top: int = 3
    max_tokens: int = 8000


class Facility:
    """The agent's window on a world: the public spec and the ticks observed so far. The trajectory is produced by
    the experimenter under the fixed design (identical for every arm) and revealed one tick at a time."""

    def __init__(self, spec: dict, trajectory: list[dict]):
        self.spec = spec
        self._traj = trajectory
        self.now = 0

    def advance(self, to: int) -> None:
        self.now = max(self.now, min(int(to), len(self._traj)))

    def observed(self) -> list[dict]:
        return [dict(r) for r in self._traj[:self.now]]


@dataclass
class Version:
    start: int            # first tick predicted by this program
    program: str
    call: int             # 0: persistence (before the first call)


@dataclass
class Episode:
    versions: list[Version] = field(default_factory=list)
    preds: dict[int, dict | None] = field(default_factory=dict)      # tick -> prediction (None: failed)
    pred_errors: dict[int, str] = field(default_factory=dict)
    calls: list[dict] = field(default_factory=list)
    stopped: str | None = None

    def program_at(self, tick: int) -> Version:
        return [v for v in self.versions if v.start <= tick][-1]


def _perf(preds: list[dict | None], hist: list[dict], a: int, b: int, spec: dict, errors: list[str]) -> dict:
    """Agent-side prospective performance of the predictions of ticks a..b-1 (scales: std over ``hist``)."""
    sc = M.scales(hist, spec["targets"])
    ticks = list(range(a, b))
    model = M.mean(M.series_errors(preds, hist, ticks, sc))
    base = M.mean(M.persistence_errors(hist, ticks, sc))
    per = M.target_errors(preds, hist, ticks, sc)
    perb = M.target_errors([M.persistence(hist, t, spec["targets"]) for t in ticks], hist, ticks, sc)
    return {"from": a, "to": b, "model": model or 0.0, "persist": base or 0.0,
            "ratio": M.ratio(model, base) or 1.0, "per_target": {k: (per[k], perb[k]) for k in per},
            "errors": len(errors), "first_error": errors[0] if errors else None}


def predict_block(program: str, spec: dict, hist: list[dict], a: int, b: int,
                  library: Library | None) -> tuple[list[dict | None], list[str]]:
    """Prequential predictions of ticks a..b-1 (refit before every tick on the ticks before it)."""
    res = run_job([program], spec, {"main": hist[:b]}, [{"op": "preq", "hist": "main", "from": a, "to": b}],
                  library.entries() if library else None)[0]
    if res.get("load") or not res.get("ops"):
        return [None] * (b - a), [res.get("load") or "no result"] * (b - a)
    preds, errs = [], []
    for r in res["ops"][0]:
        preds.append(r.get("p"))
        if "err" in r:
            errs.append(r["err"])
    return preds, errs


def check_program(program: str, spec: dict, hist: list[dict], library: Library | None) -> str | None:
    """Agent-side acceptance check on the data it has: the program loads and predicts the last few ticks."""
    n = len(hist)
    a = max(1, n - 4)
    res = run_job([program], spec, {"main": hist}, [{"op": "preq", "hist": "main", "from": a, "to": n}],
                  library.entries() if library else None)[0]
    if res.get("load"):
        return res["load"]
    op = res["ops"][0] if res.get("ops") else []
    if not op or all("err" in r for r in op):
        return "every prediction on the last ticks failed: " + (first_error(res) or "no result")
    return None


def run_episode(fac: Facility, llm: Any, library: Library | None, cfg: EpisodeConfig | None = None,
                purpose: str = "model") -> Episode:
    cfg = cfg or EpisodeConfig()
    spec = fac.spec
    ep = Episode(versions=[Version(0, PERSIST, 0)])
    calls = [c for c in cfg.calls if c < cfg.ticks]
    rejected: str | None = None
    prev = 1
    lib = library if library is not None and len(library) else None
    for k, c in enumerate(calls, 1):
        fac.advance(c)
        hist = fac.observed()
        cur = ep.versions[-1]
        preds, errs = predict_block(cur.program, spec, hist, prev, c, lib)
        for t, p in zip(range(prev, c), preds):
            ep.preds[t] = p
        for t, e in zip(range(prev, c), errs):
            ep.pred_errors[t] = e
        perf = _perf(preds, hist, prev, c, spec, errs) if cur.call > 0 else None
        lib_text, grounding = "", None
        if lib is not None:
            grounding = ground(lib, spec, hist)
            shown = shown_entries(lib, grounding, cfg.show_top)
            lib_text = PR.library_section(shown, len(lib), grounding["m"], grounding["n"])
        user = PR.model_user(spec, hist, k, len(calls), cur.program if cur.call > 0 else None, perf, rejected,
                             lib_text)
        rec: dict = {"call": k, "tick": c, "perf_before": None if perf is None else
                     {"ratio": perf["ratio"], "model": perf["model"], "persist": perf["persist"]},
                     "grounding": grounding, "prompt_chars": len(user) + len(PR.MODEL_SYSTEM),
                     "library_chars": len(lib_text)}
        try:
            res = llm.chat([{"role": "system", "content": PR.MODEL_SYSTEM}, {"role": "user", "content": user}],
                           purpose=f"{purpose}_{k}", max_tokens=cfg.max_tokens)
        except Exception as e:                      # noqa: BLE001
            if is_budget_error(e):
                ep.stopped = f"budget: {e}"
                ep.calls.append(rec)
                raise
            rec.update({"error": f"{type(e).__name__}: {str(e)[:200]}", "accepted": False})
            rejected = "the modelling call failed"
            ep.calls.append(rec)
            prev = c
            continue
        rec.update({"usd": float(res.usage.cost_usd), "prompt_tokens": int(res.usage.prompt_tokens),
                    "completion_tokens": int(res.usage.completion_tokens)})
        prog = PR.extract_program(res.text)
        if prog is None:
            rejected = "your reply contained no ```python block defining both fit and predict"
        else:
            rejected = check_program(prog, spec, hist, lib)
        rec["accepted"] = rejected is None
        if rejected is None:
            ep.versions.append(Version(c, prog, k))
            rec["program_chars"] = len(prog)
            rec["uses_schemas"] = sorted({s.id for s in (lib.schemas if lib else []) if f"{s.id}_" in prog})
        else:
            rec["reject_reason"] = rejected[:300]
        ep.calls.append(rec)
        prev = c
    fac.advance(cfg.ticks)
    hist = fac.observed()
    preds, errs = predict_block(ep.versions[-1].program, spec, hist, prev, cfg.ticks, lib)
    for t, p in zip(range(prev, cfg.ticks), preds):
        ep.preds[t] = p
    for t, e in zip(range(prev, cfg.ticks), errs):
        ep.pred_errors[t] = e
    return ep


def final_perf(ep: Episode, spec: dict, hist: list[dict], a: int, b: int) -> dict:
    """Agent-side prospective performance of the predictions of ticks a..b-1 (used to verify the final model)."""
    preds = [ep.preds.get(t) for t in range(a, b)]
    errs = [ep.pred_errors[t] for t in range(a, b) if t in ep.pred_errors]
    return _perf(preds, hist, a, b, spec, errs)


def summarise_calls(ep: Episode) -> dict:
    usd = sum(c.get("usd", 0.0) for c in ep.calls)
    return {"n_calls": len(ep.calls), "usd": usd,
            "prompt_tokens": sum(c.get("prompt_tokens", 0) for c in ep.calls),
            "completion_tokens": sum(c.get("completion_tokens", 0) for c in ep.calls),
            "accepted": sum(1 for c in ep.calls if c.get("accepted")),
            "uses_schemas": sum(1 for c in ep.calls if c.get("uses_schemas"))}


__all__ = ["EpisodeConfig", "Facility", "Episode", "Version", "run_episode", "final_perf", "summarise_calls",
           "predict_block", "check_program", "PERSIST"]
_ = math
