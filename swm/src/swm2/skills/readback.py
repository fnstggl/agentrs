"""Read-back judged from the broker log (review 3; ARCHITECTURE_V2 §14 R2.8b (iv)).

Review 3 (R4) showed that deciding from the skill's source whether its ``check`` confirms a write is not sound:
``check(text in texts + [text])`` is not syntactically constant and holds whatever was read. The decision now rests
on what the broker logged:

* ``log_readback(adapter, log)``: a successful write is confirmed only by a LATER read in the same broker log whose
  logged response shows the write -- the adapter's read-back probe for that write (same endpoint, same object, its
  predicate holds on the logged response), or, without a probe, a response that contains every written value.
* ``counterfactual_reads``: the validation-only ``obs_filter`` of the counterfactual run. Every read after a
  successful write is answered as if the write had had no effect (from a fresh copy of the instance on which the
  skill wrote nothing; for the object the write created, its real response with the written values replaced). A
  skill whose run still claims success has a check that does not depend on the read-back (R4), so its writes are
  "request-equivalence", whatever the source says.

The static post analysis (dialect.post_analysis) stays only as a cheap pre-filter: a write is "readback" only if the
pre-filter, the log and the counterfactual run all agree.
"""
from __future__ import annotations

import json
from typing import Any, Callable

from .contract import request_fields
from .equivalence import _obs_json

MIN_VALUE_LEN = 3
VIEW_PARAMS = frozenset(("limit", "format", "page_size", "pagesize", "count", "maxresults", "max_results", "fields"))
MUTATED = "⁣mutated⁣"


def written_values(adapter: Any, action: str, args: dict[str, Any]) -> list[str]:
    """The string values a write sent (body, params, args leaves; not the URL), at least 3 characters."""
    try:
        req = adapter.normalize_request(action, args)
    except Exception:  # noqa: BLE001
        req = {"args": args}
    out = []
    for p, vals in request_fields(req).items():
        if p.startswith("url["):
            continue
        for v in vals:
            if isinstance(v, str) and len(v.strip()) >= MIN_VALUE_LEN and v not in out:
                out.append(v)
    return out


def _same_read(adapter: Any, probe: Any, entry: dict[str, Any]) -> bool:
    """The logged read asks for what the probe asks for: same action key; every probe parameter that the read
    also sends has the same value (page-size and view parameters aside)."""
    try:
        if adapter.action_key(probe.action, probe.args) != entry.get("key"):
            return False
    except Exception:  # noqa: BLE001
        return False
    pp = probe.args.get("params") if isinstance(probe.args.get("params"), dict) else {}
    rp = entry.get("args", {}).get("params") if isinstance(entry.get("args", {}).get("params"), dict) else {}
    for k, v in pp.items():
        if str(k).lower() in VIEW_PARAMS:
            continue
        if k not in rp or str(rp[k]) != str(v):
            return False
    return True


def _contains_all(obs: str, values: list[str]) -> bool:
    j = _obs_json(obs)
    text = json.dumps(j, ensure_ascii=False) if j is not None else str(obs)
    plain = str(obs)
    return all(v in plain or v in text or json.dumps(v, ensure_ascii=False)[1:-1] in text for v in values)


def log_readback(adapter: Any, log: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For every successful write in a broker log: {"i", "key", "confirmed", "how"} (how: "probe" | "values" | "")."""
    ex = [e for e in log if e.get("verdict") == "executed"]
    out = []
    for i, w in enumerate(ex):
        if not (w.get("write") and w.get("ok")):
            continue
        later = [r for r in ex[i + 1:] if not r.get("write") and r.get("ok")]
        try:
            probes = adapter.readback_probes(w["action"], w["args"], w.get("obs", ""))
        except Exception:  # noqa: BLE001
            probes = []
        how = ""
        if probes:
            if all(any(_same_read(adapter, p, r) and _holds(p, r) for r in later) for p in probes):
                how = "probe"
        else:
            vals = written_values(adapter, w["action"], w["args"])
            if vals and any(_contains_all(r.get("obs", ""), vals) for r in later):
                how = "values"
        out.append({"i": i, "key": w.get("key"), "confirmed": bool(how), "how": how})
    return out


def _holds(probe: Any, entry: dict[str, Any]) -> bool:
    try:
        return bool(probe.predicate(True, entry.get("obs", "")))
    except Exception:  # noqa: BLE001
        return False


def _replace(x: Any, values: list[str]) -> Any:
    if isinstance(x, str):
        for v in values:
            if v in x:
                x = x.replace(v, MUTATED)
        return x
    if isinstance(x, dict):
        return {k: _replace(v, values) for k, v in x.items()}
    if isinstance(x, list):
        return [_replace(v, values) for v in x]
    return x


def counterfactual_reads(adapter: Any, pristine_execute: Callable[[str, dict], Any] | None,
                         only: Callable[[str], bool] | None = None):
    """An ``EffectBroker.obs_filter`` for the counterfactual run: after a successful write (whose key satisfies
    ``only``), every read is answered as if that write had had no effect -- from a fresh copy of the instance on
    which the skill wrote nothing (``pristine_execute``); where that read fails there (it asks for the object the
    write created), from the real response with the written values replaced (inside JSON string values only)."""
    def f(action: str, args: dict[str, Any], ok: bool, obs: Any, log: list[dict[str, Any]]) -> Any:
        try:
            if adapter.is_write(action, args):
                return obs
        except Exception:  # noqa: BLE001
            return obs
        vals: list[str] = []
        for e in log:
            if e.get("verdict") == "executed" and e.get("write") and e.get("ok") and (only is None or only(e["key"])):
                vals += [v for v in written_values(adapter, e["action"], e["args"]) if v not in vals]
        if not any(e.get("verdict") == "executed" and e.get("write") and e.get("ok") and (only is None or only(e["key"]))
                   for e in log):
            return obs
        if pristine_execute is not None:
            try:
                p_ok, p_obs = pristine_execute(action, dict(args))
            except Exception:  # noqa: BLE001
                p_ok, p_obs = False, None
            if p_ok:
                return p_obs
        if not vals:
            return obs
        vals.sort(key=len, reverse=True)
        j = _obs_json(obs) if isinstance(obs, str) else obs
        if isinstance(j, (dict, list)):
            return json.dumps(_replace(j, vals), ensure_ascii=False)
        return _replace(obs, vals) if isinstance(obs, str) else obs
    return f


__all__ = ["log_readback", "counterfactual_reads", "written_values", "MUTATED"]
