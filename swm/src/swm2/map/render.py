"""Rendering of service maps (new glue, round 3, Team MAP).

* ``render_markdown(payload)``: the full map of one service as Markdown (the body of its knowledge entry, i.e. the
  ``map/<service>.md`` view of ``map/<service>.json``).
* ``render_card(payloads, budget_tokens)``: the bounded briefing card for a few services. Lines are taken
  round-robin across services, and within a service in a fixed cycle of categories (write routes, read routes,
  error fixes, data flow, unresolved errors), so a small budget still shows every selected service's most-used
  write and read. ``approx_tokens(card) <= budget_tokens`` always (checked).

Both are deterministic functions of the payloads.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from swm2.knowledge.schema import approx_tokens

CARD_HEADER = ("=== Map of the software (from earlier episodes' own observations; may be incomplete) ===\n"
               "Routes are METHOD path on the host shown; field! = present in every successful call; "
               "flow = where a value came from.")
CYCLE = ("write", "read", "fix", "flow", "error")
TOOL_NAMES = {"get_base64": "base64_encode", "search_api": "api_search"}  # AB's two non-HTTP tools
NOTE_CHARS = 360


# ------------------------------------------------------------------------------------------------ pieces
def route_path(payload: Mapping[str, Any], r: Mapping[str, Any]) -> str:
    """The route's path on its host; a ``{id}`` slot that always held the same API word (``me``) shows it."""
    svc = str(payload.get("service", ""))
    route = str(r.get("route", ""))
    path = route[len(svc) + 1:] if route.startswith(svc + "/") else route
    lits = r.get("path_literals") or {}
    if lits:
        segs, k = path.split("/"), 0
        for i, seg in enumerate(segs):
            if seg.startswith("{id}"):
                lit = lits.get(f"p{k}")
                if lit:
                    segs[i] = lit + seg[4:]
                k += 1
        path = "/".join(segs)
    return path


def short_route(payload: Mapping[str, Any], key: str, *, service: str | None = None, segs: int = 3) -> str:
    """``GET users/{id}/messages`` (method + last path segments); a key of another service is prefixed
    ``<service>:``; a non-HTTP key is shown as itself."""
    r = payload.get("routes", {}).get(key)
    if r is None:
        method, _, rest = key.partition("_")
        if not rest or "/" not in rest or method not in ("get", "post", "put", "patch", "delete", "head", "options"):
            return "tool " + TOOL_NAMES.get(key, key)
        svc, _, path = rest.partition("/")
        txt = f"{method.upper()} {'/'.join(path.split('/')[-segs:])}"
        return f"{svc}:{txt}" if service is None or svc != service else txt
    p = route_path(payload, r)
    return f"{r['method']} {'/'.join(p.split('/')[-segs:])}"


def _top(d: Mapping[str, int], n: int) -> list[str]:
    return [k for k, _ in sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def _field(path: str, a: Mapping[str, Any], n_ok: int, mime: Mapping[str, int]) -> str:
    name = path.split(".", 1)[1] if "." in path else path
    types = _top(a.get("types", {}), 2)
    fmts = [f for f in _top(a.get("fmt", {}), 1) if f != "empty" and 2 * a["fmt"][f] >= a.get("n", 0)]
    req = "!" if n_ok >= 2 and a.get("n", 0) >= n_ok else ""
    t = "" if types == ["str"] and not fmts else ":" + "|".join(t for t in types if t != "str" or not fmts)
    f = ""
    if fmts and not fmts[0].startswith("id:"):
        f = (":" if t in ("", ":") else "/") + fmts[0]
        if fmts[0] == "base64-mime" and mime:
            f += "[" + ",".join(_top(mime, 6)) + "]"
    elif fmts:
        f = (":" if t in ("", ":") else "/") + "id"
    return f"{name}{req}{t.rstrip(':')}{f}"


def args_text(r: Mapping[str, Any], n: int = 5) -> str:
    n_ok = int(r.get("ok", 0))
    groups: dict[str, list[str]] = {}
    items = sorted(((p, a) for p, a in r.get("args", {}).items() if not p.startswith("path.")),
                   key=lambda pa: (-pa[1].get("n", 0), pa[0].count(".") + pa[0].count("[]"), pa[0]))
    shown = 0
    for p, a in items:
        top = p.split(".", 1)[0].split("[", 1)[0]
        if "#" in p or p.count(".") > 2 or shown >= n:
            continue
        groups.setdefault(top, []).append(_field(p, a, n_ok, r.get("mime", {})))
        shown += 1
    return " ".join(f"{g}({', '.join(fs)})" for g, fs in sorted(groups.items()))


def response_text(r: Mapping[str, Any], n: int = 6) -> str:
    resp = r.get("response", {})
    if not resp.get("n"):
        return ""
    keys = _top(resp.get("keys", {}), n)
    parts = []
    for k in keys:
        it = resp.get("items", {}).get(k)
        parts.append(f"{k}[]{{{','.join(_top(it, 4))}}}" if it and k != "[]" else
                     (f"[]{{{','.join(_top(it, 5))}}}" if it else k))
    more = len(resp.get("keys", {})) - len(keys)
    out = "{" + ", ".join(parts) + (f", +{more}" if more > 0 else "") + "}"
    paging = [p for p in _top(resp.get("paging", {}), 3)]
    if paging:
        out += " page:" + ",".join(paging)
    return out


def route_line(payload: Mapping[str, Any], key: str, r: Mapping[str, Any]) -> str:
    a = args_text(r)
    rt = response_text(r)
    bits = [f"{r['method']} {route_path(payload, r)}"]
    if a:
        bits.append(a)
    if rt:
        bits.append("-> " + rt)
    tail = f"({r['episodes']} ep" + (f", {r['err']}/{r['calls']} calls failed" if r.get("err") else "") + ")"
    return "  " + " ".join(bits) + " " + tail


def fix_line(payload: Mapping[str, Any], f: Mapping[str, Any]) -> str:
    head = f"  fix: {short_route(payload, f['route'])} \"{f['error'][:110]}\" -> "
    if f["kind"] == "other_route":
        return head + f"then used {short_route(payload, f.get('then', ''), service=payload.get('service'))}" \
                      f" ({f['n']}x)"
    d = f.get("fix") or {}
    if d.get("same_args"):
        return head + f"retried unchanged ({f['n']}x)"
    bits = [f"{k} {', '.join(d[k][:4])}" for k in ("added", "removed", "changed") if d.get(k)]
    return head + "; ".join(bits) + f" ({f['n']}x)"


def flow_line(payload: Mapping[str, Any], e: Mapping[str, Any]) -> str:
    svc = payload.get("service")
    src = short_route(payload, e["from"], service=svc) if e["from_service"] == svc else \
        short_route({}, e["from"], service=None)
    return f"  flow: {src} .{e['field']} -> {short_route(payload, e['to'])} @{e['at']} ({e['episodes']} ep)"


def error_line(payload: Mapping[str, Any], key: str, tmpl: str, e: Mapping[str, Any]) -> str:
    return f"  error: {short_route(payload, key)} \"{tmpl[:110]}\" ({e['n']}x, never fixed)"


def header_line(payload: Mapping[str, Any]) -> str:
    hosts = _top(payload.get("hosts", {}), 1)
    host = f"host {hosts[0]}; " if hosts else ""
    return f"[{payload['service']}] {host}{len(payload.get('routes', {}))} routes; seen in " \
           f"{payload.get('n_episodes', 0)} episodes"


def note_line(payload: Mapping[str, Any]) -> str | None:
    l3 = payload.get("l3") or {}
    txt = " ".join(str(l3.get("text", "")).split())
    if not txt:
        return None
    return "  notes: " + (txt if len(txt) <= NOTE_CHARS else txt[:NOTE_CHARS - 3].rsplit(" ", 1)[0] + "...")


def queues(payload: Mapping[str, Any]) -> dict[str, list[str]]:
    """Card lines of one service by category, most supported first."""
    routes = payload.get("routes", {})
    order = sorted(routes.items(), key=lambda kv: (-kv[1]["episodes"], -kv[1]["calls"], kv[0]))
    q: dict[str, list[str]] = {
        "write": [route_line(payload, k, r) for k, r in order if not r["read"] and r["ok"]],
        "read": [route_line(payload, k, r) for k, r in order if r["read"] and r["ok"]],
        "fix": [fix_line(payload, f) for f in sorted(payload.get("error_fix", {}).values(),
                                                     key=lambda f: (f["kind"] != "same_route", -f["n"], f["route"],
                                                                    f["error"]))],
        "flow": [flow_line(payload, e) for e in sorted(payload.get("edges", {}).values(),
                                                       key=lambda e: (e["kind"] != "read->write", -e["episodes"],
                                                                      -e["n"], e["from"], e["to"], e["at"]))],
        "error": [error_line(payload, k, t, e) for k, r in order for t, e in sorted(r.get("errors", {}).items())
                  if not e.get("fixed")],
    }
    seen: set[str] = set()
    for k in q:  # a flow line can repeat after shortening; keep the first
        q[k] = [x for x in q[k] if not (x in seen or seen.add(x))]
    return q


# ------------------------------------------------------------------------------------------------ card
def render_card(payloads: Sequence[Mapping[str, Any]], budget_tokens: int = 600, *,
                header: str = CARD_HEADER) -> tuple[str, dict[str, Any]]:
    """(card text, info). Services in the given order. Every service first gets its header line (and its L3 note),
    then lines are added round-robin, one per service per round, each service in its own priority order; a service
    whose next line does not fit takes no more lines. ``info``: services shown, lines shown and left out."""
    info: dict[str, Any] = {"services": [], "shown": {}, "left_out": {}}
    if not payloads or budget_tokens <= 0:
        return "", info
    per: list[tuple[str, list[str]]] = []
    for p in payloads:
        q = queues(p)
        note = note_line(p)
        seq = [header_line(p)] + ([note] if note else [])
        idx = {k: 0 for k in CYCLE}
        while any(idx[k] < len(q[k]) for k in CYCLE):
            for k in CYCLE:
                if idx[k] < len(q[k]):
                    seq.append(q[k][idx[k]])
                    idx[k] += 1
        per.append((str(p["service"]), seq))
    limit = 4 * budget_tokens + 3                 # approx_tokens(t) = len(t) // 4 <= budget
    reserve = len("\n(+99999 more map lines not shown)")
    cur = len(header)
    chosen: list[list[str]] = [[] for _ in per]
    stopped: set[int] = set()
    n_heads = [2 if len(seq) > 1 and seq[1].startswith("  notes:") else 1 for _, seq in per]
    for j, (_, seq) in enumerate(per):            # round 0: headers (and notes)
        for line in seq[:n_heads[j]]:
            if cur + 1 + len(line) + reserve <= limit:
                chosen[j].append(line)
                cur += 1 + len(line)
            else:
                stopped.add(j)
                break
    pos = list(n_heads)
    while True:
        added = False
        for j, (_, seq) in enumerate(per):
            if j in stopped or not chosen[j] or pos[j] >= len(seq):
                continue
            line = seq[pos[j]]
            if cur + 1 + len(line) + reserve <= limit:
                chosen[j].append(line)
                cur += 1 + len(line)
                pos[j] += 1
                added = True
            else:
                stopped.add(j)
        if not added:
            break
    shown_idx = [j for j in range(len(per)) if chosen[j]]
    if not shown_idx:
        return "", info
    n_left = sum(len(seq) - len(chosen[j]) for j, (_, seq) in enumerate(per))
    blocks = [header] + ["\n".join(chosen[j]) for j in shown_idx]
    if n_left:
        blocks.append(f"(+{n_left} more map lines not shown)")
    text = "\n".join(blocks)
    if approx_tokens(text) > budget_tokens:       # the reserve covers the footer; checked, not assumed
        raise AssertionError(f"map card over budget: {approx_tokens(text)} > {budget_tokens}")
    shown = [per[j][0] for j in shown_idx]
    left = {per[j][0]: len(per[j][1]) - len(chosen[j]) for j in range(len(per))}
    info.update(services=shown, shown={per[j][0]: len(chosen[j]) for j in shown_idx}, left_out=left)
    return text, info


# ------------------------------------------------------------------------------------------------ markdown
def render_markdown(payload: Mapping[str, Any]) -> str:
    """The whole map of one service (entry body)."""
    q = queues(payload)
    hosts = ", ".join(_top(payload.get("hosts", {}), 5)) or "-"
    scopes = ", ".join(f"{s} ({n})" for s, n in sorted(payload.get("scopes", {}).items())) or "-"
    lines = [f"# {payload['service']} ({payload.get('env', '')})", "",
             f"Hosts: {hosts}. Seen in {payload.get('n_episodes', 0)} episodes ({payload.get('n_calls', 0)} calls); "
             f"scopes: {scopes}.", ""]
    note = note_line(payload)
    if payload.get("l3"):
        lines += ["## Summary (L3)", "", str(payload["l3"].get("text", "")).strip(), ""]
    lines += ["## Write routes", ""] + (q["write"] or ["  (none)"]) + [""]
    lines += ["## Read routes", ""] + (q["read"] or ["  (none)"]) + [""]
    ids = []
    for k, r in sorted(payload.get("routes", {}).items()):
        for p, shapes in sorted(r.get("response", {}).get("ids", {}).items()):
            ids.append(f"  {short_route(payload, k)} .{p}: {', '.join(_top(shapes, 3))}")
    lines += ["## Identifier formats", ""] + (ids[:60] or ["  (none)"]) + [""]
    lines += ["## Error -> fix", ""] + (q["fix"] or ["  (none)"]) + [""]
    lines += ["## Errors never fixed", ""] + (q["error"] or ["  (none)"]) + [""]
    lines += ["## Data flow (value used here came from)", ""] + (q["flow"] or ["  (none)"]) + [""]
    failed = [f"  {short_route(payload, k)} ({r['calls']} calls, all failed)"
              for k, r in sorted(payload.get("routes", {}).items()) if not r["ok"]]
    if failed:
        lines += ["## Routes that never succeeded", ""] + failed + [""]
    del note
    return "\n".join(lines).rstrip() + "\n"


__all__ = ["CARD_HEADER", "render_card", "render_markdown", "queues", "route_line", "fix_line", "flow_line",
           "short_route", "header_line"]
