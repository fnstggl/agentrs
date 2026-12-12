"""Text of a decision table and of the advice for one request (compact; operations, fields, values, counts)."""
from __future__ import annotations

from typing import Any


HEADER = ("Learned decision policy (from the scores of earlier requests of this kind; where it differs from the "
          "written policy, THIS is what scored):")


def tokens(text: str) -> int:
    return (len(text) + 3) // 4


def _val(v: Any) -> str:
    return "null" if v is None else (str(v).lower() if isinstance(v, bool) else str(v))


def _num(x: float) -> str:
    return f"{x:g}" if abs(x) < 1e15 else str(x)


def pred_text(p: dict[str, Any]) -> str:
    f = p["f"]
    if p["op"] == "eq":
        return f"{f} = {_val(p['v'])}"
    if p["op"] == "in":
        return f"{f} in {{{', '.join(_val(v) for v in p['v'])}}}"
    if p["op"] == "between":
        return f"{_num(p['lo'])} < {f} <= {_num(p['hi'])}"
    sym = ">" if p["op"] == "gt" else "<="
    if p.get("named"):
        return f"{f} {sym} {_num(p['thr'])}"
    return f"{f} {sym} ~{_num(p['thr'])} (boundary between {_num(p['lo'])} and {_num(p['hi'])})"


def when_text(when: list[dict[str, Any]]) -> str:
    return " and ".join(pred_text(p) for p in when) if when else "always"


def _merge(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Regions of one decision whose condition is a single equality on the same field become one ``in``."""
    out: list[dict[str, Any]] = []
    for g in groups:
        w = g["when"]
        if len(w) == 1 and w[0]["op"] == "eq":
            prev = next((o for o in out if o["decision"] == g["decision"] and len(o["when"]) == 1
                         and o["when"][0]["op"] in ("eq", "in") and o["when"][0]["f"] == w[0]["f"]
                         and o.get("_m")), None)
            if prev is not None:
                p0 = prev["when"][0]
                vals = (p0["v"] if p0["op"] == "in" else [p0["v"]]) + [w[0]["v"]]
                prev["when"] = [{"f": p0["f"], "op": "in", "v": vals}]
                for k in ("n",):
                    if k in g:
                        prev[k] = prev.get(k, 0) + g[k]
                if "support" in g:
                    prev["support"] = {"full": prev["support"]["full"] + g["support"]["full"],
                                       "below": prev["support"]["below"] + g["support"]["below"]}
                continue
            out.append({**g, "_m": True})
        else:
            out.append(dict(g))
    return out


def lookups(table: dict[str, Any]) -> str:
    by: dict[str, list[str]] = {}
    for f in table.get("features") or []:
        op, _, path = f.partition(".")
        by.setdefault(op, []).append(path)
    return "; ".join(f"{op} ({', '.join(ps[:5])})" for op, ps in by.items())


def table_text(table: dict[str, Any], *, max_tokens: int = 320, max_avoid: int = 6) -> str:
    """The kind's decision list: rules, default, situations in which a decision is known to score 0."""
    lines = [HEADER, f"For {table['kind'].replace('|', ', ')} ({table['n']} graded requests):"]
    for g in _merge(table["rules"]):
        s = g["support"]
        lines.append(f"- if {when_text(g['when'])} -> {g['decision']} [{s['full']}/{s['full']} full score"
                     + ("; tentative]" if s["full"] < 2 else "]"))
    if table.get("default"):
        c = table["decisions"][table["default"]]
        lines.append(f"- otherwise: decide by the written policy (most often {table['default']}: {c['full']} full scores)")
    used = {g["decision"] for g in table["rules"]} | {table.get("default")}
    shown = [a for a in table["avoid"] if a["n"] >= 2 or (a.get("then") is None and a["decision"] in used)]
    for a in _merge(shown)[:max_avoid]:   # one-off failures of trial decisions stay out of the table
        adv = a.get("then")
        tail = f" -> use {adv}" if adv else "; what scores here is NOT settled"
        cond = f"when {when_text(a['when'])}: " if a["when"] else ""
        lines.append(f"- {cond}{a['decision']} scored 0 ({a['n']}x){tail}")
    for p in (table.get("proposals") or [])[:3]:
        lines.append(f"- untested hypothesis: if {when_text(p['when'])} -> {p['decision']}")
    need = lookups(table)
    if need:
        lines.append(f"Look up before deciding: {need}.")
    text = "\n".join(lines)
    while tokens(text) > max_tokens and len(lines) > 4:
        lines.pop(-2 if need else -1)
        text = "\n".join(lines)
    return text


def advice_text(table: dict[str, Any], adv: dict[str, Any], *, serving: bool, explore: bool,
                untried: list[str] = (), suggested: str | None = None, max_tokens: int = 170) -> str:
    """The line(s) about THIS request. ``serving`` and ``explore``: an unsettled situation may be tried out."""
    veto = "; ".join(f"{v['decision']} scored 0 here ({v['n']}x: {when_text(v['when'])})" for v in adv.get("vetoed") or [])
    if adv["state"] == "advice":
        s = adv["support"]
        if adv.get("rule"):
            ev = f"{s['full']} earlier full scores" if s["full"] >= 2 else "1 earlier full score: tentative"
            text = (f"Learned policy for THIS request (matches: {when_text(adv['when'])}) -> {adv['decision']} "
                    f"[{ev}].")
            if veto:
                text += f" Known: {veto}."
        elif veto:
            text = (f"Learned policy for THIS request: {veto} -> {adv['decision']} [what scored in the other "
                    f"requests of this kind: {s['full']} earlier full scores].")
        else:
            # no decision is named: outside what was learned the written policy decides, not a majority
            text = "Learned policy for THIS request: no learned exception applies; decide by the written policy."
        for u in (adv.get("unless") or [])[:2]:
            ops = sorted({p["f"].partition(".")[0] for p in u["when"]})
            text += (f" Unless {when_text(u['when'])} (then {u['decision']} scored 0, {u['n']}x): look up "
                     f"{', '.join(ops)} first.")
    else:
        text = f"Learned policy for THIS request: NOT settled. Known: {veto}. Do not repeat a decision that scored 0 here."
        if untried:
            text += " Not yet tried here: " + ", ".join(untried[:8]) + " (or another value the tools allow)."
        if suggested:
            text += f" Best current hypothesis: {suggested}."
        if serving and explore:
            text += (f" This request is the trial that settles it: decide exactly {suggested}." if suggested else
                     " This request is a chance to find out: choose the most plausible untried decision.")
    return text[: max_tokens * 4]


__all__ = ["HEADER", "advice_text", "lookups", "pred_text", "table_text", "tokens", "when_text"]
