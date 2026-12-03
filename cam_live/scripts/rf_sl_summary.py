"""RF section 6: ServiceLab summary - arms paired by objective position against reference arms (sl_report's exact
sign-flip p and bootstrap interval), with the relevance measures (unneeded installs, decoy installs, learned rho per
component, relevance authority).

    python rf_sl_summary.py LABEL=RUN_JSON [LABEL=RUN_JSON ...] --vs L,Ld [--json OUT] [--markdown OUT]

RUN_JSON: a ``servicelab run`` result file (``<root>/w<world>/<name>.json``). Each arm in ``--vs`` is compared with
every other arm that has the same plan (features in the same order).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sl_report import _mean, paired, rows  # noqa: E402

METRICS = [("discounted_return", "return"), ("achieved", "achieved"), ("good_rate_ordinary", "ordinary progress"),
           ("unneeded_installs", "unneeded installs"), ("decoy_hit", "decoy installed"), ("rho_auc", "relevance AUC"),
           ("incompatible", "incompatible installs"), ("inspects", "inspects")]


def _unneeded(seq: List[str], feature: str, world: int) -> Optional[int]:
    """Installs outside the feature's closure, from the recorded sequence (runs written before the measure existed)."""
    try:
        from cam_live.eval.servicelab import World
    except Exception:  # noqa: BLE001
        return None
    w = World.make(world)
    need = w.closure(w.requires[feature])
    n = 0
    for x in seq or []:
        op, rest = x.split(":", 1)
        comp = rest.split("/", 1)[0].split("=", 1)[0]
        if op == "install" and rest.endswith("=installed") and comp not in need:
            n += 1
    return n


def _rho_auc(rho: Dict[str, float], feature: Optional[str], world: int, decoy: str = "") -> Optional[float]:
    """How well the learned relevance separates the components the feature needs (its closure) from the others (the
    decoy counts as not needed): P(rho(needed) > rho(other)), ties 1/2. None without both kinds."""
    if not rho or not feature:
        return None
    try:
        from cam_live.eval.servicelab import World
    except Exception:  # noqa: BLE001
        return None
    w = World.make(world)
    need = w.closure(w.requires[feature])
    vals = {k.split(".")[-1]: float(v) for k, v in rho.items()}
    pos = [v for c, v in vals.items() if c in need and c != decoy]
    neg = [v for c, v in vals.items() if c not in need or c == decoy]
    if not pos or not neg:
        return None
    return sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in pos for b in neg) / (len(pos) * len(neg))


def arm_rows(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = rows(run)
    for r, o in zip(out, run["objectives"]):
        s = o.get("servicelab") or {}
        if r.get("unneeded_installs") is None and s.get("sequence") is not None and o.get("feature"):
            r["unneeded_installs"] = _unneeded(s["sequence"], o["feature"], int(run.get("world", 0)))
        r["decoy_hit"] = None if not s.get("decoy") else (1.0 if s.get("decoy_installed_at") is not None else 0.0)
        rel = (o.get("lcl") or {}).get("relevance") or {}
        r["relevance_authority"] = rel.get("authority")
        r["rho"] = rel.get("rho") or {}
        r["rho_auc"] = _rho_auc(r["rho"], o.get("feature"), int(run.get("world", 0)), s.get("decoy") or "")
        r["decoy"] = s.get("decoy") or ""
    return out


def fmt(v: Any, d: int = 3) -> str:
    return "-" if v is None else (f"{v:.{d}f}" if isinstance(v, (int, float)) else str(v))


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--vs", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--markdown", default="")
    a = ap.parse_args(argv)
    arms: Dict[str, Dict[str, Any]] = {}
    for spec in a.runs:
        label, path = spec.split("=", 1)
        if not os.path.exists(path):
            continue
        with open(path) as f:
            run = json.load(f)
        arms[label] = {"path": path, "plan": run.get("plan"), "code": run.get("code"), "rows": arm_rows(run),
                       "decoy": run.get("decoy") or {}, "n": len(run.get("objectives") or [])}
    out: Dict[str, Any] = {"arms": {}, "paired": {}}
    md = ["| arm | objectives | " + " | ".join(n for _, n in METRICS) + " | relevance authority (last) |",
          "|---|---|" + "---|" * len(METRICS) + "---|"]
    for label, arm in arms.items():
        rs = arm["rows"]
        means = {k: _mean([r.get(k) for r in rs]) for k, _ in METRICS}
        last_rel = next((r["relevance_authority"] for r in reversed(rs) if r.get("relevance_authority") is not None),
                        None)
        out["arms"][label] = {"objectives": arm["n"], "code": arm["code"], "means": means,
                              "relevance_authority_last": last_rel,
                              "rho_last": next((r["rho"] for r in reversed(rs) if r.get("rho")), {}),
                              "per_objective": [{k: r.get(k) for k in ("feature", "achieved", "discounted_return",
                                                                        "unneeded_installs", "decoy_hit", "decoy",
                                                                        "relevance_authority")} for r in rs]}
        md.append(f"| {label} | {arm['n']} | " + " | ".join(fmt(means[k]) for k, _ in METRICS) +
                  f" | {fmt(last_rel)} |")
    vs = [x for x in a.vs.split(",") if x]
    md += ["", "| comparison | " + " | ".join(n for _, n in METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for ref in vs:
        if ref not in arms:
            continue
        for label, arm in arms.items():
            if label == ref or arm["plan"] != arms[ref]["plan"]:
                continue
            n = min(len(arm["rows"]), len(arms[ref]["rows"]))
            res = {k: paired([r.get(k) for r in arm["rows"][:n]], [r.get(k) for r in arms[ref]["rows"][:n]])
                   for k, _ in METRICS}
            out["paired"][f"{label}-{ref}"] = res
            cells = []
            for k, _ in METRICS:
                p = res[k]
                cells.append("-" if not p.get("n") else f"{p['mean']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}] "
                             f"p {p['p']:.3f}")
            md.append(f"| {label} - {ref} (n={n}) | " + " | ".join(cells) + " |")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    text = "\n".join(md)
    if a.markdown:
        with open(a.markdown, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
