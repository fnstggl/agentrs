"""Recorded SLB streams as test suites (offline; nothing here talks to the environment).

A *stream* is one learning run of one scenario: its graded serving episodes (window 0) and the frozen test episodes
run on its snapshot. Each episode becomes a ``rulecheck.case_of`` case plus, FOR ANALYSIS ONLY, the category label
of the result row (``cat``); ``public(case)`` is the view a learner or a program may see and never contains it.
"""
from __future__ import annotations

import glob
import gzip
import json
import re
from pathlib import Path
from typing import Any

from swm2.learner import rulecheck as rc

READ_PREFIX = ("get_", "read_", "find_", "list_", "search", "lookup", "calculate", "think")
ALLOWED = ("banking_l1", "banking_l2", "retail_l1")   # development scenarios; nothing else is ever opened
_SCEN_RE = re.compile(r"_(banking_l[12]|retail_l1)_w0")


def is_read(name: str) -> bool:
    return name.startswith(READ_PREFIX)


def record(x: dict[str, Any]) -> dict[str, Any]:
    """Episode file / trace -> the compact record ``case_of`` reads (same construction as ``block.episode_record``)."""
    if "steps" in x:
        return x
    steps = []
    for tr in x.get("transitions") or []:
        args = tr.get("args") if isinstance(tr.get("args"), dict) else {}
        obs = tr.get("observation", "")
        obs = obs if isinstance(obs, str) else json.dumps(obs, default=str)
        steps.append({"action": str(tr.get("action", "")), "args": args, "ok": bool(tr.get("ok")), "obs": obs,
                      "read": is_read(str(tr.get("action", "")))})
    fb = x.get("feedback") or {}
    return {"id": x.get("evidence_id") or x.get("ref"), "t": int(x.get("t") or 0),
            "instruction": str(x.get("instruction") or ""), "score": float(fb.get("score") or 0.0), "steps": steps}


def _case(rec: dict[str, Any], **extra: Any) -> dict[str, Any]:
    c = rc.case_of(rec)
    c["text_full"] = rc._STAMP_RE.sub("", str(rec.get("instruction") or ""))
    c["docs"] = [(s["action"], s.get("args") or {}, s["obs"]) for s in rec["steps"]
                 if s["read"] and s["ok"] and not s["obs"].lstrip().startswith(("{", "["))]
    c["lk_full"] = []
    for s in rec["steps"]:
        if s["read"] and s["ok"] and s["obs"].lstrip().startswith("{"):
            try:
                c["lk_full"].append([s["action"], s.get("args") or {}, json.loads(s["obs"])])
            except ValueError:
                pass
    first = next((i for i, s in enumerate(rec["steps"]) if not s["read"] and s["ok"]), len(rec["steps"]))
    c["reads"] = []
    for s in rec["steps"][:first]:
        if not (s["read"] and s["ok"]) or s["action"] in ("read_docs", "think"):
            continue
        try:
            res = json.loads(s["obs"])
        except ValueError:
            res = s["obs"]
        c["reads"].append([s["action"], s.get("args") or {}, res])
    c["calls_full"] = [[s["action"], s.get("args") or {}] for s in rec["steps"] if not s["read"] and s["ok"]]
    c["n_writes"] = len(c["calls_full"])
    c.update(extra)
    return c


def discover(results: Path, runs: Path) -> list[dict[str, Any]]:
    """Every (run directory, rep) that has serving records and test traces for an allowed scenario."""
    out = []
    for d in sorted(results.glob("p3x_slb_fix[56]_*_w0*")):
        m = _SCEN_RE.search(d.name + "_w0" if not d.name.endswith(("w0", "w0b", "w0b2", "w0c")) else d.name)
        if not m or m.group(1) not in ALLOWED:
            continue
        for sf in sorted(d.glob("serving_*_r*.jsonl")):
            arm, rep = re.match(r"serving_(.+)_r(\d+)\.jsonl", sf.name).groups()
            out.append({"scenario": m.group(1), "run": d.name, "arm": arm, "rep": int(rep), "dir": d,
                        "sys": runs / d.name / "systems" / f"{arm}_r{rep}",
                        "snap": runs / d.name / "snaps" / f"{arm}_r{rep}" / "w0",
                        "name": f"{d.name.replace('p3x_slb_', '')}/r{rep}"})
    return out


def load_stream(s: dict[str, Any]) -> dict[str, Any]:
    d: Path = s["dir"]
    srows = [json.loads(x) for x in open(d / f"serving_{s['arm']}_r{s['rep']}.jsonl")]
    by_ref = {r["ref"]: r for r in srows}
    serving = []
    for base in (s["snap"], s["sys"]):
        files = sorted(glob.glob(str(base / "episodes" / "ep*.json")))
        if files:
            break
    for f in files:
        x = json.loads(Path(f).read_text())
        row = by_ref.get(x.get("ref"))
        if row is None or row.get("phase") != "serving" or int(row.get("window", 0)) != 0:
            continue
        serving.append(_case(record(x), ref=x["ref"], cat=row.get("category"), row_score=row.get("score")))
    serving.sort(key=lambda c: c["t"])
    test = []
    rows = [json.loads(x) for f in sorted(d.glob("rows_shard*.jsonl")) for x in open(f)]
    for r in rows:
        if int(r.get("rep", -1)) != s["rep"] or r.get("phase") != "test" or r.get("status") != "ok":
            continue
        f = d / "traces" / s["arm"] / f"r{s['rep']}_{r['ref']}.json.gz"
        if not f.exists():
            continue
        t = json.load(gzip.open(f))["trace"]
        rec = record(t)
        rec["score"] = float(r["score"]) * (100.0 if float(r["score"]) <= 1.0 else 1.0)
        test.append(_case(rec, ref=r["ref"], cat=r.get("category"), row=
                          {k: r.get(k) for k in ("rules_guard_fired", "rules_xp")}))
    for c in serving:
        c["score"] = float(c["score"]) * (100.0 if float(c["score"]) <= 1.0 else 1.0)
    return {**s, "serving": serving, "test": test, "n_serving_rows": len(srows), "n_test_rows":
            sum(1 for r in rows if int(r.get("rep", -1)) == s["rep"] and r.get("phase") == "test")}
