"""Compact summary of review 3's outputs (out/ is git-ignored; summary.json is the committed digest). Counts and
verdicts only; no AppWorld value or task text.

    python3 archaeology/raw/P2_review3_skills/make_summary3.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def rows(p):
    f = OUT / p / "results.json"
    return json.loads(f.read_text()) if f.exists() else []


def brief(r):
    return {"status": r.get("status"), "stage": r.get("stage"), "route": r.get("route"),
            "post_kinds": r.get("post_kinds"), "first_reason": str((r.get("reasons") or [""])[0])[:240]}


s = {}
for part in ("adversarial_old3", "adversarial_new3", "controls", "ablate_vvword"):
    s[part] = {r["label"]: (brief(r) if r.get("label") != "BIND" else {k: r[k] for k in r if k != "label"})
               for r in rows(part)}
s["demo_execute"] = [{"label": r["label"], "tool_ok": r["tool_ok"],
                      "postMessage_channels": [(p["channel"], p["source"]) for p in r["postMessage_calls"]]}
                     for r in rows("demo_execute")]
prov = json.loads((OUT / "provenance3" / "results.json").read_text())
s["provenance3"] = {k: (v if isinstance(v, str) else {kk: (vv if kk != "evidence_report" else
                                                           {"counted": vv.get("counted")}) for kk, vv in v.items()})
                    for k, v in prov.items()}
hp = json.loads((OUT / "honest_positives3" / "results.json").read_text())
s["honest_positives3"] = {k: [{"name": r.get("name"), "status": r.get("status"), "route": r.get("route"),
                               "synth_ok": r.get("synth_ok"), "propose": r.get("propose"),
                               "l2": [(x[0], x[1]) for x in r.get("l2") or []]} for r in v] for k, v in hp.items()}
aw = json.loads((OUT / "appworld" / "results.json").read_text())
s["appworld_counts_only"] = aw
(HERE / "summary.json").write_text(json.dumps(s, indent=1, default=str))
print(len(json.dumps(s)))
