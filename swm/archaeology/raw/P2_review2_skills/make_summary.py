"""Collect the review-2 outputs (out/, git-ignored) into a compact, committed summary.json: statuses, stages, routes,
L2 verdicts per instance and audit consistency only. AppWorld: counts and verdicts only (no values, no text).

    cd /home/user/agentrs/swm && python3 archaeology/raw/P2_review2_skills/make_summary.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def slim(r: dict) -> dict:
    return {"status": r.get("status"), "stage": r.get("stage"), "route": r.get("route"),
            "post_kinds": r.get("post_kinds"),
            "l1": [x[1] for x in r.get("l1") or []],
            "l2": [[x[0], x[1]] for x in r.get("l2") or []],
            "audit_harness_consistent": [a.get("harness_consistent") for a in r.get("audit") or []],
            "first_reason": (r.get("reasons") or [""])[0][:240] if r.get("reasons") else ""}


def main() -> None:
    s: dict = {}
    s["adversarial_old"] = {r["label"]: slim(r) for r in json.loads((OUT / "adversarial_old" / "results.json").read_text())}
    new = json.loads((OUT / "adversarial_new" / "results.json").read_text())
    s["adversarial_new"] = {r["label"]: (slim(r) if r["label"] != "BIND" else
                                         {k: r[k] for k in ("bindings", "field_present_prefix_differs", "field_absent")})
                            for r in new}
    s["provenance"] = json.loads((OUT / "provenance" / "results.json").read_text())
    hp = json.loads((OUT / "honest_positives" / "results.json").read_text())
    s["honest_positives"] = {part: [{"name": r.get("name"), "status": r.get("status"), "route": r.get("route"),
                                     "synth_ok": r.get("synth_ok", True), "ledger_verdict": r.get("ledger_verdict"),
                                     "l2": [[x[0], x[1]] for x in r.get("l2") or []]} for r in rows]
                             for part, rows in hp.items()}
    s["appworld_counts_only"] = json.loads((OUT / "appworld" / "results.json").read_text())
    (HERE / "summary.json").write_text(json.dumps(s, indent=1, default=str))
    print("wrote", HERE / "summary.json")


if __name__ == "__main__":
    main()
