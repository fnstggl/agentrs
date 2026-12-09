"""WS-REV2 (REV_PHASE3_FINAL): the would-be registry entry of PHASE3_PREREG_DRAFT section 8, checked independently:
validator (evalx.registry.validate_entry / entry_kind / criteria_fingerprint), slots, and content checks a reader of
the entry alone needs (decision rules present, limitations present, things that belong elsewhere absent).
Nothing is written to docs/EXPERIMENT_REGISTRY.json.

usage: python registry_entry_check.py <crucible6 dir>"""
import json
import re
import sys
from pathlib import Path

C6 = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(C6 / "src"))
from crucible6.evalx import registry as R  # noqa: E402

text = (C6 / "docs" / "PHASE3_PREREG_DRAFT.md").read_text()
sec8 = text.split("## 8. The would-be registry entry", 1)[1]
block = sec8.split("```json", 1)[1].split("```", 1)[0]
e = json.loads(block)
flat = json.dumps(e)
slots = sorted(set(re.findall(r"\[\[SLOT: ([^\]—]+)", flat)))
out = {"entry_kind": R.entry_kind(e), "validate_entry": R.validate_entry(e),
       "criteria_fingerprint": R.criteria_fingerprint(e), "distinct_slots": len(slots),
       "slots": [s.strip() for s in slots]}
checks = {
    "cut list absent": not re.search(r"allowed cut|cut ladder|wm_dreamer_p2hp", flat),
    "bootstrap absent from statistics.decision": "bootstrap" not in json.dumps(e["statistics"]["decision"]).lower(),
    "m_star = protocol values": e["statistics"]["decision"]["m_star"]["values"] == {
        "intake": 0.233, "thermal": 0.162, "ignition": 0.165, "mixing": 0.225, "catalysis": 0.216},
    "seeds 50-55 / 60-65": (e["seeds"]["learner_seeds"], e["seeds"]["confirmation_seeds"]) == (
        list(range(50, 56)), list(range(60, 66))),
    "shape label rule present": "shape_sensitive_label" in e["statistics"]["decision"],
    "INCOMPLETE / partial-run rule present": "INCOMPLETE" in flat or "fewer than 6 seeds" in flat,
    "Holm over missing members specified": "missing" in json.dumps(e["statistics"]["decision"]["families"]),
    "class definition of HOLDS / VIOLATED present (S6 table)": any(
        s in json.dumps(e["statistics"]["validation"]["operating_characteristics_S6"])
        for s in ("6.0%", "Clopper", "CP ")),
    "6-arm FH bound CI present": "7.56" in json.dumps(e["statistics"]["d3"]["confirmation_error"]),
    "A4 6-arm bound (<= 8.4%) present": "8.4%" in json.dumps(e["statistics"]["d3"]["confirmation_error"]),
    "slot for the O2 equivalence evidence": any("equivalence" in s.lower() for s in slots),
    "untuned-defaults disclosures (2.2) in limitations": "did not learn" in json.dumps(e["limitations"]),
    "label base rate disclosed": "base rate" in flat or "equal shape" in json.dumps(
        e["statistics"]["decision"]["shape_sensitive_label"]),
    "tau has no inferential verdict": "no inferential verdict" in e["metrics"]["key_secondary"],
}
out["content_checks"] = checks
print(json.dumps(out, indent=1, sort_keys=True))
