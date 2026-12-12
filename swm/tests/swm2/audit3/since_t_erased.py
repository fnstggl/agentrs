"""Audit helper (read-only): for every final rule of the measured streams that carries valid_from (since_t), list the
graded episodes BEFORE valid_from that contradict it (what since_t removed from the check). Run in the VM:
    python -I tests/swm2/audit3/since_t_erased.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from swm2.learner import rulecheck as rc  # noqa: E402

home = Path.home() / "swm" / "runs" / "slb"
for run in ("p3x_slb_full_m1", "p3x_slb_full_m2", "p3x_slb_full_m3"):
    for sd in sorted((home / run / "snaps").glob("R2B*_r1")):
        last = sorted(sd.glob("w[0-9]"))[-1]
        st = json.loads((last / "ckpt" / "state.json").read_text())["l2_block"]
        cases = sorted(st["cases"].values(), key=lambda c: c["t"])
        by = {c["id"]: c for c in cases}
        for r in st["rules"].values():
            now = rc.check(r, cases)
            allh = rc.check({**r, "valid_from": 0}, cases)
            erased = [i for i in allh["contra_same"] + allh["contra_other"] if by[i]["t"] < int(r.get("valid_from") or 0)]
            if not r.get("valid_from"):
                continue
            fields = [c["field"] for c in r["when"]]
            print(f"{run} {sd.name} [{r['id']}] {r['status']} vf={r['valid_from']} when={rc.when_text(r['when'])} => "
                  f"{r['decision_action']}({r.get('decision_args')}) support_now={len(now['support'])} "
                  f"erased_contradictions={len(erased)}")
            for i in erased[-6:]:
                c = by[i]
                print("      t=%d %s -> %s scored %d" % (c["t"], {f: c["facts"].get(f) for f in fields},
                                                         rc.decision_text(c), round(100 * c["score"])))
