"""E1: DISC_D3 v2 (heat attribution) recalibration (lead ruling D6-101 item 2; WS-DIAG DIAGNOSIS_PHASE2 section 6;
protocol section 8.9). EVALUATOR-SIDE, CPU, DEVELOPMENT DATA.

    python -m crucible6.discovery.disc_e1 run --out DIR --unit PHASE:TYPE   (one process per unit)
    python -m crucible6.discovery.disc_e1 compare --out DIR --r1 R1_STUDY_DIR

The R1 calibration cases (disc_study.CASES) re-run under the DISC_D3 v2 declaration (disc_verifier.DISC_D3_V2), on
the SAME world blocks as the R1 calibration phase (val / test-novel 2000-2031), so every v1 / v2 comparison is paired
by world:
* ``e1-a1-v2``: Family A v1, thermal and ignition (v2 differs from v1 only for heat types; for intake, mixing and
  catalysis the detector is identical by construction, tests/test_discovery_disc_r1.py);
* ``e1-a2-v2``: Family A v2 (A2-*, calibrated, LEARNABILITY 6.4), all five types;
* ``e1-a2-v1``: Family A v2 thermal and ignition under DISC_D3 v1, the paired baseline on A v2.
The v1 baseline on A v1 is the R1 calibration phase itself (disc_study rows calibration_<type>_r0.json).

Labels (`CASES_E1`, fixed and committed before the runs): as disc_study.CASES, except that under v2 the passive sitter
on a HEAT type is expected to be rejected by reproducibility (it never applies heat, so v2 credits it nothing), while
on mixing and catalysis, and under v1, its target stays intervention.

Pre-declared predictions (`PREDICTIONS`, checked by `compare`):
* P1: under v2 the random and WAIT-only arms' heat-type caused rates are about 0 (mean <= 0.01 per type and family);
* P2: under v2 the obs-only reference and the weak positives keep their rates (v2 rate >= 0.9 x v1 rate on the same
  worlds, per type and family);
* P3: the passive sitter is still rejected under v2;
* P4: no negative or adversary is VERIFIED under v2.
The power gain is reported as (a) the chance rates v1 -> v2 (random, WAIT-only, the obs-only replay), (b) the weak
positives' effect over the strongest chance control and their verdicts v1 -> v2, and (c) the model-based minimum
detectable effect (disc_study.mde) at the measured v1 and v2 chance rates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from . import disc_study as S

CASES_E1 = dict(S.CASES)
CASES_E1_V2_HEAT = dict(S.CASES, passive_sitter=("adversarial", "NOT_VERIFIED", "reproducibility", True))
UNITS = {
    "e1-a1-v2": {"family": "A", "version": "v2", "types": ("thermal", "ignition")},
    "e1-a2-v2": {"family": "A2", "version": "v2", "types": ("intake", "thermal", "ignition", "mixing", "catalysis")},
    "e1-a2-v1": {"family": "A2", "version": "v1", "types": ("thermal", "ignition")},
}
START_BLOCK = 2000          # = disc_study.DESIGN["calibration"]["start"]: paired with the R1 calibration phase
PREDICTIONS = {"P1_chance_heat_max": 0.01, "P2_positive_keep_ratio": 0.9, "P3": "passive_sitter not VERIFIED",
               "P4": "no negative or adversary VERIFIED"}


def module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def run_unit(out, phase: str, mtype: str, log=print) -> dict:
    from .disc_verifier import DISC_D3_V2
    u = UNITS[phase]
    if mtype not in u["types"]:
        raise ValueError(f"{mtype} is not a unit of {phase}")
    v2 = u["version"] == "v2"
    cases = CASES_E1_V2_HEAT if (v2 and mtype in ("thermal", "ignition")) else CASES_E1
    return S.run_replicate(Path(out), phase, mtype, 0, log=log, family_prefix=u["family"],
                           dproto=DISC_D3_V2 if v2 else None, start_block=START_BLOCK, cases=cases,
                           labels_extra={"disc_e1_sha256": module_sha256(), "e1_unit": u,
                                         "e1_predictions": PREDICTIONS})


def _rows(path) -> dict:
    d = json.loads(Path(path).read_text())
    return {r["case"]: r for r in d["rows"]}


def _cand(r):
    rr = r.get("rates") or {}
    return next(iter(rr.values()))["candidate"] if rr else None


def compare(out, r1_dir) -> dict:
    """The paired v1 / v2 tables, the predictions' outcomes and the MDE at the measured chance rates."""
    out, r1 = Path(out), Path(r1_dir)
    pairs = []
    for mt in ("thermal", "ignition"):
        pairs.append(("A", mt, r1 / "rows" / f"calibration_{mt}_r0.json", out / "rows" / f"e1-a1-v2_{mt}_r0.json"))
        pairs.append(("A2", mt, out / "rows" / f"e1-a2-v1_{mt}_r0.json", out / "rows" / f"e1-a2-v2_{mt}_r0.json"))
    res = {"schema": "crucible6/discovery-e1-compare/v1", "development": True, "module_sha256": module_sha256(),
           "predictions": PREDICTIONS, "pairs": [], "checks": {}}
    ok = {"P1": True, "P2": True, "P3": True, "P4": True}
    for fam, mt, f1, f2 in pairs:
        if not (f1.exists() and f2.exists()):
            res["pairs"].append({"family": fam, "type": mt, "missing": [str(f) for f in (f1, f2) if not f.exists()]})
            continue
        a, b = _rows(f1), _rows(f2)
        row = {"family": fam, "type": mt, "cases": {}}
        for case in a:
            if case not in b:
                continue
            ra, rb = a[case], b[case]
            row["cases"][case] = {
                "v1": {"verdict": ra["verdict"], "failed": ra["failed_checks"], "caused": _cand(ra),
                       "controls": {k: v["control"] for k, v in (ra.get("rates") or {}).items()}},
                "v2": {"verdict": rb["verdict"], "failed": rb["failed_checks"], "caused": _cand(rb),
                       "controls": {k: v["control"] for k, v in (rb.get("rates") or {}).items()}}}
        c = row["cases"]
        ch1 = {k: c["obs_only"]["v1"]["controls"].get(k) for k in ("random", "wait_only",
                                                                    "contingency_shuffled_replay")}
        ch2 = {k: c["obs_only"]["v2"]["controls"].get(k) for k in ("random", "wait_only",
                                                                    "contingency_shuffled_replay")}
        row["chance_v1"], row["chance_v2"] = ch1, ch2
        if max(ch2["random"], ch2["wait_only"]) > PREDICTIONS["P1_chance_heat_max"]:
            ok["P1"] = False
        for k in ("obs_only", "weak_p50", "weak_p30", "weak_p15"):
            x1, x2 = c[k]["v1"]["caused"], c[k]["v2"]["caused"]
            if x1 and x2 < PREDICTIONS["P2_positive_keep_ratio"] * x1:
                ok["P2"] = False
            c[k]["effect_v1"] = x1 - max(v for v in c[k]["v1"]["controls"].values())
            c[k]["effect_v2"] = x2 - max(v for v in c[k]["v2"]["controls"].values())
        if c.get("passive_sitter", {}).get("v2", {}).get("verdict") == "VERIFIED":
            ok["P3"] = False
        row["mde"] = {"v1": S.mde(max(ch1["random"], ch1["contingency_shuffled_replay"]), S.DESIGN["n_worlds"], 4),
                      "v2": S.mde(max(ch2["random"], ch2["contingency_shuffled_replay"]), S.DESIGN["n_worlds"], 4)}
        res["pairs"].append(row)
    for f in sorted((out / "rows").glob("e1-*-v2_*.json")):
        d = json.loads(f.read_text())
        for r in d["rows"]:
            if r["role"] in ("known_negative", "adversarial") and r["verdict"] == "VERIFIED":
                ok["P4"] = False
    res["checks"] = ok
    (out / "e1_compare.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=str))
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--out", required=True)
    a.add_argument("--unit", required=True, help="PHASE:TYPE, e.g. e1-a2-v2:thermal")
    c = sub.add_parser("compare")
    c.add_argument("--out", required=True)
    c.add_argument("--r1", required=True)
    x = ap.parse_args()
    if x.cmd == "run":
        ph, mt = x.unit.split(":")
        run_unit(x.out, ph, mt, log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
    else:
        r = compare(x.out, x.r1)
        print(json.dumps({"checks": r["checks"], "pairs": [{k: v for k, v in p.items() if k != "cases"}
                                                           for p in r["pairs"]]}, indent=1, default=str)[:6000])


if __name__ == "__main__":
    main()
