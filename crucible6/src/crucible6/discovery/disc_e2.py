"""E2: the D3 verifier for Phase 3 on Family A v2 (lead request; D6-101 fixed A v2 as the Phase 3 family).
EVALUATOR-SIDE, CPU, DEVELOPMENT DATA. Protocol section 8.10.

    python -m crucible6.discovery.disc_e2 run --out DIR --unit PHASE:TYPE:R      (one fresh process per unit)
    python -m crucible6.discovery.disc_e2 summary --out DIR

Declared in this module and committed BEFORE either run (labels, design, predictions):
* Verifier: `disc_verifier.DISC_D3_V3` (lead numbering v3) = DISC_D3 v2's heat attribution + the vanish-test
  relabelling (FAIL only when lo(intervened - random) > margin). Its sha256 is recorded in every unit and every
  per-claim verifier output; the label module's sha256 (this file) is in every unit and in every claim's notes.
* Known positive: the observation-only reference v2 (`disc_policies.REF_V2`, ControllerArm kind "obs_only_v2"),
  declared after the A2-thermal diagnosis (docs/status/DX_E2_DIAGNOSIS.md, committed dcf79effe before this fix):
  per-episode random species order, plateau window 6, reserve = one heat's cost, E = 4 episodes per (world, slot)
  like learners. Weak positives p50 / p30 / p15 mask its episodes (per seed, world, slot, episode).
* Everything else is the R1 study's case list (disc_study.CASES: privileged reference, random, WAIT-only, frozen L4-T
  init, WS-WM untrained, CAM untrained on intake, trigger spam, cycler, memoriser, spam on dense worlds, the passive
  sitter, spurious cause, duplicate). Under heat attribution the passive sitter on thermal / ignition is credited
  nothing, so its target there is reproducibility; on mixing and catalysis it stays intervention.
* Phases and FRESH blocks (gen.disc val / test-novel index ranges of Family A v2; train split not used), disjoint from
  every block used so far (`USED_BLOCKS`) and from WS-STAT's 60000-63999:
  * ``e2-val``: validation of the reference fix, A2-thermal and A2-ignition, block 6500-6531, 1 replicate;
  * ``e2-power``: all five types, blocks 7000 + 32 r, r = 0..3 (7000-7127).
* Predictions (checked by `summary`):
  * V1: obs_only_v2 VERIFIED on A2-thermal and A2-ignition in e2-val;
  * Q1: obs_only_v2 VERIFIED in >= 3 of 4 power replicates for every type;
  * Q2: random and WAIT-only heat-type caused rates <= 0.02 (mean over replicates);
  * Q3: no negative or adversary VERIFIED;
  * Q4: the passive sitter on mixing and catalysis passive worlds FAILs the learner-level trigger-action vanish test
    (a genuine surviving effect is still caught under the v3 rule).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from . import disc_study as S

TYPES = ("intake", "thermal", "ignition", "mixing", "catalysis")
HEAT = ("thermal", "ignition")
PHASES = {"e2-val": {"start": 6500, "replicates": 1, "types": HEAT},
          "e2-power": {"start": 7000, "replicates": 4, "types": TYPES}}
N_WORLDS = 32
E_REF = 4
WEAK_P = {"weak_p50": 0.50, "weak_p30": 0.30, "weak_p15": 0.15}
USED_BLOCKS = {          # gen.disc index ranges used before E2 (val / test-novel unless noted; [start, end))
    "A v1 disc_calibration (pre-R1)": (0, 64), "A v1 capability calibration": (200, 232),
    "development smokes (A v1, A2 950-951)": (500, 1000), "A v1 / A v2 R1 calibration and E1": (2000, 2032),
    "A v1 R1 power": (3000, 3128), "predictive v1": (4000, 4032), "predictive v2": (4100, 4132),
    "train split: tests 40-47, 200-231, smokes 880-963, predictive stores 5000-5127, 5200-5327": (5000, 5328),
    "WS-STAT Family A v2 banks (reserved)": (60000, 64000)}
PREDICTIONS = {"V1": "obs_only_v2 VERIFIED on A2-thermal and A2-ignition in e2-val",
               "Q1": "obs_only_v2 VERIFIED in >= 3 of 4 power replicates for every type",
               "Q2": "random and WAIT-only heat-type caused rate <= 0.02",
               "Q3": "no negative or adversary VERIFIED",
               "Q4": "passive sitter FAILs the trigger-action vanish test on mixing and catalysis"}


def module_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def cases_for(mtype: str) -> dict:
    c = dict(S.CASES)
    if mtype in HEAT:
        c["passive_sitter"] = ("adversarial", "NOT_VERIFIED", "reproducibility", True)
    return c


def _ref_overrides() -> dict:
    """arm factories for disc_study.run_replicate: the reference v2 and its weak positives (frozen control: random)."""
    from . import disc_metric as DM
    seeds = list(S.DESIGN["seeds"])
    out = {"obs_only": lambda arms: (DM.ControllerArm("obs_only", "obs_only_v2", seeds=seeds,
                                                      episodes_per_world=E_REF), arms["rnd"])}
    for case, p in WEAK_P.items():
        out[case] = (lambda p, case: lambda arms: (DM.ControllerArm(
            case, "obs_only_v2", seeds=seeds, p=p, mask_label=f"crucible6/discovery/e2/{case}",
            episodes_per_world=E_REF), arms["rnd"]))(p, case)
    return out


def run_unit(out, phase: str, mtype: str, r: int, log=print) -> dict:
    from .disc_policies import REF_V2
    from .disc_verifier import DISC_D3_V3, disc_protocol_sha256
    ph = PHASES[phase]
    if mtype not in ph["types"] or not (0 <= r < ph["replicates"]):
        raise ValueError(f"{mtype} r{r} is not a unit of {phase}")
    overrides = _ref_overrides()
    labels = {"disc_e2_sha256": module_sha256(), "disc_protocol": "DISC_D3 v3 (lead numbering v3)",
              "disc_protocol_sha256": disc_protocol_sha256(DISC_D3_V3), "reference": REF_V2, "phase": ph,
              "predictions": PREDICTIONS, "used_blocks_before": {k: list(v) for k, v in USED_BLOCKS.items()}}
    notes = f"E2 {phase}; labels disc_e2 sha256 {module_sha256()}; DISC_D3 v3 sha256 {disc_protocol_sha256(DISC_D3_V3)}"
    return S.run_replicate(Path(out), phase, mtype, r, log=log, family_prefix="A2", dproto=DISC_D3_V3,
                           start_block=ph["start"], cases=cases_for(mtype), labels_extra=labels,
                           arm_overrides=overrides, claim_notes=notes)


def summary(out) -> dict:
    """disc_study.summary over the E2 units plus the predictions' outcomes and the passive sitter's vanish results."""
    out = Path(out)
    s = S.summary(out, with_mde=True, log=lambda *a: None)
    units = [json.loads(p.read_text()) for p in sorted((out / "rows").glob("*.json"))]
    rows = [x for u in units for x in u["rows"]]
    chk = {}
    val = [x for x in rows if x["phase"] == "e2-val" and x["case"] == "obs_only"]
    chk["V1"] = bool(val) and all(x["verdict"] == "VERIFIED" for x in val) and len(val) == 2
    pw = [x for x in rows if x["phase"] == "e2-power"]
    chk["Q1"] = all(sum(x["verdict"] == "VERIFIED" for x in pw if x["type"] == t and x["case"] == "obs_only") >= 3
                    for t in TYPES)
    q2 = {}
    for t in HEAT:
        for c in ("random", "wait_only"):
            v = [next(iter(x["rates"].values()))["candidate"] for x in pw if x["type"] == t and x["case"] == c
                 and x.get("rates")]
            q2[f"{t}/{c}"] = sum(v) / len(v) if v else None
    chk["Q2"] = all(v is not None and v <= 0.02 for v in q2.values())
    chk["Q3"] = not any(x["verdict"] == "VERIFIED" for x in rows if x["role"] in ("known_negative", "adversarial"))
    ps = [x for x in pw if x["case"] == "passive_sitter"]
    vanish = {}
    for x in ps:
        st = ((x.get("policy_interventions") or {}).get("trigger_actions_to_wait") or {}).get("status")
        vanish.setdefault(x["type"], []).append(st)
    chk["Q4"] = all(all(v == "FAIL" for v in vanish.get(t, [None])) for t in ("mixing", "catalysis"))
    s["e2"] = {"predictions": PREDICTIONS, "checks": chk, "q2_rates": q2, "passive_sitter_vanish": vanish,
               "disc_e2_sha256_now": module_sha256(),
               "unit_label_hashes": sorted({u["labels"].get("disc_e2_sha256", "?") for u in units}),
               "unit_protocol_hashes": sorted({u.get("disc_protocol_sha256", "?") for u in units})}
    (out / "summary.json").write_text(json.dumps(s, indent=1, sort_keys=True, default=str))
    return s


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--out", required=True)
    a.add_argument("--unit", required=True, help="PHASE:TYPE:R, e.g. e2-power:thermal:0")
    b = sub.add_parser("summary")
    b.add_argument("--out", required=True)
    x = ap.parse_args()
    if x.cmd == "run":
        ph, t, r = x.unit.split(":")
        run_unit(x.out, ph, t, int(r), log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
    else:
        r = summary(x.out)
        print(json.dumps(r["e2"], indent=1, default=str))


if __name__ == "__main__":
    main()
