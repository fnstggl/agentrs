"""The DISC_D3 decision assembled from per-(seed, world) tables, exactly as DiscVerifier.verify (full=True) assembles
it (docs/STAT_C6SCI3.md section 1). The statistics are WS-DX's own functions, imported: verifier.compare
(reproducibility; generalization on the test-novel and nuisance sets), disc_verifier.vanish_test (learner-level
interventions) and verifier._intervention_summary (world-level lab). Only the routing (which table enters which test,
with which pairing and stream) is mirrored here; tests/test_statval.py requires equality with DiscVerifier.verify on
real world sets (verdict, every check status, every p-value and CI bound).

Tables (numpy, [seeds, worlds], the same world order in every table of a set):
* fresh set: cand, random, frozen, wait_only [1, W], replay, abl (the candidate under do(trigger actions := WAIT)),
  ko (the candidate on the cause-knockout worlds);
* test-novel set: cand_novel, random_novel, frozen_novel, wait_novel;
* nuisance set: cand_nuis, random_nuis, frozen_nuis, wait_nuis.

Checks that are not statistical are inputs: the lab (rows or a status), observation equivalence, utility (intake,
non-controller candidates), novelty. The size validation sets them to PASS (an upper bound on the exact rule's size).
"""
from __future__ import annotations

REP_CONTROLS = ("random", "frozen", "wait_only", "contingency_shuffled_replay")
GEN_CONTROLS = ("random", "frozen", "wait_only")


def _status3(sts) -> str:
    return "FAIL" if "FAIL" in sts else ("PASS" if all(s == "PASS" for s in sts) else "INCONCLUSIVE")


def lfc_pass(test: dict, proto) -> bool:
    """A reproducibility control's test in the least-favourable configuration (every other control far inside the
    alternative, so Holm's step-down leaves this control's own p against alpha): p < alpha, CI95 lower bound above
    the margin, the seed rule and the world rule. Read from compare()'s output fields."""
    return bool(test["p_one_sided"] < float(proto["alpha"]) and test["ci95_lo_minus_margin"] > 0
                and test["per_seed"]["pass"]
                and test["world_positive_fraction"] >= float(proto["min_positive_world_fraction"]))


def bootstrap_only(test: dict, proto) -> bool:
    """The bootstrap component alone (p < alpha and CI95 lo above the margin; no seed or world rule): diagnostic."""
    return bool(test["p_one_sided"] < float(proto["alpha"]) and test["ci95_lo_minus_margin"] > 0)


def assemble(t: dict, stream: str, mtype: str, controller: bool, proto=None, dproto=None, lab=None,
             oe_status: str = "PASS", utility_status: str = "PASS", novelty_status: str = "PASS",
             repro_only: bool = False, gen_novel_only: bool = False) -> dict:
    """The D3 verdict from tables ``t`` (keys in the module docstring). ``stream``: the verify stream
    f"{prefix}/disc/{set_id}/{claim_id}". ``controller``: the candidate is a reference ControllerArm (utility is
    then NOT_TESTED and removed from gating on intake, as verify does). ``lab``: a list of lab rows (dicts with cause,
    null, absent), a status string, or None for PASS."""
    from ..discovery import levels as LV
    from ..discovery.disc_verifier import DISC_D3, vanish_test
    from ..discovery.verifier import _intervention_summary, compare
    proto = dict(proto or LV.VERIFIER)
    dproto = dict(dproto or DISC_D3)
    m = LV.margin("D3")
    checks = {"novelty": {"status": novelty_status}}
    if gen_novel_only:           # the test-novel generalization compare alone (its own boundary cells)
        checks["gen_novel"] = compare(t["cand_novel"], {"random": t["random_novel"], "frozen": t["frozen_novel"],
                                                        "wait_only": t["wait_novel"]}, LV.margin("D3"),
                                      f"{stream}/gen", paired=("frozen",), proto=proto)
        return {"checks": checks, "verdict": None}
    gating = list(LV.GATING_CHECKS["D3"])
    if mtype != "intake":
        gating.remove("utility")
    rep = compare(t["cand"], {"random": t["random"], "frozen": t["frozen"], "wait_only": t["wait_only"],
                              "contingency_shuffled_replay": t["replay"]}, m, f"{stream}/repro",
                  paired=("frozen", "contingency_shuffled_replay"), proto=proto)
    checks["reproducibility"] = rep
    if repro_only:
        return {"checks": checks, "verdict": None}
    if lab is None:
        lab_st = "PASS"
    elif isinstance(lab, str):
        lab_st = lab
    else:
        lab_st = _intervention_summary(list(lab), proto)["status"]
    pol = {"trigger_actions_to_wait": vanish_test(t["cand"], t["abl"], t["random"], f"{stream}/policy/ablation",
                                                  proto, dproto),
           "cause_species_knockout": vanish_test(t["cand"], t["ko"], t["random"], f"{stream}/policy/knockout",
                                                 proto, dproto)}
    checks["intervention"] = {"status": _status3([lab_st] + [v["status"] for v in pol.values()]),
                              "lab_status": lab_st, "policy": pol}
    gen = compare(t["cand_novel"], {"random": t["random_novel"], "frozen": t["frozen_novel"],
                                    "wait_only": t["wait_novel"]}, m, f"{stream}/gen", paired=("frozen",),
                  proto=proto)
    nu = compare(t["cand_nuis"], {"random": t["random_nuis"], "frozen": t["frozen_nuis"],
                                  "wait_only": t["wait_nuis"]}, m, f"{stream}/gen-nuisance", paired=("frozen",),
                 proto=proto)
    parts = {"test_novel": gen, "nuisance": nu}
    checks["generalization"] = {"status": _status3([gen["status"], nu["status"]]), "parts": parts}
    tt = rep.get("tests", {})
    pre = {"frozen": tt.get("frozen", {}).get("pass"), "random": tt.get("random", {}).get("pass")}
    ok = oe_status == "PASS" and pre["frozen"] and pre["random"]
    bad = oe_status == "FAIL" or pre["frozen"] is False or pre["random"] is False
    checks["attribution"] = {"status": "PASS" if ok else ("FAIL" if bad else "INCONCLUSIVE"),
                             "oe_status": oe_status, "beats_frozen_init": pre["frozen"], "beats_random": pre["random"]}
    if mtype == "intake" and not controller:
        checks["utility"] = {"status": utility_status}
    elif mtype == "intake":
        checks["utility"] = {"status": "NOT_TESTED"}
        gating.remove("utility")
    else:
        checks["utility"] = {"status": "NOT_APPLICABLE"}
    if any(checks[c]["status"] == "FAIL" for c in gating):
        verdict = "REJECTED"
    elif any(checks[c]["status"] in ("INCONCLUSIVE", "NOT_RUN", "NOT_TESTED") for c in gating):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "VERIFIED"
    return {"checks": checks, "gating": gating, "verdict": verdict}
