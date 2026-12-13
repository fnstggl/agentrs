#!/usr/bin/env python3
"""Attach checkers to the locked requirements: rewrites ONLY the `checkers` and `note` fields of manifest.json.
Ids, areas, titles and dims are left byte-for-byte as build_manifest.py wrote them (asserted below against the
lock digest). A checker attached to a dimension the requirement does not have is an error.

    python acceptance/checkers/attach.py        # then: python acceptance/run_checkers.py

Dimensions (kept apart on purpose):
  implemented  the component's own tests pass (the code exists and does what its unit tests say);
  integrated   the path through the live system (SWMv2 / the benchmark runner) invokes it: a test through the
               system, or a trace of a live run;
  functional   the intended operation was demonstrated and survived the independent audits' reproducers;
  empirical    a measured behavioural result of a live run supports the claimed benefit.
A dimension with no honest checker is left without one (UNVERIFIED) and the reason is in `note`.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PT = "python3 acceptance/checkers/pt.py"
RES = "python3 acceptance/checkers/res.py"
T = "tests/swm2"


def pt(*targets, vm=False, skips=False, min_pass=1):
    return " ".join([PT, *(["--vm"] if vm else []), *(["--allow-skips"] if skips else []),
                     *(["--min-pass", str(min_pass)] if min_pass != 1 else []), *[f"{T}/{t}" for t in targets]])


def res(name): return f"{RES} {name}"


XP_I = pt("experience/test_experience_pipeline.py")
XP_G = pt("experience/test_experience_system.py")
XP_AUD = pt("audit/test_audit_experience.py", "audit2/test_audit2_experience.py", "audit2/test_audit2_experience_pass.py")
INTERP_AUD = pt("audit/test_audit_interp.py", "audit2/test_audit2_interp.py", "audit2/test_audit2_interp_pass.py")
SK_AUD = pt("audit2/test_audit2_skills.py", "audit2/test_audit2_skills_pass.py")
SMAP_AUD = pt("audit/test_audit_smap.py", "audit2/test_audit2_smap.py", "audit2/test_audit2_smap_pass.py")
CTL_AUD = pt("audit2/test_audit2_control.py", "audit2/test_audit2_control_pass.py")
CN_AUD = pt("audit2/test_audit2_consolidation.py", "audit2/test_audit2_consolidation_pass.py")
VM_SANDBOX = pt("audit2/test_audit2_sandbox.py", "audit2/test_audit2_sandbox_pass.py", "skills/test_swm3_nsbox_vm.py",
                "skills/test_swm3_nsbox_e2e.py", vm=True)
VM_SLB = pt("slb3", vm=True)
SMAP_I, SMAP_G = pt("smap/test_smap_map.py"), pt("smap/test_smap_runtime.py")
CN_I, CN_G = pt("consolidation/test_consolidation_v2.py"), pt("consolidation/test_system_flag.py")
CN_F = [pt("consolidation/test_mutations.py"), pt("consolidation/test_audit2_fixes.py"), CN_AUD]
OL = pt("control/test_control_online.py")
FINAL = res("final_sealed")
BANK = ("Live evidence is ServeLearnBench banking_l1 only (a development scenario whose test sets were seen by "
        "predecessors of the measured code; audit round 3).")

# id -> (checkers per dimension, note)
REG = {
 "EX-1": ({"implemented": [XP_I], "integrated": [XP_G], "functional": [XP_AUD], "empirical": [res("xp_live")]},
          "Empirical: full-score serving episodes of the live banking_l1 streams. " + BANK),
 "EX-2": ({"implemented": [XP_I], "integrated": [XP_G],
           "functional": [pt("experience/test_experience_hardening.py"), XP_AUD]},
          "Coarse mapping: whole test files, not single tests."),
 "EX-3": ({"implemented": [XP_I], "integrated": [XP_G],
           "functional": [pt("experience/test_experience_hardening.py", "experience/test_experience_audit2.py"), XP_AUD]},
          "The SIGKILL test is in test_experience_system.py (integrated)."),
 "EX-4": ({"implemented": [XP_I], "integrated": [XP_G],
           "functional": [pt("experience/test_experience_audit2.py"), XP_AUD]}, ""),
 "EX-5": ({"implemented": [XP_I], "integrated": [XP_G],
           "functional": [pt("experience/test_experience_decision.py"), XP_AUD]}, ""),
 "EX-6": ({"implemented": [pt("experience/test_experience_decision.py")], "integrated": [XP_G, res("xp_neg_live")],
           "functional": [XP_AUD]}, ""),
 "EX-7": ({"implemented": [XP_I], "functional": [res("backfill")]},
          "Backfill of two real AutomationBench stores (A-R5 system and the round-1 store), extraction version 3."),
 "EX-8": ({"implemented": [pt("control/test_control_selection.py", "control/test_control_decision.py")],
           "integrated": [VM_SLB]},
          "Functional and empirical UNVERIFIED: no run isolates an experience record that was retrieved in a "
          "DIFFERENT real task, used, and followed by a verified outcome. In the measured arm (R2BS) per-task "
          "procedures are off; what reaches the executor is the block learner's rulebook and skills."),
 "SK-1": ({"implemented": [pt("skills/test_swm3_interp_semantics.py", "skills/test_swm3_interp_backends.py")],
           "integrated": [pt("skills/test_swm3_interp_e2e.py", "skills/test_swm3_mining.py")],
           "functional": [pt("skills/test_swm3_interp_adversarial.py", "skills/test_swm3_interp_repairs.py",
                             "skills/test_swm3_interp_repairs2.py"), INTERP_AUD,
                          pt("skills/test_swm3_interp_e2e.py", "skills/test_swm3_interp_adversarial.py", vm=True)]},
          "Functional needs the same tests on Linux (VM checker registered, not run by default). No live run used "
          "the interpreter backend: every live skill ran on nsbox."),
 "SK-2": ({"implemented": [pt("skills/test_swm3_interp_backends.py")], "integrated": [res("skills_nsbox_live")],
           "functional": [VM_SANDBOX]},
          "macOS path = the Colima Linux VM (scripts/vm). The sandbox tests run only inside the VM."),
 "SK-3": ({"implemented": [pt("skills/test_swm3_contracts_lifecycle.py")], "integrated": [pt("skills/test_swm3_auto.py")],
           "functional": [pt("skills/test_swm3_contracts_repairs.py"), SK_AUD]},
          "The lifecycle is derived from the record history; state names differ from the directive's list."),
 "SK-4": ({"implemented": [pt("skills/test_swm2_skills_units.py")],
           "integrated": [pt("skills/test_swm2_skills_component.py", skips=True)],
           "functional": [pt("skills/test_swm2_skills_review_regressions.py", "skills/test_swm2_skills_review2_regressions.py",
                             "skills/test_swm2_skills_review2_provenance.py", "skills/test_swm2_skills_review3_regressions.py",
                             "skills/test_swm2_skills_review3_units.py", "skills/test_swm2_skills_review4_contract.py",
                             skips=True), SK_AUD]}, ""),
 "SK-5": ({"implemented": [pt("skills/test_swm3_mining.py")], "integrated": [pt("skills/test_swm3_auto.py")],
           "functional": [pt("skills/test_swm3_mining.py"), SK_AUD]},
          "Mining is deterministic; the LLM-guided and hybrid alternatives of the directive were not compared."),
 "SK-6": ({"implemented": [pt("skills/test_swm3_auto.py", "skills/test_swm3_thick.py")],
           "integrated": [pt("slb3/test_slb3_skills_auto.py", "slb3/test_slb3_skills_thick.py", vm=True)],
           "functional": [res("accept_skills_live")], "empirical": [res("skills_live")]},
          "Empirical PASS means: learned automatically, admitted, loaded by a separate test process, executed on "
          "test tasks with a verified outcome. " + BANK + " It is not a claim about efficiency."),
 "SK-7": ({"implemented": [pt("skills/test_swm3_interp_adversarial.py")],
           "integrated": [pt("skills/test_swm2_skills_sandbox.py", vm=True)],
           "functional": [INTERP_AUD, VM_SANDBOX]}, ""),
 "SK-8": ({"implemented": [res("sk8")],
           "integrated": [pt("skills/test_swm3_contracts_accept.py", "skills/test_swm3_contracts_repairs_accept.py")]},
          "experiments/p2 (frozen round-2 harness) still carries kinds_blocked; it is not used for SWM3 acceptance."),
 "CT-1": ({"implemented": [pt("skills/test_swm3_contracts.py")], "integrated": [pt("skills/test_swm3_thick.py")],
           "functional": [pt("skills/test_swm3_contracts_repairs.py"), SK_AUD]}, ""),
 "CT-2": ({"implemented": [pt("skills/test_swm3_contracts.py")], "integrated": [res("contracts_live")],
           "functional": [pt("skills/test_swm3_contracts_repairs.py"), SK_AUD]}, ""),
 "CT-3": ({"implemented": [pt("skills/test_swm3_contracts.py")], "integrated": [pt("skills/test_swm3_thick.py")],
           "functional": [pt("skills/test_swm3_contracts_repairs.py"), SK_AUD]},
          "Recovery is shown on toys with scripted models; no live episode exercised a postcondition failure "
          "(0 in the measured test rows)."),
 "CT-4": ({"implemented": [pt("skills/test_swm3_planner.py")], "functional": [pt("skills/test_swm3_planner.py")]},
          "Integrated and empirical UNVERIFIED: the planner tool is behind a flag that is off in every live arm; "
          "no held-out task was solved by a composed plan."),
 "NT-1": ({"implemented": [pt("control/test_control_presets.py")], "integrated": [res("d2_table")],
           "functional": [res("d2_table")]},
          "Empirical UNVERIFIED: the P0-P11 factorial is covered in part only (see the checker output)."),
 "NT-2": ({"implemented": [pt("runtime/test_utilization.py", "control/test_control_selection.py")], "integrated": [OL],
           "functional": [pt("control/test_control_audit2.py"), CTL_AUD]}, ""),
 "NT-3": ({"functional": [res("nt3")]},
          "Empirical UNVERIFIED: the D2 diagnosis explains the AutomationBench store of that date; nothing "
          "machine-checkable ties it to the current configuration."),
 "NT-4": ({"implemented": [pt("control/test_control_selection.py")], "integrated": [OL, res("ctl_live")],
           "functional": [pt("control/test_control_audit2.py"), CTL_AUD]},
          "Empirical UNVERIFIED: no measured arm isolates the controller's contribution (D2: the new store "
          "through the controller did not beat fresh)."),
 "NT-5": ({"empirical": [res("nt5_ab_d2"), FINAL]},
          "FAIL reflects the only learned-vs-fresh-SWM measurement that exists (AutomationBench D2). The current "
          "R2BS configuration has no fresh-SWM arm on any benchmark; add one or this stays FAIL."),
 "NT-6": ({"empirical": [res("nt6_dev"), FINAL]},
          "Development evidence is positive (see nt6_dev output); the status stays UNVERIFIED until the "
          "pre-registered sealed-scenario run writes results/swm3/slb/p3x_slb_final_report.json. " + BANK),
 "NT-7": ({}, "UNVERIFIED: no report totals learner + skill-job + executor cost per arm under a matched budget. "
              "Executor-side cost only is in full_report.json; environment actions went UP with skills (audit 3, F3)."),
 "MP-1": ({"implemented": [SMAP_I], "integrated": [SMAP_G], "functional": [res("smap_check"), SMAP_AUD]}, ""),
 "MP-2": ({"implemented": [SMAP_I], "integrated": [SMAP_G],
           "functional": [res("smap_check"), pt("smap/test_smap_audit_fixes.py", "smap/test_smap_audit2_fixes.py"), SMAP_AUD]}, ""),
 "MP-3": ({"implemented": [SMAP_I], "integrated": [SMAP_G],
           "functional": [pt("smap/test_smap_audit_fixes.py", "smap/test_smap_audit2_fixes.py"), SMAP_AUD]}, ""),
 "MP-4": ({"implemented": [SMAP_I], "integrated": [SMAP_G],
           "functional": [pt("smap/test_smap_audit2_fixes.py"), SMAP_AUD]}, ""),
 "MP-5": ({"implemented": [SMAP_I], "integrated": [SMAP_G], "functional": [res("smap_check")]},
          "'Where is the control located' has no answer in an API environment; no GUI environment was mapped live."),
 "MP-6": ({"empirical": [res("nav_bench")]},
          "Only a scripted toy benchmark exists; the live AutomationBench map-on/off test is in progress on swm3/map."),
 "OL-1": ({"implemented": [OL], "integrated": [OL], "functional": [CTL_AUD]},
          "test_control_online.py covers both the component and the live SWMv2.step path."),
 "OL-2": ({"implemented": [OL], "integrated": [OL], "functional": [CTL_AUD]}, ""),
 "OL-3": ({"implemented": [OL], "integrated": [OL], "functional": [CTL_AUD]}, ""),
 "OL-4": ({"implemented": [OL], "integrated": [OL], "functional": [OL]},
          "Empirical UNVERIFIED: the three-arm comparison exists with scripted executors only; no real task shows "
          "knowledge created mid-task changing a later action, for map, knowledge or skills."),
 "CN-1": ({"implemented": [CN_I], "integrated": [CN_G], "functional": CN_F}, "consolidation_v2 is off by default."),
 "CN-2": ({"implemented": [CN_I], "integrated": [CN_G], "functional": CN_F}, ""),
 "CN-3": ({"implemented": [CN_I], "integrated": [CN_G], "functional": CN_F}, ""),
 "CN-4": ({"implemented": [CN_I], "integrated": [CN_G], "functional": CN_F}, ""),
 "CN-5": ({}, "UNVERIFIED: only a synthetic benchmark exists (tests/swm2/consolidation/test_benchmark.py, "
              "results/swm3/consolidation_v2); no live long-stream on/off comparison. Paused by the user's priority order."),
 "WM-1": ({"implemented": [pt("wmeval/test_predictors.py")], "functional": [res("wmeval")]},
          "Integrated and empirical UNVERIFIED: the ladder is an offline evaluation; the live system uses the "
          "existing predictor."),
 "WM-2": ({"implemented": [pt("wmeval/test_splits.py", "wmeval/test_metrics.py")], "functional": [res("wmeval")]},
          "Empirical UNVERIFIED: no checker asserts a result of these evaluations (report: results/swm3/wmeval/report.md)."),
 "WM-3": ({"implemented": [pt("wmeval/test_context_advisor.py")]},
          "Integrated, functional, empirical UNVERIFIED: decision utility is an OFFLINE counterfactual replay; "
          "prediction is not on the action-selection path of any measured arm."),
 "RF-1": ({}, "UNVERIFIED: no machine-readable reproduction matrix file exists."),
 "RF-2": ({"implemented": [pt("control/test_control_presets.py")], "functional": [pt("control/test_control_presets.py")]},
          "Integrated UNVERIFIED on this host: R0/R1/R2 run end to end only in tests/swm2/slb3 (VM). R3-R6 have "
          "never been run live; R6 is a placeholder equal to R2."),
 "RF-3": ({}, "UNVERIFIED: D2 used 35 held-out tasks x 2 after 40 learning tasks, not the 100 / 100 protocol."),
 "RF-4": ({}, "UNVERIFIED: no world-understanding exam exists."),
 "RF-5": ({"empirical": [res("rf5")]}, ""),
 "EV-1": ({"implemented": [pt("slb3/test_slb3_env.py", vm=True)], "functional": [res("ev1")]},
          "Integrated UNVERIFIED on this host (the hold-out refusal test needs the ServeLearnBench venv in the VM)."),
 "EV-2": ({"functional": [res("prereg")]}, ""),
 "EV-3": ({}, "UNVERIFIED: results are per ServeLearnBench window, not at the 0/1/2/5/10/20/50/100 checkpoints."),
 "EV-4": ({}, "UNVERIFIED: no retention tolerance is registered and no backward-transfer measurement exists."),
 "EV-5": ({}, "UNVERIFIED: partial ablations only (R2B = no skills, R2BSn = no guard); none for map, examples, "
              "online learning, consolidation, predictor."),
 "EV-6": ({}, "UNVERIFIED: one store was built by Opus and used by ds-flash in D2 (no gain); no transfer of the "
              "current configuration's store across models."),
 "VR-1": ({}, "UNVERIFIED: mutation testing exists for the consolidation tests (17/17 killed) and is described "
              "for other components, but the CHECKERS registered here have not been mutation-tested."),
 "VR-2": ({}, "UNVERIFIED: three independent audit rounds exist (results/swm3/audit, audit2, audit3) but they "
              "cover components, not every requirement of this manifest."),
 "IN-1": ({"integrated": [VM_SLB]},
          "Implemented and functional UNVERIFIED: no per-component contribution instrumentation across all four "
          "representations; the measured arm does not use the predictor, the planner or online learning."),
 "IN-2": ({"functional": [pt(d, skips=True) for d in ("audit", "audit2", "audit3", "consolidation", "control", "core",
                                                        "experience", "learner", "policy", "runtime", "skills", "smap",
                                                        "wmeval")]},
          "macOS host suite only (VM-only tests are skipped and allowed here). No comparison against the baseline "
          "tag is made by this checker."),
}


def main():
    mp = HERE / "manifest.json"; man = json.loads(mp.read_text())
    lock = json.loads((HERE / "manifest.lock").read_text())
    ids = [r["id"] for r in man["requirements"]]
    assert sorted(ids) == sorted(lock["ids"]), "manifest ids differ from the lock"
    assert set(REG) == set(ids), f"registry / manifest mismatch: {set(REG) ^ set(ids)}"
    frozen = lambda: hashlib.sha256(json.dumps([[r["id"], r["area"], r["title"], r["dims"]]
                                                for r in man["requirements"]]).encode()).hexdigest()
    before = frozen()
    for r in man["requirements"]:
        chk, note = REG[r["id"]]
        for dim in chk:
            assert r["dims"].get(dim), f"{r['id']}: checker attached to dimension {dim!r}, which does not apply"
        r["checkers"], r["note"] = {d: list(c) for d, c in chk.items() if c}, note
    assert frozen() == before
    mp.write_text(json.dumps(man, indent=1) + "\n")
    n = sum(len(c) for r in man["requirements"] for c in r["checkers"].values())
    dims = sum(sum(r["dims"].values()) for r in man["requirements"])
    cov = sum(len(r["checkers"]) for r in man["requirements"])
    print(f"attached {n} checker commands; {cov} of {dims} applicable (requirement, dimension) cells have a checker")


if __name__ == "__main__":
    sys.exit(main())
