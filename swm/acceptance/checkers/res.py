#!/usr/bin/env python3
"""Acceptance checkers that read COMMITTED result files (no model call, no VM, no network).

    python acceptance/checkers/res.py <check name>

Exit 0 PASS | 1 FAIL | 77 BLOCKED (infrastructure or access blocker, reason printed) |
78 PENDING (the evidence this requirement needs has not been produced yet; run_checkers reports UNVERIFIED).
A missing input file is exit 78, never a pass. Every check prints the numbers it judged and its limits.

Limits that apply to every live-run check here (audit round 3, results/swm3/audit3/FINDINGS.md):
* the live ServeLearnBench results are `banking_l1` only, a DEVELOPMENT scenario whose test sets were seen by
  predecessors of the measured code (windows 0-1 before the criteria were fixed);
* the old notes arm R1 is not a fair notes baseline, so no check compares against R1 as "notes";
* `own_actions` is neither executor effort nor environment load, so no check uses it as an efficiency claim.
"""
from __future__ import annotations
import glob, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # swm/
R3 = ROOT / "results" / "swm3"
SLB = R3 / "slb"
FULL = ["p3x_slb_full_m1", "p3x_slb_full_m2"]  # the two pre-registered full banking_l1 streams
HELD_OUT = ("banking_l3", "retail_l2", "retail_l3", "pitch_l1", "pitch_l2", "pitch_l3")
FINAL = SLB / "p3x_slb_final_report.json"  # written only by the pre-registered sealed-scenario run


class Pending(Exception): pass
class Blocked(Exception): pass


def need(p: Path) -> Path:
    if not p.exists(): raise Pending(f"missing input {p.relative_to(ROOT)}")
    return p

def jload(p): return json.loads(need(Path(p)).read_text())
def rows(p): return [json.loads(l) for l in need(Path(p)).read_text().splitlines() if l.strip()]
def test_rows(run, arm=None):
    fs = sorted(glob.glob(str(SLB / run / "rows_shard*.jsonl")))
    if not fs: raise Pending(f"no test rows for {run}")
    return [r for f in fs for r in rows(f) if arm is None or r["arm"] == arm]
def ok(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg); return bool(cond)


def backfill():
    """EX-7: historical episodes of two real stores re-extracted; every full-score episode accounted for."""
    good = True
    for name in ("audit_system.json", "audit_system_R1.json"):
        a = jload(R3 / "backfill_v3" / name); acc = a["accounted"]
        good &= ok(a["ok"] and not a["violations"] and not a["malformed_jobs"], f"{name}: audit ok, no violations")
        good &= ok(sum(acc.values()) == a["full_score_episodes"] > 0,
                   f"{name}: accounted {acc} == full-score episodes {a['full_score_episodes']}")
        good &= ok(set(a["jobs"]) == {"extract:done"}, f"{name}: jobs {a['jobs']}")
    return good


def xp_live():
    """EX-1: in the live banking_l1 streams every full-score serving episode has an experience record created or
    an explicit association with a retained one."""
    good, pending = True, 0
    for run in FULL:
        for arm in ("R2B", "R2BS"):
            s = rows(SLB / run / f"serving_{arm}_r1.jsonl"); full = [r for r in s if r["score"] == 1.0]
            pend = [r["ref"] for r in full if str(r.get("xp")) == "pending"]
            bad = [r["ref"] for r in full if r["ref"] not in pend
                   and not re.match(r"positive:(created|associated)", str(r.get("xp")))]
            good &= ok(full and not bad, f"{run} {arm}: {len(full)} full-score serving episodes, {len(bad)} with no "
                                         f"record and no queued job, {len(pend)} logged as 'pending'")
            pending += len(pend)
    if good and pending:
        raise Pending(f"{pending} full-score episodes (R2B streams) were logged while their extraction job was still "
                      "queued; no committed artifact (a pipeline audit of those system roots) shows the jobs "
                      "completed. Run the experience audit on the archived systems to settle this.")
    return good


def xp_neg_live():
    """EX-6: failed live episodes produced labelled negative records."""
    n = 0
    for run in FULL:
        s = rows(SLB / run / "serving_R2BS_r1.jsonl")
        n += sum(str(r.get("xp")).startswith("negative:") for r in s if r["score"] < 1.0)
    return ok(n > 0, f"{n} failed live serving episodes carry a negative experience label")


def skills_live():
    """SK-6: live banking_l1: skills admitted automatically during serving (no manual status edit: the admission
    event is written by the auto job after the L2 rung), then executed with a verified outcome on frozen test
    tasks by a separate process that loaded the window snapshot (restart)."""
    good = True
    for run in FULL:
        ev = rows(SLB / run / "skills_events_R2BS_r1.jsonl")
        adm = [e for e in ev if e["kind"] == "auto_admitted"]
        good &= ok(adm and all(e["status"] == "admitted_L2" and e["instances"] >= 2 for e in adm),
                   f"{run}: {len(adm)} automatic admissions, each admitted_L2 on >= 2 instances")
        vr = rows(SLB / run / "skills_skill_runs_R2BS_r1.jsonl")
        good &= ok(vr and {r["backend"] for r in vr} == {"nsbox"}, f"{run}: {len(vr)} validation runs, all on nsbox")
        t = test_rows(run, "R2BS"); used = [r for r in t if r["skill_succeeded"] > 0]
        good &= ok(all(r["status"] == "ok" and r["phase"] == "test" for r in t), f"{run}: {len(t)} test rows ok")
        good &= ok(len(used) >= 0.5 * len(t), f"{run}: skill succeeded in {len(used)}/{len(t)} test tasks")
        good &= ok(all(r["score"] == 1.0 for r in used) or sum(r["score"] for r in used) / len(used) >= 0.9,
                   f"{run}: verifier score on tasks that used a skill {sum(r['score'] for r in used) / max(1, len(used)):.3f}")
        good &= ok(sum(r["skill_unverified"] for r in t) == 0, f"{run}: no skill use left unverified")
    print("limits: banking_l1 only (development scenario); test tasks are unseen by the learning stream but the "
          "scenario's test sets were seen by predecessors of this code")
    return good


def skills_nsbox_live():
    """SK-2 (integrated): the live runs executed generated Python only inside the Linux namespace sandbox."""
    good = True
    for run in FULL:
        vr = rows(SLB / run / "skills_skill_runs_R2BS_r1.jsonl")
        good &= ok(vr and {r["backend"] for r in vr} == {"nsbox"} and all(r.get("mac") for r in vr),
                   f"{run}: {len(vr)} MAC-signed validation runs, backends {sorted({r['backend'] for r in vr})}")
    return good


def accept_skills_live():
    """SK-6 (functional): experiments/swm3/accept_skills.py verdict recorded on a live system root."""
    d = jload(SLB / "p3x_slb_skills_w0c" / "accept_skills_S_r1.json")
    full = [k for k, v in d["skills"].items() if all(isinstance(x, dict) and x.get("ok") for x in
            (v.get(c) for c in ("admitted_through_library_api", "resolvable_real_instance_evidence",
                                "contract_with_pre_and_post", "contract_passed_the_non_vacuity_rung",
                                "execute_use_with_postconditions_true")))]
    return (ok(d["verdict"] == "PASS" and d["exit_code"] == 0, f"verdict {d['verdict']} exit {d['exit_code']}")
            & ok(d["backend"] == "nsbox" and d["mechanics_only"] is False, f"backend {d['backend']}, live origin")
            & ok(len(full) >= 1, f"skills meeting all five criteria: {full}"))


def contracts_live():
    """CT-2 (integrated): in live test episodes every skill invocation is accounted for by a checked outcome
    class, and none is reported as a success without a verified postcondition."""
    good = True
    for run in FULL:
        t = test_rows(run, "R2BS")
        parts = ("skill_succeeded", "skill_refused_precondition", "skill_refused_other",
                 "skill_postcondition_failed", "skill_failed_other", "skill_unverified")
        att = sum(r["skill_attempted"] for r in t); tot = {p: sum(r[p] for r in t) for p in parts}
        good &= ok(att > 0 and att == sum(tot.values()), f"{run}: attempted {att} == {tot}")
        good &= ok(tot["skill_unverified"] == 0, f"{run}: unverified successes {tot['skill_unverified']}")
    return good


def ctl_live():
    """NT-4 (integrated): the utilization controller ran on the live path (decisions logged per episode)."""
    good = True
    for run in FULL:
        s = rows(SLB / run / "serving_R2BS_r1.jsonl"); n = sum(r["ctl_decisions"] > 0 for r in s)
        good &= ok(n >= 0.9 * len(s), f"{run}: controller decisions logged in {n}/{len(s)} serving episodes")
        zero = sum(r["ctl_decisions"] > 0 and r["ctl_items"] == 0 for r in s)
        good &= ok(zero > 0, f"{run}: {zero} episodes where the controller selected nothing (zero-selection is normal)")
    return good


def _ci(pair, metric="score_all", key="full"):
    d = jload(SLB / "p3x_slb_full_m1" / "full_report.json"); return d["paired_ci95"][key][pair][metric]


def nt6_dev():
    """NT-6 development evidence: learned (R2BS) minus plain (R0), paired, lower CI bound > 5 points, on the
    pooled test set and separately on windows 2 and 3 (not seen before the criteria were fixed)."""
    good = True
    for key in ("full", "full_w2", "full_w3"):
        est, lo, hi, n = _ci("R2BS-R0", key=key)
        good &= ok(lo > 5.0, f"{key}: R2BS - R0 = {est:+.2f} [{lo:+.2f}, {hi:+.2f}] (n={n}); threshold lo > +5")
    print("limits: banking_l1 only; development scenario; the pre-registered criterion K4 named R1 (which scores "
          "like plain), R0 is the plain agent of the same run; one R0 pass")
    return good


def nt5_ab_d2():
    """NT-5: the only measurement of a learned store against a FRESH SWM (AutomationBench D2, 35 tasks x 2)."""
    c = jload(R3 / "dev2" / "summary.json")["paired_diff_cluster_ci95"]
    est, lo, hi, n = c["fresh2-r2:score"]
    print("note: this is the three-component store of 2026-12-12 (D2), not the current R2BS configuration; "
          "R2BS has not been measured against a fresh-SWM arm on any benchmark")
    return ok(hi < 0, f"learned - fresh = {-est:+.4f} [{-hi:+.4f}, {-lo:+.4f}] (n={n} tasks); needs lower bound > 0")


def final_sealed():
    """The pre-registered final run on the sealed scenarios."""
    if not FINAL.exists():
        raise Pending(f"{FINAL.relative_to(ROOT)} does not exist: the sealed scenarios {HELD_OUT} have not been "
                      "run (configuration not frozen yet)")
    d = json.loads(FINAL.read_text())
    return ok(bool(d.get("criteria")) and all(c["pass"] for c in d["criteria"].values()), f"criteria {d.get('criteria')}")


def smap_check():
    """MP-1/2/5: the checker's verdict on maps built from the recorded steps of two real AutomationBench stores."""
    good = True
    for name in ("round2A_check.json", "R1_check.json"):
        c = jload(R3 / "smap_v3" / name)
        good &= ok(c["ok"] and c["verified"] and not c["errors"] and not c["missing_kinds"], f"{name}: ok, verified")
        good &= ok(all(c["queries"].values()), f"{name}: queries {c['queries']}")
        good &= ok(c["dangling_references"] == 0 and c["evidence"]["refs_unresolved"] == 0,
                   f"{name}: {c['evidence']['refs']} evidence references, 0 unresolved")
        ra = c["route_audit"]
        good &= ok(ra["precision"] == 1.0 and not ra["invalid"], f"{name}: route audit {ra['valid']}/{ra['sampled']} valid")
        rep = c["representation"]
        good &= ok(all(rep[k] > 0 for k in ("entity_schemas", "operations_with_params", "preconditions",
                                             "relationships", "transitions_with_evidence", "failure_modes")),
                   f"{name}: representation {rep}")
    print("limits: offline build from recorded episodes (API environment); says nothing about benefit to an agent")
    return good


def nav_bench():
    """MP-6 mechanics: scripted navigation in TOY environments with and without the map. Not a live result."""
    res = jload(R3 / "smap" / "nav_benchmark.json")["results"]; good = True
    for b, r in res.items():
        for env in ("api", "gui"):
            m, n = r[f"{env}/map"], r[f"{env}/no_map"]
            good &= ok(m["success"] >= n["success"] and m["mean_steps"] <= n["mean_steps"]
                       and m["invalid_actions"] <= n["invalid_actions"],
                       f"{b} {env}: map {m['success']}/{m['tasks']} in {m['mean_steps']} steps vs no map "
                       f"{n['success']}/{n['tasks']} in {n['mean_steps']}")
    raise Pending("toy benchmark above " + ("holds" if good else "FAILS") +
                  "; the live map-on vs map-off comparison on AutomationBench has not produced a result file")


def wmeval():
    """WM-1 / WM-2: the predictor ladder was evaluated with the frequency baselines kept, on the wider splits."""
    w = jload(R3 / "wmeval" / "report.json"); good = True
    want = {"b_unseen_action_arg", "c_unseen_entity_ids", "e_context_dependent", "g_multistep", "f_learning_curve",
            "h_synthetic_connectivity_flip", "d_heldout_tasks"}
    good &= ok(want <= set(w["splits"]), f"splits present: {sorted(want & set(w['splits']))}")
    text = json.dumps(w)
    good &= ok(all(f'"W{i}"' in text for i in range(6)), "models W0..W5 all reported")
    good &= ok(w["meta"]["reference"] == "W1" and w["meta"]["bootstrap"] >= 1000, f"reference {w['meta']['reference']}")
    return good


def d2_table():
    """NT-1: the diagnostic arms were run on paired tasks (AutomationBench, 35 tasks x 2 repetitions)."""
    d = jload(R3 / "dev2" / "summary.json"); arms = d["per_arm"]
    ok70 = [a for a, v in arms.items() if v["n"] >= 35]
    print("arms:", {a: (v["n"], v["score"]) for a, v in arms.items()})
    print("note: the directive's P0-P11 list is covered only in part (no length-matched irrelevant-context arm, "
          "no skills-only arm in this table)")
    return ok(len(ok70) >= 8 and {"plain", "fresh2", "notes", "r2"} <= set(arms), f"{len(ok70)} arms with n >= 35")


def nt3():
    """NT-3: the diagnosis tables exist and are non-empty."""
    good = True
    for f in ("q2_13_task_causes.csv", "q3_category_counts.csv", "per_task_scores.csv", "injection_per_episode.csv"):
        p = need(R3 / "dev2" / "diagnosis" / f); n = len(p.read_text().splitlines())
        good &= ok(n > 1, f"{f}: {n} lines")
    return good


def sk8():
    """SK-8: no SWM3 code or acceptance configuration excludes the skill kind."""
    hits = [str(p.relative_to(ROOT)) for d in ("experiments/swm3", "src/swm2")
            for p in (ROOT / d).rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".sh")
            and p.name != "res.py" and "kinds_blocked" in p.read_text(errors="ignore")
            and not re.search(r"replaces the ``kinds_blocked", p.read_text(errors="ignore"))]
    return ok(not hits, f"files under experiments/swm3 and src/swm2 that use kinds_blocked: {hits}") \
        & ok((ROOT / "experiments/swm3/accept_skills.py").exists(), "accept_skills.py present")


def ev1():
    """EV-1: no committed SWM3 result directory or plan names a held-out scenario."""
    bad = [str(p.relative_to(ROOT)) for p in R3.rglob("*") if any(h in p.name for h in HELD_OUT)]
    for p in SLB.glob("*/plan.json"):
        t = p.read_text()
        bad += [f"{p.relative_to(ROOT)}:{h}" for h in HELD_OUT if f'"scenario": "{h}"' in t]
    return ok(not bad, f"held-out scenario names in results/swm3: {bad}")


def prereg():
    """EV-2: each measured SWM3 run family has a pre-registration file, and the full report used a seeded
    bootstrap."""
    good = True
    for f in ("dev2/PREREG.md", "slb/p3x_slb_block_PREREG.md", "slb/p3x_slb_thick_PREREG.md",
              "slb/p3x_slb_policy_PREREG.md", "slb/p3x_slb_full_PREREG.md", "slb/p3x_slb_fair_PREREG.md",
              "slb/p3x_slb_gen_PREREG.md"):
        good &= ok((R3 / f).exists() and (R3 / f).stat().st_size > 1000, f"{f} present")
    d = jload(SLB / "p3x_slb_full_m1" / "full_report.json")
    good &= ok(d["resamples"] >= 1000 and d["seed"] and all(len(v) == 4 for v in d["paired_ci95"]["full"]["R2BS-R0"].values()),
               f"paired CIs from {d['resamples']} seeded resamples")
    print("limit: this checks that the files exist, not that each was committed before its first paid call")
    return good


def rf5():
    """RF-5: ServeLearnBench evaluated; OSWorld and ApprenticeBench blocked."""
    d = jload(SLB / "p3x_slb_full_m1" / "full_report.json")
    if not ok(d["pooled_full"]["R2BS"]["n"] >= 100, f"ServeLearnBench banking_l1 evaluated, n={d['pooled_full']['R2BS']['n']}"):
        return False
    raise Blocked("ApprenticeBench is not released (no environment, tasks or grader are public: "
                  "archaeology/A_neocognition.md 2.5); OSWorld has no adapter or VM image in this repository")


CHECKS = {f.__name__: f for f in (backfill, xp_live, xp_neg_live, skills_live, skills_nsbox_live, accept_skills_live,
                                  contracts_live, ctl_live, nt6_dev, nt5_ab_d2, final_sealed, smap_check, nav_bench,
                                  wmeval, d2_table, nt3, sk8, ev1, prereg, rf5)}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in CHECKS: sys.exit(f"unknown check {name!r}; known: {sorted(CHECKS)}")
    print(f"[{name}] {(CHECKS[name].__doc__ or '').strip()}")
    try:
        sys.exit(0 if CHECKS[name]() else 1)
    except Pending as e:
        print(f"PENDING: {e}"); sys.exit(78)
    except Blocked as e:
        print(f"BLOCKED: {e}"); sys.exit(77)
