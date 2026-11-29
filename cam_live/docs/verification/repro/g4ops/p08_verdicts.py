"""G4-ops verdict source: notes per requirement; combined with the JUnit results of my runs into the report table and
docs/verification/verdicts_g4ops.json.  usage: python3 verdicts_src.py MANIFEST JUNIT... OUT_JSON OUT_MD_TABLE"""
import json, sys, xml.etree.ElementTree as ET

SHA = "2f550789e0600d78ea82a1347e75e30d7f8e3d71"
R = "docs/verification/repro/g4ops"
STAGING = f"{R}/out/staging_20261129T020302Z.json"
LIVE = f"{R}/out/p06_live_checks.json"
P01 = f"{R}/out/p01_live_records.json"
P03 = f"{R}/out/p03_reproduce.txt"
P04 = f"{R}/out/p04_g2_probes.txt"
P05 = f"{R}/out/p05_g2i_probes.txt"
G2F = f"{R}/out/p07_g2final_probes.txt"
CK = f"{R}/out/p02_checkpoint_load_7b9f026.json"
CKH = f"{R}/out/p02_checkpoint_load_2f55078.json"
JU = f"{R}/out/G4ops_default.xml"
JM = f"{R}/out/G4ops_marked.xml"
JP = f"{R}/out/G4ops_privileged.xml"

V = {
 "LX-02": ("partial", "No strategy in the shipped task files (probe: 5 shipped files clean) and the round-3 scan holds for what it covers, but G2F-1 still reproduces at 2f55078 (tasks.py unchanged since fdab7d3): 9 of 9 disguised variants are accepted by load_task(for_run=True) and reach learner_view while each plain control is refused (G4O-8). A deny-list over text CAM receives verbatim stays heuristic.", [G2F]),
 "LX-03": ("partial", "Membership verification holds in my re-runs (probe_verifier_live_source 10/10, probe_baseline_rejoin 4/4: members present at the start who leave and rejoin are excluded, newcomers count) and ran live: 4 signed outcomes in attempt 4 (0 members, 1 bot excluded, signature checked by the runtime). G2F-2 still reproduces: an older signed amendment applied after a newer one replaces it and the verifier signs FAILED on the superseded deadline (probe_assign_order 1, 1b; G4O-9).", [G2F, P04, LIVE]),
 "LX-04": ("partial", "Live attempt 4: the backbone-written choices named and described a community ('Genuine Community Hub', 'A community focused on mutual support, shared interests, and genuine engagement.', written 11 times) and created 12 generic channels (several duplicated) without reading which existed. A concept was proposed autonomously, but it is generic: no niche, no value proposition, no research behind it; attempts 1-3 proposed none.", [P01, LIVE]),
 "LX-05": ("failed", "Contradicted by the live runs: 0 navigations to an address in 368 decisions (attempts 1-4; attempt 4: open_tab with empty arguments, select_tab, scroll on blank tabs), 0 notes, no resource generated. The harness capability exists; the model does not research.", [P01]),
 "LX-06": ("partial", "Trial and error happens and enters the weights (attempt 4: frequent 49 and slow-adapter 3 updates with weight changes; failed and refused actions are experience records). No improvement from it: 56 of 92 decisions repeat an identical action, 21 writes fall inside a refusal's retry-after window, and CAM's learned score had weight 0 in every backbone_prior choice (G4O-2). The status claim '143 with a measured behavioural change' counts non-empty prediction_change; 30 updates carry behaviour_changed (G4O-7).", [LIVE, P01]),
 "LX-10": ("verified", "Files unchanged since fdab7d3. Acceptance tests re-run (default and browser marks); probe_dashboard 19/19 and probe_control_signed 9/9 re-run on my copy; the live stop of attempt 4 was a signed operator command applied by the runtime (control.json sig, operator_command event authenticated, learner checkpointed). G2F-3 (malformed thresholds) is judged under OP-03.", [JU, JM, P04]),
 "LX-11": ("failed", "Re-run at 2f55078 with every default on the real configuration (REPRODUCE.md section 5): exit 1, 15 of 16 checks hold (meta-update applied with meta-gradient 2.73 and a policy change, resource limit, recovery, held-out TV 0.489 -> 0.0 after restoring the weights), lock 793 s <= 840. approvals_exercised fails: in the 5 decisions of the approvals objective the default rule backbone_prior chose browser.select_tab x4 and browser.open_tab, so no approval was ever requested (G4O-1). A second run with --seed 1: 15 of 16, the same check fails (one approval requested for browser.fill, approved and executed, no second request, nothing rejected; lock 778 s). The CPU debug run fails the same check (15/16). Staging validation does not pass.", [STAGING, f"{R}/out/staging_seed1_20261129T024944Z.json", P03]),
 "LX-12": ("verified", "Files changed since the last verdict only in d1d06dc (an unavailable tool outside authorized_tools no longer blocks; its test passes). The live preflight ran against the running services at each launch and reported LIVE: READY with the accepted persistent_storage risk (attempt 4: run dir preflight.json = the evidence copy); offline every live item is named (planning 9/8, execution task 25/24, probe_preflight 7/7). Its use as level-3 evidence is a checker defect (G4O-3), not a preflight defect.", [JU, P04, P03]),
 "LX-14": ("partial", "Limits enforced and exhaustion checkpoints (tests; probe_limits_program 4 of 5 hold, check 3 obsolete as G2-final recorded); live: attempt 4 ended 'limit max_external_actions exhausted' at 60 of 60 with ckpt_00000093 and status exhausted, awaiting the operator. G2F-2 still reproduces: the boundary in force can be replaced by an older signed amendment (G4O-9).", [JU, P04, G2F, LIVE]),
 "LX-16": ("verified", "Separated persistent process: test_rt_separated passes (privileged, run from a copy the service uids can traverse; from the scratchpad the auth uid cannot reach /tmp/claude-0 — an environment limit, not a defect), and live attempt 4 ran 2 h 32 min as a detached supervisor with five services under their uids (supervisor.log: start order, learner exit 0 on the stop, clean termination).", [JP, JU]),
 "LX-17": ("partial", "Secondary metrics are separate quantities in the live outcomes (participation, operating cost, resource use, time; retention 'not measured' until the window; feedback not permitted). Usefulness of community resources is still reported as not measured (G2R-3b), and secondary.compute_s is the authorization ledger's per-action charge: 0.0 in all four live outcomes while the learner spent 2479 s (G4O-11).", [LIVE, JU]),
 "LX-18": ("partial", "After the signed live authorization CAM itself received the objective (byte-identical in all 368 decisions of attempts 1-4) and pursued it with its own loop: every task action was authorized for the learner uid; root authorized only the preflight's identity / permission reads; operator answers (attempts 1-2) were facts or declines. Not pursued until verified success or a genuine external blocker: every attempt ended at the planning task's decision / external-action limit (or a stop), 0 of 100 members; the experiment task was never run. In attempt 4 CAM's learned score had weight 0 in every choice (G4O-2). Signing by the development agent on the operator's chat approval: G4O-12.", [P01, LIVE]),
 "CM-02": ("verified", "cam-live init with the default factory cam_live.agent:build_agent (debug configuration): exit 0, state root, resolved configuration, dashboard token, initial checkpoint 'init'; --no-agent: exit 0. Acceptance tests pass. The F status 'partial' is stale (G4O-13).", [P03, JU]),
 "CM-04": ("verified", "The command works as documented: --mode staging executed on the real configuration (exit 1, report and evidence written, 793 s within --budget-s 840) and with --debug (exit 1, 15/16, 146 s, tiny backbone); --mode live refused with exit 2. Acceptance tests pass. Whether the validation passes is LX-11.", [STAGING, P03, JU]),
 "CM-06": ("verified", "cam-live run: the in-process LabWorld run (exit 0, 4 decisions, checkpoints) and the separated start (test_rt_separated) pass; live starts with a signed record were executed by attempts 1-4 (supervisor: services, task and record registered, live preflight against the services, learner started only when ready). Refusals tested. d1d06dc's preflight change has its own passing test.", [P03, JP, JU]),
 "CM-10": ("verified", "cam-live evaluate-transfer on a weights-only export of my LabWorld run: exit 0 in 12 s, executed, per-domain summary, fresh-process runs. Acceptance tests pass. The F status 'module is absent: exit 4' is stale (G4O-13).", [P03, JU]),
 "CM-13": ("partial", "REPRODUCE.md is the one place and its commands run as documented (26 executed on my copy, every exit code as stated), but it describes fdab7d3 while its header claims no later code commit (75 exist): stale configuration values (max_prompt_tokens 6144 vs 8192) and test counts (1679 vs 1934); the launch of attempts 3-4 from code snapshots is documented nowhere (G4O-4, G4O-5).", [P03]),
 "IN-01": ("partial", "The workstreams are wired into the running agent (acceptance tests pass; live attempt 4 ran the integrated agent: imagination, novelty, prior residual, information value, segment credit recorded per decision), but several integrated mechanisms are off by default (history-CPC, persistent chain, CB2 flags, proposer evidence) and the learned components had no weight in the live choices (G4O-2). The claim itself is partial.", [JU, LIVE]),
 "IN-02": ("verified", "The G, G2, G3 and G4 reports inspect actual code: findings cite file:line and are backed by probes that import the code under test (I re-ran 8 G2-runtime, 5 G2-integration and 4 G2-final probes on my copy; their results match what the reports say is still open or fixed).", [P04, P05, G2F]),
 "IN-03": ("verified", "Independent verification executes the required tests: each lens records its JUnit and probe runs (G2_*.md, G3_*.md, G4_learn.md); I re-ran the acceptance tests of my 39 requirements on my own copy (default, browser, slow and privileged marks).", [JU, JM, JP]),
 "IN-05": ("partial", "Commands documented and the executed sample holds (26 commands incl. section 15's help lines, count_params, plan-report with the run's code, the real-configuration validation of section 5). Not current: the header's 'no commit after fdab7d3 touches src' is false at 2f55078; stale values in sections 2.5 and 3; section 15's launch line is not how attempts 3-4 ran (snapshot launch undocumented), and its snapshot commands write bytecode into the snapshot (G4O-4, G4O-5).", [P03, STAGING]),
 "IN-06": ("verified", "KNOWN_FAILURES.md (to 5b91847) records the scientific failures and deployment blockers in my scope: live attempts 1-4 (KF-L01..L12), staging validation not passing (KF-D12), G2F-1/2/3, the G3 verdicts, no persistent volume and the rental end. Cosmetic: KF-L06 still describes attempt 4 as running (84 decisions).", ["docs/KNOWN_FAILURES.md"]),
 "IN-07": ("verified", "End-to-end pathway on the real configuration at 2f55078 (my staging run): predictions registered before 170 resolved outcomes, 49 delayed outcomes linked, internal rewards, 54/54 experiential and 6/12 adapter updates non-zero, held-out behaviour change TV 0.489 that restoring the weights removes, 1 meta-update applied with a non-zero meta-gradient; live attempt 4: Discord observations -> store (58/58) -> later contexts (57) -> weight updates (90 experience ids). Acceptance tests pass. No improvement is claimed or shown.", [STAGING, LIVE, JU]),
 "IN-08": ("verified", "Independent verification inspected the computer-use implementation (G_env, G_sec, G2_harness) and its connection to the neural training loop (G2_integration section 2: grounded browser actions -> experience -> updates on the real configuration; G3_act). My staging run's computer phase (7 decisions through the authorization service and executor) fed the same learner.", [STAGING]),
 "IN-09": ("partial", "The code is standalone (p05 checks 1, 2, 5 hold: no CAM Unified / Crucible / AgentRS module loaded or imported). The runtime environment is not: torch, transformers etc. load from /workspace/agentrs/.venv through _shared_base.pth (p05 check 3). (p05 check 4 failed only because my environment set CAM_LIVE_GPU_LOCK to the machine lock.)", [P05, JU]),
 "DL-02": ("verified", "MODEL_ARCHITECTURE.md matches the code: trainable counts re-measured on the CPU at 2f55078 equal param_counts_fe9460f.json key by key (total 74,956,535; the same numbers are in the attempt-4 checkpoint MANIFEST and my loaded copy); ~45 sampled claims and 328/328 citations hold. Minor inconsistencies (header and section 1.1 say not re-measured, debug counts and 'model alone' from fdab7d3, 'nn/ unchanged'): G4O-14.", [CK, f"{R}/out/docs_A/pc_vs_evidence.txt"]),
 "DL-04": ("partial", "Section 15 holds against the code (29 items, 56 numerical comparisons, the 20-row parameter table, math_check.py reproduced), but the document's promise that every contradicted statement of sections 1-14 is marked stale fails for 9 statements, among them the meta-gradient utility default ('return_to_go'; code 'direct') and the bootstrap formula without its information-value term (G4O-15).", [f"{R}/out/docs_B/num_checks.out", f"{R}/out/docs_B/repro_discrepancies.out"]),
 "DL-19": ("unverified", "No research report exists at 2f55078 (none in docs/; the live plan reports are CAM's own records and contain no research). Nothing to verify.", []),
 "DL-20": ("verified", "OPERATOR_RESOURCES.md states precisely what the code requires: offline preflights 9/8 (planning, launch check) and 25/24 (execution task) live items with the listed names, the 16 REQUIRED values, every command and option, launch_live.sh, the standing profile and the Discord scope. Minor omissions and misstatements (grounding_models not listed, '--dest required', publishing false, service-user creation): G4O-16.", [f"{R}/out/docs_A/pf_discord_100_accept.txt", f"{R}/out/docs_A/pf_planning_accept.txt"]),
 "OP-01": ("verified", "Storage guard: p03 checks 1-5 hold on my copy (save, promote, export_weights and export-checkpoint refused below the minimum, nothing written; the runtime pauses: acceptance tests pass). The agent.py changes since fdab7d3 do not touch the guard calls.", [P05, JU]),
 "OP-02": ("verified", "Retention: p03 checks 6-10 hold (newest 2 kept, optimizer state only in the newest, protected kept, symlinks not followed, learner promotions pruned); live attempt 4 kept ckpt_00000092 (no optim/) and ckpt_00000093 (optim/). Acceptance tests pass.", [P05, JU]),
 "OP-03": ("verified", "doctor's disk check uses storage.min_free_gb (p03 11; my doctor runs), dashboard health shows the guard level (probe_dashboard_storage 2-4), runtime guard (OP-01). G2F-3 still reproduces (string / null thresholds in the learner-written state.json -> 500, NaN -> 'ok'; G4O-10), minor.", [G2F, P05, JU]),
 "OP-04": ("verified", "The official-bot integration ran against the real API on the operator's server in live attempts 2-4 at code after a1cdc0e / 204e9d4 (attempt 4 at 7b9f026): 86 executor credential accesses, all for https://discord.com/api/v10; reads and writes executed (get_guild_settings 15, get_permissions 8, modify_guild 13, create_channel 12 ok), Discord errors classified (400 Invalid Form Body, 403 Missing Permissions); preflight identity / permission check live at each launch. The Gateway path was last exercised by the 2026-11-27 check. Staging acceptance tests pass.", [LIVE, JU]),
 "OP-05": ("verified", "Live (attempt 4): 58 of 58 observations of executed Discord actions are items of the learner's experience store, 57 are in later decision contexts (model input), 92 live experience records, and the frequent / slow updates used 90 experience ids, all in the store; staging p06 6/6 on my copy.", [LIVE, P05]),
 "OP-06": ("verified", "The request pathway works and grants nothing by itself (p02 14/14 on my copy: recorded, deduplicated, answered once as an operator-trust event, authorization state byte-identical, the action still denied); acceptance tests pass. Since 7b9f026 the default is passive (the tool is withheld from the decision loop per the redirection, section 3; attempt 4 wrote 28 passive-report lines and 0 requests) — the capability exists as the 'interactive' setting.", [P05, JU, LIVE]),
 "OP-07": ("verified", "Acceptance tests pass, including the privileged isolation test (run from a copy the service uids can traverse). Live attempt 4: only the executor uid accessed the bot credential (86 times, discord.com only); no Discord-token-shaped string in any learner-side record, store or blob (pattern count, nothing printed; other encodings not covered).", [JP, JU, LIVE]),
 "OP-08": ("partial", "Secret-scanned pushes hold (p01 8/8 on my copy, incl. G2I-16 zip and G2I-17 duplicate blob, now fixed). The record of what has no durable backup is correct when generated, but the milestone commit carries the 2026-11-27 completion status (durability '799f032 / 25 commits not on the remote'; truth at 2f55078: origin at 7b9f026, 13 commits not pushed), the current one is uncommitted (G4O-6); run data, the attempt-4 checkpoint and its learner stores have no off-instance copy (G4O-17).", [P05]),
 "OP-09": ("verified", "Files changed since the last verdict in the AU standing-authorization commits (6890c15, 433fe07, fcd8294, 6b5c270, 1270623); the 16 acceptance tests (incl. the three browser tests) pass on my copy; live: no browser or raw-request action on a Discord host in attempt 4, the bot credential used only with the Bot scheme destination discord.com/api/v10.", [JU, JM, LIVE]),
 "OP-10": ("partial", "Substantive evaluations on the full-size agent with open-ended generation exist and match their summaries (X0 5/9, X1 11/12, X5 5/8 at 257267c; amended X0 6/9, X1 10/12), but X2-X4 were not run, arms are unpaired (G3A-3; the later CB2 'paired' seeds are not paired either, G4-learn G4L-6) and no difference is readable. tests/eval passes on my copy.", [JU, "docs/evidence/S/v3/summary_x0.json", "docs/evidence/S/v6/summary_amended_vs_baseline.json"]),
 "OP-11": ("partial", "Mechanism holds: CAM received the operator's objective verbatim (every decision of attempts 1-4), its records are exported unedited (attempt-4 plan report regenerates identically from the run directory), and the development agent made no plan and took no task action. The deliverable does not exist: 0 notes, 0 research, 0 plan in every attempt; operator requests 2 / 14 / 7 / 0 (attempt 4 passive by default).", [P01, LIVE]),
}


def main():
    man, juf, out_json, out_md = sys.argv[1], sys.argv[2:-2], sys.argv[-2], sys.argv[-1]
    m = json.load(open(man))
    reqs = m["requirements"]
    reqs = reqs if isinstance(reqs, dict) else {r["id"]: r for r in reqs}
    res, seen = {}, {}
    for f in juf:
        for tc in ET.parse(f).getroot().iter("testcase"):
            name = tc.get("classname", "").replace(".", "/") + ".py::" + tc.get("name")
            st = "failed" if tc.find("failure") is not None or tc.find("error") is not None else \
                ("skipped" if tc.find("skipped") is not None else "passed")
            key = tc.get("name").split("[")[0]          # parametrized cases count under the test function
            prev = res.get(key)
            # a later passing run (the privileged re-run) replaces an earlier failure or skip; a skip never replaces a
            # result; within one parametrized function a failure of any case wins over its passes in the same file
            if prev is None or st == "passed" and prev in ("skipped", "failed") and f != seen.get(key) or \
                    st == "failed" and seen.get(key) == f or prev == "skipped" and st != "skipped":
                res[key] = st
            seen[key] = f
    verdicts, rows = {}, []
    for rid, (status, notes, ev) in V.items():
        tests = (reqs.get(rid) or {}).get("acceptance_tests", [])
        c = {"passed": 0, "failed": 0, "skipped": 0, "not run": 0}
        for t in tests:
            if "::" not in t:
                continue
            c[res.get(t.split("::")[-1], "not run")] += 1
        tl = f"{c['passed']}/{sum(c.values())} passed" + (f", {c['failed']} failed" if c['failed'] else "") + \
             (f", {c['skipped']} skipped" if c['skipped'] else "") + (f", {c['not run']} not run" if c['not run'] else "")
        if not [t for t in tests if "::" in t]:
            tl = "none named" if not tests else "directory: " + ", ".join(tests)
        verdicts[rid] = {"status": status, "by": "G4-ops", "commit": SHA, "supersedes": "all",
                         "notes": notes + f" Acceptance tests (my runs at 2f55078): {tl}.", "evidence": ev}
        rows.append(f"| {rid} | **{status}** | {tl} | {notes} |")
    json.dump(verdicts, open(out_json, "w"), indent=1, ensure_ascii=False)
    with open(out_md, "w") as f:
        f.write("| id | verdict | acceptance tests (mine) | basis |\n|---|---|---|---|\n" + "\n".join(rows) + "\n")
    from collections import Counter
    print(Counter(v["status"] for v in verdicts.values()), res and Counter(res.values()))


if __name__ == "__main__":
    main()
