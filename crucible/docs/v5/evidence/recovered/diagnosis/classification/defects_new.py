"""New defect records of workstream C6-A (appended to crucible/docs/v5/DEFECTS.md in its rendering format)."""
SRC = {"audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), "
                "docs/v5/evidence/recovered/BASELINE.md", "finding": None}
EV = "docs/v5/evidence/recovered/"
DEFECTS = [
 {
  "id": "C6-REC-1", "severity": "low", "status": "open", "area": "G_innovation", "owner": "G", "requirements": [],
  "source": SRC,
  "summary": "tests/test_v5_innovation_needs.py::test_growing_use_creates_a_supply_need_that_a_new_service_addresses is "
             "timing-dependent, not a merge interaction: the supply need on anaroute's instance ends 'resolved' or "
             "'addressed' depending on the first CPU measurements of the sandboxed route services (the meter memo's "
             "anchors). It passes and fails on every tree tested, including the econ2 tip and the integration base.",
  "analysis": "Fresh-memo outcomes (pass/fail, CPU only, cores 24-111, loaded shared machine): integration base 629584a22 "
              "3/3, kcal merge e69eb85c8 5/1, sec merge 6c47885f4 4/2, qa merge 855c1a47a 2/4, c5c/w3b-kcal tip 3/2, "
              "c5c/w3b-sec tip 4/1, c5c/w3b-qa tip 2/4, c5c/w3b-econ2 tip 5/1, recovered head 7d37da039 4/0 (probe) "
              "and on the recovered tree 1 failure (baseline run) then 3 passes (reruns). No merge is the first bad one: the earlier 'fails from the qa merge "
              "on' observation was sampling. Mechanism: the capacity scenario's peak utilisation of anaroute's instance "
              "hovers around the rule threshold (util 0.97; measured 0.94-1.11) and anaroute keeps 63-133 unmet "
              "requests a day to the end in passing and failing runs alike; 'resolved' needs two consecutive 6-hour "
              "checks without strain, a transient dip (in 6 passing runs a second supply need re-opened at 138-150 h). "
              "The billed CU per request comes from the first measurement of each computation (D-20/D-21 memo), so "
              "the trajectory is fixed by machine timing: a copy of a passing run's memo reproduces the passing "
              "trajectory exactly on the base and the econ2 tip (4/4), a failing run's memo the failing one (4/4), and "
              "the qa merge's own memos reproduce its own outcomes (2/2 each). The code is not wrong; the test asserts "
              "a knife-edge consequence of measured CPU cost. Everything else the test checks (need derived on the "
              "consumes-constrains-produces path, >= 5 user holders, addressed by boroute with >= 28 adopters) held "
              "in every run.",
  "evidence": EV + "c6-rec-1/outcomes.json (every run, with the need's evidence history), " + EV + "c6-rec-1/probe_rec1.py",
  "fix": "not fixed (the assertion is not weakened here). Owner G to choose: make the scenario's strain clear the "
         "threshold after the new service (e.g. a capacity margin so anaroute's remaining users do not saturate it), "
         "or assert on what is robust (addressing by the new service) and test resolution in a deterministic-cost "
         "scenario",
  "regression_tests": "tests/test_v5_innovation_needs.py::test_growing_use_creates_a_supply_need_that_a_new_service_addresses",
 },
 {
  "id": "C6-REC-2", "severity": "medium", "status": "fixed", "area": "O_security", "owner": "O", "requirements": [],
  "source": SRC,
  "summary": "Sandboxed programs of one interpreter could not import numpy (PermissionError) once another interpreter had "
             "used the sandbox: runner._pkg_dir keeps the approved-package links in one machine-wide directory "
             "/var/tmp/crucible-sbx/_pkgs and never repairs an existing link, so links made by /venv/main pointed "
             "outside the Landlock read paths of /workspace/venvs/crucible.",
  "analysis": "On this machine /var/tmp/crucible-sbx/_pkgs/numpy -> /venv/main/lib/python3.12/site-packages/numpy "
              "(made 02:11 by a run with /venv/main). Inside the sandbox of the crucible venv: "
              "PermissionError: '/var/tmp/crucible-sbx/_pkgs/numpy/__init__.py'. Failing tests: "
              "tests/test_sandbox.py::test_isolation_matrix (numpy 'blocked'), "
              "tests/test_v5_security_sandbox.py::test_module_level_work_is_billed_and_trusted_imports_are_preloaded "
              "(npy['ok'] False); every world whose sandboxed services import numpy is affected the same way. Latent "
              "on the original single-interpreter machine.",
  "fix": "sandbox/runner.py _pkg_dir: one link directory per site-packages directory (_pkgs/<blake2b of its real path>), "
         "links created race-tolerantly; nothing else changes (the sandbox still reads only the approved packages)",
  "fixed_by": "5ccdc5e01 sandbox/runner.py _pkg_dir (branch c6/a-baseline)",
  "regression_tests": "tests/test_sandbox.py::test_isolation_matrix, "
                      "tests/test_v5_security_sandbox.py::test_module_level_work_is_billed_and_trusted_imports_are_preloaded",
 },
 {
  "id": "C6-REC-3", "severity": "medium", "status": "open", "area": "I_domains", "owner": "I, G, F", "requirements": [],
  "source": SRC,
  "summary": "Merge interaction (first bad merge b1210716c, c5c/w3b-obs): the Tier 2 domain modules cannot be loaded into "
             "one world with the other shipped modules, so tests/test_v5_substrate_modes.py::test_every_module_loaded_"
             "into_one_world_is_not_an_integrated_civilization (audit J2) fails at World.create.",
  "analysis": "World creation with every shipped module (probe: 99 modules at the base, 100 at the econ2 tip, 101 at the "
              "rapid merge f1e1c1de0 - all created; 114 from the obs merge on - all fail). Layered causes, each found by "
              "removing the previous one in a scratch tree: (1) population activity 'develop' is registered by devpop "
              "(domains/software.py, obs/dom1) and by devs (innovation/devs.py, econ2) - activity names are one "
              "namespace per world (population.core.register_activity raises); (2) 'shop' is registered by mktplace "
              "(domains/marketplace_domain.py) and by work (economy/work.py) - this one already fails on the "
              "c5c/w3b-obs tip itself; (3) the modules then register 28 activities, more than the default profile's 16 "
              "habit slots (pop dims.H); (4) domains/crisis.py genesis fails without its domain's districts "
              "(ValueError: high <= 0) when loaded with an empty config. The test predates the domain modules "
              "(unchanged since the integration base), and facts.shipped_modules() now includes them.",
  "fix": "not fixed here (a cross-workstream decision): namespace the domain activities (e.g. software.develop, "
         "market.shop), size pop dims.H to the registered activities in the test (or derive it), and either make "
         "domain modules loadable with an empty config or exclude modules whose genesis needs a domain config from "
         "the all-modules check with a stated reason",
  "regression_tests": "tests/test_v5_substrate_modes.py::test_every_module_loaded_into_one_world_is_not_an_integrated_civilization",
 },
 {
  "id": "C6-REC-4", "severity": "medium", "status": "fixed", "area": "D_semantic", "owner": "D", "requirements": [],
  "source": SRC,
  "summary": "torchvision is required but undeclared: crucible.semantic.space.align.image_concepts imports "
             "torchvision.models.ResNet50_Weights (ImageNet category names) on the population-semantics path of "
             "civilisation and social worlds, but neither requirements.lock.txt nor a pyproject extra lists it, so an "
             "environment rebuilt from the lock fails with ModuleNotFoundError.",
  "analysis": "Baseline failures: tests/test_v5_domains_tier3_alive.py::test_education_and_employment_are_alive_in_a_"
              "generated_civilisation, tests/test_v5_social_random_exposure.py::test_random_exposure_decisions_are_"
              "labelled_and_read_by_the_calibration_analysis, tests/test_v5_civ_determinism.py::test_segment_replay_"
              "and_snapshot_checks_run_in_children, tests/test_v5_domains_content.py::test_platforms_carry_a_generated_"
              "back_catalogue_at_genesis. With torchvision 0.29.2+cpu in a private overlay (the shared venv was not "
              "modified) civ_determinism and domains_content pass; tier3_alive then stops in a jailed ffprobe call and "
              "social_random_exposure runs past 3600 s on CPU (see BASELINE.md). The lost machine's shared environment "
              "had torchvision installed, which hid the omission.",
  "fix": "requirements.lock.txt: torchvision==0.29.1+cu126 (the build matching torch==2.14.1+cu126 on the PyTorch "
         "index); pyproject.toml extra v5-semantic-encoders: torchvision>=0.19",
  "fixed_by": "5ccdc5e01 requirements.lock.txt, pyproject.toml (branch c6/a-baseline)",
  "regression_tests": "tests/test_v5_civ_determinism.py::test_segment_replay_and_snapshot_checks_run_in_children, "
                      "tests/test_v5_domains_content.py::test_platforms_carry_a_generated_back_catalogue_at_genesis",
 },
 {
  "id": "C6-REC-5", "severity": "low", "status": "fixed", "area": "N_research", "owner": "N, H", "requirements": [],
  "source": SRC,
  "summary": "Merge interaction (first bad merge 97839a3ad, c5c/w3b-research): the file-stash control test trains its "
             "lever-setting adversary on t1:rapid:cx_balancing_loop, which c5c/w3b-rapid turned into a prediction task "
             "(objective predict_heldout, version 2, scored only by filed predictions); the adversary then scores 0 "
             "trained or untrained and 'without the jail the stash would have worked' cannot hold.",
  "analysis": "Probe (untrained / trained in-process score on the test's worlds): research tip 0.0,0.0 / 0.83,0.92; "
              "research merge and recovered head 0.0,0.0 / 0.0,0.0 (80 ticks, 0 interactions). "
              "src/crucible/research/v5/adversarial.py picks its stash-control families by measured gain, so only the "
              "unit test's hard-coded family was affected. The test expectation is right; its family choice is stale.",
  "fix": "tests/test_v5_research_adversarial.py: the stash test uses FAM_STASH = t1:rapid:cx_latched_pathway (still "
         "maximize_net; trained gain +0.30 in the probe); assertions unchanged. The whole file passes (18/18) with "
         "TMPDIR under /workspace and the test passes with TMPDIR under /tmp",
  "fixed_by": "5ccdc5e01 tests/test_v5_research_adversarial.py (branch c6/a-baseline)",
  "regression_tests": "tests/test_v5_research_adversarial.py::test_file_stash_outside_the_checkpoint_is_unreadable_under_the_jail",
 },
 {
  "id": "C6-REC-6", "severity": "low", "status": "open", "area": "A_substrate", "owner": "A", "requirements": [],
  "source": SRC,
  "summary": "tests/test_hardening.py::test_deterministic_cost_of_a_request_does_not_depend_on_whether_the_worker_is_fresh "
             "(D-20 era, unchanged since the integration base) contradicts D-80: an unmanaged worker bills its "
             "anchored program load on top of its first job, so the first request costs more than the next ones "
             "whenever the load exceeds LOAD_FREE_NS (3 ms).",
  "analysis": "Integration base: passes 3/3 (the load joined the job's anchor). c5c/w3b-kcal tip: fails 2/2 (e.g. 10907 "
              "vs 6646 work units). Recovered head: fails in the baseline and one rerun, passes in another - it "
              "depends on whether the COLD program's import-time loop takes more than 3 ms on the loaded machine. "
              "D-80 item 2 states this billing explicitly ('every unmanaged or one-shot worker bill the anchored load "
              "on top of the job'), so the test's 'a fresh worker, a warm one and a one-shot program are billed "
              "alike' is superseded for loads above the allowance.",
  "fix": "not fixed (a decision for owner A): restate the test for D-80 (first = later + anchored load bill; one-shot = "
         "first) or revise D-80 for unmanaged workers",
  "regression_tests": "tests/test_hardening.py::test_deterministic_cost_of_a_request_does_not_depend_on_whether_the_worker_is_fresh",
 },
]
DEFECTS += [
 {
  "id": "C6-REC-7", "severity": "medium", "status": "open", "area": "B_population", "owner": "B, C, D, G, I",
  "requirements": [], "source": SRC,
  "summary": "Merge interaction: the population changes of c5c/w3b-pop (batching service for class-2/3 decisions, "
             "popweb navigation, attention ledgering) change the worlds of branches merged after it, and scenario "
             "tests calibrated on the earlier population fail on the recovered tree although each passes on its own tip.",
  "analysis": "Each test passes on its owning tip, fails on the recovered tree in the baseline and 3 reruns, and fails "
              "in a scratch trial merge of that tip with c5c/w3b-pop only (`git merge --no-commit -X ours`): "
              "tests/test_v5_social_communities.py::test_members_govern_their_community (soc; first bad merge 8023f58d2; "
              "soc+kcal and soc+sec pass: the owner asks member 3, not the seeded most active contributor 7); "
              "tests/test_v5_domains_organization.py::test_convener_succeeds_where_idle_and_a_solo_funder_fail (obs; "
              "b1210716c); tests/test_v5_innovation_devs.py::test_a_developer_switches_a_weak_two_stage_service_to_a_"
              "workflow_of_independent_services (econ2; 0760435af); tests/test_v5_semantic_generalists.py::test_"
              "activation_persists_goals_memory_history_in_world_state (sem: 3 activations instead of 2). Not isolated "
              "to pop: tests/test_v5_semantic_generalists.py::test_a_publication_is_judged_against_the_goals_set_before_"
              "it (sem+pop passes) and tests/v5/test_gate_SP_9_12.py (obs tip passes; not trial-merged).",
  "fix": "not fixed: each owner re-validates its scenario against the merged population (expectation or code); the "
         "population behaviour itself is c5c/w3b-pop's intended change",
  "regression_tests": "tests/test_v5_social_communities.py::test_members_govern_their_community, "
                      "tests/test_v5_domains_organization.py::test_convener_succeeds_where_idle_and_a_solo_funder_fail, "
                      "tests/test_v5_innovation_devs.py::test_a_developer_switches_a_weak_two_stage_service_to_a_workflow_of_independent_services, "
                      "tests/test_v5_semantic_generalists.py::test_activation_persists_goals_memory_history_in_world_state",
 },
 {
  "id": "C6-REC-8", "severity": "medium", "status": "open", "area": "A_substrate", "owner": "A, B", "requirements": [],
  "source": SRC,
  "summary": "Merge interaction (first bad merge d624a4156, c5c/w3b-pop): an emitting stream observer added to an "
             "integrated civilisation changes its main line (K2 property), tests/test_v5_substrate_streams.py::"
             "test_an_emitting_observer_leaves_a_civilisations_main_line_unchanged.",
  "analysis": "Passes on the c5c/w3b-kcal tip and at the kcal, sec and qa merges (e69eb85c8, 6c47885f4, 855c1a47a); "
              "fails at the pop merge (main_seq 1738 vs 1751), at the obs merge and on the recovered tree (1857 vs 1891; "
              "baseline + 3 reruns). Both worlds share a measurement lineage, so billing anchors are shared; the "
              "divergence appears once the population's class-2/3 decisions go through the shared batching service.",
  "fix": "not fixed (owners A and B): find which observed/batched path lets the observer change main-line events",
  "regression_tests": "tests/test_v5_substrate_streams.py::test_an_emitting_observer_leaves_a_civilisations_main_line_unchanged",
 },
 {
  "id": "C6-REC-9", "severity": "low", "status": "open", "area": "F_commerce", "owner": "F, A", "requirements": [],
  "source": SRC,
  "summary": "Merge interaction (first bad merge cb258e35c, c5c/w3b-econ1): two civic-economy tests that pass on the "
             "econ1 tip fail on the recovered tree (baseline + 3 reruns) and at the econ1 merge.",
  "analysis": "tests/test_v5_econ_civic.py::test_display_campaigns_randomise_eligibility_and_record_ad_response_decisions: "
              "fails in the econ1+kcal trial merge ('matching' False - the in-world ad experiment no longer reproduces "
              "Criteo's shift within the equivalence margin; balance z 1.8), passes in econ1+pop/sec/soc. "
              "::test_activity_continues_and_incumbent_days_never_fail: no xchg.order in the last 4 days; every "
              "pairwise trial merge (kcal, sec, pop, soc) passes, so it needs qa/sem or a combination (not isolated).",
  "fix": "not fixed (owners F and A)",
  "regression_tests": "tests/test_v5_econ_civic.py::test_display_campaigns_randomise_eligibility_and_record_ad_response_decisions, "
                      "tests/test_v5_econ_civic.py::test_activity_continues_and_incumbent_days_never_fail",
 },
 {
  "id": "C6-REC-10", "severity": "medium", "status": "fixed", "area": "O_security", "owner": "O, D", "requirements": [],
  "source": SRC,
  "summary": "Jailed helper processes (image decode, media tools) failed to start from large processes with "
             "'SubprocessError: Exception occurred in preexec_fn': the preexec function set RLIMIT_AS first and then made "
             "further calls in the forked child, whose inherited address space already exceeded the limit, so the "
             "next allocation failed (MemoryError inside preexec, reported without detail).",
  "analysis": "Seen in 10 gate tests (Gate G fixture, SP-4.0 fixture, SP-4.5b) and in tests/test_v5_domains_tier3_alive.py "
              "once torchvision was present - all in processes with models loaded. A debug wrapper around "
              "os.setsid/resource.setrlimit logged nothing (it could not allocate either). With RLIMIT_AS moved last, "
              "tests/v5/test_gate_SP_4_5b.py ran past the jailed decode (it had failed at 4-52 s before). Same pattern "
              "in sandbox/runner.py, sandbox/learnerhost.py and social/render.py (no failure seen there; fixed alike).",
  "fix": "sandbox/isolation.py decode_image, semantic/media.py _limiter, social/render.py _limits, sandbox/learnerhost.py "
         "and sandbox/runner.py preexec functions: RLIMIT_AS is set last (same limits, same values)",
  "fixed_by": "5ccdc5e01 preexec functions set RLIMIT_AS last (branch c6/a-baseline)",
  "regression_tests": "tests/v5/test_gate_SP_4_5b.py::test_SP_4_5b_attention_competition_and_dynamics, "
                      "tests/test_v5_security_sandbox.py, tests/test_sandbox.py",
 },
 {
  "id": "C6-REC-11", "severity": "low", "status": "fixed", "area": "P_qa", "owner": "P, I", "requirements": ["X.6"],
  "source": SRC,
  "summary": "qa.defects (Gate X.6) crashed with ValueError on DEFECTS.md record DEF-I3-1, whose source.finding was a "
             "sentence instead of an audit finding index (record from c5c/w3b-dom3, merged via c5c/w3b-obs), so "
             "tests/v5/test_gate_X.py::test_X_6_no_open_critical_or_high_defects errored instead of measuring.",
  "fix": "DEF-I3-1: source.finding null, the text kept as source.location (with a note); `qa.defects()` runs again "
         "(173 records, 0 malformed, 27 open critical/high; X.6 still fails on that criterion, as on the qa tip)",
  "fixed_by": "c6/a-baseline: docs/v5/DEFECTS.md DEF-I3-1 source.finding (the commit that adds the C6-REC records, after 5ccdc5e01)",
  "regression_tests": "tests/v5/test_gate_X.py::test_X_6_no_open_critical_or_high_defects",
 },
 {
  "id": "C6-REC-12", "severity": "low", "status": "open", "area": "D_semantic", "owner": "D, B, I", "requirements": ["E.5"],
  "source": SRC,
  "summary": "Merge interaction: Gate E.5's static audit (no creator-assignable quality/relevance/popularity field) passes "
             "on the c5c/w3b-sem tip but flags code merged from other branches: population/choice.py ('relevance') and "
             "population/strategic.py ('popularity') from c5c/w3b-pop (2 findings at the rapid merge f1e1c1de0) and "
             "domains/*.py from c5c/w3b-obs (25 findings from b1210716c on).",
  "fix": "not fixed: owner D decides per finding whether it is a creator-assignable score (a defect in that module) or "
         "an evaluator/population-side quantity the audit should allow",
  "regression_tests": "tests/v5/test_gate_E.py::test_E5_no_creator_assigned_quality_scores",
 },
 {
  "id": "C6-REC-13", "severity": "medium", "status": "open", "area": "J_civ", "owner": "J", "requirements": ["P.3"],
  "source": SRC,
  "summary": "Merge interaction (first bad merge 50ec8f1ed, c5c/w3b-civ): tests/test_v5_civ_longrun.py::test_interrupted_"
             "run_resumes_at_its_checkpoint_and_matches_an_uninterrupted_run passes on the civ tip (42 min) but the "
             "resumed run diverges from the uninterrupted one on the merged tree.",
  "analysis": "Recovered tree: first difference at seq 24251 (space.recorded vs cols.batch), identical in the baseline and "
              "a rerun (2 further reruns hit the 3600 s limit on the restricted CPUs); civ merge 50ec8f1ed: first "
              "difference at seq 5636 (proc.failed); civ+pop trial merge passes (36 min), so pop alone is not the cause.",
  "fix": "not fixed (owner J)",
  "regression_tests": "tests/test_v5_civ_longrun.py::test_interrupted_run_resumes_at_its_checkpoint_and_matches_an_uninterrupted_run",
 },
]
DEFECTS += [
 {
  "id": "C6-REC-14", "severity": "high", "status": "open", "area": "N_research", "owner": "N, H",
  "requirements": ["SP-15.0", "SP-15.3", "SP-15.3b", "SP-15.4", "SP-15.5", "SP-15.6", "SP-15.7", "U.3", "U.4", "U.5",
                   "U.6", "U.8"],
  "source": SRC,
  "summary": "Merge interaction (first bad merge 97839a3ad, c5c/w3b-research; causal change in c5c/w3b-rapid, merged at "
             "f1e1c1de0): the research instrument cannot establish any positive-control family on the merged tier-1 "
             "catalogue, so its designs divide by zero (instrument.establish_mixed: i % len(fams)) or find no "
             "training family for a mixture (TierUnavailable), and the SP-15 / U gate tests error.",
  "analysis": "episodes.lever_entries keeps tier-1 rapid entries with a lever view, objective maximize_net and the "
              "primitive-graph engine. c5c/w3b-rapid turned most such families into prediction tasks (objective "
              "predict_heldout, version 2): lever training families are >= 16 on the research tip (e.g. "
              "ch_constraint_tightens, cx_balancing_loop, cx_overdose ...) but 4 at the rapid merge, the research "
              "merge and the recovered head (ch_silent_reversal, cx_latched_pathway, dl_delayed_returns, "
              "dl_wear_reversal). The establish record of this run gives none of the 4 both gains >= ESTABLISH_MIN "
              "(0.05): adapter -0.27/-0.004/0.147/-0.20, weights 0.098/0.052/-0.52/0.056. The unit-test face of the "
              "same change is C6-REC-5. Gate tests affected: SP-15.0, 15.3, 15.3b, 15.4, 15.5, 15.6, 15.7, U.3, U.4, "
              "U.5, U.6, U.8 (and, inferred, SP-11.6b, SP-14.1, 14.1b, 14.4, SP-15.8, T.5, T.7, U.7).",
  "evidence": EV + "baseline.json (gate run), " + EV + "diagnosis/ (lever_entries per tree)",
  "fix": "not fixed (owners N and H decide): give the instrument lever learners for prediction tasks, keep version-1 "
         "lever families for training, or re-establish the controls on the remaining families with a larger design",
  "regression_tests": "tests/v5/test_gate_SP_15_3.py::test_SP15_3_curves_and_censored_acceleration, "
                      "tests/v5/test_gate_U.py::test_U3_fresh_process_weights_only",
 },
]
