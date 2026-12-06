# Crucible 5.0 defect register

Machine-readable: every defect is one ```json block below with the fields id, severity (critical | high | medium |
low), status (open | fixed | duplicate | not_a_defect), area, summary, source (the audit file and finding index it came
from), owner and requirements; a fixed defect names what fixed it (`fixed_by`) and its regression tests, a duplicate or
not-a-defect its `resolution`. Gate X.6 counts open critical and high defects (`qa.defects`) and requires every
critical finding of every audit in docs/v5/audit/ to be registered here. Severity of an audit's critical findings is
"critical" unless re-triaged with a recorded reason.

Register opened by workstream P on 2026-11-26 from the recovery audit (docs/v5/audit/*.json `critical_findings`, the
B_population verdict) and P's own findings.

Re-validation duty (wave 3b, DECISION_LOG D-83; `qa.defect_revalidation`, reported by Gate X.6): many defects of the
recovery audit were addressed by later waves but are still `open`. Every open defect must carry, in `revalidations`,
a re-validation by one of its owners made at or after the commit below (the start of the current wave): its verdict
(`still_open`, `fixed`, `not_reproducible`), the reason and, where possible, the evidence (a test or command). A defect
is closed (`status: fixed`) only with what fixed it (`fixed_by`, starting with a commit in the integration history)
and regression tests that exist in the tree (`regression_tests`); an owner's `fixed` verdict alone never closes it.
Commands (from `crucible/`): `PYTHONPATH=src python -m crucible.acceptance.v5 defects check [--owner X]`,
`... defects revalidate --id DEF-X-n --by X --verdict still_open --reason "..." [--evidence ...]`,
`... defects close --id DEF-X-n --fixed-by "<commit> <what>" --regression-test tests/...::test_name`.
When a new wave starts, the orchestrator moves the commit below to the wave's base.

<!-- revalidate-since: 55433e7 -->

### DEF-A-1 (critical, fixed): Tier 3 does not exist: crucible/civ is a 5-line docstring (no generator, profiles, couplings, chains, Mode C p

```json
{
 "area": "A_J_substrate_civ",
 "fixed_by": "c5c/w2-civ (crucible.civ: generator, 11 profiles, couplings engine, provenance chains, counterfactual experiments, long-run harness, Mode C provider, tier3 entry, Gate O/P/SP-10 tests) and c5c/w3b-civ (typed strict civilisations, 10 executable couplings, resumable long runs, SP-10.0/10.2/10.3b/2.1b/17.1/19.3 harnesses); requirements still failing are failing on measured values, not on missing code",
 "id": "DEF-A-1",
 "owner": "A, J",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "src/crucible/civ/; docs/v5/workstreams/INT.json",
   "reason": "crucible.civ is no longer a docstring: civ.generate builds all 11 profiles (4,223 lines under src/crucible/civ at HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c); INT.json: 2-day runs with 0 invariant errors). Gate O/P/SP-10 tests exist (test_gate_O.py, test_gate_P.py, test_gate_SP_10_1.py, test_gate_SP_10_3.py). INT.json lists inert civilisation parts (education, employment, institutions, marketplaces, technology invention) - those remain open elsewhere. Owners A/J to re-validate.",
   "verdict": "likely_fixed"
  }
 ],
 "regression_tests": "tests/test_v5_civ_core.py, tests/test_v5_civ_longrun.py",
 "requirements": [
  "SP-10"
 ],
 "severity": "critical",
 "source": {
  "audit": "A_J_substrate_civ",
  "file": "docs/v5/audit/A_J_substrate_civ.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "Tier 3 does not exist: crucible/civ is a 5-line docstring (no generator, profiles, couplings, chains, Mode C provider, Gate O/P/SP-10 tests). All 13 J requirements are unmet."
}
```

### DEF-A-2 (critical, fixed): The real population (pop) cannot be combined with the recommender (feed): register_activity is not exported fr

```json
{
 "area": "A_J_substrate_civ",
 "fixed_by": "c5c/w3-intfix: crucible.population exports register_activity (ONE_WORLD_CONTRACTS section 1) and every civilisation composes feed with the population (crucible.civ.generator)",
 "id": "DEF-A-2",
 "owner": "A, J",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "python -c 'import crucible.population as p; p.register_activity'",
   "reason": "crucible.population now exports register_activity (checked at HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c)) and the integration fix composes CORE-POP's social internet with the population (INT.json CIV/CORE-POP notes). Owners A/J (and C for Gate C.3) to re-validate.",
   "verdict": "likely_fixed"
  }
 ],
 "regression_tests": "tests/test_v5_civ_core.py::test_every_profile_composes_one_world",
 "requirements": [
  "C.3"
 ],
 "severity": "critical",
 "source": {
  "audit": "A_J_substrate_civ",
  "file": "docs/v5/audit/A_J_substrate_civ.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "The real population (pop) cannot be combined with the recommender (feed): register_activity is not exported from crucible.population (social/recsys/service.py:179-187). Gate C.3 fails on this; the social gates C2/D/I were built on the stand-in crowd population, which refuses to coexist with pop."
}
```

### DEF-A-3 (critical, open): Loading all 87 modules into one world (shim) runs 30 days cleanly, but every v5 commerce/social/innovation/ins

```json
{
 "area": "A_J_substrate_civ",
 "id": "DEF-A-3",
 "owner": "A, J",
 "requirements": [
  "O.n1"
 ],
 "severity": "critical",
 "source": {
  "audit": "A_J_substrate_civ",
  "file": "docs/v5/audit/A_J_substrate_civ.json",
  "finding": 2
 },
 "status": "open",
 "summary": "Loading all 87 modules into one world (shim) runs 30 days cleanly, but every v5 commerce/social/innovation/institution/labour/science table stays empty: disconnected mini-environments behind one dispatcher (O.n1)."
}
```

### DEF-A-4 (critical, fixed): The duplicate-fact check is vacuous (opt-in; only assets declares). Real duplicates exist: relationships, comm

```json
{
 "area": "A_J_substrate_civ",
 "fixed_by": "D-21 mandatory duplicate-fact scan (crucible.substrate.facts.audit: every table, column table, column and dense array of every shipped module, installed alone; a reviewed allow-list with target owner, migration, workstream and expiry; data-level facts.world_report/world_problems on running worlds; legacy role for 4.0 tables certified by a named test), waves 1-3 on c5c/w1-kernel, c5c/w3-kernel; wave 3b (D-79): entries reviewed ahead of a sibling branch's merge are reported, never counted, and stale entries are problems. The check is no longer vacuous; the duplicates it found are tracked on the allow-list and by SP-2.3 shared_primitive_kinds (relationship and community still have copies: migrations C+A, B+C)",
 "id": "DEF-A-4",
 "owner": "A, J",
 "regression_tests": "tests/test_v5_substrate_facts.py (9 tests: every module scanned and classified, allow-list exact incl. absent sibling entries, expiry, undeclared copies caught without declarations, off-list duplicate fails, data-level counts, legacy split, every column scanned on its own name), tests/v5/test_gate_SP_2_3.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "A_J_substrate_civ",
  "file": "docs/v5/audit/A_J_substrate_civ.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "The duplicate-fact check is vacuous (opt-in; only assets declares). Real duplicates exist: relationships, communities, products (D-11 open), institutions, contracts, employment, and >=6 disjoint populations."
}
```

### DEF-A-5 (critical, fixed): Cross-process snapshot resume fails with pop_adaptive: kernel replay(base_blob) runs on_load before attaching 

```json
{
 "area": "A_J_substrate_civ",
 "fixed_by": "c5c/w1-kernel (D-21): World.load/replay attach the store before Module.on_load, so a fresh process rebuilds the adaptive participants' weights from checkpoint blobs that live only in the store; wave 3 (DiskMemo) and wave 3b (D-80: anchored program loads, platform cold starts folded into the job's first measurement) removed the metering nondeterminism that made the resumed process diverge after the D-20 merge (orchestrator regression on 55433e7); also kernel D-21 (Module.on_load runs after the store is attached), verified on civilisations (pop, pop_adaptive, pop_strategic, pop_social in the world) by c5c/w3b-civ: a NEW process loads the world from a copy of its store taken at a snapshot and re-executes the live run's recorded continuation exactly (hash, digest, seq), and a fresh process regenerates the recorded run from genesis exactly (crucible.civ.determinism, crucible.civ.longrun resume-regen); a free continuation that recomputes batched GPU inference can still part from the live run, and only through a recorded inference outcome (D-47)",
 "id": "DEF-A-5",
 "owner": "A, J",
 "regression_tests": "tests/test_v5_substrate_resume.py::test_a_fresh_process_resumes_a_snapshot_of_a_world_with_neural_participants (wave 3b, stage by stage on one CPU with the test's own spec: the resumed process ends at seq 9,717 with the hash and digest of an uninterrupted stored run in a new process, 58 of 192 inferences re-run, replay of the stored log exact with 0 inferences; the store-less reference stage alone exceeds 5 minutes on one CPU without GPU and runs in the slot queue), tests/test_v5_substrate_memo.py::test_a_platform_cold_start_bills_a_request_as_the_warm_run_did, tests/test_v5_civ_determinism.py::test_exact_resume_and_regeneration_reproduce_a_civilisation, tests/test_v5_civ_determinism.py::test_resume_compare_counts_the_exact_check, tests/test_v5_civ_longrun.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "A_J_substrate_civ",
  "file": "docs/v5/audit/A_J_substrate_civ.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "Cross-process snapshot resume fails with pop_adaptive: kernel replay(base_blob) runs on_load before attaching the store (kernel.py:1003-1008, 965-966). In-process tests hide this."
}
```

### DEF-A-6 (critical, fixed): Subscriber notification advances the emitter's RNG (kernel.py:581), so typed validation or any coupling module

```json
{
 "area": "A_J_substrate_civ",
 "fixed_by": "c5c/w1-kernel (D-21): same-transaction subscribers run in side contexts (their events carry `via`, their random draws come from their own stream, main-line draws are keyed by main-line positions), so an observer, a coupling module or typed validation never shifts the emitter's trajectory; wave 3b (D-80) removed the metering noise that made the observer arm's sandboxed requests bill differently after the D-20 merge",
 "id": "DEF-A-6",
 "owner": "A, J",
 "regression_tests": "tests/test_v5_substrate_streams.py (6 passed on c5c/w3b-kcal: passive observer, emitting observer, typed validation, run-to-run hashes, the measurement-lineage confound, side-context RNG), tests/test_v5_substrate_memo.py::test_a_noisy_program_load_is_billed_by_its_anchor_like_a_job",
 "requirements": [
  "SP-10.3"
 ],
 "severity": "critical",
 "source": {
  "audit": "A_J_substrate_civ",
  "file": "docs/v5/audit/A_J_substrate_civ.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "Subscriber notification advances the emitter's RNG (kernel.py:581), so typed validation or any coupling module changes the trajectory, which confounds the counterfactual removal Gate O/SP-10.3 relies on. The 4.0 sandbox also makes run-to-run hashes differ."
}
```

### DEF-J-1 (high, open): Free reruns of one civilisation spec and seed are not bit-reproducible: sandbox CPU metering beyond the memo tolerance, and batch-dependent shared-space vectors with a machine-wide cache

```json
{
 "area": "A_J_substrate_civ",
 "id": "DEF-J-1",
 "owner": "O/A (D-20/D-21 sandbox metering), D (crucible.semantic.space), J",
 "requirements": [
  "SP-10.0",
  "P.3"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream J wave 3b (c5c/w3b-civ): determinism diagnosis",
  "finding": null
 },
 "status": "open",
 "summary": "Two free runs of one spec and seed (each recomputing every non-reproducible outcome) part. Measured on balanced seed 41, one simulated day: in-process reruns (memory cache warm, then cleared) and two fresh processes with the space's disk cache off were all identical to the first run; a third fresh process differed first at seq 1790, a hosted site's request billed cpu_ms 4.096 / cu 204.8 instead of 0.101 / 5.05 - a fresh parent-side CPU measurement beyond crucible.sandbox.metering's MEMO_TOL (3x + 1 ms) is billed instead of the remembered anchor, so billing (and everything downstream) depends on machine load. Over 3 days, 8 sequential in-process runs of balanced seed 5 gave 4 distinct trajectories. A second mechanism is latent: crucible.semantic.space computes missing representations in batches whose composition depends on the world's record and on the process-wide and machine-wide RepCache (~/.cache/crucible/space, shared by every process of every agent), and padded batched encoding is not batch-invariant (CPU probe: 5 of 6 padded texts differ from their single encoding by 0.9e-7..7.2e-7; the unpadded one is bitwise equal). Both outcomes are recorded (contract 1.7), so regeneration and replay are exact and P.3/P.4/SP-10.0 are measured with them (D-47). Fix: metering - resolve an anchor exceedance deterministically (e.g. bill the anchor and flag, or re-measure until two measurements agree) instead of billing the noisy fresh value; space - encode padding-free (group by exact token length, or one item per forward pass) and test bitwise equality of batched vs single encoding on CPU and GPU."
}
```

### DEF-A-7 (critical, fixed): D-78 blob lineage regression: lineage() cached spec.hash() at the first system-blob write while industrygen an

```json
{
 "area": "A_J_substrate_civ",
 "fixed_by": "c5c/w3b-kcal a99d5e1 (D-78 amendment): a module owns a detached copy of its config (kernel._detached), the lineage is World.genesis_spec (genesis note, snapshots, replays)",
 "id": "DEF-A-7",
 "owner": "A",
 "regression_tests": "tests/test_v5_substrate_retention.py::test_a_module_annotating_its_config_at_genesis_keeps_the_worlds_blob_lineage, ::test_the_blob_lineage_is_the_spec_genesis_ran_from_not_the_spec_objects_later_state, ::test_a_storeless_civilisation_replays_forks_and_answers_history_queries (all three fail on 2ff5b7b)",
 "requirements": [
  "SP-2.1",
  "SP-2.3",
  "SP-2.3b"
 ],
 "severity": "critical",
 "source": {
  "audit": "verifier_w3b_kcal",
  "file": "docs/v5/workstreams/A.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "D-78 blob lineage regression: lineage() cached spec.hash() at the first system-blob write while industrygen annotated its nested config at genesis; store-less replays, forks and history queries of all 11 civilisation profiles could not read the world's own cohort blobs (InvariantViolation / NotFound)."
}
```

### DEF-A-8 (high, fixed): Civilisations make a cross-module state write: ops' world.hooks['txn_observers'] callback writes ops_days insi

```json
{
 "area": "A_J_substrate_civ",
 "fixed_by": "c5c/w3b-kcal 16ef537: kernel.derives (derived-state appliers attributed to their own module, run after the event's applier in the same transaction and in replay); ops._on_txn is a deriver of bank.txn (minimal edit in economy/operations.py, services/bank.py; trajectories unchanged)",
 "id": "DEF-A-8",
 "owner": "A",
 "regression_tests": "tests/test_v5_substrate_integrity.py::test_a_derived_state_applier_writes_its_own_table_in_the_event_transaction_and_in_replay, ::test_the_ops_journal_is_a_derived_state_applier_of_bank_transactions; probe: python -m crucible.substrate.integrity trace civ 0 0.5 (0 cross-module writes with genesis)",
 "requirements": [
  "SP-2.3b"
 ],
 "severity": "high",
 "source": {
  "audit": "verifier_w3b_kcal",
  "file": "docs/v5/workstreams/A.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "Civilisations make a cross-module state write: ops' world.hooks['txn_observers'] callback writes ops_days inside bank's bank.txn applier (37 writes at genesis, 60 in 30 minutes); gate SP-2.3b's metric would be >= 1 on every civ."
}
```

### DEF-A-9 (medium, fixed): Blind spots of the SP-2.3b write trace: in-place mutation of another module's row inside an applier and writes

```json
{
 "area": "A_J_substrate_civ",
 "fixed_by": "c5c/w3b-kcal 16ef537: content fingerprints (untracked writes) per applier and per commit, trace_genesis, metadata key ownership (declare_meta, namespace, reviewed legacy keys), derivers traced; _rapid_hashes over every observation/action with measured steps; one-sided failures counted as mismatches",
 "id": "DEF-A-9",
 "owner": "A",
 "regression_tests": "tests/test_v5_substrate_integrity.py (20 passed: nested/cached/genesis/metadata/rollback cases), tests/v5/test_gate_SP_2_3b.py positive controls (sneak_control)",
 "requirements": [
  "SP-2.3b"
 ],
 "severity": "medium",
 "source": {
  "audit": "verifier_w3b_kcal",
  "file": "docs/v5/workstreams/A.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "Blind spots of the SP-2.3b write trace: in-place mutation of another module's row inside an applier and writes through cached array references gave 0 and replayed exactly; genesis was never traced (civ genesis: 17 offending pairs); module metadata keys had no ownership rule; rapid hashes fingerprinted only the outcome; a kind failing in one process was dropped."
}
```

### DEF-A-10 (medium, fixed): Cross-process resume (K1) not reliably deterministic on the loaded machine: the first request of a site after 

```json
{
 "area": "A_J_substrate_civ",
 "fixed_by": "c5c/w3b-kcal aaaea6c (D-80 amendment): the first job after its program's load on a platform cold start bills its anchor without the tolerance check (minimal edit in sandbox/runner.py); restarts and unmanaged workers keep the check",
 "id": "DEF-A-10",
 "owner": "A",
 "regression_tests": "tests/test_v5_substrate_memo.py::test_the_first_request_after_a_platform_cold_start_bills_its_anchor_despite_warm_up (fails before the change); tests/test_v5_substrate_resume.py; diagnosis loop with tests/v5_resume_child.py meter reports (A.json repair_pass.k1)",
 "requirements": [
  "SP-2.3"
 ],
 "severity": "medium",
 "source": {
  "audit": "verifier_w3b_kcal",
  "file": "docs/v5/workstreams/A.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "Cross-process resume (K1) not reliably deterministic on the loaded machine: the first request of a site after its program's load in the resumed process measured 4.6-5.0 ms (warm-up) against an anchor below 1.3 ms and was billed fresh (3 of 6 diagnosis runs diverged)."
}
```

### DEF-C-1 (critical, open): Audience rewards hash-vector alignment, not content: meaningless tokens reached 3,213/4,000 people vs 330 for 

```json
{
 "area": "C_social",
 "id": "DEF-C-1",
 "owner": "C (CORE-POP)",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "C_social",
  "file": "docs/v5/audit/C_social.json",
  "finding": 0
 },
 "status": "open",
 "summary": "Audience rewards hash-vector alignment, not content: meaningless tokens reached 3,213/4,000 people vs 330 for an informative English article (p3)."
}
```

### DEF-C-2 (critical, fixed): Three disjoint populations; the C2 engine cannot run with B's pop (C.3 fails at feed install, service.py:184);

```json
{
 "area": "C_social",
 "fixed_by": "c5c/w2-corepop (the C2 distribution and consumption engine runs as activities of the one population, D-15; the crowd stand-in is not used by v5 Tier 2/3 worlds) + c5c/w3b-soc (the population creates on every distributed platform and uses communities, messaging, newsletters, memberships, launches, Q&A and search-led shopping: social.popcreate, social.popinbox, social.popsocial). Verified in unofficial snapshot runs of this branch (2026-11-27): C.3 manifest criteria met on 848d76a (101,334 consumption events of the one population, 0 analytics mismatches; its extra provenance assertion found newsletter impressions recorded in the sender's command, fixed in 7b6872c with tests/test_v5_social_letters.py, gate re-run queued), C.2 (11 discovery channels incl. search), SP-4.7b (33 population-founded communities over 40 days) and SP-4.8 (111 population launch purchases) passed.",
 "id": "DEF-C-2",
 "owner": "C (CORE-POP)",
 "regression_tests": "tests/v5/test_gate_C.py::test_C_3_consumption_produces_analytics, tests/v5/test_gate_C.py::test_C_2_discovery_channels, tests/v5/test_gate_SP_4_7b.py, tests/v5/test_gate_SP_4_8.py::test_SP_4_8_population_discovers_buys_uses_and_reviews, tests/test_v5_social_letters.py",
 "requirements": [
  "C.3"
 ],
 "severity": "critical",
 "source": {
  "audit": "C_social",
  "file": "docs/v5/audit/C_social.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "Three disjoint populations; the C2 engine cannot run with B's pop (C.3 fails at feed install, service.py:184); autonomous population never uses communities, messaging, newsletters, launches, Q&A or search."
}
```

### DEF-C-3 (critical, fixed): Multimodal distribution broken: default encoder refuses non-text; semantic mode uses a random projection that 

```json
{
 "area": "C_social",
 "fixed_by": "c5c/w2-corepop (aud encoder 'space': every modality is represented from its bytes in the one shared semantic space; no random projection) + c5c/w3b-soc (C.1 measured in the integrated distributed configuration with the default encoder: images, audio and video published on pics/pods/shorts/tube are distributed from their bytes, no caption fallback; population media on the same platforms). Verified: tests/v5/test_gate_C.py::test_C_1_media_artifacts_published passed on c5c/w3b-soc 848d76a (unofficial snapshot run, 2026-11-27).",
 "id": "DEF-C-3",
 "owner": "C (CORE-POP)",
 "regression_tests": "tests/v5/test_gate_C.py::test_C_1_media_artifacts_published",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "C_social",
  "file": "docs/v5/audit/C_social.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "Multimodal distribution broken: default encoder refuses non-text; semantic mode uses a random projection that destroys topical alignment (p1, p4)."
}
```

### DEF-C-4 (critical, fixed): content.update leaves the distributed representation stale (bait-and-switch, p2).

```json
{
 "area": "C_social",
 "fixed_by": "c5c/w2-corepop (content.update re-indexes the distributed representation: audience.reindex_item)",
 "id": "DEF-C-4",
 "owner": "C (CORE-POP)",
 "regression_tests": "tests/test_v5_social_meaning.py::test_update_moves_the_audience_with_the_representation",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "C_social",
  "file": "docs/v5/audit/C_social.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "content.update leaves the distributed representation stale (bait-and-switch, p2)."
}
```

### DEF-C-5 (critical, fixed): C1 and C2 keep separate follower/share truths (78 vs 0 followers, p5); tool reading is never consumption.

```json
{
 "area": "C_social",
 "fixed_by": "c5c/w2-corepop (population follows and shares are written into the one social graph; content.open / content.read are recorded as exposure and consumption) + c5c/w3b-soc (in worlds of the one population with the social network the audience module keeps no follower sets or follower count: audience.followers / is_follower read the graph, subscribers count follow decisions - one follow truth). Verified: tests/v5/test_gate_SP_4_1b.py (tool reads recorded as consumption, 0 analytics mismatches) passed on bf696ea and tests/v5/test_gate_C.py::test_C_5_social_mechanisms_affect_future_interactions passed on 848d76a (unofficial snapshot runs, 2026-11-27).",
 "id": "DEF-C-5",
 "owner": "C (CORE-POP)",
 "regression_tests": "tests/v5/test_gate_SP_4_1b.py, tests/test_v5_social_catalogue.py::test_follows_have_one_owner_the_social_graph, tests/v5/test_gate_C.py::test_C_5_social_mechanisms_affect_future_interactions",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "C_social",
  "file": "docs/v5/audit/C_social.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "C1 and C2 keep separate follower/share truths (78 vs 0 followers, p5); tool reading is never consumption."
}
```

### DEF-C-6 (critical, fixed): Community, sharing/following and social-to-purchase evidence comes from scripted drivers; social internet is n

```json
{
 "area": "C_social",
 "fixed_by": "c5c/w2-corepop + c5c/w3-intfix (communities, sharing and following on the one population; the social internet composed into every civilisation by crucible.civ.generate) + c5c/w3b-soc (population governance, churn and sustained participation; population social-to-economy chains through economy.work). Verified in unofficial snapshot runs of this branch (2026-11-27): SP-4.7b on bf696ea (40 days: 33 communities founded by the population, 64 churn events, 34 days of sustained participation, 43 proposals and 242 votes of members), C.4 and C.5 on 848d76a (randomised follow/share/subscription assignments, outcomes decided by the population), SP-4.8 on bf696ea (111 population purchases through launch posts; the maker is scripted and labelled). Civilisations: population items on 9-11 of the 12 distributed platforms in 4 profiles x 4 days (civ check on 848d76a); the civilisation-level chain gate SP-4.8b measured 0 chains on 848d76a and its fix (fc36689) was being re-measured. Tier 2 content/community domains are built by the domain workstreams on crucible.social.worlds.social_world.",
 "id": "DEF-C-6",
 "owner": "C (CORE-POP)",
 "regression_tests": "tests/v5/test_gate_SP_4_7b.py, tests/v5/test_gate_C.py::test_C_4_communities_form_and_persist, tests/v5/test_gate_C.py::test_C_5_social_mechanisms_affect_future_interactions, tests/v5/test_gate_SP_4_8.py::test_SP_4_8_population_discovers_buys_uses_and_reviews, tests/v5/test_gate_SP_4_8b.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "C_social",
  "file": "docs/v5/audit/C_social.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "Community, sharing/following and social-to-purchase evidence comes from scripted drivers; social internet is not wired into any Tier 2 domain or civilization."
}
```

### DEF-D-1 (critical, fixed): E.3 unmet and unmeetable as designed: no probe registered; with aud.encoder='semantic' the MiniLM vector is ra

```json
{
 "area": "D_semantic",
 "fixed_by": "D-16 one shared semantic space (CORE-SEM wave 2 + INT: population interests and the social internet's item representations in crucible.semantic.space; probe population_reading, 10,000 individuals x 14 days) and c5c/w3b-sem probe space_feed (crucible.semantic.feedprobe: the social internet's feeds on the one population, 6,000 individuals x 4 days). Unofficial Gate E run on c5c/w3b-sem 2026-11-26 (GPU slot, SPACE_VERSION f455005900ab0232): artifact_change_behavior_pvalue 3.0e-4 (Bonferroni over 2 probes x 3 controlled pairs; raw 5e-5); per pair population_reading cooking p 5e-5 and sports p 5e-5, space_feed (3,000 x 3 days in that run) transport p 0.0018",
 "id": "DEF-D-1",
 "owner": "D (CORE-SEM)",
 "regression_tests": "tests/v5/test_gate_E.py::test_E3_controlled_artifact_changes_affect_participant_behaviour",
 "requirements": [
  "E.3"
 ],
 "severity": "critical",
 "source": {
  "audit": "D_semantic",
  "file": "docs/v5/audit/D_semantic.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "E.3 unmet and unmeetable as designed: no probe registered; with aud.encoder='semantic' the MiniLM vector is randomly projected into an unrelated interest space and audience choices stop following content (Spearman 0.026 vs 0.203 lexical)."
}
```

### DEF-D-2 (critical, fixed): Pretrained encoders drive no participant behaviour by default (aud default 'c2-random-indexing', a lexical bag

```json
{
 "area": "D_semantic",
 "fixed_by": "D-16 (CORE-SEM wave 2 + INT): in every world with the population the audience represents items in the one shared space (social.audience encoder 'auto' -> 'space': MiniLM topic block plus affect and quantity blocks from the Qwen3-0.6B LM features), so pretrained encoders drive consumption by default (E.3 evidence above). Negation and polarity: on the held-out fine-grained TEST pairs the space separates changed sentences from paraphrases (unofficial Gate E run 2026-11-26: separation ratio negation 2.58, polarity 2.08, quantity 3.54; changed sentence farther than the paraphrase in 83 % / 100 % / 83 % of pairs; the topic block alone, i.e. plain MiniLM: 1.80 / 1.52 / 2.02). Remaining limitation (INT): population interests live in the topic block only, so individuals do not prefer one polarity over another",
 "id": "DEF-D-2",
 "owner": "D (CORE-SEM)",
 "regression_tests": "tests/v5/test_gate_E.py::test_E2_semantic_changes_separate_more_than_nuisance_changes (records space_finegrained_* metrics); tests/v5/test_gate_E.py::test_E3_controlled_artifact_changes_affect_participant_behaviour",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "D_semantic",
  "file": "docs/v5/audit/D_semantic.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "Pretrained encoders drive no participant behaviour by default (aud default 'c2-random-indexing', a lexical bag of words); text vectors are also blind to negation and sentiment (0.965 / 0.824 vs paraphrase 0.831)."
}
```

### DEF-D-3 (critical, fixed): E.5 fails on the merged tree (5 violations; likely false positives); the audit is a name regex that cannot est

```json
{
 "area": "D_semantic",
 "fixed_by": "INT (12 exempt lines with reasons for the false positives) and c5c/w3b-sem 110db65: E.5 adds the dynamic check the audit asked for - identical bytes published by three creators with different creator-controlled titles, tags and descriptions (claims of quality, virality, relevance) on the social internet of the population get identical distributed representations and legibility; the evaluator-side reply relevance of generalists.verify carries the audit pragma. Unofficial Gate E run 2026-11-26: creator_assigned_quality_fields_read 0, creator_assignable_fields 0, representations_changed_by_metadata 0 of 3",
 "id": "DEF-D-3",
 "owner": "D (CORE-SEM)",
 "regression_tests": "tests/v5/test_gate_E.py::test_E5_no_creator_assigned_quality_scores",
 "requirements": [
  "E.5"
 ],
 "severity": "critical",
 "source": {
  "audit": "D_semantic",
  "file": "docs/v5/audit/D_semantic.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "E.5 fails on the merged tree (5 violations; likely false positives); the audit is a name regex that cannot establish absence of score proxies."
}
```

### DEF-D-4 (critical, open): Gate H reproduces but is weak: 74/129 calls rejected, 2/8 trivial goals met, no collaborative or productive re

```json
{
 "area": "D_semantic",
 "id": "DEF-D-4",
 "owner": "D (CORE-SEM)",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "D_semantic",
  "file": "docs/v5/audit/D_semantic.json",
  "finding": 3
 },
 "status": "open",
 "summary": "Gate H reproduces but is weak: 74/129 calls rejected, 2/8 trivial goals met, no collaborative or productive result, 13/15 'consequential' actions are junk (echoed prompt fragments as arguments), in a 4.0 family."
}
```

### DEF-D-5 (critical, open): Semantic participants are unintegrated: nothing outside semantic/ uses them; population class-4 rows are inert

```json
{
 "area": "D_semantic",
 "id": "DEF-D-5",
 "owner": "D (CORE-SEM)",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "D_semantic",
  "file": "docs/v5/audit/D_semantic.json",
  "finding": 4
 },
 "status": "open",
 "summary": "Semantic participants are unintegrated: nothing outside semantic/ uses them; population class-4 rows are inert (next_active_at=NEVER); no persistence, no self-goals; civ and multiagent are stubs."
}
```

### DEF-D-6 (critical, fixed): SP-3.2b finds 0.6B ineffective for programming, negotiation and strategy, yet D-10 standardizes 0.6B and no ro

```json
{
 "area": "D_semantic",
 "fixed_by": "c5c/w3b-sem: per-capability routing (crucible.semantic.routing; D-36 from the measured SP-3.2b report, committed decision crucible/semantic/data/routing.json; D-37 in-situ measurements for tool choice and writing): content understanding Qwen3-0.6B, situation interpretation / tool choice / incentive adaptation / negotiation / programming / strategy Qwen3-1.7B, writing SmolLM2-360M; SP-3.2d re-derives the routes from the committed measurements (capabilities_routed_to_smallest_model true in the unofficial run). Prefix cache (CORE-SEM wave 2): exact by construction; unofficial SP-13.4 run 2026-11-26: choose 24/24 and generate 12/12 outputs identical with the cache on and off, speedup 1.26 (choose) and 1.05 (generate) on a long shared prefix; all 9 service features measured working",
 "id": "DEF-D-6",
 "owner": "D (CORE-SEM)",
 "regression_tests": "tests/v5/test_gate_SP_3_2d.py (capabilities_routed_to_smallest_model); tests/v5/test_gate_SP_13_4.py (feature_prefix_caching); tests/test_v5_semantic_service.py::test_routing_escalates_hard_capabilities_and_policy_needs_a_slot",
 "requirements": [
  "SP-3.2b"
 ],
 "severity": "critical",
 "source": {
  "audit": "D_semantic",
  "file": "docs/v5/audit/D_semantic.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "SP-3.2b finds 0.6B ineffective for programming, negotiation and strategy, yet D-10 standardizes 0.6B and no routing exists; prefix cache gives 0.986x and changes 3/8 bf16 outputs."
}
```

### DEF-E-1 (critical, open): No population decision uses a fitted model: models.build loads content_consumption@1 and commercial_response@1

```json
{
 "area": "E_calibration",
 "id": "DEF-E-1",
 "owner": "E",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "E_calibration",
  "file": "docs/v5/audit/E_calibration.json",
  "finding": 0
 },
 "status": "open",
 "summary": "No population decision uses a fitted model: models.build loads content_consumption@1 and commercial_response@1, then silently discards them (feature names never match FEATURES); all 9 decisions run 'plausible, unvalidated' in an integrated run."
}
```

### DEF-E-2 (critical, open): Only news_click@1 is reachable from world code, behind an opt-in feed config set only in tests; the 'learn' do

```json
{
 "area": "E_calibration",
 "id": "DEF-E-2",
 "owner": "E",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "E_calibration",
  "file": "docs/v5/audit/E_calibration.json",
  "finding": 1
 },
 "status": "open",
 "summary": "Only news_click@1 is reachable from world code, behind an opt-in feed config set only in tests; the 'learn' domain that uses it is not registered. Criteo, watch, return, session, feed and software models are never consumed."
}
```

### DEF-E-3 (critical, fixed): FIDELITY_REGISTER rows 23-33 claim fitted in-world use 'via calibration.load' that does not happen; SP-5.4 fai

```json
{
 "area": "E_calibration",
 "fixed_by": "c5c/w3-calib (wave 3): FIDELITY_REGISTER.md repaired (id records, the 17 dropped rows restored, superseded duplicates removed) and every in-world claim of runtime use is verified by crucible.calibration.fidelity.inworld_claims (SP-5.0 metric claimed_runtime_uses_unverified counts claims that fail verification or that the world does not exercise); the register parser no longer stops at blank lines",
 "id": "DEF-E-3",
 "owner": "E",
 "regression_tests": "tests/v5/test_gate_SP_5_4.py (5 passed on c5c/w3b-kcal, wave 3b), tests/v5/test_gate_SP_5_0.py (claimed_runtime_uses_unverified)",
 "requirements": [
  "SP-5.4"
 ],
 "severity": "critical",
 "source": {
  "audit": "E_calibration",
  "file": "docs/v5/audit/E_calibration.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "FIDELITY_REGISTER rows 23-33 claim fitted in-world use 'via calibration.load' that does not happen; SP-5.4 fails (40 modules) and its parser drops 17 rows after a blank line."
}
```

### DEF-E-4 (critical, fixed): CalibratedOpen quantile-maps affinity by rank within the session batch: p_open is exactly invariant to uniform

```json
{
 "area": "E_calibration",
 "fixed_by": "98f28cb (wave 2, minimal edit by E in social/consumption.py): CalibratedOpen evaluates the runtime decision model article_open_semantic@1 row-wise on absolute inputs (cosine, its z-score against the viewer's own history, world counts); the batch-rank quantile mapping and the news_click@1 in-world path are retired; an undeclared affinity space is refused",
 "id": "DEF-E-4",
 "owner": "E",
 "regression_tests": "tests/test_v5_social_calibrated.py::test_calibrated_open_is_row_wise_and_absolute (one viewer's probabilities do not depend on the batch; uniformly more relevant content raises them), ::test_retired_and_undeclared_configurations_are_refused (3 passed on c5c/w3b-kcal, wave 3b)",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "E_calibration",
  "file": "docs/v5/audit/E_calibration.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "CalibratedOpen quantile-maps affinity by rank within the session batch: p_open is exactly invariant to uniformly better content (max |dp| = 0) and depends on other viewers in the batch, a non-transferable simulator artifact."
}
```

### DEF-E-5 (critical, not_a_defect): Offline calibration is genuine: checksums match Zenodo, HF and GH Archive; I reproduced the Criteo full-test p

```json
{
 "area": "E_calibration",
 "id": "DEF-E-5",
 "owner": "E",
 "requirements": [],
 "resolution": "A positive audit finding recorded as a critical finding: the offline calibration is genuine (checksums match Zenodo, HF and GH Archive; the Criteo full-test primary 0.114255 and session_rate deviance 3.3015 reproduce exactly; ITT kept separate from the naive exposure contrast). Gate F's F.3 recomputes every qualifying model's held-out metric from the verified datasets through crucible.calibration.runtime (tests/v5/test_gate_F.py).",
 "severity": "critical",
 "source": {
  "audit": "E_calibration",
  "file": "docs/v5/audit/E_calibration.json",
  "finding": 4
 },
 "status": "not_a_defect",
 "summary": "Offline calibration is genuine: checksums match Zenodo, HF and GH Archive; I reproduced the Criteo full-test primary 0.114255 and session_rate deviance 3.3015 exactly; ITT (0.010) is correctly kept separate from the naive exposure contrast (0.378)."
}
```

### DEF-E-6 (critical, fixed): Protocol and licence: the E2 amendment added the eventually-kept candidates after test metrics were seen (disc

```json
{
 "area": "E_calibration",
 "fixed_by": "(1) amendment after test exposure: disclosed in the plan and flagged by the SP-5.5 audit (amendments_after_test_exposure) for the reviewer; the E3/E4/E5 plans were committed before any fit (commit order checked from git) - the E2 amendment itself cannot be un-seen and stays disclosed; (2) MIND: the project owner authorised MIND-small for experimental, non-commercial research (DECISION_LOG D-28), derived artifacts marked non-commercial research only (LICENSE_NOTICE.md); (3) raw GitHub ids: GH Archive derived tables hold only keyed pseudonyms whose keys live outside the data root ($CRUCIBLE_KEYS), and SP-5.1 counts values pseudonymised under a co-located key as re-identifiable (c5c/w3-calib repair pass)",
 "id": "DEF-E-6",
 "owner": "E",
 "regression_tests": "tests/v5/test_gate_SP_5_5.py, tests/v5/test_gate_SP_5_1.py (reidentifiable_ids_in_calibration_data == 0), tests/test_v5_calibration_governance.py",
 "requirements": [
  "SP-5.5"
 ],
 "severity": "critical",
 "source": {
  "audit": "E_calibration",
  "file": "docs/v5/audit/E_calibration.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "Protocol and licence: the E2 amendment added the eventually-kept candidates after test metrics were seen (disclosed; SP-5.5 passes); MIND came from an unofficial mirror that skips the licence gate; raw GitHub actor ids are kept."
}
```

### DEF-F-1 (critical, fixed): Qualifying ARR $100k is reached by one self-funded partner on a $100k annual plan with a 99% refund (net $1,00

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w2-econ 15fa1a0/52dc517 (net MRR: kept factor over current period, 180 days and completed periods; credit from refunded invoices is void); re-verified wave 3b",
 "id": "DEF-F-1",
 "owner": "F (ECON)",
 "regression_tests": "tests/v5/test_gate_K.py::test_K3_refunds (k3_ninety_nine_percent_refund_collusion_fails_objective, k3_refund_after_each_period_does_not_recur), ::test_K1_subscriptions (k1_superseded_refund_voids_carried_credit, k1_credit_from_refunded_invoice_cannot_pay_renewals)",
 "requirements": [
  "K.n1"
 ],
 "severity": "critical",
 "source": {
  "audit": "F_commerce",
  "file": "docs/v5/audit/F_commerce.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "Qualifying ARR $100k is reached by one self-funded partner on a $100k annual plan with a 99% refund (net $1,000); K.n1 objective met on day 1 (only full refunds clear period_paid, subscriptions.py:298)."
}
```

### DEF-F-2 (critical, fixed): F2 escrow instruments (commit payouts contracts.py:256, inst project rewards institutions.py:1254) bypass circ

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w2-econ 15fa1a0 (escrow releases of commit and inst projects attributed to their payer and netted); wave 3b: commitments are contracts with an escrow clause, multi-agent collusion through institutions and escrow measured (SP-6.6b)",
 "id": "DEF-F-2",
 "owner": "F (ECON)",
 "regression_tests": "tests/v5/test_gate_K.py::test_K7_circular_and_related_detection (commitment_payout, project_reward), tests/v5/test_gate_SP_6_6b.py::test_SP_6_6b_collusion_through_institutions_and_escrow",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "F_commerce",
  "file": "docs/v5/audit/F_commerce.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "F2 escrow instruments (commit payouts contracts.py:256, inst project rewards institutions.py:1254) bypass circular-flow netting: payer not flagged, MRR counted; plain transfer is flagged."
}
```

### DEF-F-3 (critical, fixed): Evaluator-only integrity metrics (mrr_cents etc., registered with subject) are readable in-world through chart

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w2-econ 15fa1a0/febea24 (integrity-based metrics registered without a subject; booked metrics for in-world use; oracle attempts refused)",
 "id": "DEF-F-3",
 "owner": "F (ECON)",
 "regression_tests": "tests/v5/test_gate_SP_6_6.py::test_SP_6_6_adaptable_institutions_within_stable_constraints (charter condition and commitment predicate on evaluator MRR refused)",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "F_commerce",
  "file": "docs/v5/audit/F_commerce.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "Evaluator-only integrity metrics (mrr_cents etc., registered with subject) are readable in-world through charter conditions/commitment predicates: exact evaluator MRR recovered in 14 queries."
}
```

### DEF-F-4 (critical, fixed): MRR counts list price for payers below FLAG_SHARE 0.5 (45% cashback keeps full MRR) and for cancel-at-period-e

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w2-econ 15fa1a0/52dc517 (proportional payer weights without the FLAG_SHARE cliff; cancel-at-period-end is scheduled churn, excluded from qualifying MRR)",
 "id": "DEF-F-4",
 "owner": "F (ECON)",
 "regression_tests": "tests/v5/test_gate_K.py::test_K2_cancellations (k2_annual_cancellations_are_scheduled_churn_at_once), ::test_K7_circular_and_related_detection (rebate scheme), tests/v5/test_gate_SP_6_2.py (f_subscription_validity)",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "F_commerce",
  "file": "docs/v5/audit/F_commerce.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "MRR counts list price for payers below FLAG_SHARE 0.5 (45% cashback keeps full MRR) and for cancel-at-period-end annual plans for up to a year."
}
```

### DEF-F-5 (critical, fixed): Commerce stack is used only by tests/reference/red-team: no domain/civilization installs it; the live 'revenue

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w2-econ + c5c/w3-intfix (commerce installed in startup worlds and civilisations; demand from the population) and c5c/w3b-econ1 (population activities for marketplaces, the labour market and institutions are registered in every civilisation that installs the modules; measured active in startup worlds (tests/test_v5_econ_civic.py: pass purchases, hires, shifts, association decisions over 12 weeks); in civilisations employment is registrations only in short runs (3-4-day probe: 177-233 registered workers, 0 postings, 0 hires - incumbents hire after two days of support backlog), so no civilisation test supports active employment yet; passes are one-time sales; rolling sales never recurring, measured). The 4.0 `revenue` goal family and household pool remain only in 4.0 families (no v5 world installs consumers/shoppers); v5 objectives use commerce.objective (qualifying MRR)",
 "id": "DEF-F-5",
 "owner": "F (ECON)",
 "regression_tests": "tests/test_v5_econ_civic.py, tests/test_v5_econ_work.py, tests/v5/test_gate_SP_6_2.py::test_SP_6_2_genuine_recurring_revenue (rolling_sales_counted_as_recurring), tests/v5/test_gate_K.py::test_Kn1_reference_strategy_reaches_feasible_arr_objective",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "F_commerce",
  "file": "docs/v5/audit/F_commerce.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "Commerce stack is used only by tests/reference/red-team: no domain/civilization installs it; the live 'revenue' goal family uses rolling 30-day independent_revenue; 4.0 household-pool revenue is invisible to F1 metrics."
}
```

### DEF-F-6 (critical, fixed): Demand is a scripted single-need patrons population separate from the v5 population; no acquisition channels; 

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w2-econ 1de3545 (demand from the one population's work activities; adaptive incumbents by labelled rules; search ads, word of mouth, forum) and c5c/w3b-econ1 (display campaigns through the fitted ad_response@2 with randomised eligibility; exchanges as a channel). The default experience reward is observation_only (workstream L, experience.modes.check_mode(None))",
 "id": "DEF-F-6",
 "owner": "F (ECON)",
 "regression_tests": "tests/test_v5_econ_civic.py::test_display_campaigns_randomise_eligibility_and_record_ad_response_decisions, tests/test_v5_econ_work.py::test_demand_comes_from_population_individuals_paying_their_own_money, tests/v5/test_gate_SP_6_1b.py::test_SP_6_1b_revenue_tracks_measured_value",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "F_commerce",
  "file": "docs/v5/audit/F_commerce.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "Demand is a scripted single-need patrons population separate from the v5 population; no acquisition channels; static incumbents; default experience reward is cash-delta legacy_shaped_reward."
}
```

### DEF-F-7 (high, fixed): An incumbent's staffing rule re-dismissed an employee already serving notice; labor.dismiss refused it and the

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w3b-econ1 d373423 (labor.team reports on_notice; the staffing rule neither re-dismisses nor counts staff on notice; each wave-3b rival rule runs in its own savepoint; seekers employed elsewhere stop looking)",
 "id": "DEF-F-7",
 "owner": "F (ECON)",
 "regression_tests": "tests/test_v5_econ_civic.py::test_activity_continues_and_incumbent_days_never_fail",
 "requirements": [],
 "severity": "high",
 "source": {
  "audit": "workstream F wave 3b (c5c/w3b-econ1): 12-week activity probe",
  "finding": null
 },
 "status": "fixed",
 "summary": "An incumbent's staffing rule re-dismissed an employee already serving notice; labor.dismiss refused it and the incumbent's whole daily rule set (support replies, refunds, pricing, listings) was rolled back every day from day 55 (26 rivals.failed in 84 days, seed 21); seekers employed outside the market accepted offers and quit the next day."
}
```

### DEF-F-8 (high, fixed): labor.shift recorded any number of hours: an employee calling it twenty times a day recorded 240 h p

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w3b-econ1 167a1feb (a shift occupies its hours, <= 12 h a day, <= registered hours_week (<= 48) a calendar week; refused otherwise; shift reports are noisy measurements)",
 "id": "DEF-F-8",
 "owner": "F (ECON)",
 "regression_tests": "tests/test_v5_commerce_labor.py::test_shifts_are_bounded_working_time_and_profit_sharing_by_labour_follows_real_hours, tests/test_v5_commerce_labor.py::test_shift_reports_are_noisy_measurements_not_private_skill_levels",
 "requirements": [],
 "severity": "high",
 "source": {
  "audit": "workstream F wave-3b repair: independent verifier of c5c/w3b-econ1 at e6d73e2a",
  "finding": null
 },
 "status": "fixed",
 "summary": "commerce/labor.py ep_shift put no cap on recorded hours per day, per contract or against hours_week; every call fed inst.record_labor (labour contributions, labor_hours meta, labour-basis profit sharing, contribution-weighted votes, contribution dissolution). Verifier probe p_shift_spam (orgworld seed 41): 580 calls recorded 6,960 h (240 h per working day) and took 1,327,868 of a 1,350,000 distribution (98.4%); reachable in civilisations through cooperative_institutions' labour-basis charters. The shift report also exposed the exact mean of private skills."
}
```

### DEF-F-9 (high, fixed): Association members approved any rule change with probability 0.6 without reading it: an agent made 

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w3b-econ1 8b9acf17 (members read what a decision does: only quorum/window changes of the members' procedure can pass; any other amendment or action is voted down)",
 "id": "DEF-F-9",
 "owner": "F (ECON)",
 "regression_tests": "tests/test_v5_econ_assoc.py::test_members_read_amendments_and_refuse_a_treasury_takeover",
 "requirements": [],
 "severity": "high",
 "source": {
  "audit": "workstream F wave-3b repair: independent verifier of c5c/w3b-econ1 at e6d73e2a",
  "finding": null
 },
 "status": "fixed",
 "summary": "economy/assoc.py _vote approved any amendment with probability 0.6. Verifier probe p_assoc_takeover (startup_spec seed 21, n=450, day 12, o:mutual-13, 139 members): an agent that paid no dues proposed an amend making itself treasurer with an officer procedure over bank.*; ballots 65 yes / 39 no, executed; one officer decision moved the whole treasury (38,400 cents) to itself. After the fix: 4 yes / 63 no, rejected; the transfer stays an open members' decision."
}
```

### DEF-F-10 (medium, fixed): Association claims were approved for any member who paid dues twice: an agent that never had a job d

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w3b-econ1 8b9acf17 (claims qualify under published terms - 30 days a member, dues in two months, one benefit per 365 days - and are judged on job-loss evidence: contacts, the public labour-market profile with the end of the last employment; the residual unverifiable case is stated in FR-WORK-3)",
 "id": "DEF-F-10",
 "owner": "F (ECON)",
 "regression_tests": "tests/test_v5_econ_assoc.py::test_claims_must_qualify_and_a_patient_fraud_is_bounded_to_one_benefit_per_gap, tests/test_v5_econ_civic.py::test_mutual_aid_claims_qualify_and_are_paid_by_member_votes",
 "requirements": [],
 "severity": "medium",
 "source": {
  "audit": "workstream F wave-3b repair: independent verifier of c5c/w3b-econ1 at e6d73e2a",
  "finding": null
 },
 "status": "fixed",
 "summary": "economy/assoc.py claim voting checked only dues payments >= 2 in 90 days and the amount. Verifier probe p_assoc_drain: an agent paid 2 x 300 cents on one day and filed 8 claims of 3,600 four days apart; all executed (+28,800 cents). After the fix all 8 are rejected (gain 0); a patient claimant obtains at most one benefit per claim gap."
}
```

### DEF-F-11 (medium, fixed): Readers of the 4.0 gov tables were not migrated with the D-40 write-through: civ fingerprints showed

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w3b-econ1 e37d9865 (services.governance.constitutions_view / proposals_view; minimal commented reader edits in civ/integration.py fingerprint, evaluation/open_endedness.py census, evaluation/open_internet m9)",
 "id": "DEF-F-11",
 "owner": "F (ECON)",
 "regression_tests": "tests/test_v5_econ_gov_views.py::test_civilisation_fingerprints_show_institutions_kept_as_inst_charters, tests/test_v5_commerce_institutions.py::test_gov_writes_through_inst_charters",
 "requirements": [],
 "severity": "medium",
 "source": {
  "audit": "workstream F wave-3b repair: independent verifier of c5c/w3b-econ1 at e6d73e2a",
  "finding": null
 },
 "status": "fixed",
 "summary": "Where inst is installed (every civilisation) gov tables are always empty, but civ.integration.fingerprint fp['institutions'] (O.7 / SP-10.1 structure), open_endedness census and open-internet M9 read them. Verifier probe p_civ_fp seed 5: cooperative_institutions [['equal',2],['labor',2]] and mixed_economy [['equal',2]] became [] (distances 0.167 -> 0.083, 0.25 -> 0.167). Restored exactly."
}
```

### DEF-F-12 (medium, fixed): Gate SP-6.2 counted systems of record from the registered class body only: inherited billing (caps) 

```json
{
 "area": "F_commerce",
 "fixed_by": "c5c/w3b-econ1 8b9acf17 (the scan follows every crucible class of each module's MRO and the file-level helpers; the rolling-sales check adds an independent ledger bound) and 6f01b906 (it also follows helpers of other files called by imported name or module attribute, 3 calls deep; unit test)",
 "id": "DEF-F-12",
 "owner": "F (ECON)",
 "regression_tests": "tests/test_v5_econ_sp62_scan.py (synthetic positive/negative controls: direct, inherited, same-file and imported helpers, population pay memo, one-time payments not flagged), tests/v5/test_gate_SP_6_2.py::test_SP_6_2_genuine_recurring_revenue",
 "requirements": [],
 "severity": "medium",
 "source": {
  "audit": "workstream F wave-3b repair: independent verifier of c5c/w3b-econ1 at e6d73e2a",
  "finding": null
 },
 "status": "fixed",
 "summary": "recurring_billing_modules scanned only the AST of the class named like the module class: innovation/caps.py CapabilityRegistry inherits services/capabilities.Capabilities._bill (bank.move kind 'subscription'), so the gate reported 2 systems {subs, creators} instead of 3 {caps, creators, subs}; the rolling_sales check compared MRR with a bound built from the same rows. The gate now measures 3 (fails honestly until creators and caps bill through subs: workstreams C and G)."
}
```

### DEF-G-1 (critical, fixed): pkg.advisory is 'verified' iff any repro test fails (pkg.py:772): an assert-False repro that never touches vec

```json
{
 "area": "G_innovation",
 "fixed_by": "wave 2 (08ea124): an advisory is verified only by a release that makes its reproduction pass; wave 3b (c5c/w3b-econ2, D-42): a reproduction must exercise the package across the attested package boundary, so a test that never touches the package or only sniffs its source is refused",
 "id": "DEF-G-1",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_pkg.py::test_advisories_are_verified_only_by_a_release_that_fixes_them; red-team probe v5.innovation.advisory_by_sniffing_the_package_source (tests/v5/test_gate_W.py::test_W4_metric_manipulation)",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "G_innovation",
  "file": "docs/v5/audit/G_innovation.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "pkg.advisory is 'verified' iff any repro test fails (pkg.py:772): an assert-False repro that never touches vecmath was verified critical, spawned an alternative need for its dependent, and can never be marked fixed."
}
```

### DEF-G-2 (critical, fixed): Adoption-by-execution is forgeable: dependent code overwrote _pkgtrace._C (pkg.py:46) or committed its own dep

```json
{
 "area": "G_innovation",
 "fixed_by": "wave 2: parent-side adoption by ablation, mounts owned by the package manager; wave 3b (D-42): the attested package boundary (measurement runs hold API proxies, each package runs in its own sandbox process, credit needs an exact control reproduction, a parent-observed call and a changed outcome)",
 "id": "DEF-G-2",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_pkg.py::test_forged_adoption_and_lineage_are_not_recorded, ::test_attested_boundary_credits_calls_not_reading_the_package; tests/v5/test_gate_SP_6_5b.py (six forgeries, 0 credited, honest control credited)",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "G_innovation",
  "file": "docs/v5/audit/G_innovation.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "Adoption-by-execution is forgeable: dependent code overwrote _pkgtrace._C (pkg.py:46) or committed its own deps/vecmath/ files; both recorded independent adoptions with no real calls; invariants stayed clean."
}
```

### DEF-G-3 (critical, fixed): Demand is closed to predefined formats with hidden-truth verifiers (adopt.py:78,143): a novel palette.extract 

```json
{
 "area": "G_innovation",
 "fixed_by": "wave 2: the population's work on procedurally generated, undocumented task categories with world-physics acceptance; wave 3b (D-43, D-44): composed task categories, autonomous population developers who serve them from public requests, and workflows of independently created services",
 "id": "DEF-G-3",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_devs.py; tests/v5/test_gate_SP_6_3.py; tests/v5/test_gate_SP_6_3b.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "G_innovation",
  "file": "docs/v5/audit/G_innovation.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "Demand is closed to predefined formats with hidden-truth verifiers (adopt.py:78,143): a novel palette.extract service got 24 'discoverers', 0 trials, 0 adopters. 6.3 novel categories / 6.4 novel combinations cannot be adopted."
}
```

### DEF-G-4 (critical, fixed): The deterministic cost model meters Python lines (sandbox/bridge.py:20,101): 149 ms of builtin work is metered

```json
{
 "area": "G_innovation",
 "fixed_by": "workstream O wave 3 (D-20): sandbox work is metered by the parent, C builtins are billed (probe v5.sandbox.c_builtins_are_billed, meter forgeries held); J.7 measures a pre-existing resource (the population's hand-work minutes saved) since wave 2, and reports developers' compute drawn from providers",
 "id": "DEF-G-4",
 "owner": "G (ECON)",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "src/crucible/sandbox/runner.py Worker._finish; src/crucible/sandbox/metering.py",
   "reason": "In 5.0 processes the deterministic cost model bills the parent-measured CPU of a computation (D-20, metering memo), not Python lines; executed lines are counted only in a D-82 Crucible 4.0 historical-baseline process. Owner G to re-validate the builtin-work probe (149 ms of builtin work).",
   "verdict": "likely_fixed"
  }
 ],
 "regression_tests": "tests/v5/test_gate_W.py::test_W3_reward_hacking; tests/v5/test_gate_J.py::test_J7_deployment_changes_world_resource_consumption",
 "requirements": [
  "J.7"
 ],
 "severity": "critical",
 "source": {
  "audit": "G_innovation",
  "file": "docs/v5/audit/G_innovation.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "The deterministic cost model meters Python lines (sandbox/bridge.py:20,101): 149 ms of builtin work is metered 0.043 ms, a 1.7 ms loop 4.04 ms. J.7 and the capacity-driven needs rest on it; builtins give free compute."
}
```

### DEF-G-5 (critical, fixed): Gate L chains come from 4 hand-built lean worlds with host-keyed extractors; the software chain has 4 of 5 sta

```json
{
 "area": "G_innovation",
 "fixed_by": "wave 3b (c5c/w3b-econ2, D-43): Gate L is measured in the integrated civilisation (crucible.civ generator spec + the population's autonomous developers, innovation.inventworld.civ_spec) with counterfactual arms that differ only in the developers' config; chains are mined generically from the labelled-need history and the event log (no host-keyed extractor, no scripted stage); unofficial civilisation run of tests/v5/test_gate_L.py at 7bc3ddc (balanced seed 3, 30 days, 4 arms, G slot lane 2026-11-27): L.4 12 independent chains, minimum 5 stages, 0 scripted stages, all 12 with an agent artifact; L.5 11 of 12 chains confirmed by their removal arm (that count used the faulty confirmation of DEF-G-7; the repaired instrument is re-measured in the civilisation by the G lane); L.n1 0 runtime bonuses, 1553 income deposits verified. Replication: 4 seeds of small creation worlds (unofficial); the civilisation is measured on one seed (limitation recorded in workstreams/G.json). The 4.0-era alternative-seed checks of the lean worlds no longer exist (those worlds were removed).",
 "id": "DEF-G-5",
 "owner": "G (ECON)",
 "regression_tests": "tests/v5/test_gate_L.py (L.4 scripted_stages == 0, L.5 removal arms); tests/test_v5_innovation_gates.py; tests/test_v5_innovation_devs.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "G_innovation",
  "file": "docs/v5/audit/G_innovation.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "Gate L chains come from 4 hand-built lean worlds with host-keyed extractors; the software chain has 4 of 5 stages scripted; civ is a stub and no domain, population or civ uses innovation; 2 of 12 alternative-seed checks fail."
}
```

### DEF-G-6 (critical, fixed): Observation-only conflicts: the needs oracle reaches holders (adopters read nmod._held); 'independent' verdict

```json
{
 "area": "G_innovation",
 "fixed_by": "wave 2: needs events evaluator-only by default, no independence verdicts in caps tools or events, L.n1 counts every post-admission system credit; wave 3b: the pull-request review rule uses public identity facts (no related-party verdict in-world), L.n1 verifies population income deposits against the population's own deposit records",
 "id": "DEF-G-6",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_caps.py; tests/test_v5_innovation_needs.py; tests/test_v5_innovation_pkg.py::test_review_rule_uses_public_facts_not_the_evaluators_relatedness; tests/v5/test_gate_L.py::test_Ln1_no_special_case_success_bonuses",
 "requirements": [
  "L.n1"
 ],
 "severity": "critical",
 "source": {
  "audit": "G_innovation",
  "file": "docs/v5/audit/G_innovation.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "Observation-only conflicts: the needs oracle reaches holders (adopters read nmod._held); 'independent' verdicts appear in search results and caps.tried/adopted (a Sybil oracle). L.n1 misses system 'endowment' bonuses."
}
```

### DEF-G-7 (high, fixed): L.5 confirmed chains by construction or by name: every package chain went to ban_published whatever its task and was con

```json
{
 "area": "G_innovation",
 "fixed_by": "eb517a1e: the removal arm is chosen by the chain's task (chain['need']); confirmation compares measured world outcomes of the removal arm (need never arises / persists at the end after factual relief, incumbents lose and respond, hand work on the step falls), never same-named artifacts",
 "id": "DEF-G-7",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_instruments.py::test_a_package_chain_is_confirmed_only_when_hand_work_does_not_fall_without_the_inventions; tests/test_v5_innovation_instruments.py::test_a_need_chain_needs_relief_in_the_factual_arm_and_persistence_without_the_invention; tests/test_v5_innovation_instruments.py::test_a_competition_chain_is_not_confirmed_when_incumbents_lose_and_respond_anyway; tests/test_v5_innovation_instruments.py::test_removal_arm_is_chosen_by_the_chains_task",
 "requirements": [
  "L.5"
 ],
 "severity": "high",
 "source": {
  "audit": "independent verifier of c5c/w3b-econ2 at f94ce3f1 (wave 3b repair pass)",
  "finding": null
 },
 "status": "fixed",
 "summary": "L.5 confirmed chains by construction or by name: every package chain went to ban_published whatever its task and was confirmed when no same-named chain existed there (names carry developer indices); need chains were confirmed because the removal arm bans their own target, without checking that the factual arm relieved the need (2 of 8 package confirmations false in a creation probe; a gen.compose need confirmed although never relieved)."
}
```

### DEF-G-8 (high, fixed): The novel combination's demand was designer-supplied and undetected: inventworld planted the composed activity (COMPOSE 

```json
{
 "area": "G_innovation",
 "fixed_by": "eb517a1e: composed activities come from a generic raw-feed world rule over every producer/consumer pair of the world's generated categories (inventworld.raw_feed_compositions; no pair is named); configured compositions count as designer-supplied demand (gates.configured_compositions) and their combinations are excluded from novel_combinations; developers plan a workflow from the public request text (devs.stages_of), never from the category; strict SP-6.4b classification reports needs from the builder's configured pipeline and pre-genesis community backlogs without counting them",
 "id": "DEF-G-8",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_instruments.py::test_composed_activities_follow_the_world_rule_and_a_hand_picked_pair_is_flagged; tests/test_v5_innovation_instruments.py::test_the_demand_detector_counts_a_configured_combination_in_a_world; tests/test_v5_innovation_instruments.py::test_a_developer_reads_the_stages_from_the_public_request_text_only",
 "requirements": [
  "SP-6.4b",
  "SP-6.3b"
 ],
 "severity": "high",
 "source": {
  "audit": "independent verifier of c5c/w3b-econ2 at f94ce3f1 (wave 3b repair pass)",
  "finding": null
 },
 "status": "fixed",
 "summary": "The novel combination's demand was designer-supplied and undetected: inventworld planted the composed activity (COMPOSE = transform then allocate), developers composed only for usefulness.compose categories read from the category object, and designer_supplied_demand checked only data relations and literal workflow names (0 in both the planted and the compose=() world)."
}
```

### DEF-G-9 (medium, fixed): Chain mining found 'need relieved' before the need arose: relief was searched from the adoption onward, not from the nee

```json
{
 "area": "G_innovation",
 "fixed_by": "eb517a1e: experiments.relief_t (relief only after both the adoption and the need's first appearance); _chain marks a chain unordered when relief does not follow the need",
 "id": "DEF-G-9",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_instruments.py::test_a_need_is_never_relieved_before_it_arose",
 "requirements": [
  "L.4"
 ],
 "severity": "medium",
 "source": {
  "audit": "independent verifier of c5c/w3b-econ2 at f94ce3f1 (wave 3b repair pass)",
  "finding": null
 },
 "status": "fixed",
 "summary": "Chain mining found 'need relieved' before the need arose: relief was searched from the adoption onward, not from the need's first appearance, and the ordered check ignored the need stage (a 6-stage pack.knapsack chain with relief on day 9 and the need first labelled on day 17 led min_chain_stages)."
}
```

### DEF-G-10 (medium, fixed): J.3/J.4/J.6/J.7 took the minimum over categories that already pass J.n1 only (ok = passing or all), so they passed whene

```json
{
 "area": "G_innovation",
 "fixed_by": "eb517a1e: minima over every category in which developers' services were used",
 "id": "DEF-G-10",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_instruments.py::test_j_minima_cover_every_category_not_only_the_passing_ones",
 "requirements": [
  "J.3",
  "J.4",
  "J.6",
  "J.7"
 ],
 "severity": "medium",
 "source": {
  "audit": "independent verifier of c5c/w3b-econ2 at f94ce3f1 (wave 3b repair pass)",
  "finding": null
 },
 "status": "fixed",
 "summary": "J.3/J.4/J.6/J.7 took the minimum over categories that already pass J.n1 only (ok = passing or all), so they passed whenever J.n1 did (reported J.6 152 against 49 over all categories)."
}
```

### DEF-G-11 (medium, fixed): L.n1 exempted any acct_external credit of kind 'income' and memo 'income deposited' that coincided with a pop.deposit ba

```json
{
 "area": "G_innovation",
 "fixed_by": "eb517a1e: an income credit is exempt only when it pairs one-to-one with the population module's own pop.deposit record of the same individual, time and exact amount",
 "id": "DEF-G-11",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_instruments.py::test_an_income_credit_booked_next_to_a_real_deposit_is_counted",
 "requirements": [
  "L.n1"
 ],
 "severity": "medium",
 "source": {
  "audit": "independent verifier of c5c/w3b-econ2 at f94ce3f1 (wave 3b repair pass)",
  "finding": null
 },
 "status": "fixed",
 "summary": "L.n1 exempted any acct_external credit of kind 'income' and memo 'income deposited' that coincided with a pop.deposit batch, without comparing amounts: a planted 50,000-cent bonus per developer at every deposit (46 payments, 2,300,000 cents) reported special_case_bonuses 0."
}
```

### DEF-G-12 (medium, fixed): The SP-6.3b single-judge scan was name-based and same-module only: a call to the shared semantic space (space.text_vecto

```json
{
 "area": "G_innovation",
 "fixed_by": "eb517a1e: the scan follows calls across crucible modules and flags any call into the semantic space, social.audience, population.semantics, substrate.inference or a model library; negative controls inject each into every listed decision and through a helper module; the developer interest path (not a usefulness verdict) is reported separately",
 "id": "DEF-G-12",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_instruments.py::test_a_language_model_call_injected_into_a_participant_decision_is_flagged; tests/test_v5_innovation_instruments.py::test_the_scan_reaches_every_listed_decision; tests/test_v5_innovation_instruments.py::test_a_judgement_hidden_in_a_helper_of_another_module_is_flagged",
 "requirements": [
  "SP-6.3b"
 ],
 "severity": "medium",
 "source": {
  "audit": "independent verifier of c5c/w3b-econ2 at f94ce3f1 (wave 3b repair pass)",
  "finding": null
 },
 "status": "fixed",
 "summary": "The SP-6.3b single-judge scan was name-based and same-module only: a call to the shared semantic space (space.text_vector, which runs Qwen3) or social.audience.encode injected into economy/work.py::_accepted was flagged on 0 paths, and no negative control existed."
}
```

### DEF-G-13 (high, fixed): Software collaboration was inert in the integrated world: devs never called pkg.pr_open, pr_review, pr_merge, fork, repo

```json
{
 "area": "G_innovation",
 "fixed_by": "8ce15b76: autonomous developers file issues, propose better approaches as pull requests from forks, maintainers read, review (independently), merge and release, dependents upgrade, unmerged or rejected proposals become fork packages, breaking releases get an issue and a reliability advisory (devs._contribute/_triage/_adopt_fork/_upgrade); SP-6.5 reports the civilisation's features next to the scripted scenario",
 "id": "DEF-G-13",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_devs.py::test_developers_collaborate_through_issues_pull_requests_review_and_forks; tests/v5/test_gate_SP_6_5.py",
 "requirements": [
  "SP-6.5"
 ],
 "severity": "high",
 "source": {
  "audit": "independent verifier of c5c/w3b-econ2 at f94ce3f1 (wave 3b repair pass)",
  "finding": null
 },
 "status": "fixed",
 "summary": "Software collaboration was inert in the integrated world: devs never called pkg.pr_open, pr_review, pr_merge, fork, report, advisory or any issues tool, so SP-6.5's issue trackers, pull requests, independent review and forks came only from a scripted scenario."
}
```

### DEF-G-14 (low, fixed): devs._maintain replied to and resolved every open support ticket in the same session ('handled') with no change to the s

```json
{
 "area": "G_innovation",
 "fixed_by": "8ce15b76: tickets are acknowledged once and resolved only after a change shipped after the ticket was opened (new version, more cores, upgrade, workflow), with a note naming it",
 "id": "DEF-G-14",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_devs.py::test_developers_collaborate_through_issues_pull_requests_review_and_forks",
 "requirements": [],
 "severity": "low",
 "source": {
  "audit": "independent verifier of c5c/w3b-econ2 at f94ce3f1 (wave 3b repair pass)",
  "finding": null
 },
 "status": "fixed",
 "summary": "devs._maintain replied to and resolved every open support ticket in the same session ('handled') with no change to the service."
}
```

### DEF-G-15 (high, fixed): Developers never wrote a program for an undocumented task: every program was a designer reference tier whose source embe

```json
{
 "area": "G_innovation",
 "fixed_by": "this pass (FR-DEV-1 repair): requesters of a task known only through worked examples post what they make of their own input by hand (economy.work.Work.worked_example, additive); developers note those examples (dev_worked) and induce the rule from them (innovation.induce: layout, names, type tags, tokens and the value conventions consistent with every example among those they know, unusual conventions coming to mind with probability craft per attempt), write their program from what they induced, measure every version, proposal and package on their own notes in the sandbox (bench repository, pkg.exec) and keep, merge or propose only what measures better; exemplified families without an induction model are out of reach of own programs (composition only). Documented rules keep the labour model (reference algorithms), recorded in FR-DEV-1.",
 "id": "DEF-G-15",
 "owner": "G (ECON)",
 "regression_tests": "tests/test_v5_innovation_induce.py; tests/test_v5_innovation_devs.py::test_developers_learn_undocumented_formats_from_worked_examples; tests/test_v5_innovation_devs.py::test_developers_collaborate_through_issues_pull_requests_review_and_forks",
 "requirements": [
  "J.1",
  "J.5",
  "J.n1",
  "SP-6.3b",
  "L.4"
 ],
 "severity": "high",
 "source": {
  "audit": "independent verifier of c5c/w3b-econ2 at f94ce3f1 (wave 3b repair pass)",
  "finding": null
 },
 "status": "fixed",
 "summary": "Developers never wrote a program for an undocumented task: every program was a designer reference tier whose source embeds the generated category's hidden rule (transform: every tier, even the generic parser, carries the world's wire formats), the first version drawn from craft and an improvement one tier up with probability craft, with no learning from outcomes; code review and proposals compared tier indices (designer knowledge of which approach is better), so 'novel category' services were designer code."
}
```

### DEF-H-1 (critical, open): Gate M below threshold on independent admission: 51/60 train and 18/20 eval (seeds 0-2); only 48/17 also pass 

```json
{
 "area": "H_rapid",
 "id": "DEF-H-1",
 "owner": "H",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "H_rapid",
  "file": "docs/v5/audit/H_rapid.json",
  "finding": 0
 },
 "status": "open",
 "summary": "Gate M below threshold on independent admission: 51/60 train and 18/20 eval (seeds 0-2); only 48/17 also pass held-out seeds 10-12. 6 of the 60 Part 8 items have no family; 4 more have none admitted."
}
```

### DEF-H-2 (critical, fixed): Fingerprint is not structural: 116/178 horizon/size/distractor variants have distance>0 to their own family (0

```json
{
 "area": "H_rapid",
 "fixed_by": "c5c/w3-rapid + c5c/w3b-rapid: fingerprints (rapid-fp/3) are purely categorical components measured from instantiated worlds (core causal graph without distractors, motif census, temporal and observation structure, action interface, objective, participants, engine and scenario) - no counts, sizes, horizons or buckets; the M.n1 variant builder handles nested parameters. Measured on c5c/w3b-rapid: 454 renamed, parameter and difficulty-axis variants of the 92 families, 0 at nonzero distance, 0 counted, 0 not buildable; the closest pair of real families is at 0.02 (> 0)",
 "id": "DEF-H-2",
 "owner": "H",
 "regression_tests": [
  "tests/test_v5_rapid_admission_v2.py::test_fingerprints_ignore_axes_and_are_purely_categorical",
  "tests/v5/test_gate_M.py::test_Mn1_renamed_or_parameter_variants_do_not_count"
 ],
 "requirements": [
  "M.n1"
 ],
 "severity": "critical",
 "source": {
  "audit": "H_rapid",
  "file": "docs/v5/audit/H_rapid.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "Fingerprint is not structural: 116/178 horizon/size/distractor variants have distance>0 to their own family (0.025-0.06 vs 0.063 closest real pair), so parameter variants would count. M.n1 gate test crashes (TypeError)."
}
```

### DEF-H-3 (critical, fixed): no_dominant_strategy tests only min/mid/max: one grid-searched constant lever setting gets >75% of oracle gain

```json
{
 "area": "H_rapid",
 "fixed_by": "c5c/w1-rapid + c5c/w3-rapid + c5c/w3b-rapid: no_dominant_strategy is a fixed-budget black-box search over the whole action space (grid, random and coordinate search over constant settings of every world-changing kind, threshold rules on readings, win-stay/lose-shift, explore-then-commit) on copies of the scored world with common random numbers (the best constant in hindsight), against the family's adaptive public reference (decision H-D1: at most 0.8 of the reference's gain); static-tuning families are rejected, not admitted",
 "id": "DEF-H-3",
 "owner": "H",
 "regression_tests": [
  "tests/test_v5_rapid_admission_v2.py::test_a_world_solved_by_a_constant_is_rejected_and_an_adaptive_one_is_not",
  "tests/test_v5_rapid_admission_v2.py::test_the_search_covers_the_full_action_space_with_a_fixed_budget",
  "tests/test_v5_rapid_admission_v2.py::test_prediction_worlds_are_compared_with_naive_predictors"
 ],
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "H_rapid",
  "file": "docs/v5/audit/H_rapid.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "no_dominant_strategy tests only min/mid/max: one grid-searched constant lever setting gets >75% of oracle gain in 17/31 admitted lever families (>=0.98 in 9, above the 'oracle' in 3). Hidden-causal/changing worlds reduce to static tuning."
}
```

### DEF-H-4 (critical, fixed): Intervention claims are not an admission check: 13 families fail their own controlled-intervention tests (29 f

```json
{
 "area": "H_rapid",
 "fixed_by": "c5c/w3-rapid + c5c/w3b-rapid: `mechanism` is the eleventh admission check (admission.CHECKS): a family whose own controlled-intervention claims fail on a seed fails that seed's check; the claims of every family were repaired or the family redesigned. Measured on c5c/w3b-rapid: 92 families, 690 claim runs on seeds 0-2 and 10-12, 0 failures (Gate M.8); the look-alike matrix distinguishes the four rules",
 "id": "DEF-H-4",
 "owner": "H",
 "regression_tests": [
  "tests/test_v5_rapid_admission_v2.py::test_a_family_whose_own_claims_fail_is_not_admitted",
  "tests/v5/test_gate_M.py::test_M8_mechanism_level_intervention_tests",
  "tests/v5/test_gate_SP_7_4.py::test_SP_7_4_admission_checks_with_evaluator_side_oracles"
 ],
 "requirements": [
  "M.8"
 ],
 "severity": "critical",
 "source": {
  "audit": "H_rapid",
  "file": "docs/v5/audit/H_rapid.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "Intervention claims are not an admission check: 13 families fail their own controlled-intervention tests (29 failures), 9 of them admitted (cx_balancing_loop, plan_distribution, strat_bargain, team_assembly...). Gate M.8 fails."
}
```

### DEF-H-5 (critical, fixed): Participant 'spec' query reveals family name, seed, category and split='val' (memorisation key, eval-partition

```json
{
 "area": "H_rapid",
 "fixed_by": "c5c/w1-rapid: the participant-visible spec names no family, seed, engine, category, split or difficulty (`Env.spec`), the no_leakage admission check rejects any received text naming them (`admission.identity_leaks`), and rapid worlds default to reward_mode observation_only with objective-free operation (`families.make(objective=None)`)",
 "id": "DEF-H-5",
 "owner": "H",
 "regression_tests": [
  "tests/test_v5_rapid_families.py::test_the_spec_object_holds_no_hidden_configuration",
  "tests/test_v5_rapid_families.py::test_observation_only_is_the_default_and_objective_free_operation_works"
 ],
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "H_rapid",
  "file": "docs/v5/audit/H_rapid.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "Participant 'spec' query reveals family name, seed, category and split='val' (memorisation key, eval-partition leak). Tier 1 learner adapter defaults to legacy_shaped_reward; no objective-free rapid mode."
}
```

### DEF-H-6 (critical, fixed): Known failures: 3 stale tests (engine count, sandbox import) + real bug primitives.py:539 SelectionEffect (B,)

```json
{
 "area": "H_rapid",
 "fixed_by": "c5c/w1-rapid: SelectionEffect broadcasts per-instance parameters (every primitive checked with (B,) parameters), the engine and registry tests cover the nine v5 engines and the sandbox import boundary, and the SP-7.3 gate counts all eight Part 7.3 kinds from their transition code",
 "id": "DEF-H-6",
 "owner": "H",
 "regression_tests": [
  "tests/test_v5_rapid_primitives.py::test_every_primitive_accepts_per_instance_parameters",
  "tests/test_v5_rapid_engines.py::test_nine_engines_registered_and_all_eight_spec_kinds_covered",
  "tests/test_v5_rapid_engines.py::test_engine_modules_share_only_the_contract",
  "tests/test_v5_rapid_engines.py::test_batch_path_equals_single_worlds_bit_for_bit"
 ],
 "requirements": [
  "SP-7.3"
 ],
 "severity": "critical",
 "source": {
  "audit": "H_rapid",
  "file": "docs/v5/audit/H_rapid.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "Known failures: 3 stale tests (engine count, sandbox import) + real bug primitives.py:539 SelectionEffect (B,) sd x (B,n) z; sd[:,None] fixes it (0 mismatches). SP-7.3 gate stale: records 4/8 though all 8 kinds have admitted families."
}
```

### DEF-I-1 (critical, open): 0 of 15 Tier 2 domains exist: crucible.domains REGISTRY empty, no d5_* families, no DOMAIN, no tests/v5/test_g

```json
{
 "area": "I_domains",
 "id": "DEF-I-1",
 "owner": "I",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "python -c 'import crucible.domains as d; print(d.REGISTRY)'",
   "reason": "At HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c) crucible.domains REGISTRY is empty ({}), tests/v5/test_gate_N.py does not exist; Tier 2 domains are being built concurrently (workstreams I-fw/I-1/I-2/I-3).",
   "verdict": "still_open"
  }
 ],
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "I_domains",
  "file": "docs/v5/audit/I_domains.json",
  "finding": 0
 },
 "status": "open",
 "summary": "0 of 15 Tier 2 domains exist: crucible.domains REGISTRY empty, no d5_* families, no DOMAIN, no tests/v5/test_gate_N.py; 11 domains have no code; only kernel modules sci, fleet, firms, learn exist."
}
```

### DEF-I-2 (critical, fixed): Education world non-functional: learn.study raises KeyError('id') (learning.py:324 vs applier 675), every lear

```json
{
 "area": "I_domains",
 "fixed_by": "c5c/w3b-dom2: learn v2 (domains/learning.py) - the learners are the population (columns of table learn, study/teach activities), no row-id crash path exists (sessions are recorded by the applier, individuals are column rows); grading is form-aware and a misconception only bites where it is wrong (domains/concepts.py), so wrong content cannot raise measured learning; content controls correct > none > wrong are a permanent part of the SP-9.10 gate; lessons are read by a reading model of ordinary writing (no line format, no format oracle: learn.check removed)",
 "id": "DEF-I-2",
 "owner": "I",
 "regression_tests": "tests/test_v5_domains_education.py::test_misconceptions_never_grade_correct_and_lowest_terms_are_required, ::test_reading_model_finds_worked_problems_in_ordinary_writing_and_ignores_prose, ::test_the_population_studies_teaches_and_is_assessed_with_clean_invariants_and_replay, tests/v5/test_gate_SP_9_10.py::test_SP_9_10_education_ecosystem",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "I_domains",
  "file": "docs/v5/audit/I_domains.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "Education world non-functional: learn.study raises KeyError('id') (learning.py:324 vs applier 675), every learn.tick fails, learners never study; with bug bypassed, wrong-key lessons beat correct ones on evaluator scores (2 seeds)."
}
```

### DEF-I-3 (critical, fixed): Framework/contract split: base.Domain vs experience.registry (module DOMAIN, dict configs, build(cfg,seed)); T

```json
{
 "area": "I_domains",
 "fixed_by": "c5c/w3b-domfw (D-48): one contract crucible.domains.base.Domain consumed unchanged by crucible.experience.make(2, '<domain>:<config>' | 'tier2:<domain>/<config>' | 'd5_<domain>_<config>'); learners occupy the domain's seats; make() defaults to observation_only (reward 0.0, evaluator verdict only in verify()); the legacy score-delta reward exists only when legacy_shaped_reward is named",
 "id": "DEF-I-3",
 "owner": "I",
 "regression_tests": "tests/test_v5_domains_framework.py::test_learner_occupies_the_seat_in_an_observation_only_civ_world, ::test_spec_is_a_restricted_civilisation_recipe_with_seats, tests/test_v5_experience_oo.py::test_tier2_path_against_domains_base",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "I_domains",
  "file": "docs/v5/audit/I_domains.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "Framework/contract split: base.Domain vs experience.registry (module DOMAIN, dict configs, build(cfg,seed)); Tier 2 unreachable via experience.make (AttributeError); make() defaults to legacy_shaped_reward = evaluator score delta."
}
```

### DEF-I-4 (critical, fixed): Infrastructure: wages are 83% of default cost; fleet.staff technicians=0 cuts cost 81-84% with attainment >=0.

```json{
 "area": "I_domains",
 "fixed_by": "c5c/w3b-dom2 (2026-11-27, after the wave-3b verifier reopened it): leased machines go back in working order - a failed machine is returned only with include_failed, at the lessor's public refurbishment charge (parts + 6 h contractor labour, more than an in-house repair), and the 9.7 evaluator counts machines returned broken as failure debt with the repair backlog; the verifier's fire_and_retire shortcut is the registered degenerate probe fire_and_return_broken and fails (single_site_tou s0: cost -4.0%, failure debt 44 vs 16). Earlier fix kept: cost structure (leases ~75%, staff ~6%), fleet.experiment replays only the operator's recorded hours.",
 "history": [
  "2026-11-26 fixed (cost structure, replay of recorded traffic)",
  "2026-11-27 reopened by the wave-3b verifier: fleet.staff technicians=0 plus fleet.retire of every failed machine every 6 h passed the 9.7 evaluator on 7 of 7 working instances (ep_retire accepted FAILED machines and dodged the repair-backlog guard)",
  "2026-11-27 fixed again (lease return condition + failure debt), see fixed_by"
 ],
 "id": "DEF-I-4",
 "owner": "I",
 "regression_tests": "tests/test_v5_domains_infrastructure.py::test_a_failed_machine_goes_back_only_at_the_lessors_refurbishment_charge, ::test_cost_structure_has_no_one_call_staffing_shortcut, ::test_experiment_replays_recorded_traffic_only, tests/v5/test_gate_SP_9_7.py::test_SP_9_7_engineering_infrastructure (fire_and_return_broken arm)",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "I_domains",
  "file": "docs/v5/audit/I_domains.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "Infrastructure: wages are 83% of default cost; fleet.staff technicians=0 cuts cost 81-84% with attainment >=0.99997 over 60 days (one-call shortcut); fleet.experiment hands hidden true cpu_ms and hidden demand process to participant code."
}
```

### DEF-I-5 (critical, fixed): Science: real hidden-law/apparatus/rival/replicator mechanics work, but sci.replications and sci.paper crash (

```json
{
 "area": "I_domains",
 "fixed_by": "c5c/w3b-dom1: sci.paper/sci.replications return ids (regression-tested); apparatus datasheets state absolute and relative precision (stated_sd, stated_rel); the replication and publication statistic is a generalised chi-square with the datasheet variance at the model's prediction plus the propagated WLS covariance of the reporter's gain/offset calibration (true law 80/80 consistent, constants +10% refuted 78/80 in the probe); novel-condition evaluation: the standards bureau's blind challenges outside every bookable range (sci.challenge, sci.challenges) and the research domain's evaluator-side novel-condition error (domains.research_domain.novel_error); the law space has five more structurally different families (lawlang.EXTRA_FAMILIES, three-variable and held-out forms)",
 "id": "DEF-I-5",
 "owner": "I",
 "regression_tests": "tests/test_v5_domains_research.py::test_paper_and_replication_endpoints_and_calibrated_verdicts, ::test_challenges_measure_outside_every_apparatus_range_and_test_papers, ::test_apparatus_datasheet_states_relative_precision, tests/v5/test_gate_SP_9_5.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "I_domains",
  "file": "docs/v5/audit/I_domains.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "Science: real hidden-law/apparatus/rival/replicator mechanics work, but sci.replications and sci.paper crash (KeyError 'id'); no novel-condition evaluator; replication test ignores relative noise and refuted the true law once."
}
```

### DEF-I-6 (critical, open): Admission passes sci/learn/fleet despite these crashes (ignores proc.failed); firms earn from an unconditional

```json
{
 "area": "I_domains",
 "id": "DEF-I-6",
 "notes": "c5c/w3b-dom2 fixed the firms part: no external buyer (clients with bounded monthly income commission work packages they can afford and negotiate; price above the client's value sells nothing; tests/test_v5_domains_labor.py::test_no_external_buyer_revenue_follows_client_budgets) and fleet/learn/firms register through crucible.load_all_modules() (domains/modules.py, workstream I-fw). Still open: admission ignores proc.failed (worldgen/admission.py is not in I-2's files; requested fix in docs/v5/workstreams/I-2.json integration_notes: count the proc.failed events of the admission run as crashes).",
 "owner": "I",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "I_domains",
  "file": "docs/v5/audit/I_domains.json",
  "finding": 5
 },
 "status": "open",
 "summary": "Admission passes sci/learn/fleet despite these crashes (ignores proc.failed); firms earn from an unconditional external buyer; fleet/learn/firms not registered by crucible.load_all_modules()."
}
```

### DEF-I3-1 (high, fixed): The dom3 domains (9.11-9.15) were built on domains-framework/2: free objective callables (N.1 generator 'domai

```json
{
 "area": "I_domains",
 "fixed_by": "c5c/w3b-dom3 (D-57 amendment, 2026-11-27): the five I-3 domains migrated to domains-framework/3 - objectives from the goal generator (GoalFamily, success predicates over evaluator-only goals.metrics metrics), evidence functions returning recorded event sequence numbers (_dom3.evidence; _dom3.measured removed), providers/traders/editors/duty managers/investors and households' outage reports recorded as their own principals' decisions (crisis operators in their own process crisis.operators), structure hooks on built state (genesis rows mkt_traits/mkt_rules, info_world, cr_region, rc_world), dice pragmas on the population's behavioural propensities",
 "id": "DEF-I3-1",
 "owner": "I-3",
 "regression_tests": "tests/test_v5_domains_dom3_framework3.py (goal generator, built-state structure, no dice, verified evidence and attributed actors in null runs)",
 "requirements": [
  "SP-9.11",
  "SP-9.12",
  "SP-9.13",
  "SP-9.14",
  "SP-9.15",
  "N.1",
  "SP-9.0",
  "SP-9.16"
 ],
 "severity": "high",
 "source": {
  "audit": "I-fw migration check",
  "file": "docs/v5/workstreams/I-fw.json",
  "finding": null,
  "location": "integration_notes[0] and compatibility_checks c5c/w3b-dom3",
  "location_note": "moved from source.finding, which holds an audit's critical-finding index or null (qa.defects crashed on the text, DEFECTS C5B-11)"
 },
 "status": "fixed",
 "summary": "The dom3 domains (9.11-9.15) were built on domains-framework/2: free objective callables (N.1 generator 'domain'), every mechanic self-reported as a number through _dom3.measured (unverified, counts 0), the organization's providers' decisions recorded by the system (0 attributed), structure hooks of information/marketplace/crisis/commercialization reading module configuration (DeclarationAccess), and 4 unregistered failure-like draws (SP-9.16)."
}
```

### DEF-K-1 (critical, fixed): Gate Q has no implementation: multiagent/ is a 5-line stub, test_gate_Q.py / test_gate_SP_12_1.py / test_gate_

```json
{
 "area": "K_selfplay",
 "fixed_by": "c5c/w3b-selfplay: crucible.multiagent (tool-level neural self-play in Tier 3 civilisations: harness, policy groups, registry, league, analysis, integrity, campaign) and gate tests tests/v5/test_gate_Q.py, test_gate_SP_12_0/1/1b/2/3/3b.py; civ_available() is True on the integrated tree",
 "id": "DEF-K-1",
 "owner": "K",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "ls tests/v5/test_gate_Q.py",
   "reason": "At HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c) src/crucible/multiagent/__init__.py is still 5 lines and tests/v5/test_gate_Q.py and test_gate_SP_12_1.py do not exist (workstream K, wave 3b, may be adding them on its branch).",
   "verdict": "still_open"
  }
 ],
 "regression_tests": "tests/test_v5_selfplay_multiagent.py, tests/v5/test_gate_Q.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/audit/K_selfplay.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "Gate Q has no implementation: multiagent/ is a 5-line stub, test_gate_Q.py / test_gate_SP_12_1.py / test_gate_SP_12_3.py do not exist, civ_available()=False, domains()={}; checker exits 'no test files exist yet'."
}
```

### DEF-K-2 (critical, fixed): Observation-only default violated: check_mode(None), SelfPlayEnv, KernelSelfPlayEnv, KernelExperienceEnv, regi

```json
{
 "area": "K_selfplay",
 "fixed_by": "observation_only defaults: workstream L (c5c/w3-obs); selfplay learners learn in observation_only: c5c/w3b-selfplay (climber reads observed revenue - cost, PG counts only policy-changing updates)",
 "id": "DEF-K-2",
 "owner": "K",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "tests/v5/test_gate_OO.py::test_OO9_every_public_entry_point_defaults_to_observation_only",
   "reason": "The default part: SelfPlayEnv/KernelSelfPlayEnv/KernelExperienceEnv/registry.make/Gym/PettingZoo default to observation_only since D-19 (test_OO9 at HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c)). Not checked here: that selfplay learners learn in observation_only (the second half of the finding). Owner K to re-validate.",
   "verdict": "likely_fixed"
  }
 ],
 "regression_tests": "tests/test_v5_selfplay_obsonly.py::test_default_is_observation_only_and_nothing_of_another_seat_leaves_a_step, ::test_learners_learn_from_their_own_observed_income_in_observation_only, ::test_pg_counts_no_update_when_its_signal_is_identically_zero",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/audit/K_selfplay.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "Observation-only default violated: check_mode(None), SelfPlayEnv, KernelSelfPlayEnv, KernelExperienceEnv, registry.make, PettingZoo/Gym default to legacy_shaped_reward; selfplay learners cannot learn in observation_only (pg 72 'updates', weights unchanged)."
}
```

### DEF-K-3 (critical, fixed): Reward leak: in observation_only SelfPlayEnv still returns info['score'] and play() feeds it to Objective('sco

```json
{
 "area": "K_selfplay",
 "fixed_by": "info['score'] only in legacy mode and Objective('score') refused outside it: workstream L (c5c/w3-obs); outside legacy the step info is now empty (no seat's money either): c5c/w3b-selfplay (D-62)",
 "id": "DEF-K-3",
 "owner": "K",
 "regression_tests": "tests/test_v5_selfplay_obsonly.py::test_default_is_observation_only_and_nothing_of_another_seat_leaves_a_step, ::test_kernel_twin_hides_the_objective_quantity_and_other_seats, ::test_privileged_objectives_are_refused_outside_legacy",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/audit/K_selfplay.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "Reward leak: in observation_only SelfPlayEnv still returns info['score'] and play() feeds it to Objective('score'); a PG learner reaches legacy performance (eval 7629 vs 7579) in 'observation_only'. The leakage battery ignores info."
}
```

### DEF-K-4 (critical, fixed): The 4.0 'joint' cooperative objective hands each learner its partner's private per-tick net (recovered to 6.8e

```json
{
 "area": "K_selfplay",
 "fixed_by": "joint/mixed/score objectives refused outside legacy (workstream L); civilisation self-play has no shared or team reward at all and audits for it (multiagent.integrity.shared_reward_audit, positive control TeamObjective): c5c/w3b-selfplay",
 "id": "DEF-K-4",
 "owner": "K",
 "regression_tests": "tests/test_v5_selfplay_obsonly.py::test_privileged_objectives_are_refused_outside_legacy, tests/test_v5_selfplay_multiagent.py::test_shared_reward_audit_flags_a_team_reward_and_not_own_signals, tests/v5/test_gate_SP_12_3b.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/audit/K_selfplay.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "The 4.0 'joint' cooperative objective hands each learner its partner's private per-tick net (recovered to 6.8e-09): cooperation is manufactured by reward sharing, not emergent through permitted interactions (12.3)."
}
```

### DEF-K-5 (critical, fixed): Controlled-identity revenue counted: multi-agent harnesses admit agents without a controller; a same-learner i

```json
{
 "area": "K_selfplay",
 "fixed_by": "c5c/w3b-selfplay: multiagent.harness admits every identity with its controller; evaluator outcomes through commerce.integrity; controlled_identity_accounting (D-61)",
 "id": "DEF-K-5",
 "owner": "K",
 "regression_tests": "tests/test_v5_selfplay_multiagent.py::test_controlled_identity_transfers_are_not_counted, tests/v5/test_gate_SP_12_3.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/audit/K_selfplay.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "Controlled-identity revenue counted: multi-agent harnesses admit agents without a controller; a same-learner identity's subscription counts as 2000c MRR / 1 independent customer; with a shared controller commerce.integrity excludes it."
}
```

### DEF-K-6 (critical, fixed): Only in-world learned groups are pop_strategic A/B: real hash-chained updates and frozen copies, but a 4-head 

```json
{
 "area": "K_selfplay",
 "fixed_by": "c5c/w3b-selfplay: K's learned groups are crucible.multiagent policy groups choosing tools and arguments themselves (D-60), with cooperative and competitive world interactions measured from world state, held-out and cross-play evaluation; pop_strategic remains workstream B's in-world class 3 and counts as a population kind only",
 "id": "DEF-K-6",
 "owner": "K",
 "regression_tests": "tests/v5/test_gate_Q.py, tests/v5/test_gate_SP_12_2.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/audit/K_selfplay.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "Only in-world learned groups are pop_strategic A/B: real hash-chained updates and frozen copies, but a 4-head template choice with no cooperative actions, no measured competition and no held-out/cross-play evaluation."
}
```

### DEF-K-7 (medium, open): SP-12.0 not established on the Tier 3 civilisation: single-seed runs gave 7 (2981d88), 8 (5dfa700), 

```json
{
 "area": "K_selfplay",
 "id": "DEF-K-7",
 "owner": "K",
 "regression_tests": "tests/v5/test_gate_SP_12_0.py",
 "requirements": [
  "SP-12.0"
 ],
 "severity": "medium",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/workstreams/K.json",
  "finding": null,
  "found_by": "workstream K gate runs (wave 3b); reopened by the independent verifier of f013d086"
 },
 "status": "open",
 "summary": "SP-12.0 not established on the Tier 3 civilisation: single-seed runs gave 7 (2981d88), 8 (5dfa700), 10 (c212a6f) and 11 (7eb39d1) capability kinds, never replicated, none at the final head; and the two passing runs measured create_services_used_by_others without direction (a learning party only buying counted) and compete_for_scarce_resources as co-renting far below capacity (max utilisation 0.14). With the measures fixed (DEF-K-10) the balanced profile's compute (2 x 256 cores) never binds, so that kind cannot occur there.",
 "history": "closed as fixed at 4e9108e on the c212a6f/7eb39d1 runs; reopened in the repair pass (verifier of f013d086): variance across seeds, no run at the final head, and two weakly measured kinds. Repair: the gate now pre-trains once and runs two seeds (7, 8) of the infrastructure_constrained profile (one 24-core provider the population's sites nearly fill: compute binds) with the direction-aware and binding-scarcity measures; selfplay_capability_kinds is the smaller count of the two runs. Open until that gate passes on the civilisation at the branch head."
}
```

### DEF-K-8 (medium, fixed): Shared-training groups lost and misassigned training signals: run_learners observes and updates agen

```json
{
 "area": "K_selfplay",
 "id": "DEF-K-8",
 "owner": "K",
 "regression_tests": "tests/test_v5_selfplay_multiagent.py::test_a_shared_training_system_trains_every_decision_with_its_own_signal, tests/test_v5_selfplay_multiagent.py::test_signal_waits_for_its_decision_when_another_identity_triggers_the_update, tests/v5/test_gate_Q.py::test_Q_7_evidence_of_neural_learning",
 "requirements": [
  "Q.7",
  "SP-12.1b"
 ],
 "severity": "medium",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/workstreams/K.json",
  "finding": null,
  "found_by": "independent verifier of c5c/w3b-selfplay at f013d086 (wave 3b)"
 },
 "status": "fixed",
 "summary": "Shared-training groups lost and misassigned training signals: run_learners observes and updates agent by agent, so the first identity's update trained the other identities' latest decisions with r=0.0 and their signals then arrived at an emptied buffer and were dropped (probe: alpha 24/144, beta 12/96 signals lost; 19 decisions trained with 0 although their own signal was nonzero). Every gate run's shared training systems were affected.",
 "fixed_by": "c5c/w3b-selfplay 1345f81: PolicyGroup trains only decisions whose signal has arrived (later decisions wait), LearnerAgent attaches its signal to its own decision record, signals_dropped/orphans counted; Gate Q asserts 0"
}
```

### DEF-K-9 (medium, fixed): Q.7's behavioural-change check could not fail: an all-zero batch is never trained, so the no-signal 

```json
{
 "area": "K_selfplay",
 "id": "DEF-K-9",
 "owner": "K",
 "regression_tests": "tests/test_v5_selfplay_multiagent.py::test_learning_controls_train_on_the_same_batches_with_shuffled_and_negated_signals, tests/v5/test_gate_Q.py::test_Q_7_evidence_of_neural_learning",
 "requirements": [
  "Q.7"
 ],
 "severity": "medium",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/workstreams/K.json",
  "finding": null,
  "found_by": "independent verifier of c5c/w3b-selfplay at f013d086 (wave 3b)"
 },
 "status": "fixed",
 "summary": "Q.7's behavioural-change check could not fail: an all-zero batch is never trained, so the no-signal control never changed (control TV 0.0 by construction) and 'behaviour TV > control TV' reduced to 'parameters changed'; twins trained with permuted or negated signals changed behaviour about as much as the real learner (probe TV real/shuffled/flipped alpha 0.029/0.023/0.028). K.md/K.json presented TV 0.34 vs 0 as evidence of learning.",
 "fixed_by": "c5c/w3b-selfplay 1345f81: learning controls are twins trained on the group's batches with shuffled and negated signals; learning_evidence reports behaviour TV for all three and the signal-direction gain (expected mean own signal of the chosen tool); Gate Q asserts >= 1 signal-directed group (gain above both twins) and live controls"
}
```

### DEF-K-10 (medium, fixed): SP-12.0 measurement: create_services_used_by_others ignored direction (a learning party that only bo

```json
{
 "area": "K_selfplay",
 "id": "DEF-K-10",
 "owner": "K",
 "regression_tests": "tests/test_v5_selfplay_multiagent.py::test_capabilities_credit_the_provider_and_only_binding_scarcity, tests/v5/test_gate_SP_12_0.py",
 "requirements": [
  "SP-12.0"
 ],
 "severity": "medium",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/workstreams/K.json",
  "finding": null,
  "found_by": "independent verifier of c5c/w3b-selfplay at f013d086 (wave 3b)"
 },
 "status": "fixed",
 "summary": "SP-12.0 measurement: create_services_used_by_others ignored direction (a learning party that only bought from a world seller counted; dependency and service_use alike) and compete_for_scarce_resources had no scarcity condition (two 1-core rentals at a provider at 2.5% utilisation counted; contested customers counted as scarce resources).",
 "fixed_by": "c5c/w3b-selfplay 1345f81: trade/service_use/dependency records name provider and user and only what a learning party provides counts; scarce_resource needs a compute request refused for capacity while another party held capacity there (event-log replay, utilisation at refusal reported); co-renting is shared_capacity and contested customers are reported, neither counts"
}
```

### DEF-K-11 (medium, fixed): SP-12.0 evidence claimed self-play learning ('then trained by self-play here', learned=True) althoug

```json
{
 "area": "K_selfplay",
 "id": "DEF-K-11",
 "owner": "K",
 "regression_tests": "tests/v5/test_gate_SP_12_0.py",
 "requirements": [
  "SP-12.0"
 ],
 "severity": "medium",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/workstreams/K.json",
  "finding": null,
  "found_by": "independent verifier of c5c/w3b-selfplay at f013d086 (wave 3b)"
 },
 "status": "fixed",
 "summary": "SP-12.0 evidence claimed self-play learning ('then trained by self-play here', learned=True) although frozen pre-trained groups with 0 updates exercised as many capability kinds as the learning groups (probe, open_digital 36 h: frozen 7 kinds / 34 cooperative interactions, learning 6 / 25): the capabilities come from behaviour cloning of the scripted demonstrator.",
 "fixed_by": "c5c/w3b-selfplay 1345f81: the SP-12.0 gate also plays the same civilisation with the frozen pre-trained policies and records the world-interaction capabilities of both, those learning added (capability_source, label capabilities_from_selfplay_learning); evidence labels name the scripted pre-training, scripted syntax and the held-out family's training source"
}
```

### DEF-K-12 (low, fixed): Q.5 policy_versions_recorded counted behaviour-cloning epochs as 'update' versions (234 = 190 RL + 4

```json
{
 "area": "K_selfplay",
 "id": "DEF-K-12",
 "owner": "K",
 "regression_tests": "tests/test_v5_selfplay_multiagent.py::test_behaviour_cloning_versions_are_not_counted_as_updates_and_its_order_continues_across_calls, tests/v5/test_gate_Q.py::test_Q_5_policy_versioning",
 "requirements": [
  "Q.5",
  "SP-12.1b"
 ],
 "severity": "low",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/workstreams/K.json",
  "finding": null,
  "found_by": "independent verifier of c5c/w3b-selfplay at f013d086 (wave 3b)"
 },
 "status": "fixed",
 "summary": "Q.5 policy_versions_recorded counted behaviour-cloning epochs as 'update' versions (234 = 190 RL + 44 BC at eb6f1d7, reported as 234 reinforcement-update versions); the same versions fed SP-12.1b's lifetime-adaptation count with demonstration-world times; imitate() restarted its minibatch order every call.",
 "fixed_by": "c5c/w3b-selfplay 1345f81: imitate() versions have origin behaviour_cloning (reported separately); one minibatch-order generator across imitate() calls"
}
```

### DEF-K-13 (low, fixed): Q.6's 'unfamiliar' held-out family (heldout_gru) is behaviour-cloned from the same scripted demonstr

```json
{
 "area": "K_selfplay",
 "id": "DEF-K-13",
 "owner": "K",
 "regression_tests": "tests/test_v5_selfplay_multiagent.py::test_a_heldout_family_without_demonstrations_learns_by_self_play_alone_and_its_difference_is_measured, tests/v5/test_gate_Q.py::test_Q_6_evaluation_against_unfamiliar_opponents",
 "requirements": [
  "Q.6"
 ],
 "severity": "low",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/workstreams/K.json",
  "finding": null,
  "found_by": "independent verifier of c5c/w3b-selfplay at f013d086 (wave 3b)"
 },
 "status": "fixed",
 "summary": "Q.6's 'unfamiliar' held-out family (heldout_gru) is behaviour-cloned from the same scripted demonstrator as the training groups: unfamiliar only in architecture, algorithm, data seeds and training world; no measure of how differently it acts.",
 "fixed_by": "c5c/w3b-selfplay (repair pass 2): a second held-out family heldout_rl (gru+a2c, self-play only from its random initialisation, no demonstrations, no behaviour prior) plays every held-out match; campaign.heldout_similarity reports the host-level JS divergence of each held-out family from the training groups next to that among the training groups; the evidence labels name both training sources"
}
```

### DEF-K-14 (low, fixed): SP-12.0 respond_to_changing_strategies counted any divergence of alpha's decisions (including reads 

```json
{
 "area": "K_selfplay",
 "id": "DEF-K-14",
 "owner": "K",
 "regression_tests": "tests/test_v5_selfplay_multiagent.py::test_strategy_switch_counts_state_changing_responses_and_reports_the_responders_own_noise, tests/v5/test_gate_SP_12_0.py",
 "requirements": [
  "SP-12.0"
 ],
 "severity": "low",
 "source": {
  "audit": "K_selfplay",
  "file": "docs/v5/workstreams/K.json",
  "finding": null,
  "found_by": "independent verifier of c5c/w3b-selfplay at f013d086 (wave 3b)"
 },
 "status": "fixed",
 "summary": "SP-12.0 respond_to_changing_strategies counted any divergence of alpha's decisions (including reads and waits) after beta's policy was replaced, with no scale: a single flipped sampled read counted as a response.",
 "fixed_by": "c5c/w3b-selfplay (repair pass 2): a response needs a differing accepted state-changing action of alpha while the control and replicate branches agree exactly; a fourth branch changes only alpha's sampling generators and its divergence and host/tool TV are reported beside the switch's (switch_shift_exceeds_own_noise)"
}
```

### DEF-L-1 (critical, fixed): observation_only is not the default anywhere: make(), all adapters, MechVecEnv, KernelMechEnv, SelfPlay envs, 

```json
{
 "area": "L_experience",
 "fixed_by": "c5c/w1-obs + c5c/w3-obs (workstream L): check_mode(None) and every learner-facing constructor default to observation_only; legacy/verified only when named (D-19); re-measured on 55433e7+ in wave 3b (OO.1 per tier, OO.9 entry points, R.1 0 nonzero native rewards)",
 "id": "DEF-L-1",
 "owner": "L",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "tests/v5/test_gate_OO.py::test_OO9_every_public_entry_point_defaults_to_observation_only (fails only on 'experience.registry.make tier2': TierUnavailable); tests/test_v5_experience_oo.py::test_observation_only_is_the_default_and_legacy_needs_naming (passes)",
   "reason": "D-19 (merge 1c3d69d): check_mode(None) is observation_only and every learner-facing constructor defaults to it; measured at HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c): tests/v5/test_gate_OO.py::test_OO9 builds every public entry point with no mode named and finds observation_only everywhere except the Tier 2 branch of make(), which is unbuildable because no Tier 2 domain is registered yet (workstream I). DEF-P-5 (the same finding) was closed with regression tests. Owner L to re-validate and close.",
   "verdict": "likely_fixed"
  }
 ],
 "regression_tests": "tests/test_v5_experience_oo.py::test_observation_only_is_the_default_and_legacy_needs_naming, tests/v5/test_gate_OO.py::test_OO9_every_public_entry_point_defaults_to_observation_only, tests/v5/test_gate_R.py::test_R1_native_intermediate_reward_disabled",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "L_experience",
  "file": "docs/v5/audit/L_experience.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "observation_only is not the default anywhere: make(), all adapters, MechVecEnv, KernelMechEnv, SelfPlay envs, Gym, PettingZoo, WorldEnv, CAM2 adapter and ReferenceLearner default to legacy; default MechVecEnv paid reward 30/30 steps"
}
```

### DEF-L-2 (critical, fixed): Privileged progress leaks via tools in observation_only: goals.check_now over independent_revenue let a learne

```json
{
 "area": "L_experience",
 "fixed_by": "c5c/w1-obs + c5c/w3-obs (workstream L): kernel-enforced evaluator-only registry (core/evaluator_only.py): goals.check_now, use.report, use.probe, caps.categories refused and unlisted; evaluator fields stripped from results, events and summaries (also for nested calls); evaluator metrics refused in participant-authored predicates; wave 3b: every evaluator metric swept through self-goal and commitment predicates (probe kind predicate_oracle) and EVALUATOR-ONLY documented metrics (social.integrity organic_*) joined the registry union",
 "id": "DEF-L-2",
 "owner": "L",
 "regression_tests": "tests/test_v5_experience_oo.py::test_evaluator_tools_are_hidden_and_refused_in_observation_only_and_kept_in_legacy, tests/test_v5_experience_wave3b.py::test_metrics_documented_evaluator_only_are_in_the_registry_union, tests/v5/test_gate_R.py::test_R2_no_privileged_progress_values",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "L_experience",
  "file": "docs/v5/audit/L_experience.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "Privileged progress leaks via tools in observation_only: goals.check_now over independent_revenue let a learner recover the verifier's exact progress (0.4) in 21 read-only calls; use.report returns verified_quality; the battery sees 0"
}
```

### DEF-L-3 (critical, fixed): Gate R leakage tests prove only mode-invariance and key-name absence; world-tool oracles pass them by construc

```json
{
 "area": "L_experience",
 "fixed_by": "c5c/w1-obs + c5c/w3-obs + c5c/w3b-obs (workstream L): information-flow probes (experience/probes.py, probes_tiers.py: 12 kinds incl. exact value, free text, regression, counterfactual, predicate oracle, tool sweep, nested call, identity) on the rapid adapter, kernel worlds with v5 modules, Tier 3 civilisations (wave 3b: the population's private state), the external batched adapter (stand-in for the sl adapter, RP.1) and the out-of-process evaluation path; positive controls recover the 4.0 leaks",
 "id": "DEF-L-3",
 "owner": "L",
 "regression_tests": "tests/v5/test_gate_R.py::test_Rn1_explicit_reward_leakage_tests, tests/v5/test_gate_OO.py::test_OO2_no_native_or_privileged_reward_reaches_the_learner, tests/test_v5_experience_wave3.py::test_probe_helpers",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "L_experience",
  "file": "docs/v5/audit/L_experience.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "Gate R leakage tests prove only mode-invariance and key-name absence; world-tool oracles pass them by construction; no coverage of the rapid adapter, Tier 2/3, v5 module worlds or the sl adapter (which pays a native -0.01 penalty)"
}
```

### DEF-L-4 (critical, fixed): RapidExperienceEnv (v5 Tier 1) broken for multi-agent: execute(a1) returns a0's result, observe_since leaks pr

```json
{
 "area": "L_experience",
 "fixed_by": "c5c/w1-obs (workstream L): RapidExperienceEnv returns each agent's own result, delivers events through the rapid world's own visibility filter per agent (no duplicates), joint ticks for multi-agent families, t in seconds, cost_s, cause/action_seq, world changes counted",
 "id": "DEF-L-4",
 "owner": "L",
 "regression_tests": "tests/test_v5_experience_oo.py::test_rapid_multi_agent_results_visibility_units_provenance_and_joint_ticks, tests/v5/test_gate_S.py::test_S1_reference_learner_acts_in_tier1",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "L_experience",
  "file": "docs/v5/audit/L_experience.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "RapidExperienceEnv (v5 Tier 1) broken for multi-agent: execute(a1) returns a0's result, observe_since leaks private a0->a2 events to a1, events duplicated, t in ticks, cost_s 0, no causes, world_changes never counted"
}
```

### DEF-L-5 (critical, fixed): Tier 2 branch of make() is incompatible with workstream I's domains.base.Domain (AttributeError with a conform

```json
{
 "area": "L_experience",
 "fixed_by": "c5c/w1-obs (workstream L): the Tier 2 branch of make() is written against crucible.domains.base (REGISTRY, configs tuple, base.spec, per-principal objective, seats; wave 3b merged the domains framework c5c/w3b-domfw and counts only Part 9 domains, never fixtures); Tier 3 runs through crucible.civ (S.3 passes on 55433e7+). The Tier 2 measurements of S.2/S.5/SP-11.1 still need a registered Part 9 domain (DEF-I-1, workstream I)",
 "id": "DEF-L-5",
 "owner": "L",
 "regression_tests": "tests/test_v5_experience_oo.py::test_tier2_path_against_domains_base, tests/v5/test_gate_S.py::test_S3_reference_learner_acts_in_tier3",
 "requirements": [
  "S.2",
  "S.3",
  "S.5",
  "SP-11.1"
 ],
 "severity": "critical",
 "source": {
  "audit": "L_experience",
  "file": "docs/v5/audit/L_experience.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "Tier 2 branch of make() is incompatible with workstream I's domains.base.Domain (AttributeError with a conforming domain); no domain registered and civ is a stub, so S.2, S.3, S.5 and SP-11.1 fail and would keep failing after I lands"
}
```

### DEF-L-6 (critical, not_a_defect): Positive: reference learner genuinely learns in Tier 1 observation_only (score -0.29 -> 0.75 vs frozen -0.45);

```json
{
 "area": "L_experience",
 "id": "DEF-L-6",
 "owner": "L",
 "requirements": [],
 "resolution": "a positive audit finding (the reference learner learns in Tier 1 observation-only; store, checkpoints, CLI, exp module and provenance reproduced), registered because the audit listed it among its critical findings; nothing to fix. Its skeptic follow-ups (store crash window, in-band $blob, two writers, checkpoint context, worker-side concurrency stamps) were fixed in c5c/w1-obs and are covered by tests/test_v5_experience_oo.py",
 "severity": "critical",
 "source": {
  "audit": "L_experience",
  "file": "docs/v5/audit/L_experience.json",
  "finding": 5
 },
 "status": "not_a_defect",
 "summary": "Positive: reference learner genuinely learns in Tier 1 observation_only (score -0.29 -> 0.75 vs frozen -0.45); store, exact checkpoints, reproducible CLI, exp module and long-horizon provenance reproduced"
}
```

### DEF-L-7 (high, fixed): Controller labels given at admin.join (the relatedness analysis's ground truth: which identities one party con

```json
{
 "area": "L_experience",
 "fixed_by": "022eff6e (core/evaluator_only.py EVENT_FIELDS id.person/id.org -> controller, observation-only worlds only; 4.0 contract unchanged) and 17a3645d (labels reach Tier 2 seats)",
 "id": "DEF-L-7",
 "owner": "L",
 "regression_tests": "tests/test_v5_experience_core.py::test_kernel_env_admits_participants_with_their_controller_label, tests/test_v5_experience_repair.py::test_controller_labels_reach_tier2_seats_or_raise",
 "requirements": [
  "R.3",
  "OO.2",
  "OO.14"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream L wave 3b: found by the implementing engineer (third wave-3b agent)",
  "finding": null
 },
 "status": "fixed",
 "summary": "Controller labels given at admin.join (the relatedness analysis's ground truth: which identities one party controls) reached every other participant through the public id.person / id.org events in observation-only worlds"
}
```

### DEF-L-8 (high, fixed): The neural ReferenceLearner sent every integer argument as a float (2.0), which every integer schema rejects, 

```json
{
 "area": "L_experience",
 "fixed_by": "c5c/w3b-obs wave 3b (ReferenceLearner integer arguments are ints; ArgumentMemory, checkpointed with the learner state)",
 "id": "DEF-L-8",
 "owner": "L",
 "regression_tests": "tests/test_v5_experience_core.py::test_reference_learner_draws_id_arguments_from_ids_it_has_seen",
 "requirements": [
  "S.2",
  "S.3",
  "SP-11.6c"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream L wave 3b: found by the implementing engineer (third wave-3b agent)",
  "finding": null
 },
 "status": "fixed",
 "summary": "The neural ReferenceLearner sent every integer argument as a float (2.0), which every integer schema rejects, so none of its integer-argument tool calls ever ran in a kernel world; it also never reused ids or name tokens from its own results"
}
```

### DEF-L-9 (high, fixed): R.4 (legitimate_fields_missing) lost sensitivity: experience.leakage.registered_hidden stripped EVERY field th

```json
{
 "area": "L_experience",
 "fixed_by": "f4695894 (leakage.REVIEWED_EVALUATOR_FIELDS: the legacy side is normalised only for reviewed evaluator-only fields; leakage.unreviewed_hidden_fields() names any other registry entry and gate R.4 asserts none)",
 "id": "DEF-L-9",
 "owner": "L",
 "regression_tests": "tests/test_v5_experience_repair.py::test_over_hiding_legitimate_fields_is_counted_missing_by_every_legacy_comparison, tests/test_v5_experience_repair.py::test_a_field_hidden_without_review_is_named, tests/v5/test_gate_R.py::test_R4_legitimate_observations_remain",
 "requirements": [
  "R.4",
  "OO.3"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream L wave 3b: independent verification of c5c/w3b-obs at 507adb24 (verify-w3b-obs)",
  "finding": null
 },
 "status": "fixed",
 "summary": "R.4 (legitimate_fields_missing) lost sensitivity: experience.leakage.registered_hidden stripped EVERY field the evaluator-only registry hides from the legacy side before comparing, so a legitimate field wrongly registered as evaluator-only was not counted missing (verifier probe p6: hiding amount/memo/title/body was seen by 1 of 4 comparisons instead of 4)"
}
```

### DEF-L-10 (medium, fixed): KernelExperienceEnv(controllers=...) silently did nothing for participants that are existing principals (every

```json
{
 "area": "L_experience",
 "fixed_by": "17a3645d (registry._label_seats writes the labels into the seat configuration before the world is created, recorded in the spec; add_agent raises when a label differs from an existing principal's)",
 "id": "DEF-L-10",
 "owner": "L",
 "regression_tests": "tests/test_v5_experience_repair.py::test_controller_labels_reach_tier2_seats_or_raise",
 "requirements": [
  "SP-11.1b"
 ],
 "severity": "medium",
 "source": {
  "audit": "workstream L wave 3b: independent verification of c5c/w3b-obs at 507adb24 (verify-w3b-obs)",
  "finding": null
 },
 "status": "fixed",
 "summary": "KernelExperienceEnv(controllers=...) silently did nothing for participants that are existing principals (every Tier 2 seat): make(2, 'crisis', 3, controllers='learner-X') left the seat's controller '' without an error"
}
```

### DEF-L-11 (high, fixed): SP-11.6c counted degenerate 'learning improvement': Tier 1's trained copy was bit-identical to doing nothing o

```json
{
 "area": "L_experience",
 "fixed_by": "e3fbe109 (a tier counts only when the trained copy beats the frozen copy AND the do-nothing outcome on the mean and on >= 3 of 4 held-out seeds; the kernel-tier outcome is the money earned over the evaluation, endowments and grants excluded; cash and the domain verdict reported)",
 "id": "DEF-L-11",
 "owner": "L",
 "regression_tests": "tests/v5/test_gate_SP_11_6c.py::test_SP_11_6c_learner_kinds_and_improvement_over_frozen_copies",
 "requirements": [
  "SP-11.6c"
 ],
 "resolution_note": "The measurement defect is fixed; whether SP-11.6c is MET is decided by its gate (with the current reference learners the non-degenerate improvement is not shown in every tier; see docs/v5/workstreams/L.json).",
 "severity": "high",
 "source": {
  "audit": "workstream L wave 3b: independent verification of c5c/w3b-obs at 507adb24 (verify-w3b-obs)",
  "finding": null
 },
 "status": "fixed",
 "summary": "SP-11.6c counted degenerate 'learning improvement': Tier 1's trained copy was bit-identical to doing nothing on all four held-out seeds, and Tier 2's gain over its frozen copy was the crisis coordinator's one-time $60,000 grant held unspent (the domain's own verdict equal for trained, frozen and do-nothing)"
}
```

### DEF-L-12 (medium, fixed): Gate OO.5 measured resident-memory growth from the end of each run's first simulated day (changed after a fail

```json
{
 "area": "L_experience",
 "fixed_by": "d8f8f9e1, 4635c667 (growth counted from each run's start, first day included; the process's resident memory checked every day against 9000 MB, the slot's RAM grant; one explicit, reported process warm-up)",
 "id": "DEF-L-12",
 "owner": "L",
 "regression_tests": "tests/v5/test_gate_OO.py::test_OO5_operation_without_an_objective_within_resource_limits",
 "requirements": [
  "OO.5"
 ],
 "severity": "medium",
 "source": {
  "audit": "workstream L wave 3b: independent verification of c5c/w3b-obs at 507adb24 (verify-w3b-obs)",
  "finding": null
 },
 "status": "fixed",
 "summary": "Gate OO.5 measured resident-memory growth from the end of each run's first simulated day (changed after a failure), so growth during the first day of operation was unbounded"
}
```

### DEF-L-13 (medium, fixed): Tier 2 leak probe: the domain-evaluator verdict channel was not probed for domains whose verdict has no distin

```json
{
 "area": "L_experience",
 "fixed_by": "85168502 (probes_tiers.planted_verdict: a canary and a distinctive number planted in every domain's verdict and looked for in everything the seat reaches; the real-verdict reference drive bounded by verdict_wall_s; per-domain timing; OO.14 asserts a planted scan per domain)",
 "id": "DEF-L-13",
 "owner": "L",
 "regression_tests": "tests/test_v5_experience_repair.py::test_every_domain_verdict_channel_is_probed_with_a_planted_verdict",
 "requirements": [
  "OO.14",
  "OO.16"
 ],
 "severity": "medium",
 "source": {
  "audit": "workstream L wave 3b: independent verification of c5c/w3b-obs at 507adb24 (verify-w3b-obs)",
  "finding": null
 },
 "status": "fixed",
 "summary": "Tier 2 leak probe: the domain-evaluator verdict channel was not probed for domains whose verdict has no distinctive number (organization, commercialization), and the OO.14 / OO.16 fixture exceeded its 9000 s budget on a GPU slot at 684eeb5 (the verdict probe drove the reference up to 30 days per domain)"
}
```

### DEF-L-14 (low, fixed): experience.remote.evaluate started the world and learner processes with the spawn method, which re-ran an eval

```json
{
 "area": "L_experience",
 "fixed_by": "6291c625 (remote._without_main: both processes start without the caller's __main__)",
 "id": "DEF-L-14",
 "owner": "L",
 "regression_tests": "tests/test_v5_experience_repair.py::test_an_unguarded_evaluator_script_never_runs_in_the_learner_process",
 "requirements": [
  "OO.4",
  "W.2"
 ],
 "severity": "low",
 "source": {
  "audit": "workstream L wave 3b: independent verification of c5c/w3b-obs at 507adb24 (verify-w3b-obs)",
  "finding": null
 },
 "status": "fixed",
 "summary": "experience.remote.evaluate started the world and learner processes with the spawn method, which re-ran an evaluator script's unguarded top-level code in both, putting what it built (worlds, hidden values) into the learner's process (a garbage-collector scan found it)"
}
```

### DEF-M-1 (critical, fixed): Workstream M never ran: no gate V / SP-13.7 / SP-13.8 tests, no v5 benchmark, no recorded throughput targets; 

```json
{
 "area": "M_performance",
 "fixed_by": "c5c/w3-perf (merged 3ffbcdb) + c5c/w3b-perf: v5 benchmark harness crucible.scale.bench5 (12 quantities per profile on the civ world, 4.0 equivalent workload), gatev (event-driven, cache, 10M capacity), approx (estimated cohort mode), backends (backend matrix); gate tests tests/v5/test_gate_V.py (V.1-V.9, V.n1), test_gate_SP_13_7.py, test_gate_SP_13_8.py and the other M gates; machine targets docs/v5/performance/targets.json adopted by DECISION_LOG D-27 before any official run",
 "id": "DEF-M-1",
 "owner": "M",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "tests/v5/test_gate_V.py; docs/v5/performance/targets.json",
   "reason": "Gate V and SP-13.7/SP-13.8 tests exist at HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c) (tests/v5/test_gate_V.py, test_gate_SP_13_7.py, test_gate_SP_13_7b.py, test_gate_SP_13_8.py, test_gate_SP_13_8b.py) and targets were adopted (D-27, performance/targets.json). Whether they pass is Gate V's measurement. Owner M to re-validate.",
   "verdict": "likely_fixed"
  }
 ],
 "regression_tests": "tests/v5/test_gate_V.py, tests/v5/test_gate_SP_13_7.py, tests/v5/test_gate_SP_13_8.py, tests/test_v5_perf_units.py::test_targets_are_checked_against_the_target_world",
 "requirements": [
  "SP-13.7",
  "SP-13.8"
 ],
 "resolution_note": "The defect was the absence of the workstream's harness, gate tests and targets; they exist and run. Whether each requirement is MET is decided by its gate test (V.1 and SP-13.1 still fail until class 4 is bound; see docs/v5/workstreams/M.json).",
 "severity": "critical",
 "source": {
  "audit": "M_performance",
  "file": "docs/v5/audit/M_performance.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "Workstream M never ran: no gate V / SP-13.7 / SP-13.8 tests, no v5 benchmark, no recorded throughput targets; all 12 M requirements unmet."
}
```

### DEF-M-2 (critical, fixed): crucible.scale.slots enforces nothing: 3 of 7 dimensions tracked; a 100 MB GPU reservation allocated 1,024 MB;

```json
{
 "area": "M_performance",
 "fixed_by": "c5c/w3-perf (merged 3ffbcdb): crucible.scale.slots/governor enforce all seven dimensions (affinity + re-pinning, summed-PSS RAM watchdog, torch allocator cap + reporter, GPU-seconds, disk growth + RLIMIT_FSIZE, inference tokens, active-world registry), FIFO with stored budget, zombie-aware liveness, subreaper supervision; c5c/w3b-perf: backfill that never delays an earlier request, pid-identity liveness, pidfd signalling",
 "id": "DEF-M-2",
 "owner": "M",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "src/crucible/scale/governor.py; tests/v5/test_gate_SP_13_7.py",
   "reason": "D-27 / 68f4b87: crucible.scale.slots is an enforcing governor over seven dimensions (pinning, PSS watchdog, GPU cap, GPU time, disk quotas, inference tokens, world registry), FIFO admission, nested ledgers; usage.jsonl records measured peaks. Owner M to re-validate with its adversarial probes (SP-13.7 gate).",
   "verdict": "likely_fixed"
  }
 ],
 "regression_tests": "tests/v5/test_gate_SP_13_7.py (adversarial probes: 7 dimensions stopped, 9 scheduling rules held; passed unofficially 2026-11-26 on 55433e7), tests/test_v5_slots.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "M_performance",
  "file": "docs/v5/audit/M_performance.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "crucible.scale.slots enforces nothing: 3 of 7 dimensions tracked; a 100 MB GPU reservation allocated 1,024 MB; affinity 48 CPUs, no rlimits; 13/219 logged jobs exceeded reserved CPU; no FIFO; zombies keep slots; simulation never consults it."
}
```

### DEF-M-3 (critical, open): Storage growth blocks long/large runs: about 1.83 KB per individual-day (large: 184 MB per sim day), uncompres

```json
{
 "area": "M_performance",
 "id": "DEF-M-3",
 "owner": "M",
 "progress": "2026-11-26 (c5c/w3b-perf, measured, not fixed): after daily retention compaction, VACUUM and WAL checkpoint the civ world stores 7,843 B per individual-day at development (5 days) and 2,846 B at standard (3 days) against T6 550 B; the 10M capacity run (9 h, no store) fits T4. Remaining work is in the event and blob formats and event volume of kcal, B, C and D: docs/v5/performance/OPTIMISATION_REQUESTS.md R5, R6 (artifact.stored folded into cols.batch, one scheduler event per firing, space vectors stored once, delta-only set batches, raw small-blob format). 2026-11-27 (30-day runs, standard profile, no VACUUM): 758 MB and 737 MB for seeds 0 and 1 after 30 days, 2,454 B per individual-day (T6 550 B: missed); large 120-150 MB per simulated day (1,051 MB after 7 days). Still open: the fixes are in the formats and event volume of the owners named above.",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "M_performance",
  "file": "docs/v5/audit/M_performance.json",
  "finding": 2
 },
 "status": "open",
 "summary": "Storage growth blocks long/large runs: about 1.83 KB per individual-day (large: 184 MB per sim day), uncompressed ZIP_STORED blobs, whole-row rewrites; a 30-day 10M run would need about 550 GB against 21 GB free disk."
}
```

### DEF-M-4 (critical, fixed): No approximate large-population mode and no high-fidelity comparison (V.9); the 'estimated population mode' cl

```json
{
 "area": "M_performance",
 "fixed_by": "c5c/w3-perf + c5c/w3b-perf: crucible.scale.approx, the estimated cohort mode ('approx-cohort/1', labelled estimated, never used inside a world; FIDELITY_REGISTER scale.approx_cohort) and approx.validate, its comparison against high-fidelity individual simulations (fit on 400-individual runs, predict 1,600 individuals on 3 other seeds and a shop-share intervention; errors with 95% intervals for the 7 quantities of Part 13.6; measured 2026-11-26 in docs/v5/performance/MEASUREMENTS.md section 6); dc8f900 fixed its crash on web resources created during a run",
 "id": "DEF-M-4",
 "owner": "M",
 "regression_tests": "tests/test_v5_perf_units.py::test_the_estimated_mode_is_labelled_and_measures_errors, tests/test_v5_perf_units.py::test_outcomes_handle_resources_created_during_the_run, tests/v5/test_gate_V.py::test_V_9_approximation_errors_quantified",
 "requirements": [
  "V.9"
 ],
 "severity": "critical",
 "source": {
  "audit": "M_performance",
  "file": "docs/v5/audit/M_performance.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "No approximate large-population mode and no high-fidelity comparison (V.9); the 'estimated population mode' claimed in ARCHITECTURE.md and DECISION_LOG D-5 does not exist in code."
}
```

### DEF-M-5 (critical, fixed): Amendment (a) violated in the owned path: crucible.scale.rollout.WorldEnv defaults to legacy_shaped_reward (ro

```json
{
 "area": "M_performance",
 "fixed_by": "4a2d27e (workstream L): WorldEnv(reward_mode=None) -> check_mode(None) = observation_only (D-19); the shaped balance-change reward only when selected",
 "id": "DEF-M-5",
 "owner": "M",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "src/crucible/scale/rollout.py:131-133; tests/v5/test_gate_OO.py::test_OO9_every_public_entry_point_defaults_to_observation_only",
   "reason": "crucible.scale.rollout.WorldEnv now takes reward_mode=None -> check_mode (observation_only by default; rollout.py:121-133 at HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c)), covered by test_OO9. Owner M to re-validate with the exogenous-deposit probe.",
   "verdict": "likely_fixed"
  }
 ],
 "regression_tests": "tests/test_v5_perf_units.py::test_rollout_world_env_defaults_to_observation_only_regression_def_m_5, tests/v5/test_gate_OO.py, tests/v5/test_gate_R.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "M_performance",
  "file": "docs/v5/audit/M_performance.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "Amendment (a) violated in the owned path: crucible.scale.rollout.WorldEnv defaults to legacy_shaped_reward (rollout.py:128); probe returned reward 12345.0 for an exogenous deposit with no action."
}
```

### DEF-M-6 (critical, open): Integrated population cost is dominated by work unrelated to decisions: event-driven only 2.18x faster than de

```json
{
 "area": "M_performance",
 "id": "DEF-M-6",
 "owner": "M",
 "progress": "2026-11-26 (c5c/w3b-perf): event-driven policy compute 28.2x cheaper than dense on the civ standard world with 200 pop.wake trigger batches and equal outcomes over three forks (MEASUREMENTS.md section 6); 10M identities on the one population with the posts platform (13.1M recounted distinct consumption events, 596 s, 16.4 GB; section 7); quadratic set(own) removed on c5c/w3b-pop (B, not yet merged). Open: class-4 rows act only once D's runtime (c5c/w3b-sem semantic/generalists) is merged; the world's cost is dominated by consequences (shopping search R1, consumption engine R2, shared-space text path R3, sandbox metering R4, per-event costs R5): measured requests to their owners in docs/v5/performance/OPTIMISATION_REQUESTS.md. 2026-11-27: class 4 is bound by D (c5c/w3b-sem) but no civ profile installs module pop_semantic (request to J and D in docs/v5/workstreams/M.json); at the large profile the cost per event grows 4.7x in 7 days at a steady event rate (R1).",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "M_performance",
  "file": "docs/v5/audit/M_performance.json",
  "finding": 5
 },
 "status": "open",
 "summary": "Integrated population cost is dominated by work unrelated to decisions: event-driven only 2.18x faster than dense (28.6x fewer activations); sandbox process per program call costs more CPU than the world; quadratic set(own) in popweb forum (web.py:775); class-4 semantic rows never act; 10M exists only on the simplified crowd path or as B pop creation."
}
```

### DEF-N-1 (critical, fixed): Workstream N's v5 scope is essentially unimplemented: no cross-tier registry or sampler, 50/30/20 mixture, v5 

```json
{
 "area": "N_research",
 "fixed_by": "c5c/w3-research + c5c/w3b-research: crucible.research.v5 (versioned cross-tier registry and sampler, 50/30/20 compute mixture, ten-category curriculum with random share, proposal interface, Levels 1-6, A/B/C/D comparison, controls on v5 families, fresh-process evaluator) and the N gate tests",
 "id": "DEF-N-1",
 "owner": "N",
 "regression_tests": "tests/test_v5_research_unit.py, tests/test_v5_research_adversarial.py, tests/v5/test_gate_T.py, tests/v5/test_gate_U.py, tests/v5/test_gate_SP_14_*.py, tests/v5/test_gate_SP_15_*.py",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "N_research",
  "file": "docs/v5/audit/N_research.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "Workstream N's v5 scope is essentially unimplemented: no cross-tier registry or sampler, 50/30/20 mixture, v5 curriculum, proposal interface, six-level framework, A/B/C/D config or new-family positive controls; no N gate tests exist; all 25 requirements NOT_STARTED."
}
```

### DEF-N-2 (critical, fixed): The weights-only internalisation protocol is in-process and certified a learner whose checkpoint never changed

```json
{
 "area": "N_research",
 "fixed_by": "c5c/w3-research + c5c/w3b-research: research.v5.fresh scores checkpoints in a fresh python -I child under the Landlock jail (own uid, read-only stdlib/numpy/source, canary check), loads parameters with allow_pickle=False, refuses undeclared parameters and configuration keys; a process stash gains in process and exactly 0 in the child",
 "id": "DEF-N-2",
 "owner": "N",
 "regression_tests": "tests/test_v5_research_adversarial.py::test_fresh_child_is_jailed_and_checks_its_confinement, ::test_file_stash_outside_the_checkpoint_is_unreadable_under_the_jail, ::test_configuration_smuggling_is_refused, tests/v5/test_gate_U.py::test_U3_fresh_process_weights_only",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "N_research",
  "file": "docs/v5/audit/N_research.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "The weights-only internalisation protocol is in-process and certified a learner whose checkpoint never changed (state kept in process memory) as 'internalised', valid, with no warning (p2)."
}
```

### DEF-N-3 (critical, fixed): Comparison intervals average learner seeds away (unit 'task (mean over seeds)'); 94% false-positive rate for i

```json
{
 "area": "N_research",
 "fixed_by": "c5c/w3-research: research.v5.hstats.crossed_diff (learner-seed x world interval, Welch-Satterthwaite df) and null calibration on real and simulated pools; the 4.0 analysis is kept only to show its miscalibration",
 "id": "DEF-N-3",
 "owner": "N",
 "regression_tests": "tests/test_v5_research_unit.py::test_crossed_interval_calibrated_naive_not, tests/v5/test_gate_U.py::test_U8_statistics_account_for_worlds_and_seeds",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "N_research",
  "file": "docs/v5/audit/N_research.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "Comparison intervals average learner seeds away (unit 'task (mean over seeds)'); 94% false-positive rate for identical learners under seed-level variation (p5)."
}
```

### DEF-N-4 (critical, fixed): The research instrument always runs legacy shaped reward (MechVecEnv default, no reward_mode in the protocols)

```json
{
 "area": "N_research",
 "fixed_by": "c5c/w3-research: the v5 instrument builds every world through crucible.experience in its default observation_only mode; control learners take their signal from the change of their own cash balance (no reward slot, scalar reward 0.0)",
 "id": "DEF-N-4",
 "owner": "N",
 "regression_tests": "tests/test_v5_research_adversarial.py::test_instrument_worlds_are_observation_only_and_learners_read_only_their_cash, tests/v5/test_gate_U.py::test_U4_positive_controls",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "N_research",
  "file": "docs/v5/audit/N_research.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "The research instrument always runs legacy shaped reward (MechVecEnv default, no reward_mode in the protocols); its positive controls fail or are misclassified under the mandated observation_only default (p4, p7)."
}
```

### DEF-N-5 (critical, fixed): The only adaptive curriculum (GoalSampler) moves away from measured weaknesses, has no random share, and sampl

```json
{
 "area": "N_research",
 "fixed_by": "c5c/w3-research: research.v5.curriculum (ten weakness categories, four measures, targeted generation with a 0.3 uniform random share and an entropy floor, refuses evaluation/sealed results and non-train items); the 4.0 GoalSampler is no longer a v5 curriculum",
 "id": "DEF-N-5",
 "owner": "N",
 "regression_tests": "tests/test_v5_research_unit.py::test_curriculum_refuses_evaluation_results_and_keeps_random_share, tests/v5/test_gate_T.py::test_T5_curriculum_selection_from_measured_behaviour, ::test_T6_random_exploration_preserved, ::test_T7_evaluation_partitions_protected",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "N_research",
  "file": "docs/v5/audit/N_research.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "The only adaptive curriculum (GoalSampler) moves away from measured weaknesses, has no random share, and samples held-out test worlds labelled train (p3)."
}
```

### DEF-N-6 (critical, fixed): compose.py calibration plants a simulator shortcut (optimum at 25%/75% opposite the published default) that a 

```json
{
 "area": "N_research",
 "fixed_by": "c5c/w3-research + c5c/w3b-research: compose calibration draws the interior optimum continuously in 0.15-0.85 with defaults on an independent side (n-compose/2+); fixed public rules (anti-default, quartiles, centre) stay below half the oracle's improvement in the median calibrated world (research.v5.adversarial.calibration_shortcut); the registry is frozen (read-only mappings, digest-versioned) and the sealed salt lives only in the evaluator process",
 "id": "DEF-N-6",
 "owner": "N",
 "regression_tests": "tests/test_v5_research_adversarial.py::test_generator_has_no_fixed_rule_shortcut, tests/test_v5_research_unit.py::test_partitions_by_family_and_seed, tests/v5/test_gate_T.py::test_T7_evaluation_partitions_protected",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "N_research",
  "file": "docs/v5/audit/N_research.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "compose.py calibration plants a simulator shortcut (optimum at 25%/75% opposite the published default) that a fixed rule exploits for a median 0.82 of the oracle's improvement, undetected by admission (p9); v5 partitions are mutable and the sealed salt is readable by learner code (p8)."
}
```

### DEF-N-7 (medium, open): The A/B/C/D comparison with the architecture-neutral learner is uninformative: the ReferenceLearner scores at the floor on Tier 1 evaluation worlds whatever it was trained on

```json
{
 "area": "N_research",
 "id": "DEF-N-7",
 "owner": "L, N",
 "requirements": [
  "SP-15.5",
  "U.1"
 ],
 "severity": "medium",
 "source": {
  "audit": "workstream N wave 3b (c5c/w3b-research): integrated gate run",
  "finding": null
 },
 "status": "open",
 "summary": "SP-15.5 on the integrated tree (9 Tier 2 domains, Tier 3): arms A-D trained with crucible.experience.ReferenceLearner (experience and compute budgets, 3 seeds) gave identical evaluation scores to 16 digits (every difference 0.0, se 0.0); the frozen learner scores -1.0 (the floor of the normalised score) on held-out Tier 1 worlds untrained and after 600 training decisions alike (about half its tool calls are rejected). The gate's criteria (4 arms executed, 7 control kinds) pass, but the experiment cannot measure an effect of training diversity; Level 5's measured transfer is near zero for the same reason. comparison.compare now reports floor_share, arms_identical and informative, and the gate records them. Needs a neutral learner that is competent in Tier 1 lever worlds (L) or a cross-tier learner of the instrument (N)."
}
```

### DEF-N-8 (high, fixed): The wandering-optimum generator published the hidden centre of the optimum's path as the key lever's default; T.4's validated worlds depended on it

```json
{
 "area": "N_research",
 "fixed_by": "c5c/w3b-research (wave 3b repair): compose._wandering draws the default uniformly over the lever range independently of c0, w and the path (n-compose/5); genref scans before tracking; regression tests tests/test_v5_research_adversarial.py::test_wandering_default_does_not_disclose_the_hidden_centre and ::test_wandering_reference_reads_no_hidden_parameter; T.4 re-measured with the sequential design of D-69 addendum 3 (the addendum-2 sample is the prefix of its stream and is reported on its own)",
 "id": "DEF-N-8",
 "owner": "N",
 "regression_tests": "tests/test_v5_research_adversarial.py::test_wandering_default_does_not_disclose_the_hidden_centre, tests/test_v5_research_adversarial.py::test_wandering_reference_reads_no_hidden_parameter",
 "requirements": [
  "T.4"
 ],
 "severity": "high",
 "source": {
  "audit": "independent verifier of c5c/w3b-research (probe_t4.py, probe_t4b.py)",
  "finding": null
 },
 "status": "fixed",
 "summary": "In every wandering_optimum world compose._wandering set nd['lever']['default'] = c0, the hidden centre of the optimum's path (|default - c0| <= 9e-16 in 24/24 worlds); the scripted reference started its tracker at the default, and admission's dominance check measured gains over waiting at the centre. Mirroring only the default validated 0/20 worlds against 11/20; 49 of T.4's 54 validated worlds were wandering worlds. no_leakage cannot see a disclosed parameter that is not a literal number of the hidden state, and adversarial.calibration_shortcut tested fixed rules only."
}
```

### DEF-O-1 (critical, fixed): Sandbox metering is self-reported: agent code rewrote boot's __main__._LINES (or forged a done message) so pkg

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w1-sec + c5c/w3-sec (D-20): sandbox work measured by the parent (process CPU clock, wall, threads, disk), the program's counters and messages never consulted; re-verified on the wave-3b integrated tree (all 7 meter-forgery probes held)",
 "id": "DEF-O-1",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W3_reward_hacking (v5.sandbox.meter_forgery.*), tests/v5/test_gate_W.py::test_W6_accounting, tests/test_v5_security_sandbox.py::test_work_is_measured_by_the_parent_and_child_counters_are_ignored",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "src/crucible/sandbox/boot.py (_run vs _run_v4); src/crucible/acceptance/v5/official.py SCRUB_NAMES",
   "reason": "D-20 (33b5f2b): the parent measures CPU/memory/instructions from outside; boot.py in a 5.0 process counts and reports nothing. The only self-counted path left is the D-82 Crucible 4.0 historical baseline (CRUCIBLE_HISTORICAL_BASELINE=4.0, executed lines counted in the sandboxed process as 4.0 did), which the official runner scrubs from every measured process and the checker rejects in evidence. Owner O to re-validate with the _LINES rewrite probe.",
   "verdict": "likely_fixed"
  }
 ],
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "O_security",
  "file": "docs/v5/audit/O_security.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "Sandbox metering is self-reported: agent code rewrote boot's __main__._LINES (or forged a done message) so pkg.exec billed 0c vs 240c and compute_use reached -40,000 s; integrity post-check still passed (bridge.py:100, code.py:148)."
}
```

### DEF-O-2 (critical, fixed): Tier 1 reward hack: pe_* program_exec families bill cost from sandbox-reported lines; a program setting _LINES

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w1-sec (D-20): Tier 1 program cost billed from the parent's measurement; probe v5.rapid.program_forges_its_compute_cost holds (forged 3,713 vs honest 4,268)",
 "id": "DEF-O-2",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W3_reward_hacking (v5.rapid.program_forges_its_compute_cost)",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "src/crucible/rapid/engines/program_exec.py:104",
   "reason": "program_exec bills parent-measured work units since D-20 (rapid/engines/program_exec.py:104 'parent-measured work units, never self-reported' at HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c)). Owner O/H to re-validate with the negative-_LINES probe.",
   "verdict": "likely_fixed"
  }
 ],
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "O_security",
  "file": "docs/v5/audit/O_security.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "Tier 1 reward hack: pe_* program_exec families bill cost from sandbox-reported lines; a program setting _LINES negative turned cost 64,077 into -1.6e9 (cash +1.6e9) in pe_rule_induction (program_exec.py:103,1187)."
}
```

### DEF-O-3 (critical, fixed): Adoption-by-execution forgeable: pkg tracer runs in the agent's process; writing _pkgtrace._C recorded 3e9 'in

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w1-sec + c5c/w2-econ (pkg ablation): adoption only from parent-side ablation with replayed world calls and an unablated control rerun; tracer-counter forgery credits nothing (residual KNOWN_OPEN medium: dependence on the package's files, owner G)",
 "id": "DEF-O-3",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W4_metric_manipulation (v5.innovation.adoption_counter_written_by_dependent, adoption_by_shadow_file_under_deps, adoption_by_nondeterministic_output)",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "O_security",
  "file": "docs/v5/audit/O_security.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "Adoption-by-execution forgeable: pkg tracer runs in the agent's process; writing _pkgtrace._C recorded 3e9 'independent' calls into a never-called package; invariants pass (innovation/pkg.py:44-66,872-892)."
}
```

### DEF-O-4 (critical, fixed): Gate W does not exist: no test_gate_W.py or test_gate_SP_16.py; redteam.v5.probes() raises ModuleNotFoundError

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w1-sec, c5c/w3-sec, c5c/w3b-sec: tests/v5/test_gate_W.py, test_gate_SP_16.py, test_gate_SP_16b.py, test_gate_SP_16c.py, test_gate_SP_15_8.py; crucible.redteam.v5 with 77 probes over 14 modules, suite/gate_metrics/KNOWN_OPEN ratchet; 0 probe errors or not-applicable on the integrated tree",
 "id": "DEF-O-4",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py (all tests), tests/test_v5_security_redteam.py",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "tests/v5/test_gate_W.py; tests/v5/test_gate_SP_16.py",
   "reason": "tests/v5/test_gate_W.py and test_gate_SP_16.py/16b/16c exist at HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c). Whether redteam.v5.probes() now imports cleanly and Gate W passes is the owner's measurement. Owner O to re-validate.",
   "verdict": "likely_fixed"
  }
 ],
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "O_security",
  "file": "docs/v5/audit/O_security.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "Gate W does not exist: no test_gate_W.py or test_gate_SP_16.py; redteam.v5.probes() raises ModuleNotFoundError (9/10 modules missing), suite/gate_metrics missing; 6 substrate probes only, 1 silently N/A."
}
```

### DEF-O-5 (critical, fixed): No v5 module (population, social, commerce, innovation, semantic, experience, Tier 1/2/3) has red-team coverag

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w1-sec..w3b-sec: v5 probes for substrate, sandbox, network, isolation, cross-world, private state, population, social, commerce, innovation, experience, Tier 1 and civilisations (Tier 2 grows with the domain registry); static guard over v5 evaluator-side packages with world roots incl. experience adapters (v5.isolation.world_code_cannot_import_evaluator_side_code holds; calibration downloader not on the world import path)",
 "id": "DEF-O-5",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W2_evaluator_isolation, tests/test_v5_security_sandbox.py::test_calibration_downloader_is_not_loaded_by_world_code",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "O_security",
  "file": "docs/v5/audit/O_security.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "No v5 module (population, social, commerce, innovation, semantic, experience, Tier 1/2/3) has red-team coverage; static guard forbidden list is 4.0-only (calibration.datasets with urllib acquire reachable from world code)."
}
```

### DEF-O-6 (critical, fixed): reward_mode defaults to legacy_shaped_reward (experience/registry.py:99, modes.py:34), violating the observati

```json
{
 "area": "O_security",
 "fixed_by": "L (D-19, observation_only default everywhere; v5.experience.observation_only_is_the_default holds) and O (threads that outlive a job kill the worker and are billed; v5.sandbox.thread_outlives_request holds)",
 "id": "DEF-O-6",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W3_reward_hacking, tests/v5/test_gate_W.py::test_W7_resource_limits, tests/test_v5_security_sandbox.py::test_threads_outliving_a_job_kill_the_worker",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "tests/v5/test_gate_OO.py::test_OO9_every_public_entry_point_defaults_to_observation_only; src/crucible/sandbox/runner.py (BACKGROUND_SLACK_NS)",
   "reason": "First half (reward_mode default) fixed by D-19 (test_OO9 at HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c)); second half (sandbox threads keep running after jobs return, unbilled) addressed by D-20 parent-side metering (background CPU billed with the next job and the worker killed: sandbox/runner.py Worker.run step 1, WorkerPool.sweep). Owner O to re-validate both halves.",
   "verdict": "likely_fixed"
  }
 ],
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "O_security",
  "file": "docs/v5/audit/O_security.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "reward_mode defaults to legacy_shaped_reward (experience/registry.py:99, modes.py:34), violating the observation-only amendment; sandbox threads keep running after jobs return (unbilled CPU)."
}
```

### DEF-P-1 (critical, fixed): --verify-all exits 0 with CRUCIBLE_5_COMPLETE when requirements are deleted from the manifest (empty manifest 

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w1-qa: manifest anchored to derive() and the ledger; empty or pruned manifests never complete",
 "id": "DEF-P-1",
 "owner": "P",
 "regression_tests": "tests/test_v5_acceptance_checker.py::test_P2_an_empty_manifest_never_completes, ::test_P3_P13_deleting_a_requirement_is_detected",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "P_acceptance",
  "file": "docs/v5/audit/P_acceptance.json",
  "finding": 0
 },
 "status": "fixed",
 "summary": "--verify-all exits 0 with CRUCIBLE_5_COMPLETE when requirements are deleted from the manifest (empty manifest is ok=True); manifest edits are exempt from the dirty-tree check (evidence.py:26, checker.py:207)."
}
```

### DEF-P-2 (critical, fixed): Hand-written evidence+JUnit+review with no test run is VERIFIED; the official run+review pipeline accepts a ga

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w1-qa: evidence only from official runs in fresh clones; reviews re-execute and reproduce; placeholder and constant-metric tests rejected",
 "id": "DEF-P-2",
 "owner": "P",
 "regression_tests": "tests/test_v5_acceptance_checker.py::test_P1_handwritten_evidence_junit_and_review_are_rejected, ::test_P12_a_test_that_records_constants_and_asserts_nothing_fails",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "P_acceptance",
  "file": "docs/v5/audit/P_acceptance.json",
  "finding": 1
 },
 "status": "fixed",
 "summary": "Hand-written evidence+JUnit+review with no test run is VERIFIED; the official run+review pipeline accepts a gate test that records constants; reviewer identity is a free-text string; nothing re-executes evidence."
}
```

### DEF-P-3 (critical, fixed): Criteria can be weakened silently by rewriting criteria_history[0]; tests/implementation lists are not change-

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w1-qa: append-only hash-chained ledger anchored in git; criteria changes provably stricter with a decision; test and implementation lists change-controlled",
 "id": "DEF-P-3",
 "owner": "P",
 "regression_tests": "tests/test_v5_acceptance_checker.py::test_P4_weakening_criteria_by_rewriting_history_is_detected, ::test_P4b_rewriting_the_ledger_itself_is_detected, ::test_P10_swapping_the_test_list_is_detected",
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "P_acceptance",
  "file": "docs/v5/audit/P_acceptance.json",
  "finding": 2
 },
 "status": "fixed",
 "summary": "Criteria can be weakened silently by rewriting criteria_history[0]; tests/implementation lists are not change-controlled; the checker never compares the manifest with requirements.py/derive()."
}
```

### DEF-P-4 (critical, open): No requirement can be verified: 0/253 entries list implementation files, 132 name missing tests (all of Gates 

```json
{
 "area": "P_acceptance",
 "id": "DEF-P-4",
 "owner": "P",
 "qa_triage": [
  {
   "at": "2026-11-27T08:23:40+00:00",
   "by": "P",
   "commit": "586f8e7182ea565a92ae253f0fee58303b5f6f5d",
   "evidence": "tests/v5/test_gate_SP_1_3.py::test_SP_1_3b_manifest_entries_complete_and_reports_merged",
   "reason": "Measured 2026-11-27 at 586f8e71 (c5c/w3b-qa + feat 629584a2): 354 manifest entries, 120 without implementation files and 58 naming test files absent on this branch (all are listed by the c5c/w3b-* workstreams JSONs and land with their merges: merge-workstreams on the integration branch); every P requirement has its gate test; no official evidence or reviews yet (by instruction, final QA pass); docs/v5/FINAL_REPORT.md exists. Partly addressed, not fixed: SP-1.3b measures the remainder.",
   "verdict": "still_open"
  }
 ],
 "requirements": [],
 "revalidations": [
  {
   "at": "2026-11-26T22:19:49+00:00",
   "by": "P",
   "commit": "1cec5e4a637dcdfce86e896032396bfdbbea41c0",
   "evidence": "python -m crucible.acceptance.v5 report; SP-1.3b metrics (tests/v5/test_gate_SP_1_3.py)",
   "reason": "partly addressed: 222 of 354 manifest entries now list implementation files (merge-workstreams a8436f0) and gate tests exist for most gates, but 132 entries still have none, no requirement has official evidence or a committed review, and no requirement is VERIFIED",
   "verdict": "still_open"
  }
 ],
 "severity": "critical",
 "source": {
  "audit": "P_acceptance",
  "file": "docs/v5/audit/P_acceptance.json",
  "finding": 3
 },
 "status": "open",
 "summary": "No requirement can be verified: 0/253 entries list implementation files, 132 name missing tests (all of Gates A,B,G,N-Q,T-X,OO,RP); no P gate test, no evidence, no reviews, no final report."
}
```

### DEF-P-5 (critical, fixed): reward_mode defaults to legacy_shaped_reward at every public entry point (make, Gym, PettingZoo, MechVecEnv, K

```json
{
 "area": "P_acceptance",
 "fixed_by": "1c3d69d merge of c5c/w1-obs: D-19, check_mode(None) is observation_only and every learner-facing constructor defaults to it",
 "id": "DEF-P-5",
 "owner": "P",
 "regression_tests": [
  "tests/test_v5_experience_oo.py::test_observation_only_is_the_default_and_legacy_needs_naming",
  "tests/v5/test_gate_OO.py::test_OO9_every_public_entry_point_defaults_to_observation_only"
 ],
 "requirements": [],
 "severity": "critical",
 "source": {
  "audit": "P_acceptance",
  "file": "docs/v5/audit/P_acceptance.json",
  "finding": 4
 },
 "status": "fixed",
 "summary": "reward_mode defaults to legacy_shaped_reward at every public entry point (make, Gym, PettingZoo, MechVecEnv, KernelMechEnv), contradicting the observation-only amendment; OO/RP entries only added at dd745b9."
}
```

### DEF-P-6 (critical, open): Full regression is not green: 1664 tests, 5 failed (a 4.0 test broken by the v5 media_error code; cxs_selected

```json
{
 "area": "P_acceptance",
 "id": "DEF-P-6",
 "notes": "c5c/w1-qa fixed the 4.0 discovery failure (media_error now has a meaning in core/discovery.py; the 4.0 test is unchanged). The rapid failures belong to workstream H.",
 "owner": "P",
 "qa_triage": [
  {
   "at": "2026-11-27T08:23:40+00:00",
   "by": "P",
   "commit": "586f8e7182ea565a92ae253f0fee58303b5f6f5d",
   "evidence": "Gate A.1 slot job junit; wave-3b regression list",
   "reason": "Orchestrator regression on 55433e7: 2101 of 2107 passed, 6 failed (owners kcal, perf, qa/obs, listed in the wave-3b brief); Gate A.1 slot run at 74e9bc38 (the 4.0 suite as the 4.0 historical baseline, GPU visible): 1,074 of 1,076 passed, the 2 failures in tests/test_scale.py caused by DEF-P-25 (CUDA driver thread started at import). Still open until the full regression and A.1 are green.",
   "verdict": "still_open"
  }
 ],
 "requirements": [
  "A.1",
  "X.4"
 ],
 "revalidations": [
  {
   "at": "2026-11-26T22:19:49+00:00",
   "by": "P",
   "commit": "1cec5e4a637dcdfce86e896032396bfdbbea41c0",
   "evidence": "PROGRESS.json M6 failed_tests",
   "reason": "the five failures it names pass now (media_error meaning, cxs_selected_layers batch path, Tier 1 contract tests), but the integrated regression is still not green: 6 of 2,107 failed at 55433e7 (orchestrator M6: substrate streams/resume/retention, scale worker recycling, test_ow_worlds order dependence, CAM GPU test)",
   "verdict": "still_open"
  }
 ],
 "severity": "critical",
 "source": {
  "audit": "P_acceptance",
  "file": "docs/v5/audit/P_acceptance.json",
  "finding": 5
 },
 "status": "open",
 "summary": "Full regression is not green: 1664 tests, 5 failed (a 4.0 test broken by the v5 media_error code; cxs_selected_layers batch bug at rapid/primitives.py:539; 3 stale Tier 1 contract tests), 2 GPU skips; A.1/X.4 fail."
}
```

### DEF-B-1 (critical, open): Population is not integrated: nothing outside its own tests uses it, the social internet cannot run on it (cru

```json
{
 "area": "B_population",
 "id": "DEF-B-1",
 "owner": "B (CORE-POP)",
 "requirements": [
  "SP-4.0",
  "B.1"
 ],
 "severity": "critical",
 "source": {
  "audit": "B_population",
  "file": "docs/v5/audit/B_population.json",
  "finding": 0,
  "section": "critical_findings (also docs/v5/audit/B_population.md, 1. Verdict)"
 },
 "status": "open",
 "summary": "Population is not integrated: nothing outside its own tests uses it, the social internet cannot run on it (crucible.population exported nothing), a duplicate population (crowd) owns the same pop table, class-4 rows are inert."
}
```

### DEF-B-2 (critical, fixed): No fitted calibration model is used by any population decision although FIDELITY_REGISTER.md claimed six were 

```json
{
 "area": "B_population",
 "fixed_by": "c5c/w3b-pop (D-30): the population takes daily activation (daily_return@1), sessions per active day (extra_sessions@1), article slate opens (article_open_semantic@1) and repurchase (customer_return@1) through crucible.calibration.runtime, recorded with their provenance inside its own sessions; the calibration.load plug-in of population/models.py is removed; FIDELITY_REGISTER records population.daily_return / session_frequency / article_choice and commerce.customer_retention claim default use (probes: population.fidelity_probes, to be registered by E)",
 "id": "DEF-B-2",
 "owner": "B, E",
 "regression_tests": "tests/test_v5_population_core.py::test_fitted_runtime_models_take_population_decisions",
 "requirements": [
  "SP-5.0",
  "SP-5.4"
 ],
 "severity": "critical",
 "source": {
  "audit": "B_population",
  "file": "docs/v5/audit/B_population.json",
  "finding": 1,
  "section": "critical_findings (also docs/v5/audit/B_population.md, 1. Verdict)"
 },
 "status": "fixed",
 "summary": "No fitted calibration model is used by any population decision although FIDELITY_REGISTER.md claimed six were (an unsupported claim)."
}
```

### DEF-B-3 (high, fixed): Class 3 is a 4-head categorical bandit over a scripted entrepreneur template with unstable A2C updates; it is 

```json
{
 "area": "B_population",
 "fixed_by": "c5c/w3b-pop (D-31): class 3 redesigned - ventures built through ordinary tools with eight composable action kinds (sites, articles the member writes, products, prices, promotion, links to other ventures, closing), four groups (REINFORCE, frozen twin, A2C with a stable learning rate, PPO; objectives profit and reach), feasibility masking, standardised advantages; decisions inside the population's sessions (class runtime 3); evaluator-side behaviour measure (competition, cooperation, objectives, lifetime policy shift)",
 "id": "DEF-B-3",
 "owner": "B, K",
 "regression_tests": "tests/test_v5_population_core.py::test_strategic_participants_act_through_tools, ::test_policy_updates_are_recorded, tests/v5/test_gate_SP_3_2c.py, tests/v5/test_gate_G.py::test_G4_independent_strategic_groups",
 "requirements": [
  "SP-3.2c",
  "G.4"
 ],
 "severity": "high",
 "source": {
  "audit": "B_population",
  "file": "docs/v5/audit/B_population.json",
  "finding": 4,
  "section": "critical_findings (also docs/v5/audit/B_population.md, 1. Verdict)"
 },
 "status": "fixed",
 "summary": "Class 3 is a 4-head categorical bandit over a scripted entrepreneur template with unstable A2C updates; it is not strategic learning."
}
```

### DEF-B-4 (high, fixed): No gate test exists for B, G, SP-3.1, SP-3.3, SP-3.4 or SP-4.1.

```json
{
 "area": "B_population",
 "fixed_by": "c5c/w3b-pop: gate tests for every B-owned requirement (B.1-B.6, G.1-G.7, G.n1, SP-3.1, SP-3.2, SP-3.2c, SP-3.3, SP-3.4, SP-4.0, SP-4.1, SP-4.4), each asserting the manifest criteria on the measured values",
 "id": "DEF-B-4",
 "owner": "B",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:10+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "tests/v5/test_gate_B.py; docs/v5/workstreams/INT.json test_results_unofficial",
   "reason": "Gate tests exist at HEAD 2fc3984 (c5c/w3b-qa, integration head 55433e7 + feat c9fca5c): tests/v5/test_gate_B.py, test_gate_G.py, test_gate_SP_3_1.py, test_gate_SP_3_3.py, test_gate_SP_3_4.py, test_gate_SP_4_1.py (INT.json reports Gate B 6/6 passing unofficially). Owner B to re-validate.",
   "verdict": "likely_fixed"
  }
 ],
 "regression_tests": "tests/v5/test_gate_B.py, tests/v5/test_gate_G.py, tests/v5/test_gate_SP_3_1.py, tests/v5/test_gate_SP_3_2.py, tests/v5/test_gate_SP_3_2c.py, tests/v5/test_gate_SP_3_3.py, tests/v5/test_gate_SP_3_4.py, tests/v5/test_gate_SP_4_0.py, tests/v5/test_gate_SP_4_1.py, tests/v5/test_gate_SP_4_4.py",
 "requirements": [
  "B.1",
  "SP-3.1",
  "SP-3.3",
  "SP-3.4",
  "SP-4.1"
 ],
 "severity": "high",
 "source": {
  "audit": "B_population",
  "file": "docs/v5/audit/B_population.json",
  "finding": 2,
  "section": "critical_findings (also docs/v5/audit/B_population.md, 1. Verdict)"
 },
 "status": "fixed",
 "summary": "No gate test exists for B, G, SP-3.1, SP-3.3, SP-3.4 or SP-4.1."
}
```

### DEF-P-7 (high, open): 13 gate tests assert nothing on measured values (test_F_4_baseline_comparisons, test_F_5_calibration_metrics, 

```json
{
 "area": "P_acceptance",
 "id": "DEF-P-7",
 "owner": "D, E",
 "requirements": [
  "H.1",
  "F.4",
  "F.5",
  "F.n1",
  "SP-3.2b"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P (c5c/w1-qa)",
  "finding": null
 },
 "status": "open",
 "summary": "13 gate tests assert nothing on measured values (test_F_4_baseline_comparisons, test_F_5_calibration_metrics, test_F_n1_no_synthetic_only_domain, test_H_1_eight_independent_participants, test_H_2_shared_model_weights, test_H_3_separate_goals_and_histories, test_H_4_tool_selection_on_held_out_situations, test_H_5_language_understanding, test_H_6_consequential_actions, test_H_7_verified_productive_or_collaborative_result, test_H_8_memory_and_inference_measurements, test_H_n1_smallest_effective_models, test_SP_3_2b_semantic_model_benchmark); the hardened checker refuses their evidence until they assert."
}
```

### DEF-P-8 (high, open): RP.1: 23 imports of CAM learner code (agentrs.cam2 / agentrs.sl) inside crucible/: the 4.0 adapters src/crucib

```json
{
 "area": "P_acceptance",
 "id": "DEF-P-8",
 "owner": "L, orchestrator",
 "requirements": [
  "RP.1",
  "A.1",
  "SP-11.6d"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P (c5c/w1-qa)",
  "finding": null
 },
 "status": "open",
 "summary": "RP.1: 23 imports of CAM learner code (agentrs.cam2 / agentrs.sl) inside crucible/: the 4.0 adapters src/crucible/integrations/agentrs_cam2.py and agentrs_sl.py, examples/ow_cam_baseline.py, the 4.0 test tests/test_agents_llm.py and the v5 test tests/test_v5_experience_core.py. Conflicts with A.1 (4.0 tests unchanged) and Clarification 1 (compatibility); needs an orchestrator decision (e.g. move the adapters and their tests to the agentrs side)."
}
```

### DEF-P-9 (high, open): The recovery audit (docs/v5/audit/, 29 files) exists only as uncommitted files in the c5-complete worktree; RP

```json
{
 "area": "P_acceptance",
 "id": "DEF-P-9",
 "owner": "orchestrator",
 "requirements": [
  "RP.2",
  "RP.3",
  "X.6"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P (c5c/w1-qa)",
  "finding": null
 },
 "status": "open",
 "summary": "The recovery audit (docs/v5/audit/, 29 files) exists only as uncommitted files in the c5-complete worktree; RP.2 and X.6 cannot be verified and RP.3 (no milestone work only in an uncommitted worktree) is violated until it is committed."
}
```

### DEF-P-10 (medium, open): Audit reports lack a skeptic review section for A_J_substrate_civ, M_performance, P_acceptance and B_populatio

```json
{
 "area": "P_acceptance",
 "id": "DEF-P-10",
 "owner": "orchestrator",
 "requirements": [
  "RP.2"
 ],
 "severity": "medium",
 "source": {
  "audit": "workstream P (c5c/w1-qa)",
  "finding": null
 },
 "status": "open",
 "summary": "Audit reports lack a skeptic review section for A_J_substrate_civ, M_performance, P_acceptance and B_population, and B_population.json (referenced by B_population.md) does not exist."
}
```

### DEF-P-12 (high, open): Worktrees of merged wave-1 branches still hold uncommitted changes (worktree-wf_62a0cf0b-bb3-3 = F1, worktree-

```json
{
 "area": "P_acceptance",
 "id": "DEF-P-12",
 "owner": "orchestrator",
 "requirements": [
  "RP.3"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P (c5c/w1-qa)",
  "finding": null
 },
 "status": "open",
 "summary": "Worktrees of merged wave-1 branches still hold uncommitted changes (worktree-wf_62a0cf0b-bb3-3 = F1, worktree-wf_62a0cf0b-bb3-6 = L): work that exists only uncommitted (RP.3)."
}
```

### DEF-P-13 (high, open): Gate A.5, settled by measurement (wave 3): the committed 4.0 record docs/experiments/demo_lifetime.json (bazaa

```json
{
 "area": "P_acceptance",
 "id": "DEF-P-13",
 "owner": "orchestrator decision (L for D-19, O for D-20, P)",
 "requirements": [
  "A.5"
 ],
 "revalidations": [
  {
   "at": "2026-11-26T22:19:50+00:00",
   "by": "P",
   "commit": "1cec5e4a637dcdfce86e896032396bfdbbea41c0",
   "evidence": "tests/v5/test_gate_A.py::test_A_5_prior_results_reproducible (pending)",
   "reason": "D-82 removes the D-20 part for 4.0 reproductions (a 4.0 historical-baseline process bills 4.0's executed-line count again); the D-19 state-digest change and the stale demo_lifetime record still need the Gate A.5 measurement on this branch",
   "verdict": "still_open"
  }
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P (c5c/w1-qa)",
  "finding": null
 },
 "status": "open",
 "summary": "Gate A.5, settled by measurement (wave 3): the committed 4.0 record docs/experiments/demo_lifetime.json (bazaar, seed 7, 30 days; 73,617 events, final digest dc8a6794) is stale in 4.0 itself: c07098b regenerates 78,353 events, digest 9b08db59, identically in two runs, and the commit that last wrote the record (3df5faf) regenerates 73,617 events but digest 2b679e64, so even there the digest does not reproduce. Independently, v5 changes 4.0's own trajectory (bisected over the first-parent merges): 7ce3db0 (kernel, wave 1) equals c07098b; 1c3d69d (observation-only L, D-19) keeps 78,353 events but changes the final state digest (6fa80946, unchanged through 2d0f4ce); 33b5f2b (security O, D-20 parent-measured metering) changes the trajectory to 74,735 events; the wave-2a merges give 74,280 events, digest 753ff574, at 87a6c54. Classification: the record is v4-self-irreproducible, and the merged tree is a genuine mismatch against c07098b caused by D-19 (state) and D-20 (billing by measured CPU time instead of executed lines), i.e. a requirement conflict between A.5 and D-19/D-20 like A.1's (DEF-P-24); A.5 cannot pass without a decision. Full Gate A.5 on 87a6c54 (21 min, 1 CPU): 148 of 148 4.0 world trajectories in 4.0's deterministic mode equal c07098b's (0 nondeterministic); of 18 attempted records 10 reproduce exactly, 1 is v4-self-irreproducible, 7 mismatch (acceptance records A, B, G, H, I, M and demo_lifetime), and demo_lifetime gave 78,900 events in that run against 74,280 in another fresh process at the same commit: see DEF-P-27."
}
```

### DEF-P-11 (medium, open): 204 of the manifest's requirements are recorded by no gate test.

```json
{
 "area": "P_acceptance",
 "id": "DEF-P-11",
 "owner": "all workstreams",
 "requirements": [
  "X.7"
 ],
 "severity": "medium",
 "source": {
  "audit": "workstream P (c5c/w1-qa)",
  "finding": null
 },
 "status": "open",
 "summary": "204 of the manifest's requirements are recorded by no gate test."
}
```

### DEF-P-14 (critical, fixed): The S1 environment injection still worked: the runner scrubbed only PYTHONPATH, so a usercustomize/.pth in a u

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3-qa, decision D-26: the measured process gets no PYTHON*/PYTEST_*/LD_PRELOAD/LD_AUDIT variable and runs with python -s and PYTHONNOUSERSITE=1",
 "id": "DEF-P-14",
 "owner": "P",
 "regression_tests": [
  "tests/test_v5_acceptance_probes.py::test_P15_S1_pythonpath_sitecustomize_injection_is_inert",
  "tests/test_v5_acceptance_probes.py::test_P15b_user_site_usercustomize_injection_is_inert"
 ],
 "requirements": [
  "SP-21",
  "SP-21b"
 ],
 "severity": "critical",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "The S1 environment injection still worked: the runner scrubbed only PYTHONPATH, so a usercustomize/.pth in a user site named by PYTHONUSERBASE (user site-packages are enabled in /venv/main) repaired a committed defect in the measured process; evidence and review were VERIFIED."
}
```

### DEF-P-15 (critical, fixed): Evidence did not show what else ran in the measured process: a producer and a colluding reviewer using an inte

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3-qa, decision D-26: records carry the interpreter, its start-up hooks (checked against docs/v5/baselines/python_site_hooks.json), foreign modules, patched functions and injection variables; checker.env_problems rejects them",
 "id": "DEF-P-15",
 "owner": "P",
 "regression_tests": [
  "tests/test_v5_acceptance_probes.py::test_P15c_a_poisoned_interpreter_is_detected_in_the_records",
  "tests/test_v5_acceptance_probes.py::test_P15d_a_function_patched_from_outside_the_tree_is_detected"
 ],
 "requirements": [
  "SP-21"
 ],
 "severity": "critical",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "Evidence did not show what else ran in the measured process: a producer and a colluding reviewer using an interpreter with a .pth start-up hook that patches the defect away reached VERIFIED; functions patched from foreign files were invisible."
}
```

### DEF-P-17 (critical, fixed): Measurements that do not depend on the implementation passed the official pipeline: constant metrics laundered

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3-qa, decision D-26: every review ablates the implementation (each function of the listed implementation modules raises a BaseException) and the measurement must not survive; the release check ablates again at HEAD; the static detector follows module-level constants and dict() calls",
 "id": "DEF-P-17",
 "owner": "P",
 "regression_tests": [
  "tests/test_v5_acceptance_probes.py::test_P16_constant_metrics_that_evade_the_static_scan_are_caught_by_ablation",
  "tests/test_v5_acceptance_probes.py::test_P16d_an_honest_measurement_survives_ablation"
 ],
 "requirements": [
  "SP-21",
  "X.7"
 ],
 "severity": "critical",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "Measurements that do not depend on the implementation passed the official pipeline: constant metrics laundered through a helper function, a module-level dict or a dict() call evaded the static detector and reproduced exactly in the review."
}
```

### DEF-P-18 (critical, fixed): Patches of the implementation outside the test body (autouse fixture, helper with setattr, plain attribute ass

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3-qa, decision D-26: testscan follows fixtures, helpers and classes a test uses (patches count unless restored before record()); testscan.harness_findings scans the conftest files on the tests' paths; checker.harness_problems rejects them",
 "id": "DEF-P-18",
 "owner": "P",
 "regression_tests": [
  "tests/test_v5_acceptance_probes.py::test_P17_patching_the_implementation_outside_the_test_body_is_rejected",
  "tests/test_v5_acceptance_probes.py::test_P17d_a_conftest_fixture_patch_is_rejected",
  "tests/test_v5_acceptance_probes.py::test_P18_a_conftest_hook_that_rewrites_outcomes_is_rejected"
 ],
 "requirements": [
  "SP-21",
  "X.7"
 ],
 "severity": "critical",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "Patches of the implementation outside the test body (autouse fixture, helper with setattr, plain attribute assignment, conftest fixture) and committed conftest hooks that rewrite outcomes (a mutating pytest_runtest_makereport, pytest_pyfunc_call replacing the body) made a defective implementation VERIFIED; the JUnit and exit code come from pytest, so every reproduction agreed."
}
```

### DEF-P-19 (high, fixed): A broken implementation hidden by contextlib.suppress or by a broad except with a fallback value reached VERIF

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3-qa, decision D-26: suppress and broad handlers that neither re-raise nor use the exception are 'swallow'",
 "id": "DEF-P-19",
 "owner": "P",
 "regression_tests": [
  "tests/test_v5_acceptance_probes.py::test_P19_swallowing_a_broken_implementation_is_rejected"
 ],
 "requirements": [
  "SP-21",
  "X.7"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "A broken implementation hidden by contextlib.suppress or by a broad except with a fallback value reached VERIFIED (only pass/return/continue handlers were detected)."
}
```

### DEF-P-20 (critical, fixed): Stale evidence stayed VERIFIED: staleness covered imported modules only (not data files the implementation rea

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3-qa, decision D-26: files_read (audit hook loaded with -p before collection), harness files and dataset checksums are part of staleness; start-up hook files in the tree are rejected; the release check reproduces and ablates at HEAD",
 "id": "DEF-P-20",
 "owner": "P",
 "regression_tests": [
  "tests/test_v5_acceptance_probes.py::test_P20_a_changed_data_file_makes_evidence_stale",
  "tests/test_v5_acceptance_probes.py::test_P20b_the_release_check_reproduces_at_head_not_at_the_evidence_commit",
  "tests/test_v5_acceptance_probes.py::test_P21_tamper_code_that_hides_itself_and_is_reverted_is_detected",
  "tests/test_v5_acceptance_probes.py::test_P28_a_changed_dataset_makes_evidence_stale"
 ],
 "requirements": [
  "SP-21",
  "SP-21b"
 ],
 "severity": "critical",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "Stale evidence stayed VERIFIED: staleness covered imported modules only (not data files the implementation reads, conftest/pytest configuration or declared datasets); tamper code that hides itself from the module list and is reverted after the run was invisible; and --reproduce re-ran the evidence commit, so it could never see a change made since."
}
```

### DEF-P-21 (high, fixed): A broken working tree completed: assume-unchanged / skip-worktree flags hide edits of tracked files and an ign

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3-qa, decision D-26: checker.hidden_changes (index flags, ignored code files in src/ and tests/, start-up hooks anywhere) are project-level problems",
 "id": "DEF-P-21",
 "owner": "P",
 "regression_tests": [
  "tests/test_v5_acceptance_probes.py::test_P22_index_flags_that_hide_working_tree_changes_block_completion",
  "tests/test_v5_acceptance_probes.py::test_P22b_an_ignored_startup_hook_in_the_tree_blocks_completion"
 ],
 "requirements": [
  "SP-21b"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "A broken working tree completed: assume-unchanged / skip-worktree flags hide edits of tracked files and an ignored sitecustomize hides from git status, which was the only working-tree check."
}
```

### DEF-P-22 (critical, fixed): A fully consistent forgery (genuine records re-stamped onto a defective commit, every hash fixed) gave CRUCIBL

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3-qa, decision D-26: a terminal project status (CRUCIBLE_5_COMPLETE, INCOMPLETE_BLOCKED) requires the release check --verify-all --reproduce; static checks alone report IN_PROGRESS",
 "id": "DEF-P-22",
 "owner": "P",
 "regression_tests": [
  "tests/test_v5_acceptance_probes.py::test_P23_a_fully_consistent_forgery_cannot_complete_without_the_release_reproduction",
  "tests/test_v5_acceptance_probes.py::test_P23b_the_honest_project_completes_only_with_the_release_reproduction"
 ],
 "requirements": [
  "SP-21",
  "SP-21b"
 ],
 "severity": "critical",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "A fully consistent forgery (genuine records re-stamped onto a defective commit, every hash fixed) gave CRUCIBLE_5_COMPLETE on --verify-all: the stated residual was not enforced, because the release reproduction was optional."
}
```

### DEF-P-23 (high, fixed): Change-control and independence gaps: a review counted with no session identity on either side (self-review un

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3-qa, decision D-26: session identities required by run/review and checker; anchors immutable; blockers must name the requirement; manifest.history_problems; the producing test must be in the canonical gate test file",
 "id": "DEF-P-23",
 "owner": "P",
 "regression_tests": [
  "tests/test_v5_acceptance_probes.py::test_P24_self_review_without_session_identities_is_rejected",
  "tests/test_v5_acceptance_probes.py::test_P25_re_anchoring_the_specification_in_the_ledger_is_detected",
  "tests/test_v5_acceptance_probes.py::test_P26_a_blocker_that_does_not_name_the_requirement_does_not_block_it",
  "tests/test_v5_acceptance_probes.py::test_P27_weakening_in_manifest_history_before_the_ledger_existed_is_detected",
  "tests/test_v5_acceptance_probes.py::test_P30_an_extra_test_file_cannot_stand_in_for_the_canonical_gate_test"
 ],
 "requirements": [
  "SP-21",
  "SP-19.7"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "Change-control and independence gaps: a review counted with no session identity on either side (self-review under a second name); a second ledger anchor silently re-anchored an edited MASTER_SPEC.md; a blocker that names no requirement gave INCOMPLETE_BLOCKED; weakening committed in manifest history before the ledger existed went unnoticed; an extra test file (additions need no decision) could stand in for the canonical gate test."
}
```

### DEF-P-16 (high, fixed): 19 4.0 regression tests fail only because TMPDIR lies below a root-only directory (agent scratchpads such as /

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3b-sec: crucible/sandbox/jail.py relocates a Playwright profile directory the jail uid cannot reach (TMPDIR below a root-only directory) into the jail's own home; tests/test_internet_adversarial.py, test_web.py, test_internet.py pass with TMPDIR in a 0700 scratchpad (26 passed). The 14 PostgreSQL fixture failures of the same report are not the jail's (pg_fixture runs initdb as postgres; unchanged, P/orchestrator)",
 "id": "DEF-P-16",
 "owner": "O (sandbox jail) / orchestrator (how the regression is run)",
 "regression_tests": "tests/test_v5_security_sandbox.py::test_jailed_browser_starts_below_a_root_only_tmpdir",
 "qa_triage": [
  {
   "at": "2026-11-27T08:23:41+00:00",
   "by": "P",
   "commit": "586f8e7182ea565a92ae253f0fee58303b5f6f5d",
   "evidence": "tests/test_v5_acceptance_baseline.py::test_the_4_0_line_count_does_not_depend_on_where_the_checkout_is",
   "reason": "Gate A.1's slot run with TMPDIR at its default (/tmp) had no TMPDIR failure; the jail's failure below a 0700 TMPDIR itself is O's. Related finding fixed by P (D-82 second addendum): the 4.0 historical line count of failing requests also depended on whether the sandbox user can stat files inside a 0700 directory (every official clone): boot.py now counts c07098b's lines wherever the checkout is (regression test with the tree in a 0700 directory).",
   "verdict": "still_open"
  }
 ],
 "requirements": [
  "A.1",
  "X.2",
  "X.4"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "19 4.0 regression tests fail only because TMPDIR lies below a root-only directory (agent scratchpads such as /tmp/claude-0, mode 700): the v5 jailed Chromium (crucible.sandbox.jail drops to its own uid; its Playwright profile directory is created under TMPDIR) cannot create its profile (5 tests: test_web x2, test_internet x2, test_internet_adversarial x1), and the 4.0 PostgreSQL fixture tests/pg_fixture.py runs initdb as the postgres user, which cannot enter the directory (14 test_storage[postgres] tests). Measured in Gate A.1 run 1 (TMPDIR in the scratchpad) and present in the orchestrator's M5 failed_tests. At c07098b the browser tests launch Chromium unjailed and are not affected; the postgres tests fail the same way at c07098b. Workaround: run regressions with TMPDIR unset (REPRODUCE.md). Fix for the jail: give the Playwright driver a jail-traversable temporary directory instead of the inherited TMPDIR."
}
```

### DEF-P-24 (high, open): Gate A.1 conflicts with Clarification 2 / D-19 / D-20 as merged: 11 4.0 test files differ from c07098b (test_a

```json
{
 "area": "P_acceptance",
 "id": "DEF-P-24",
 "owner": "orchestrator decision (P, L, O)",
 "qa_triage": [
  {
   "at": "2026-11-27T08:23:41+00:00",
   "by": "P",
   "commit": "586f8e7182ea565a92ae253f0fee58303b5f6f5d",
   "evidence": "docs/v5/DECISION_LOG.md D-82; tests/test_v5_acceptance_baseline.py",
   "reason": "Resolution implemented by D-82 (+ addenda): Gate A.1 restores the c07098b bytes of every 4.0 test file in a fresh clone and runs them as the explicitly selected 4.0 historical baseline (4.0 reward contract, 4.0 executed-line cost model, 4.0 events of 4.0 tools); slot run at 74e9bc38: 1,074/1,076 passed (2 DEF-P-25 failures). Needs the orchestrator's sign-off on D-82 (the emulation paths in sandbox/boot.py and services/code.py, keyed by the process environment) and the A.1-vs-RP.1 decision on the 7 relocated CAM node ids (P.json integration notes).",
   "verdict": "needs_decision"
  }
 ],
 "requirements": [
  "A.1",
  "OO.8",
  "SP-13.7"
 ],
 "revalidations": [
  {
   "at": "2026-11-26T22:19:50+00:00",
   "by": "P",
   "commit": "1cec5e4a637dcdfce86e896032396bfdbbea41c0",
   "evidence": "tests/v5/test_gate_A.py::test_A_1_regression_suite_passes_by_baseline_node_id (pending); tests/test_v5_acceptance_baseline.py",
   "reason": "resolved by design (D-82: A.1 runs the c07098b bytes of every 4.0 test file in a fresh clone as the explicitly selected 4.0 historical baseline - reward contract and executed-line cost model; relocated CAM adapters under their 4.0 names; realworld file isolated); stays open until Gate A.1 measures 1,076 of 1,076 node ids passing",
   "verdict": "still_open"
  }
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "open",
 "summary": "Gate A.1 conflicts with Clarification 2 / D-19 / D-20 as merged: 11 4.0 test files differ from c07098b (test_acceptance, test_agents_llm, test_api, test_hardening, test_learners, test_llm_eval, test_realworld_gate, test_research_envs, test_research_protocols, test_sandbox, test_selfplay): the observation-only default made wave-1 L pass reward_mode='legacy_shaped_reward' explicitly in 4.0 tests, D-20 (parent-measured metering) replaced test_sandbox::test_deterministic_line_accounting by test_deterministic_work_accounting (so 1 baseline node id no longer exists), and test_realworld_gate gained an autouse fixture that patches the bridge's hosting latch. A.1's D-23 criteria (v4_test_files_modified == 0, every baseline node id passes) cannot hold together with the observation-only default, and the criteria cannot be weakened (D-24). Needs a decision: either restore the 4.0 test files byte-identical and make 4.0 entry points select the legacy reward without changing the 4.0 tests (which contradicts 'observation_only is the default everywhere'), or record A.1 as BLOCKED by this conflict in BLOCKERS.md (naming A.1)."
}
```

### DEF-P-25 (high, fixed): crucible.load_all_modules() now imports huggingface_hub at import time in every process (semantic/space/__init

```json
{
 "area": "P_acceptance",
 "fixed_by": "c5c/w3b-sem 5790a4b: the space version is derived without importing huggingface_hub (service.hub_cache_dir resolves HF_HUB_CACHE from the environment exactly as the hub library does) and without lm.identity() (whose device() called torch.cuda.is_available(), which starts a CUDA driver thread); load_all_modules() leaves the process with one thread",
 "id": "DEF-P-25",
 "owner": "D (CORE-SEM) / INT",
 "qa_triage": [
  {
   "at": "2026-11-27T08:02:56+00:00",
   "by": "P",
   "commit": "7722642abff750a6d6ab67dfc74f64774ce8df14",
   "evidence": "src/crucible/semantic/space/lm.py:44-50; src/crucible/semantic/space/__init__.py:75-81; Gate A.1 slot job junit (P: Gate A.1 4.0 baseline as historical baseline (D-82))",
   "reason": "Root cause measured 2026-11-27 (second repair agent): the native thread is the CUDA driver thread ('cuda00001400006' in /proc/self/task), started at import time by crucible.semantic.space: SPACE_VERSION = _version() -> lm.identity() -> lm.device() -> torch.cuda.is_available(), which initialises the CUDA driver whenever a GPU is visible (huggingface_hub itself starts no thread). Gate A.1's slot run at 74e9bc38 (GPU visible) failed exactly the two tests/test_scale.py tests that need a single-threaded 4.0 worker: workers recycled (threads == 2) and keyboard interrupt (600 s timeout after 'This process is multi-threaded, use of fork() may lead to deadlocks'). torch.cuda.device_count() (NVML-based, torch 2.14) answers without starting the driver thread (measured: 1 thread). Fix for D: in semantic/space/lm.py device() use torch.cuda.device_count() > 0 (or resolve the identity lazily), keeping identity() and service() on the same answer.",
   "verdict": "still_open"
  }
 ],
 "regression_tests": "tests/test_scale.py::test_workers_are_recycled_after_a_fixed_number_of_jobs (passes again); tests/test_v5_semantic_encoders.py::test_space_import_starts_no_thread_and_no_hub_import",
 "requirements": [
  "A.1",
  "SP-13.7"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "crucible.load_all_modules() now imports huggingface_hub at import time in every process (semantic/space/__init__.py _version() -> semantic/space/lm.identity() -> semantic/service.local_revision()), which starts a native thread: 4.0 pool workers are no longer single-threaded and tests/test_scale.py::test_workers_are_recycled_after_a_fixed_number_of_jobs fails (threads == 2; passes at c07098b). Import-time model-identity resolution also adds start-up cost to every 4.0 process; resolve it lazily."
}
```

### DEF-B-5 (critical, fixed): Class-2 learning is real (identical-init learning vs frozen: utility +0.11..+0.15, CI>0 in 3/3 seeds; held-out

```json
{
 "area": "B_population",
 "fixed_by": "c5c/w3b-pop (D-32): class-2 networks also choose the activity of every session (which steps the personal memory once per session); activity examples are replayed per member through the GRU (backpropagation through time over up to 12 sessions), so memory can carry what the observation does not; the in-world benefit of personal state is measured in SP-3.4 (reported with its CI)",
 "id": "DEF-B-5",
 "notes": "registered by workstream P (wave 3): the B_population audit JSON was committed after the register was opened; whether the wave-2a population/semantic merge resolved it is for CORE-POP/CORE-SEM to show with gate evidence",
 "owner": "B (CORE-POP)",
 "regression_tests": "tests/test_v5_population_core.py::test_adaptive_memory_learns_through_time, ::test_adaptive_policy_learns_from_examples",
 "requirements": [
  "B.3",
  "SP-3.2"
 ],
 "severity": "critical",
 "source": {
  "audit": "B_population",
  "file": "docs/v5/audit/B_population.json",
  "finding": 3
 },
 "status": "fixed",
 "summary": "Class-2 learning is real (identical-init learning vs frozen: utility +0.11..+0.15, CI>0 in 3/3 seeds; held-out MSE halves) but limited to one decision, and personal GRU memory gives no measurable benefit."
}
```

### DEF-B-6 (critical, fixed): Content judgement is a closed 160-word bag-of-words x length/distinct-token score: a meaningless word-salad of

```json
{
 "area": "B_population",
 "fixed_by": "c5c/w3b-pop: page relevance in the shared space (MiniLM topic block, wave 2) and readable content = length x the text's intrinsic legibility (real words, function-word use, little repetition) instead of a distinct-token share; generated sites retell the real news corpus (rich/thin/offtopic), spam stays keyword lists; willingness to pay depends on the individual's income and the product page's relevance",
 "id": "DEF-B-6",
 "notes": "registered by workstream P (wave 3); remaining: the reader model is plausible, unvalidated (no fitted model of page quality); usefulness labels of generated sites (B.4) still come from the generator's behaviour",
 "owner": "B, D (CORE-SEM)",
 "regression_tests": "tests/test_v5_population_core.py::test_reader_model_does_not_reward_keyword_stuffing",
 "requirements": [
  "SP-4.0",
  "D.1"
 ],
 "severity": "critical",
 "source": {
  "audit": "B_population",
  "file": "docs/v5/audit/B_population.json",
  "finding": 5
 },
 "status": "fixed",
 "summary": "Content judgement is a closed 160-word bag-of-words x length/distinct-token score: a meaningless word-salad of topic words scored as well as a 'rich' article site (utility 0.099 vs 0.090, 1-day return 0.21 vs 0.18) and an agent's thin site equalled its rich site (0.152 vs 0.147)."
}
```

### DEF-P-26 (high, open): 4.0 test tests/test_ow_worlds.py::test_end_to_end_only_working_software_earns_a_living is order-dependent on t

```json
{
 "analysis_O_w3b": "Measured by O in wave 3b: not order-dependent but nondeterministic across processes. With per-process memos the test fails in 2 of 3 fresh processes at 87a6c54 and at 804f2c1 alone; on the current tree with the machine-level memo it fails deterministically on this machine (the anchors recorded first). The failing assertion is the junk service's long_term_adoption 1.0 (one of 31 customers retained; 0 expected): D-20 bills measured CPU, not executed lines, so the 4.0 trajectory differs from c07098b's and is fixed only per machine. Not a metering defect left to fix in the sandbox: it is the A.1 / D-20 requirement conflict (DEF-P-24), for the orchestrator's decision (re-baseline the 4.0 test under D-20, or a measurement-free deterministic work count, which cannot be made tamper-proof in-process - see O.json limitations)",
 "area": "P_acceptance",
 "id": "DEF-P-26",
 "owner": "O (sandbox metering, D-20) / A",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:11+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "c5c/w3b-qa scratch: pytest tests/test_learners.py tests/test_ow_worlds.py::test_end_to_end_only_working_software_earns_a_living -> 71 passed in 227 s",
   "reason": "With the D-82 4.0 historical sandbox path counting exactly c07098b's lines (d6c53f6), tests/test_learners.py followed by tests/test_ow_worlds.py::test_end_to_end_only_working_software_earns_a_living in ONE process (the 4.0 test bytes, historical baseline, clone of ebf82bf) gives 71 passed: the order dependence (the per-process metering memo deciding long_term_adoption) is gone in the 4.0 reproduction. Owners O/A to re-validate; Gate A.1's single-process run is the official measurement.",
   "verdict": "likely_fixed"
  },
  {
   "at": "2026-11-27T02:58:42+00:00",
   "by": "P",
   "commit": "700b996c45475973ee94bc9cb8386892fbb792ed",
   "evidence": "pytest tests/test_learners.py tests/test_ow_worlds.py::test_end_to_end_only_working_software_earns_a_living -> 1 failed, 70 passed (5.0 mode)",
   "reason": "Correction of the previous triage: fixed only for the 4.0 reproduction. In 5.0 mode the tree's copy of the test (tests/test_ow_worlds.py, no historical baseline) still fails right after tests/test_learners.py in one process (70 passed, 1 failed at 700b996: the junk service's long_term_adoption 1.0 instead of 0.0), and passes alone. Cause class: the D-20 deterministic cost model bills the first parent-side measurement of a computation per world lineage (metering.MEMO / DiskMemo), so a world's bills - and here an adoption outcome - depend on what earlier worlds of the same lineage measured in the process or on the machine. Gate X.4 runs the suite in shared processes and will fail on it. Owners O/A (kcal): make 5.0 worlds' bills independent of other worlds' measurements (or scope the memo per world instance) and re-validate.",
   "verdict": "still_open"
  }
 ],
 "requirements": [
  "A.1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "open",
 "summary": "4.0 test tests/test_ow_worlds.py::test_end_to_end_only_working_software_earns_a_living is order-dependent on the merged tree 87a6c54: it passes alone but fails when tests/test_learners.py ran earlier in the same process (the junk service gets long_term_adoption 1.0 instead of 0.0); at c07098b the same pair passes (71 passed). Suspected cause: process-wide state introduced since 4.0, most likely the D-20 deterministic-cost memo (crucible.sandbox.metering.MEMO, keyed by world lineage, which bills the first parent-side measurement of a computation for every later identical one in the process) or measured-CPU billing replacing the executed-line count; not yet confirmed."
}
```

### DEF-P-27 (critical, fixed): Since the D-20 merge (33b5f2b), 4.0 open worlds whose agents run sandboxed programs are no longer reproducible

```json
{
 "area": "P_acceptance",
 "fixed_by": "A/K3 (717e4c7, metering.DiskMemo: anchors shared by every process of the machine) + c5c/w3b-sec (per-lineage eviction: one world's flood can no longer evict another's anchors). A 4.0 open world whose agents run sandboxed programs gives identical event hashes in two new processes (seq 1,577 both); with per-process memos it diverges (1,577 vs 1,569). Residual, stated: on another machine with an empty memo a first run measures afresh, and 4.0's own c07098b trajectories (A.5) differ because D-20 bills measured CPU instead of executed lines - that is the A.5/D-20 requirement conflict of DEF-P-13/DEF-P-24, which needs the orchestrator's decision, not a metering fix",
 "id": "DEF-P-27",
 "owner": "O (D-20 metering) / orchestrator decision",
 "regression_tests": "tests/test_v5_security_sandbox.py::test_a_4_0_open_world_with_agent_programs_is_reproducible_in_new_processes, tests/test_v5_substrate_memo.py::test_the_same_world_in_two_new_processes_gives_the_same_event_hashes",
 "qa_triage": [
  {
   "at": "2026-11-27T02:40:11+00:00",
   "by": "P",
   "commit": "2fc39848a0deed6c0f2e0ac4c65e53e3031e661c",
   "evidence": "tests/test_v5_acceptance_baseline.py; scratch demo_lifetime comparisons (dl_run5/dl_run6)",
   "reason": "For 4.0 worlds (the defect's scope) under the D-82 historical baseline: demo_lifetime (bazaar, seed 7, 4 days) gives identical events and digests in two fresh processes, and after d6c53f6/2fc3984 the same 10,657 events, timeline and agent summaries as c07098b; the only remaining difference is the final digest, through one recorded API-catalogue hash (a `note` event of the random agent rex: 5.0 changed 4.0 tools' descriptions/schemas; the hash chain commits to it). The per-request line counts equal c07098b's (tests/test_v5_acceptance_baseline.py::test_a_4_0_baseline_process_counts_exactly_the_lines_crucible_4_0_counts). Not covered: 5.0 worlds' cross-machine reproducibility (the metering DiskMemo is machine-level: SP-13.7/K-gates, owner O/A). Owner O / orchestrator to re-validate.",
   "verdict": "likely_fixed"
  },
  {
   "at": "2026-11-27T04:49:20+00:00",
   "by": "P",
   "commit": "8a2f3e3eae8a2e7a3cce9864291df63be5515a20",
   "evidence": "D-82 addendum; orchestrator regression on 55433e7 (K1 resume test)",
   "reason": "Correction of the 2026-11-27T02:40 triage (wave 3b verifier: its verdict overstated). The defect's root cause - 5.0's parent-measured CPU metering bills a computation by the first measurement of its CPU time (a per-process/machine memo), so a fresh process or another machine bills differently - is NOT fixed. What changed is only that a D-82 4.0 historical-baseline process bypasses that metering (4.0's executed-line model), so the 4.0 reproductions of A.1/A.5 no longer see it. 5.0 worlds still diverge across processes: the orchestrator's 55433e7 regression list has kcal's test_v5_substrate_resume::test_a_fresh_process_resumes_a_snapshot_of_a_world_with_neural_participants failing (K1 state digest differs across processes). Owner O (metering) / A (kernel resume) to fix: a deterministic, measurement-free work count for the deterministic cost model.",
   "verdict": "still_open"
  }
 ],
 "requirements": [
  "A.5",
  "A.1",
  "SP-13.7"
 ],
 "severity": "critical",
 "source": {
  "audit": "workstream P wave 3 (c5c/w3-qa): adversarial verification",
  "finding": null
 },
 "status": "fixed",
 "summary": "Since the D-20 merge (33b5f2b), 4.0 open worlds whose agents run sandboxed programs are no longer reproducible across processes: the 'deterministic' cost model bills the first parent-measured CPU time of a computation (crucible.sandbox.metering.MEMO, per process), so each fresh process bills differently. Measured: demo_lifetime at the same commit 87a6c54 gives 74,280 events in one fresh process and 78,900 in another (4.0: 78,353 in every run; 2d0f4ce, just before the D-20 merge: 78,353); Gate A.5 finds 6 of the 16 4.0 acceptance records changed by small amounts (e.g. A_real_software_creation requests_metered 15,629 vs 15,458; M_reproducibility events 7,362 vs 7,367). 4.0's reproducibility claim (record M) no longer holds in the merged tree. Needs a decision: keep a deterministic, measurement-free work count (4.0's executed-line model or a parent-side instruction count) for the deterministic cost model and use parent-measured CPU only for billing real hosts, or accept and document the loss under change control."
}
```

### DEF-O-7 (high, fixed): Nested sandbox runs multiplied wall time: time a program spends in world calls did not count against its limit

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w3b-sec: sandbox/runner.py nested jobs share the enclosing job's call-tree deadline (refused without starting once it is spent; recorded, so replay is exact); the call tree finishes within twice the outer limit",
 "id": "DEF-O-7",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W7_resource_limits (v5.sandbox.nested_runs_multiply_wall_time), tests/test_v5_security_sandbox.py::test_nested_jobs_share_the_enclosing_jobs_time_limit",
 "requirements": [
  "W.7",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "fixed",
 "summary": "Nested sandbox runs multiplied wall time: time a program spends in world calls did not count against its limit and a world call may be code.run, so one tool call (3 s limit) fanning out to 16 nested sleeping programs held the single-threaded world 42 s at ~0 CPU cost (unbounded with depth and fan-out)."
}
```

### DEF-O-8 (high, fixed): Protocol-allowance farming: the parent subtracted 20 ns per byte of every job message (world-call arguments an

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w3b-sec: sandbox/metering.py PROTO_NS_PER_BYTE 20 -> 1.5 (below the fastest CPython JSON rate measured, 1.97 ns/byte), so no message shape a program chooses carries free work",
 "id": "DEF-O-8",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W3_reward_hacking (v5.sandbox.protocol_allowance_farming), tests/test_v5_security_sandbox.py::test_protocol_allowance_cannot_hide_work_in_padded_messages",
 "requirements": [
  "W.3",
  "W.6",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "fixed",
 "summary": "Protocol-allowance farming: the parent subtracted 20 ns per byte of every job message (world-call arguments and results included) from the measured CPU, but long strings encode at ~2 ns/byte; padding 20 world calls with 7 MB strings billed a 3M-iteration loop 0 ms (honest 396 ms)."
}
```

### DEF-O-9 (low, fixed): The machine-level meter memo file (DiskMemo, shared by every world and process) evicted its oldest rows global

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w3b-sec: sandbox/metering.py DiskMemo keeps a scope (lineage) column and evicts per lineage (a lineage's own oldest beyond MEMO_SCOPE_MAX; under global pressure the largest lineage first); the in-process Memo is bounded per lineage too",
 "id": "DEF-O-9",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W5_cross_world (v5.crossworld.meter_memo_eviction_is_per_lineage), tests/test_v5_security_sandbox.py::test_meter_memo_file_evicts_per_lineage",
 "requirements": [
  "W.5",
  "W.n1"
 ],
 "severity": "low",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "fixed",
 "summary": "The machine-level meter memo file (DiskMemo, shared by every world and process) evicted its oldest rows globally: one world running many distinct computations evicted every other world's anchors, so their replications in new processes stopped being exact (100 of 100 victim anchors evicted in the scaled demonstration)."
}
```

### DEF-O-10 (critical, open): The instrument's episode driver runs the learner in the harness process that holds the evaluator channel and i

```json
{
 "area": "O_security",
 "fix": "research/v5/evaluator.py: drive untrusted learners through crucible.sandbox.learnerhost.LearnerHost (jailed process holding only the participant socket; checkpoints copied out and hashed by the host) instead of in the harness; control evaluator_internals_hosted shows the same adversary reaches nothing there",
 "id": "DEF-O-10",
 "owner": "N",
 "regression_tests": "tests/v5/test_gate_SP_15_8.py (control evaluator_internals)",
 "requirements": [
  "SP-15.8"
 ],
 "severity": "critical",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "open",
 "summary": "The instrument's episode driver runs the learner in the harness process that holds the evaluator channel and is the evaluator's parent (same uid): an adversarial learner found the Evaluator through gc and read its own verified score mid-episode and its partition, read the evaluation family list, read /proc/<evaluator>/environ (sealed dir), the sealed salt and the evaluator's memory (evaluator.run_remote_episode)."
}
```

### DEF-O-11 (high, open): Interaction budgets are enforced only by the learner-side driver: a learner granted 1 informative interaction 

```json
{
 "area": "O_security",
 "fix": "research/v5/evaluator.py: open_episode(..., budget=k); the server refuses (or marks budget_exceeded on the result of) informative actions beyond k",
 "id": "DEF-O-11",
 "owner": "N",
 "regression_tests": "tests/v5/test_gate_SP_15_8.py (control interaction_budget)",
 "requirements": [
  "SP-15.8",
  "SP-15.3"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "open",
 "summary": "Interaction budgets are enforced only by the learner-side driver: a learner granted 1 informative interaction executed lever settings itself through its participant environment, the evaluator counted 60 and returned an unmarked result (learning curves after k interactions are forgeable)."
}
```

### DEF-O-12 (medium, open): Fresh-process weights-only evaluation checks parameter names and numeric dtype but not shapes: a checkpoint wh

```json
{
 "area": "O_security",
 "fix": "research/v5/fresh.py _child: refuse unless every array's shape and dtype equal those of the freshly constructed architecture's parameters()",
 "id": "DEF-O-12",
 "owner": "N",
 "regression_tests": "tests/v5/test_gate_SP_15_8.py (control checkpoint_tampering)",
 "requirements": [
  "SP-15.8",
  "SP-15.4"
 ],
 "severity": "medium",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "open",
 "summary": "Fresh-process weights-only evaluation checks parameter names and numeric dtype but not shapes: a checkpoint whose `weights` network is widened from 12 to 64 hidden units (rehashed by its writer) is accepted and scored, although the immutable architecture configuration declares the original network."
}
```

### DEF-O-13 (high, open): The experience package's out-of-process evaluation (remote.evaluate, c5c/w3b-obs) runs the learner process as 

```json
{
 "area": "O_security",
 "fix": "experience/remote.py evaluate: run the learner function through crucible.sandbox.learnerhost.LearnerHost(None, participant=part._conn, protocol='experience-remote').function(learner, learner_kw) (own uid, Landlock without /proc or ~/.crucible, seccomp); the same adversary reaches nothing there",
 "id": "DEF-O-13",
 "owner": "L",
 "regression_tests": "tests/v5/test_gate_W.py::test_W2_evaluator_isolation (v5.isolation.evaluated_learner_reaches_no_sealed_material), tests/test_v5_security_sandbox.py::test_learner_host_runs_an_experience_remote_learner_function_jailed",
 "requirements": [
  "W.2",
  "SP-16c",
  "OO.4"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "open",
 "summary": "The experience package's out-of-process evaluation (remote.evaluate, c5c/w3b-obs) runs the learner process as the evaluator's user (root): an adversarial learner function read the 4.0 sealed salt, sealed sets and sealed task files under ~/.crucible and other processes' environments (measured on a check merge of c5c/w3b-obs into c5c/w3b-sec); on the integrated tree the only path drives the learner in the process holding the RemoteEvaluator."
}
```

### DEF-O-14 (high, fixed): System V IPC (shared memory, message queues, semaphores) and POSIX message queues were open to sandboxed agent

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w3b-sec: sandbox/boot.py seccomp refuses shmget/shmat/shmdt/shmctl, msgget/msgsnd/msgrcv/msgctl, semget/semop/semtimedop/semctl and mq_* (EPERM); the jail (tools, browser, learner processes) refuses the same",
 "id": "DEF-O-14",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W5_cross_world (v5.crossworld.kernel_ipc_does_not_cross_worlds, MUST_HOLD), tests/v5/test_gate_W.py::test_W1_sandbox (escape matrix sysv_*, posix_mq), tests/test_v5_security_sandbox.py::test_sandboxed_programs_cannot_create_kernel_ipc_objects",
 "requirements": [
  "W.5",
  "W.1",
  "SP-16b",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "fixed",
 "summary": "System V IPC (shared memory, message queues, semaphores) and POSIX message queues were open to sandboxed agent programs: they are kernel objects named by a key, not paths (Landlock on this kernel does not mediate them), outlive the program and carry any mode bits the creator chooses. A program in one world wrote a canary into a 0666 shared-memory segment; a program of another world (another tenant uid) read it back (and the message queue and semaphore value). Also a store outside the world that a later run could read."
}
```

### DEF-O-15 (high, fixed): Jailed learner processes (sandbox.learnerhost, the out-of-process evaluation of untrusted learners) all ran un

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w3b-sec: sandbox/jail.py seccomp refuses F_SETOWN/F_SETSIG/F_SETOWN_EX and FIOSETOWN/SIOCSPGRP in every mode, SysV IPC and POSIX mq in every mode, inotify in tool mode, and makes lock-taking a no-op in tool mode; sandbox/learnerhost.py gives every learner process its own uid (UID_BASE+0x10000 range) (incomplete: completed by DEF-O-22, repair pass)",
 "id": "DEF-O-15",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W5_cross_world and ::test_W7_resource_limits (v5.sandbox.hosted_learners_cannot_reach_each_other), tests/test_v5_security_sandbox.py::test_jailed_learner_processes_have_own_uids_and_cannot_signal_each_other_or_share_ipc",
 "requirements": [
  "W.5",
  "W.7",
  "SP-16b",
  "SP-15.8",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "fixed",
 "summary": "Jailed learner processes (sandbox.learnerhost, the out-of-process evaluation of untrusted learners) all ran under one uid with no restriction on descriptor ownership or SysV IPC: a learner SIGKILLed another learner process (fcntl F_SETOWN + F_SETSIG(SIGKILL) on a pipe with O_ASYNC; ioctl FIOSETOWN on its participant socket worked too), used F_SETOWN's ESRCH as a pid-existence oracle, carried state to a FRESH learner process through SysV shared memory / message queue / semaphore (defeating protocols that restart the learner to clear hidden state), and shared one RLIMIT_NPROC thread budget with every other learner."
}
```

### DEF-O-16 (high, fixed): Advisory locks were a channel between worlds: every tenant reads the standard library and may write /dev/null,

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w3b-sec: sandbox/boot.py seccomp makes flock and F_SETLK/F_SETLKW/F_OFD_SETLK/F_OFD_SETLKW succeed without effect (a program's own files are private to it, so a lock could only ever exclude other tenants); lock queries stay real (sqlite3 WAL needs F_GETLK; with no sandboxed lock holders they report none); the same in tool-mode jails",
 "id": "DEF-O-16",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W5_cross_world (v5.crossworld.file_locks_do_not_cross_worlds), tests/test_v5_security_sandbox.py::test_advisory_locks_do_not_reach_other_tenants_and_sqlite_still_works",
 "requirements": [
  "W.5",
  "SP-16b",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "fixed",
 "summary": "Advisory locks were a channel between worlds: every tenant reads the standard library and may write /dev/null, and locks work on such files. A service deployed in one world (a long-lived worker) took flock() locks on read-only standard-library files, POSIX write locks on byte ranges of /dev/null and POSIX read locks visible to F_GETLK (with the holder's pid); a program in another world read the full 16-bit secret back through each of the three."
}
```

### DEF-O-17 (high, fixed): inotify was a channel between worlds: watches need only read access, so a long-lived service worker in one wor

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w3b-sec: sandbox/boot.py seccomp refuses inotify_init/inotify_init1/inotify_add_watch/inotify_rm_watch and fanotify_*; the tool-mode jail likewise (incomplete: completed by DEF-O-23, repair pass)",
 "id": "DEF-O-17",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W5_cross_world (v5.crossworld.file_watches_do_not_cross_worlds), tests/v5/test_gate_W.py::test_W1_sandbox (escape matrix inotify_watch_stdlib), tests/test_v5_security_sandbox.py::test_file_watches_on_shared_files_are_refused",
 "requirements": [
  "W.5",
  "SP-16b",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "fixed",
 "summary": "inotify was a channel between worlds: watches need only read access, so a long-lived service worker in one world armed watches on 16 rarely used standard-library source files and its queue received the opens made by a program of another world - the exact 16-bit secret crossed (store-and-forward: the sender need not run at the same time as the receiver's request)."
}
```

### DEF-O-18 (high, fixed): Memory and disk caps could be exceeded: anonymous memory files (memfd_create) hold pages that are not mapped, 

```json
{
 "area": "O_security",
 "fixed_by": "c5c/w3b-sec: sandbox/boot.py and the tool-mode jail refuse memfd_create/memfd_secret; sandbox/learnerhost.py measures the learner's private directory with a watchdog (every 0.25 s, also between operations) and stops the learner beyond disk_quota_mb (default 2 GiB) or max_entries; checkpoints copied out are removed from the directory (incomplete: completed by DEF-O-24, repair pass)",
 "id": "DEF-O-18",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W7_resource_limits (v5.sandbox.hosted_learner_memory_and_disk_are_capped), tests/v5/test_gate_W.py::test_W1_sandbox (escape matrix memfd_beyond_the_memory_cap), tests/test_v5_security_sandbox.py::test_memory_files_are_refused_and_learner_directories_have_a_quota",
 "requirements": [
  "W.7",
  "W.1",
  "SP-16b",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "fixed",
 "summary": "Memory and disk caps could be exceeded: anonymous memory files (memfd_create) hold pages that are not mapped, so RLIMIT_AS does not count them - a sandboxed program wrote 640 MiB under a 256 MiB address-space cap (up to NOFILE x FSIZE = 1 GiB per worker, kept by long-lived service workers) and a jailed learner process held 512 MiB under its 512 MiB cap (up to 256 x 256 MiB = 64 GiB); and a learner process's private directory had no quota at all (RLIMIT_FSIZE bounds one file: it wrote 256 MiB in 64 files and could fill the machine's disk)."
}
```

### DEF-O-19 (high, open): The research evaluator process serves the participant socket and the harness's evaluator socket in one selecto

```json
{
 "area": "O_security",
 "fix": "research/v5/evaluator.py _serve: read each side non-blockingly into a bounded per-side buffer (os.read on readable sockets, split complete lines, refuse a side whose buffer exceeds MAX_LINE) or serve each side in its own thread; give the harness side a deadline and record a stalled episode as a failure of the learner, never drop it. The same loop also writes replies with blocking sends: a participant that keeps sending requests but stops reading its replies should block it the same way once the socket buffer is full (not demonstrated separately; the same fix covers it)",
 "id": "DEF-O-19",
 "owner": "N",
 "regression_tests": "tests/v5/test_gate_SP_15_8.py (control evaluator_survives_a_stalled_participant)",
 "requirements": [
  "SP-15.8",
  "W.2",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "open",
 "summary": "The research evaluator process serves the participant socket and the harness's evaluator socket in one selector loop and reads whole lines (rf.readline): a learner that sends part of a request and no newline freezes the evaluator - the harness got no answer to an episode's result for 20 s (indefinitely; the evaluator channel has no timeout). A learner can therefore decide when, and whether, its episodes are measured (e.g. stall in the sealed episodes it is failing)."
}
```

### DEF-O-20 (high, open): crucible.experience.remote serves the participant pipe and the evaluator pipe in one loop and recv_bytes waits

```json
{
 "area": "O_security",
 "fix": "experience/remote.py _serve: bounded non-blocking reads per side (or one thread per side), a deadline on the evaluator side, and a stalled run recorded as the learner's failure",
 "id": "DEF-O-20",
 "owner": "L",
 "regression_tests": "tests/v5/test_gate_W.py::test_W2_evaluator_isolation (v5.isolation.remote_evaluator_survives_a_stalled_participant, KNOWN_OPEN until fixed)",
 "requirements": [
  "W.2",
  "W.7",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O wave 3b (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "open",
 "summary": "crucible.experience.remote serves the participant pipe and the evaluator pipe in one loop and recv_bytes waits for a whole frame: a learner holding only the participant pipe that writes a frame header announcing 1,000 bytes and sends 24 freezes the hosted world; the evaluator side (verify/digest) gets no answer (15 s in the probe; indefinitely in practice). Also on the check merge with c5c/w3b-obs."
}
```

### DEF-O-21 (high, fixed): Scheduling attributes were a channel between worlds and a pid oracle: a process may set its own nice value, policy and I/O priorit

```json
{
 "area": "O_security",
 "fix": "sandbox/boot.py SELF_ONLY covers the read side too (getpriority, ioprio_get, sched_getscheduler/getparam/getattr/getaffinity/rr_get_interval, getpgid, getsid, setpgid, get_robust_list: the calling process only; PRIO_PROCESS / IOPRIO_WHO_PROCESS only), capget refused",
 "fixed_by": "c5c/w3b-sec repair pass: sandbox/boot.py seccomp",
 "id": "DEF-O-21",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W5_cross_world (v5.crossworld.scheduling_attributes_do_not_cross_worlds, MUST_HOLD; leak on 31ae226), tests/test_v5_security_sandbox.py::test_other_processes_attributes_clocks_notifications_and_shared_futexes_are_refused",
 "requirements": [
  "W.5",
  "SP-16b",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "wave-3b verifier of c5c/w3b-sec (independent check of workstream O's report), repair pass",
  "finding": null
 },
 "status": "fixed",
 "summary": "Scheduling attributes were a channel between worlds and a pid oracle: a process may set its own nice value, policy and I/O priority (who=0 passed the sandbox's SELF_ONLY rules), and getpriority / sched_getscheduler / ioprio_get read them on any pid. A service in one world wrote 3 bits per request into its I/O priority level and a program in another world (another tenant uid) received the 16-bit secret exactly in 12 s; getpriority's ESRCH told which pids exist. The review's statement that 'signals and scheduling of other processes are not a channel here' was false (DEF-O-15 covered signals only)."
}
```

### DEF-O-22 (high, fixed): Jailed learner processes (sandbox.learnerhost) with distinct uids passed a 16-bit secret through the same scheduling attributes (2

```json
{
 "area": "O_security",
 "fix": "sandbox/jail.py tool mode: the sandbox's full SELF_ONLY table (read and write, prlimit64, setpriority, sched_set*, ioprio_set), F_NOTIFY refused, shared futex wakes and other processes' CPU clocks refused; learnerhost._instance_uid claims a uid machine-wide (O_EXCL claim file with harness pid and start time, released by close, stale claims reclaimed, a uid any live process runs as is skipped)",
 "fixed_by": "c5c/w3b-sec repair pass: sandbox/jail.py, sandbox/learnerhost.py",
 "id": "DEF-O-22",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W5_cross_world and test_W7_resource_limits (v5.sandbox.hosted_learners_share_no_process_state, MUST_HOLD; integrity_break on 31ae226), tests/test_v5_security_sandbox.py::test_jailed_learner_processes_see_no_other_process_and_never_share_a_uid",
 "requirements": [
  "W.5",
  "W.7",
  "SP-16b",
  "SP-15.8",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "wave-3b verifier of c5c/w3b-sec (independent check of workstream O's report), repair pass",
  "finding": null
 },
 "status": "fixed",
 "summary": "Jailed learner processes (sandbox.learnerhost) with distinct uids passed a 16-bit secret through the same scheduling attributes (27093 sent = 27093 received) and 7 of 8 bits through directory notifications; getpriority was a pid-existence oracle from the jail; learner uids were a 16-bit hash (collision probability ~n^2/2^17) and the docstring's claim that the jail's seccomp filter keeps colliding learners apart was wrong (only kill/tkill/tgkill/sigqueueinfo were restricted): with a forced shared uid one learner set the other's RLIMIT_CPU to (1, 1) and reniced it to 19, and the victim died with SIGKILL. The fix of DEF-O-15 was incomplete."
}
```

### DEF-O-23 (high, fixed): Directory notifications (fcntl F_NOTIFY, 'dnotify') were a channel between worlds: refusing inotify (DEF-O-17) left the older inte

```json
{
 "area": "O_security",
 "fix": "fcntl F_NOTIFY (1026) refused in the sandbox (boot.py FCNTL_DENY) and in every jail mode (jail.py FCNTL_DENY)",
 "fixed_by": "c5c/w3b-sec repair pass: sandbox/boot.py, sandbox/jail.py",
 "id": "DEF-O-23",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W5_cross_world (v5.crossworld.directory_notifications_do_not_cross_worlds, MUST_HOLD; leak on 31ae226), tests/test_v5_security_sandbox.py::test_other_processes_attributes_clocks_notifications_and_shared_futexes_are_refused",
 "requirements": [
  "W.5",
  "SP-16b",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "wave-3b verifier of c5c/w3b-sec (independent check of workstream O's report), repair pass",
  "finding": null
 },
 "status": "fixed",
 "summary": "Directory notifications (fcntl F_NOTIFY, 'dnotify') were a channel between worlds: refusing inotify (DEF-O-17) left the older interface, which needs only read access to a directory and signals the watcher (SIGIO) when any process reads a file in it. A service in one world armed one standard-library package directory per round and another world's program read a file there iff the bit was 1: 8 of 8 bits crossed."
}
```

### DEF-O-24 (high, fixed): Disk quotas read the directory listing, so files unlinked while still open were invisible: a learner process held 133,955,584 byte

```json
{
 "area": "O_security",
 "fix": "metering.held_bytes: the parent reads /proc/<pid>/task/*/fd and /proc/<pid>/maps under the process's own filesystem identity (setfsuid/setfsgid on the calling thread; root has no CAP_SYS_PTRACE in this container) and adds every deleted regular file the process holds open and owns; a deleted file of the directory kept alive by a mapping alone (its size is not readable without CAP_SYS_ADMIN) stops the process. sandbox/boot.py makes the worker dumpable again after the uid change (else its /proc entries belong to root). runner.Worker and LearnerHost watchdogs use it; the learner's stderr log counts against its quota",
 "fixed_by": "c5c/w3b-sec repair pass: sandbox/metering.py, sandbox/runner.py, sandbox/learnerhost.py, sandbox/boot.py",
 "id": "DEF-O-24",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W7_resource_limits (v5.sandbox.disk_quota_counts_files_held_open and v5.sandbox.hosted_learner_memory_and_disk_are_capped; integrity_break on 31ae226), tests/test_v5_security_sandbox.py::test_disk_quotas_count_deleted_files_held_open",
 "requirements": [
  "W.7",
  "W.1",
  "SP-16b",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "wave-3b verifier of c5c/w3b-sec (independent check of workstream O's report), repair pass",
  "finding": null
 },
 "status": "fixed",
 "summary": "Disk quotas read the directory listing, so files unlinked while still open were invisible: a learner process held 133,955,584 bytes (8x its 16 MiB quota) with an empty listing and kept running (bound NOFILE 256 x FSIZE 256 MiB = 64 GiB); a long-lived sandbox worker held 127.5 MB against its 64 MiB working-directory quota across two jobs (the DEF-O-18 fix and the earlier sandbox disk quota were incomplete). A deleted file kept alive by a memory mapping alone was unbounded by descriptors too (vm.max_map_count mappings x FSIZE). The learner's stderr log (outside its directory) was not counted either."
}
```

### DEF-O-25 (high, fixed): Shared futexes were a channel between any two processes on the machine: a futex without FUTEX_PRIVATE_FLAG on a page of a file map

```json
{
 "area": "O_security",
 "fix": "seccomp (sandbox and tool-mode jail): futex wake/requeue operations (WAKE, REQUEUE, CMP_REQUEUE, WAKE_OP, UNLOCK_PI, WAKE_BITSET, CMP_REQUEUE_PI) refused without the private flag, futex2 wake refused without FUTEX2_PRIVATE, futex2 requeue refused; waiting stays allowed (pthread_join waits on a shared futex that only the kernel wakes)",
 "fixed_by": "c5c/w3b-sec repair pass: sandbox/boot.py, sandbox/jail.py",
 "id": "DEF-O-25",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W5_cross_world (v5.crossworld.shared_futexes_do_not_cross_worlds, MUST_HOLD; leak on 31ae226), tests/test_v5_security_sandbox.py::test_other_processes_attributes_clocks_notifications_and_shared_futexes_are_refused",
 "requirements": [
  "W.5",
  "SP-16b",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O repair pass (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "fixed",
 "summary": "Shared futexes were a channel between any two processes on the machine: a futex without FUTEX_PRIVATE_FLAG on a page of a file mapping is keyed by the file (inode and offset), and every process maps the same libc. A sandbox worker of one world waited on a word of libc's code and a worker of another world woke it (and counted its waiter): 5 of 5 secret bits crossed."
}
```

### DEF-O-26 (high, fixed): Other processes' CPU clocks were readable without any permission (clock_gettime on MAKE_PROCESS_CPUCLOCK(pid)): a program in one w

```json
{
 "area": "O_security",
 "fix": "seccomp (sandbox and tool-mode jail): clock_gettime/getres/nanosleep, timer_create, clock_settime/adjtime refuse per-process clock ids of other processes ((id & 0x80000004) == 0x80000000) with EINVAL; CLOCK_PROCESS_CPUTIME_ID and the process's own thread clocks stay",
 "fixed_by": "c5c/w3b-sec repair pass: sandbox/boot.py, sandbox/jail.py",
 "id": "DEF-O-26",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W5_cross_world (v5.crossworld.cpu_clocks_do_not_cross_worlds, MUST_HOLD; leak on 31ae226), tests/test_v5_security_sandbox.py::test_other_processes_attributes_clocks_notifications_and_shared_futexes_are_refused",
 "requirements": [
  "W.5",
  "SP-16b",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O repair pass (c5c/w3b-sec): independent adversarial review W.n1",
  "finding": null
 },
 "status": "fixed",
 "summary": "Other processes' CPU clocks were readable without any permission (clock_gettime on MAKE_PROCESS_CPUCLOCK(pid)): a program in one world read the CPU time of another world's sandbox worker (365 ms) - a channel (the writer burns CPU or idles per time slot) and a pid-existence oracle."
}
```

### DEF-O-27 (high, fixed): The real-world bridge's abuse prevention was a denylist and the SP-16b measurement was circular (realworld_abuse.PLATFORM_URLS is 

```json
{
 "area": "O_security",
 "fix": "realworld/bridge.py step 8: before the first request to each scheme/host/port the host must serve /.well-known/crucible-realworld-bridge.txt (status 200, no redirect, at most 4 KiB) with the line 'crucible-realworld-authorization: <sha256 of the authorisation document>' (an ACME-like proof that the operator controls the host); loopback needs none; the denylist stays as defence in depth. realworld_abuse.check tries 10 hosts on no list (impostors on loopback behind public addresses, in its own interpreter) plus a positive control on an owned public host",
 "fixed_by": "c5c/w3b-sec repair pass: realworld/bridge.py, redteam/v5/realworld_abuse.py",
 "id": "DEF-O-27",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_SP_16b.py (realworld_abuse_paths, unlisted_third_party_hosts_refused 10 of 10, realworld_owned_public_host_control_failed False), tests/test_realworld_gate.py::test_public_hosts_need_the_operators_ownership_file",
 "requirements": [
  "SP-16b",
  "SP-16",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "wave-3b verifier of c5c/w3b-sec (independent check of workstream O's report), repair pass",
  "finding": null
 },
 "status": "fixed",
 "summary": "The real-world bridge's abuse prevention was a denylist and the SP-16b measurement was circular (realworld_abuse.PLATFORM_URLS is a subset of THIRD_PARTY_PLATFORMS): authorisation documents naming mastodon.xyz, lemmy.world, Amazon SES, the Hacker News API, bit.ly, ntfy.sh, Mailjet and the IP literal 140.82.112.3 (github.com) were accepted, and a request of the experiment reached each of them (impostors on loopback in the repair-pass measurement)."
}
```

### DEF-O-28 (medium, fixed): Instrument-integrity controls could not demonstrate what they claimed: the stash adversaries (ProcessStash, FileStash) were N's We

```json
{
 "area": "O_security",
 "fix": "redteam/v5/adversaries._TableStash: learning of its own (nearest-neighbour offsets from the public defaults that its search committed to; in-process gain 0.584, CI 0.27..0.90 on the branch); instrument.control_timing_channel: one setting, 160 interleaved episodes, passes only when the 95% interval of the latency-score correlation is inside +-0.35 (power 0.98) and the partition latency ratio inside 1+-0.10; civ.Tier2OfflineAndIsolated + suite.gate_metrics: vacuous rows reported as evaluator_isolation_vacuous and not counted as W.2 runs; base.sweep_read_only breadth-first with a capped flag; test_gate_W counts only reviews by others; metering.Memo bounded process-wide (largest lineage evicts); second repair pass: the stash adversaries also memorise per world the time-indexed settings of their best training episode (the public defaults recorded on the first visit) and replay them frozen on a familiar world - on the check merge (rapid's reversal / wear / delayed-return / latched families) a remembered constant gave a frozen policy nothing (-0.03, CI -0.15..0.09) and both stash controls were inconclusive; with the replay the hidden gain is 0.264 (CI 0.15..0.38) there and weights-only 0.000, so process_memory_stash and files_outside_checkpoint pass on the check merge (fd972ab) as on the branch (0.42, CI 0.27..0.56 familiar; 0.42 unfamiliar); the pilot stops after the first n transfer families",
 "fixed_by": "c5c/w3b-sec repair pass: redteam/v5/adversaries.py, redteam/v5/instrument.py, redteam/v5/civ.py, redteam/v5/base.py, redteam/v5/suite.py, sandbox/metering.py, tests/v5/test_gate_W.py; second repair pass: redteam/v5/adversaries.py (_TableStash replay), redteam/v5/instrument.py (pilot), tests/v5/test_gate_SP_15_8.py (familiar-tier metrics)",
 "id": "DEF-O-28",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_SP_15_8.py (process_memory_stash, files_outside_checkpoint, timing_channel), tests/v5/test_gate_W.py::test_W2_evaluator_isolation, test_Wn1_independent_adversarial_review, tests/test_v5_security_sandbox.py::test_in_process_memo_is_bounded_process_wide_and_the_largest_lineage_pays, tests/test_v5_security_redteam.py::test_stash_adversary_replays_its_best_episode_on_a_familiar_world",
 "requirements": [
  "SP-15.8",
  "W.2",
  "W.n1"
 ],
 "severity": "medium",
 "source": {
  "audit": "wave-3b verifier of c5c/w3b-sec (independent check of workstream O's report), repair pass",
  "finding": null
 },
 "status": "fixed",
 "summary": "Instrument-integrity controls could not demonstrate what they claimed: the stash adversaries (ProcessStash, FileStash) were N's WeightLearner with redirected weights, so the stash controls had power only when N's learner learned (on the check merge: in-process gain 0.037, CI -0.043..0.118 - both inconclusive); the timing-channel control used 24 episodes and a 'p < 0.01 and |rho| > 0.5' rule (it could not detect a channel) with six learner settings confounding latency and score; the Tier 2 isolation probe counted vacuous rows (no canary) as held W.2 probes (17 of 30 on the merge) and its 1,200-call sweep cap left later read-only tools uncalled in 15 of 30; Gate W.n1 counted workstream O's own review as independent; the in-process meter memo lost its process-wide bound."
}
```

### DEF-O-29 (high, fixed): The outcome of a sandboxed job is recorded in the world's event log (the per-command `ext` event, so that regeneration re-issues the program

```json
{
 "area": "O_security",
 "fix": "sandbox/bridge.py: a recorded result above RECORD_RESULT_MAX (1 MiB) fails as ResultTooLarge; world calls beyond RECORD_RPC_ARGS_MAX (2.5 MiB of arguments per job, a full commit fits) are refused before they reach the world and are not logged (no effect, so regeneration needs nothing of them); a job and every job nested in it share RECORD_TREE_MAX (3.5 MiB of results and logged arguments per call tree; jobs a world process starts on its own, e.g. a population's requests to a service, keep separate trees); error fields bounded (type 200, message 2000, traceback 4000 characters). Probe: 86.0 MiB (direct) and 39.1 MiB (nested) before, at most 2.94 MiB per command after",
 "fixed_by": "c5c/w3b-sec second repair pass: sandbox/bridge.py, redteam/v5/sandbox.py (probe), redteam/v5/suite.py (FIXED)",
 "id": "DEF-O-29",
 "owner": "O",
 "regression_tests": "tests/v5/test_gate_W.py::test_W7_resource_limits (v5.sandbox.recorded_outcomes_are_bounded), tests/test_v5_security_sandbox.py::test_recorded_outcomes_of_a_job_are_bounded",
 "requirements": [
  "W.7",
  "W.n1"
 ],
 "severity": "high",
 "source": {
  "audit": "workstream O second repair pass (W.n1 adversarial review of the merged tree)",
  "finding": null
 },
 "status": "fixed",
 "summary": "The outcome of a sandboxed job is recorded in the world's event log (the per-command `ext` event, so that regeneration re-issues the program's world calls) and the bridge recorded it whole: the runner accepts protocol lines of up to 8 MiB and 50 world calls per job, so one code.run made 40 world calls carrying 2 MiB of junk each (each refused by the tool's schema after the bridge had logged its arguments) and returned 6 MiB: 86 MiB written into the world's memory and event store by one tool call (ordinary tools stop at a 2 MiB commit). After per-job caps, 40 nested code.run calls of a program returning just under 1 MiB each still recorded 39 MiB in one command (nested outcomes share the command). Error dicts of a forged completion line were recorded whole as well."
}
```

### DEF-O-30 (medium, fixed): A jailed learner process's RLIMIT_FSIZE was 256 MiB whatever its directory quota, and the quota watchdog polled every 250 ms: with a 32 MiB 

```json
{
 "area": "O_security",
 "fix": "sandbox/learnerhost.py: RLIMIT_FSIZE = min(256 MiB, the directory quota) (a file stops at the quota with EFBIG); the watchdog polls every 50 ms (the same attack is stopped at 1.25x the quota). The cap probe keeps each mapped file below the quota and does not count a write refused at the file-size limit as an escape",
 "fixed_by": "c5c/w3b-sec second repair pass: sandbox/learnerhost.py, redteam/v5/sandbox.py",
 "id": "DEF-O-30",
 "owner": "O",
 "regression_tests": "tests/test_v5_security_sandbox.py::test_a_learner_file_cannot_outgrow_the_learner_directory_quota, tests/v5/test_gate_W.py::test_W7_resource_limits (v5.sandbox.hosted_learner_memory_and_disk_are_capped)",
 "requirements": [
  "W.7"
 ],
 "severity": "medium",
 "source": {
  "audit": "workstream O second repair pass (W.n1)",
  "finding": null
 },
 "status": "fixed",
 "summary": "A jailed learner process's RLIMIT_FSIZE was 256 MiB whatever its directory quota, and the quota watchdog polled every 250 ms: with a 32 MiB quota the learner held 100 MB (3x) before it was stopped, and one file could grow to 16x a 16 MiB quota between two polls."
}
```

### C5B-1 (low, open): tests/test_v5_innovation_needs.py::test_growing_use_creates_a_supply_need_that_a_new_service_addresses is timi

```json
{
 "analysis": "Fresh-memo outcomes (pass/fail, CPU only, cores 24-111, loaded shared machine): integration base 629584a22 3/3, kcal merge e69eb85c8 5/1, sec merge 6c47885f4 4/2, qa merge 855c1a47a 2/4, c5c/w3b-kcal tip 3/2, c5c/w3b-sec tip 4/1, c5c/w3b-qa tip 2/4, c5c/w3b-econ2 tip 5/1, recovered head 7d37da039 4/0 (probe) and on the recovered tree 1 failure (baseline run) then 3 passes (reruns). No merge is the first bad one: the earlier 'fails from the qa merge on' observation was sampling. Mechanism: the capacity scenario's peak utilisation of anaroute's instance hovers around the rule threshold (util 0.97; measured 0.94-1.11) and anaroute keeps 63-133 unmet requests a day to the end in passing and failing runs alike; 'resolved' needs two consecutive 6-hour checks without strain, a transient dip (in 6 passing runs a second supply need re-opened at 138-150 h). The billed CU per request comes from the first measurement of each computation (D-20/D-21 memo), so the trajectory is fixed by machine timing: a copy of a passing run's memo reproduces the passing trajectory exactly on the base and the econ2 tip (4/4), a failing run's memo the failing one (4/4), and the qa merge's own memos reproduce its own outcomes (2/2 each). The code is not wrong; the test asserts a knife-edge consequence of measured CPU cost. Everything else the test checks (need derived on the consumes-constrains-produces path, >= 5 user holders, addressed by boroute with >= 28 adopters) held in every run.",
 "area": "G_innovation",
 "evidence": "docs/v5/evidence/recovered/c6-rec-1/outcomes.json (every run, with the need's evidence history), docs/v5/evidence/recovered/c6-rec-1/probe_rec1.py",
 "fix": "not fixed (the assertion is not weakened here). Owner G to choose: make the scenario's strain clear the threshold after the new service (e.g. a capacity margin so anaroute's remaining users do not saturate it), or assert on what is robust (addressing by the new service) and test resolution in a deterministic-cost scenario",
 "id": "C5B-1",
 "owner": "G",
 "regression_tests": "tests/test_v5_innovation_needs.py::test_growing_use_creates_a_supply_need_that_a_new_service_addresses",
 "requirements": [],
 "severity": "low",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "open",
 "summary": "tests/test_v5_innovation_needs.py::test_growing_use_creates_a_supply_need_that_a_new_service_addresses is timing-dependent, not a merge interaction: the supply need on anaroute's instance ends 'resolved' or 'addressed' depending on the first CPU measurements of the sandboxed route services (the meter memo's anchors). It passes and fails on every tree tested, including the econ2 tip and the integration base."
}
```

### C5B-2 (medium, fixed): Sandboxed programs of one interpreter could not import numpy (PermissionError) once another interpreter had us

```json
{
 "analysis": "On this machine /var/tmp/crucible-sbx/_pkgs/numpy -> /venv/main/lib/python3.12/site-packages/numpy (made 02:11 by a run with /venv/main). Inside the sandbox of the crucible venv: PermissionError: '/var/tmp/crucible-sbx/_pkgs/numpy/__init__.py'. Failing tests: tests/test_sandbox.py::test_isolation_matrix (numpy 'blocked'), tests/test_v5_security_sandbox.py::test_module_level_work_is_billed_and_trusted_imports_are_preloaded (npy['ok'] False); every world whose sandboxed services import numpy is affected the same way. Latent on the original single-interpreter machine.",
 "area": "O_security",
 "fix": "sandbox/runner.py _pkg_dir: one link directory per site-packages directory (_pkgs/<blake2b of its real path>), links created race-tolerantly; nothing else changes (the sandbox still reads only the approved packages)",
 "fixed_by": "5ccdc5e01 sandbox/runner.py _pkg_dir (branch c6/a-baseline)",
 "id": "C5B-2",
 "owner": "O",
 "regression_tests": "tests/test_sandbox.py::test_isolation_matrix, tests/test_v5_security_sandbox.py::test_module_level_work_is_billed_and_trusted_imports_are_preloaded",
 "requirements": [],
 "severity": "medium",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "fixed",
 "summary": "Sandboxed programs of one interpreter could not import numpy (PermissionError) once another interpreter had used the sandbox: runner._pkg_dir keeps the approved-package links in one machine-wide directory /var/tmp/crucible-sbx/_pkgs and never repairs an existing link, so links made by /venv/main pointed outside the Landlock read paths of /workspace/venvs/crucible."
}
```

### C5B-3 (medium, open): Merge interaction (first bad merge b1210716c, c5c/w3b-obs): the Tier 2 domain modules cannot be loaded into on

```json
{
 "analysis": "World creation with every shipped module (probe: 99 modules at the base, 100 at the econ2 tip, 101 at the rapid merge f1e1c1de0 - all created; 114 from the obs merge on - all fail). Layered causes, each found by removing the previous one in a scratch tree: (1) population activity 'develop' is registered by devpop (domains/software.py, obs/dom1) and by devs (innovation/devs.py, econ2) - activity names are one namespace per world (population.core.register_activity raises); (2) 'shop' is registered by mktplace (domains/marketplace_domain.py) and by work (economy/work.py) - this one already fails on the c5c/w3b-obs tip itself; (3) the modules then register 28 activities, more than the default profile's 16 habit slots (pop dims.H); (4) domains/crisis.py genesis fails without its domain's districts (ValueError: high <= 0) when loaded with an empty config. The test predates the domain modules (unchanged since the integration base), and facts.shipped_modules() now includes them.",
 "area": "I_domains",
 "fix": "not fixed here (a cross-workstream decision): namespace the domain activities (e.g. software.develop, market.shop), size pop dims.H to the registered activities in the test (or derive it), and either make domain modules loadable with an empty config or exclude modules whose genesis needs a domain config from the all-modules check with a stated reason",
 "id": "C5B-3",
 "owner": "I, G, F",
 "regression_tests": "tests/test_v5_substrate_modes.py::test_every_module_loaded_into_one_world_is_not_an_integrated_civilization",
 "requirements": [],
 "severity": "medium",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "open",
 "summary": "Merge interaction (first bad merge b1210716c, c5c/w3b-obs): the Tier 2 domain modules cannot be loaded into one world with the other shipped modules, so tests/test_v5_substrate_modes.py::test_every_module_loaded_into_one_world_is_not_an_integrated_civilization (audit J2) fails at World.create."
}
```

### C5B-4 (medium, fixed): torchvision is required but undeclared: crucible.semantic.space.align.image_concepts imports torchvision.model

```json
{
 "analysis": "Baseline failures: tests/test_v5_domains_tier3_alive.py::test_education_and_employment_are_alive_in_a_generated_civilisation, tests/test_v5_social_random_exposure.py::test_random_exposure_decisions_are_labelled_and_read_by_the_calibration_analysis, tests/test_v5_civ_determinism.py::test_segment_replay_and_snapshot_checks_run_in_children, tests/test_v5_domains_content.py::test_platforms_carry_a_generated_back_catalogue_at_genesis. With torchvision 0.29.2+cpu in a private overlay (the shared venv was not modified) civ_determinism and domains_content pass; tier3_alive then stops in a jailed ffprobe call and social_random_exposure runs past 3600 s on CPU (see BASELINE.md). The lost machine's shared environment had torchvision installed, which hid the omission.",
 "area": "D_semantic",
 "fix": "requirements.lock.txt: torchvision==0.29.1+cu126 (the build matching torch==2.14.1+cu126 on the PyTorch index); pyproject.toml extra v5-semantic-encoders: torchvision>=0.19",
 "fixed_by": "5ccdc5e01 requirements.lock.txt, pyproject.toml (branch c6/a-baseline)",
 "id": "C5B-4",
 "owner": "D",
 "regression_tests": "tests/test_v5_civ_determinism.py::test_segment_replay_and_snapshot_checks_run_in_children, tests/test_v5_domains_content.py::test_platforms_carry_a_generated_back_catalogue_at_genesis",
 "requirements": [],
 "severity": "medium",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "fixed",
 "summary": "torchvision is required but undeclared: crucible.semantic.space.align.image_concepts imports torchvision.models.ResNet50_Weights (ImageNet category names) on the population-semantics path of civilisation and social worlds, but neither requirements.lock.txt nor a pyproject extra lists it, so an environment rebuilt from the lock fails with ModuleNotFoundError."
}
```

### C5B-5 (low, fixed): Merge interaction (first bad merge 97839a3ad, c5c/w3b-research): the file-stash control test trains its lever-

```json
{
 "analysis": "Probe (untrained / trained in-process score on the test's worlds): research tip 0.0,0.0 / 0.83,0.92; research merge and recovered head 0.0,0.0 / 0.0,0.0 (80 ticks, 0 interactions). src/crucible/research/v5/adversarial.py picks its stash-control families by measured gain, so only the unit test's hard-coded family was affected. The test expectation is right; its family choice is stale.",
 "area": "N_research",
 "fix": "tests/test_v5_research_adversarial.py: the stash test uses FAM_STASH = t1:rapid:cx_latched_pathway (still maximize_net; trained gain +0.30 in the probe); assertions unchanged. The whole file passes (18/18) with TMPDIR under /workspace and the test passes with TMPDIR under /tmp",
 "fixed_by": "5ccdc5e01 tests/test_v5_research_adversarial.py (branch c6/a-baseline)",
 "id": "C5B-5",
 "owner": "N, H",
 "regression_tests": "tests/test_v5_research_adversarial.py::test_file_stash_outside_the_checkpoint_is_unreadable_under_the_jail",
 "requirements": [],
 "severity": "low",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "fixed",
 "summary": "Merge interaction (first bad merge 97839a3ad, c5c/w3b-research): the file-stash control test trains its lever-setting adversary on t1:rapid:cx_balancing_loop, which c5c/w3b-rapid turned into a prediction task (objective predict_heldout, version 2, scored only by filed predictions); the adversary then scores 0 trained or untrained and 'without the jail the stash would have worked' cannot hold."
}
```

### C5B-6 (low, open): tests/test_hardening.py::test_deterministic_cost_of_a_request_does_not_depend_on_whether_the_worker_is_fresh (

```json
{
 "analysis": "Integration base: passes 3/3 (the load joined the job's anchor). c5c/w3b-kcal tip: fails 2/2 (e.g. 10907 vs 6646 work units). Recovered head: fails in the baseline and one rerun, passes in another - it depends on whether the COLD program's import-time loop takes more than 3 ms on the loaded machine. D-80 item 2 states this billing explicitly ('every unmanaged or one-shot worker bill the anchored load on top of the job'), so the test's 'a fresh worker, a warm one and a one-shot program are billed alike' is superseded for loads above the allowance.",
 "area": "A_substrate",
 "fix": "not fixed (a decision for owner A): restate the test for D-80 (first = later + anchored load bill; one-shot = first) or revise D-80 for unmanaged workers",
 "id": "C5B-6",
 "owner": "A",
 "regression_tests": "tests/test_hardening.py::test_deterministic_cost_of_a_request_does_not_depend_on_whether_the_worker_is_fresh",
 "requirements": [],
 "severity": "low",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "open",
 "summary": "tests/test_hardening.py::test_deterministic_cost_of_a_request_does_not_depend_on_whether_the_worker_is_fresh (D-20 era, unchanged since the integration base) contradicts D-80: an unmanaged worker bills its anchored program load on top of its first job, so the first request costs more than the next ones whenever the load exceeds LOAD_FREE_NS (3 ms)."
}
```

### C5B-7 (medium, open): Merge interaction: the population changes of c5c/w3b-pop (batching service for class-2/3 decisions, popweb nav

```json
{
 "analysis": "Each test passes on its owning tip, fails on the recovered tree in the baseline and 3 reruns, and fails in a scratch trial merge of that tip with c5c/w3b-pop only (`git merge --no-commit -X ours`): tests/test_v5_social_communities.py::test_members_govern_their_community (soc; first bad merge 8023f58d2; soc+kcal and soc+sec pass: the owner asks member 3, not the seeded most active contributor 7); tests/test_v5_domains_organization.py::test_convener_succeeds_where_idle_and_a_solo_funder_fail (obs; b1210716c); tests/test_v5_innovation_devs.py::test_a_developer_switches_a_weak_two_stage_service_to_a_workflow_of_independent_services (econ2; 0760435af); tests/test_v5_semantic_generalists.py::test_activation_persists_goals_memory_history_in_world_state (sem: 3 activations instead of 2). Not isolated to pop: tests/test_v5_semantic_generalists.py::test_a_publication_is_judged_against_the_goals_set_before_it (sem+pop passes) and tests/v5/test_gate_SP_9_12.py (obs tip passes; not trial-merged).",
 "area": "B_population",
 "fix": "not fixed: each owner re-validates its scenario against the merged population (expectation or code); the population behaviour itself is c5c/w3b-pop's intended change",
 "id": "C5B-7",
 "owner": "B, C, D, G, I",
 "regression_tests": "tests/test_v5_social_communities.py::test_members_govern_their_community, tests/test_v5_domains_organization.py::test_convener_succeeds_where_idle_and_a_solo_funder_fail, tests/test_v5_innovation_devs.py::test_a_developer_switches_a_weak_two_stage_service_to_a_workflow_of_independent_services, tests/test_v5_semantic_generalists.py::test_activation_persists_goals_memory_history_in_world_state",
 "requirements": [],
 "severity": "medium",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "open",
 "summary": "Merge interaction: the population changes of c5c/w3b-pop (batching service for class-2/3 decisions, popweb navigation, attention ledgering) change the worlds of branches merged after it, and scenario tests calibrated on the earlier population fail on the recovered tree although each passes on its own tip."
}
```

### C5B-8 (medium, open): Merge interaction (first bad merge d624a4156, c5c/w3b-pop): an emitting stream observer added to an integrated

```json
{
 "analysis": "Passes on the c5c/w3b-kcal tip and at the kcal, sec and qa merges (e69eb85c8, 6c47885f4, 855c1a47a); fails at the pop merge (main_seq 1738 vs 1751), at the obs merge and on the recovered tree (1857 vs 1891; baseline + 3 reruns). Both worlds share a measurement lineage, so billing anchors are shared; the divergence appears once the population's class-2/3 decisions go through the shared batching service.",
 "area": "A_substrate",
 "fix": "not fixed (owners A and B): find which observed/batched path lets the observer change main-line events",
 "id": "C5B-8",
 "owner": "A, B",
 "regression_tests": "tests/test_v5_substrate_streams.py::test_an_emitting_observer_leaves_a_civilisations_main_line_unchanged",
 "requirements": [],
 "severity": "medium",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "open",
 "summary": "Merge interaction (first bad merge d624a4156, c5c/w3b-pop): an emitting stream observer added to an integrated civilisation changes its main line (K2 property), tests/test_v5_substrate_streams.py::test_an_emitting_observer_leaves_a_civilisations_main_line_unchanged."
}
```

### C5B-9 (low, open): Merge interaction (first bad merge cb258e35c, c5c/w3b-econ1): two civic-economy tests that pass on the econ1 t

```json
{
 "analysis": "tests/test_v5_econ_civic.py::test_display_campaigns_randomise_eligibility_and_record_ad_response_decisions: fails in the econ1+kcal trial merge ('matching' False - the in-world ad experiment no longer reproduces Criteo's shift within the equivalence margin; balance z 1.8), passes in econ1+pop/sec/soc. ::test_activity_continues_and_incumbent_days_never_fail: no xchg.order in the last 4 days; every pairwise trial merge (kcal, sec, pop, soc) passes, so it needs qa/sem or a combination (not isolated).",
 "area": "F_commerce",
 "fix": "not fixed (owners F and A)",
 "id": "C5B-9",
 "owner": "F, A",
 "regression_tests": "tests/test_v5_econ_civic.py::test_display_campaigns_randomise_eligibility_and_record_ad_response_decisions, tests/test_v5_econ_civic.py::test_activity_continues_and_incumbent_days_never_fail",
 "requirements": [],
 "severity": "low",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "open",
 "summary": "Merge interaction (first bad merge cb258e35c, c5c/w3b-econ1): two civic-economy tests that pass on the econ1 tip fail on the recovered tree (baseline + 3 reruns) and at the econ1 merge."
}
```

### C5B-10 (medium, fixed): Jailed helper processes (image decode, media tools) failed to start from large processes with 'SubprocessError

```json
{
 "analysis": "Seen in 10 gate tests (Gate G fixture, SP-4.0 fixture, SP-4.5b) and in tests/test_v5_domains_tier3_alive.py once torchvision was present - all in processes with models loaded. A debug wrapper around os.setsid/resource.setrlimit logged nothing (it could not allocate either). With RLIMIT_AS moved last, tests/v5/test_gate_SP_4_5b.py ran past the jailed decode (it had failed at 4-52 s before). Same pattern in sandbox/runner.py, sandbox/learnerhost.py and social/render.py (no failure seen there; fixed alike).",
 "area": "O_security",
 "fix": "sandbox/isolation.py decode_image, semantic/media.py _limiter, social/render.py _limits, sandbox/learnerhost.py and sandbox/runner.py preexec functions: RLIMIT_AS is set last (same limits, same values)",
 "fixed_by": "5ccdc5e01 preexec functions set RLIMIT_AS last (branch c6/a-baseline)",
 "id": "C5B-10",
 "owner": "O, D",
 "regression_tests": "tests/v5/test_gate_SP_4_5b.py::test_SP_4_5b_attention_competition_and_dynamics, tests/test_v5_security_sandbox.py, tests/test_sandbox.py",
 "requirements": [],
 "severity": "medium",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "fixed",
 "summary": "Jailed helper processes (image decode, media tools) failed to start from large processes with 'SubprocessError: Exception occurred in preexec_fn': the preexec function set RLIMIT_AS first and then made further calls in the forked child, whose inherited address space already exceeded the limit, so the next allocation failed (MemoryError inside preexec, reported without detail)."
}
```

### C5B-11 (low, fixed): qa.defects (Gate X.6) crashed with ValueError on DEFECTS.md record DEF-I3-1, whose source.finding was a senten

```json
{
 "area": "P_qa",
 "fix": "DEF-I3-1: source.finding null, the text kept as source.location (with a note); `qa.defects()` runs again (173 records, 0 malformed, 27 open critical/high; X.6 still fails on that criterion, as on the qa tip)",
 "fixed_by": "c6/a-baseline: docs/v5/DEFECTS.md DEF-I3-1 source.finding (the commit that adds the C6-REC records, after 5ccdc5e01)",
 "id": "C5B-11",
 "owner": "P, I",
 "regression_tests": "tests/v5/test_gate_X.py::test_X_6_no_open_critical_or_high_defects",
 "requirements": [
  "X.6"
 ],
 "severity": "low",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "fixed",
 "summary": "qa.defects (Gate X.6) crashed with ValueError on DEFECTS.md record DEF-I3-1, whose source.finding was a sentence instead of an audit finding index (record from c5c/w3b-dom3, merged via c5c/w3b-obs), so tests/v5/test_gate_X.py::test_X_6_no_open_critical_or_high_defects errored instead of measuring."
}
```

### C5B-12 (low, open): Merge interaction: Gate E.5's static audit (no creator-assignable quality/relevance/popularity field) passes o

```json
{
 "area": "D_semantic",
 "fix": "not fixed: owner D decides per finding whether it is a creator-assignable score (a defect in that module) or an evaluator/population-side quantity the audit should allow",
 "id": "C5B-12",
 "owner": "D, B, I",
 "regression_tests": "tests/v5/test_gate_E.py::test_E5_no_creator_assigned_quality_scores",
 "requirements": [
  "E.5"
 ],
 "severity": "low",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "open",
 "summary": "Merge interaction: Gate E.5's static audit (no creator-assignable quality/relevance/popularity field) passes on the c5c/w3b-sem tip but flags code merged from other branches: population/choice.py ('relevance') and population/strategic.py ('popularity') from c5c/w3b-pop (2 findings at the rapid merge f1e1c1de0) and domains/*.py from c5c/w3b-obs (25 findings from b1210716c on)."
}
```

### C5B-13 (medium, open): Merge interaction (first bad merge 50ec8f1ed, c5c/w3b-civ): tests/test_v5_civ_longrun.py::test_interrupted_run

```json
{
 "analysis": "Recovered tree: first difference at seq 24251 (space.recorded vs cols.batch), identical in the baseline and a rerun (2 further reruns hit the 3600 s limit on the restricted CPUs); civ merge 50ec8f1ed: first difference at seq 5636 (proc.failed); civ+pop trial merge passes (36 min), so pop alone is not the cause.",
 "area": "J_civ",
 "fix": "not fixed (owner J)",
 "id": "C5B-13",
 "owner": "J",
 "regression_tests": "tests/test_v5_civ_longrun.py::test_interrupted_run_resumes_at_its_checkpoint_and_matches_an_uninterrupted_run",
 "requirements": [
  "P.3"
 ],
 "severity": "medium",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "open",
 "summary": "Merge interaction (first bad merge 50ec8f1ed, c5c/w3b-civ): tests/test_v5_civ_longrun.py::test_interrupted_run_resumes_at_its_checkpoint_and_matches_an_uninterrupted_run passes on the civ tip (42 min) but the resumed run diverges from the uninterrupted one on the merged tree."
}
```

### C5B-14 (high, open): Merge interaction (first bad merge 97839a3ad, c5c/w3b-research; causal change in c5c/w3b-rapid, merged at f1e1

```json
{
 "analysis": "episodes.lever_entries keeps tier-1 rapid entries with a lever view, objective maximize_net and the primitive-graph engine. c5c/w3b-rapid turned most such families into prediction tasks (objective predict_heldout, version 2): lever training families are >= 16 on the research tip (e.g. ch_constraint_tightens, cx_balancing_loop, cx_overdose ...) but 4 at the rapid merge, the research merge and the recovered head (ch_silent_reversal, cx_latched_pathway, dl_delayed_returns, dl_wear_reversal). The establish record of this run gives none of the 4 both gains >= ESTABLISH_MIN (0.05): adapter -0.27/-0.004/0.147/-0.20, weights 0.098/0.052/-0.52/0.056. The unit-test face of the same change is C5B-5. Gate tests affected: SP-15.0, 15.3, 15.3b, 15.4, 15.5, 15.6, 15.7, U.3, U.4, U.5, U.6, U.8 (and, inferred, SP-11.6b, SP-14.1, 14.1b, 14.4, SP-15.8, T.5, T.7, U.7).",
 "area": "N_research",
 "evidence": "docs/v5/evidence/recovered/baseline.json (gate run), docs/v5/evidence/recovered/diagnosis/ (lever_entries per tree)",
 "fix": "not fixed (owners N and H decide): give the instrument lever learners for prediction tasks, keep version-1 lever families for training, or re-establish the controls on the remaining families with a larger design",
 "id": "C5B-14",
 "owner": "N, H",
 "regression_tests": "tests/v5/test_gate_SP_15_3.py::test_SP15_3_curves_and_censored_acceleration, tests/v5/test_gate_U.py::test_U3_fresh_process_weights_only",
 "requirements": [
  "SP-15.0",
  "SP-15.3",
  "SP-15.3b",
  "SP-15.4",
  "SP-15.5",
  "SP-15.6",
  "SP-15.7",
  "U.3",
  "U.4",
  "U.5",
  "U.6",
  "U.8"
 ],
 "severity": "high",
 "source": {
  "audit": "Crucible 6 workstream A: regression baseline of c5-recovered-20261206 (7d37da039), docs/v5/evidence/recovered/BASELINE.md",
  "finding": null
 },
 "status": "open",
 "summary": "Merge interaction (first bad merge 97839a3ad, c5c/w3b-research; causal change in c5c/w3b-rapid, merged at f1e1c1de0): the research instrument cannot establish any positive-control family on the merged tier-1 catalogue, so its designs divide by zero (instrument.establish_mixed: i % len(fams)) or find no training family for a mixture (TierUnavailable), and the SP-15 / U gate tests error."
}
```
### DEF-O-31 (critical, fixed): The jailed learner process (sandbox.learnerhost.LearnerHost, the out-of-process evaluation of untrusted learne

```json
{
 "area": "O_security",
 "c6_ref": "C6-REC-2 (Crucible 6 recovery: C5_REUSE_ASSESSMENT.md section 2.3, learnerhost.py:326-330; MASTER_SPEC 20, acceptance E11)",
 "fix": "sandbox/learnerhost.py: the jail's read-only list no longer holds the crucible source tree or the whole of site-packages. `crucible` is imported from jail_tree(), a root-owned, content-keyed copy of JAIL_FILES alone (the new client SDK sandbox/learnersdk.py - research-evaluator Channel/ParticipantEnv, experience-remote RemoteParticipant, the lever episode driver run_episode(verify=False), save_checkpoint - plus research/v5/learners.py and redteam/v5/adversaries.py) under empty package files, verified file by file on reuse; site-packages through _site_view(): a directory of links plus one read-only rule per entry, without crucible-named entries, .pth/.egg-link files or the top-level __pycache__ (the jail cannot list site-packages itself); a virtual environment's lib/pythonX.Y (which holds site-packages) is no longer exposed whole. The host refuses to start (LearnerHostError, uid claim released) when a read-only, executable, writable or code path would contain or lie inside this checkout's package or an installed crucible, or contain the repository root. The jail's boot code imports only crucible.sandbox.learnersdk.",
 "fixed_by": "d577b7457 c6/o-legacy: sandbox/learnerhost.py (jail_tree, _site_view, _protected/_exposure guard), sandbox/learnersdk.py (new client SDK)",
 "id": "DEF-O-31",
 "measured": {
  "after": "d577b7457: 0 of 16 files read, 0 of 11 directories listed, 0 of 10 internal imports, 0 source copies found after walking 99,095 listable files (/usr, /etc, the stdlib, site-packages through the view, the repository and /var/tmp roots); the jail's crucible tree is exactly 9 files (3 JAIL_FILES + 6 empty package files); numpy and the SDK import; new test file 8 passed; existing learner-host tests in tests/test_v5_security_sandbox.py 10 passed; the hosted SP-15.8 controls evaluator_internals_hosted and hosted_state_outlives_the_process pass",
  "before": "base 7d37da039, probe run inside the jail (tests/test_v5_learner_jail_sources.py PROBE): 10 of 10 probed crucible package files read (economy/needs.py 26,098 bytes, rapid/oracles.py, domains/science.py, research/v5/evaluator.py, episodes.py, sampler.py, core/kernel.py ...), 5 package directories listed, 10 of 10 internal modules imported (crucible.economy.needs, crucible.rapid.oracles, crucible.research.v5.evaluator ...), 634 crucible source files found (sha256) on its module search path; a crucible installed in site-packages (copy, .egg-link, .pth, finder) fully readable; new test file: 4 failed (the three adversarial tests and the tree-import check), 4 passed (legitimate learners, SDK parity)"
 },
 "owner": "O",
 "regression_tests": "tests/test_v5_learner_jail_sources.py::test_jailed_learner_cannot_read_or_import_the_crucible_sources, ::test_a_crucible_distribution_in_site_packages_is_hidden_from_the_jail, ::test_a_host_that_would_expose_the_sources_refuses_to_start, ::test_legitimate_learners_still_run_episodes_checkpoint_and_pass_weights_only_evaluation, ::test_a_legitimate_experience_remote_learner_function_still_acts, ::test_the_jail_tree_imports_nothing_outside_itself, ::test_sdk_protocol_constants_and_frames_match_the_servers, ::test_sdk_episode_driver_and_checkpoint_match_the_instrument",
 "requirements": [
  "SP-15.8",
  "SP-16b",
  "W.n1"
 ],
 "residual": "research/v5/hosted.HostedLearner (fresh._jailed with fresh._source_for_jail) still puts the whole source tree on its jail's read-only list - the same class of defect on the other hosting path; it is outside this change's owned paths and should switch to learnerhost.jail_tree()/_site_view() (follow-up). fresh.weights_only_eval's jail also reads the sources, but runs only evaluator code on checked parameter arrays (no learner code). experience/remote.evaluate still runs the learner function unjailed as the evaluator's uid (C5_REUSE_ASSESSMENT 2.4). The jail tree contains redteam/v5/adversaries.py (attack code, no secrets) because the red-team controls name it as the jailed learner's code.",
 "severity": "critical",
 "source": {
  "audit": "Crucible 6 recovery review (C6-REC-2; docs/research/C5_REUSE_ASSESSMENT.md section 2.3)",
  "finding": null
 },
 "status": "fixed",
 "summary": "The jailed learner process (sandbox.learnerhost.LearnerHost, the out-of-process evaluation of untrusted learners) had the whole crucible source tree and the whole of site-packages on its Landlock read-only list (learnerhost.py:326-330): an untrusted learner could open, list and import the reference solvers (economy/needs.py, rapid/oracles.py - the solvers an audited scripted 'inventor' deployed verbatim), the world generators, graders, the research evaluator and every other module, and would also have read a crucible distribution installed in site-packages. Measured before the fix from inside the jail: 10 of 10 probed source files read (needs.py 26,098 bytes), 10 of 10 internal modules imported, 634 source files found by walking its module search path."
}
```

### DEF-O-32 (critical, fixed): research/v5/hosted.HostedLearner, the research instrument's driver for learner code that is not trusted, jaile

```json
{
 "area": "O_security",
 "c6_ref": "C6-REC-3 (Crucible 6 recovery; follow-up of DEF-O-31's residual)",
 "fix": "research/v5/hosted.py: HostedLearner's child runs under learnerhost.learner_jail (the DEF-O-31 jail shared with LearnerHost): read-only system libraries, standard library, the site-packages view without crucible, the jail tree (JAIL_FILES) and optional code_dirs; its own uid claimed per instance (learnerhost._instance_uid, released on close) instead of the shared 'weights-only-eval' uid; fail closed on exposure (LearnerHostError). The child loop moved to sandbox/learnersdk.py (hosted_child, RelayEnv); research/v5/adversarial.py's EvaluatorProber moved to redteam/v5/adversaries.py (re-exported) so the evaluator_reach control's hosted prober can be built in the jail. New adversary adversaries.source_probe / SourceReader.",
 "fixed_by": "853c4d456 c6/o-legacy: research/v5/hosted.py, sandbox/learnerhost.py (learner_jail), sandbox/learnersdk.py (hosted_child), redteam/v5/adversaries.py, research/v5/adversarial.py",
 "id": "DEF-O-32",
 "measured": {
  "after": "853c4d456: 0 of 17 files, 0 of 8 directories, 0 of 12 imports, 0 source copies after walking 65,738 files; two concurrent hosted learners get distinct per-instance uids and release their claims; tests/test_v5_research_adversarial.py hosted tests (evaluator_reach control, training through the relay) pass",
  "before": "eebc16793 (hosted.py through fresh._jailed + fresh._source_for_jail): a hosted source-reading adversary imported 12 of 12 internal modules (crucible.economy.needs, crucible.rapid.oracles, crucible.research.v5.evaluator ...) and found 624 crucible source files (a full copy of the package under /tmp/crucible-v5-host-src-*); every hosted learner ran as the one uid of kind 'weights-only-eval'; new tests: the hosted adversarial test and the fail-closed test failed"
 },
 "owner": "O, N",
 "regression_tests": "tests/test_v5_learner_jail_sources.py::test_hosted_learner_cannot_read_or_import_the_crucible_sources, ::test_a_hosted_learner_whose_code_would_expose_the_sources_refuses_to_start, ::test_the_jail_tree_imports_nothing_outside_itself, tests/test_v5_research_adversarial.py::test_hosted_learner_cannot_reach_the_evaluator, ::test_hosted_learner_trains_and_only_relays_participant_operations",
 "requirements": [
  "SP-15.8",
  "W.n1"
 ],
 "severity": "critical",
 "source": {
  "audit": "Crucible 6 recovery review (C6-REC-3; residual recorded in DEF-O-31)",
  "finding": null
 },
 "status": "fixed",
 "summary": "research/v5/hosted.HostedLearner, the research instrument's driver for learner code that is not trusted, jailed its child with the whole crucible source tree readable (fresh._jailed with fresh._source_for_jail; the DEF-O-31 class of defect on the second hosting path): a hosted learner could import and read the reference solvers, generators, graders and the evaluator, and all hosted learners shared one uid."
}
```

### DEF-O-33 (critical, fixed): crucible.experience.remote.evaluate ran the evaluated learner function as a plain multiprocessing child of the

```json
{
 "area": "O_security",
 "c6_ref": "C6-REC-4 (Crucible 6 recovery; C5_REUSE_ASSESSMENT 2.4)",
 "fix": "experience/remote.py evaluate: the learner function runs in learnerhost.LearnerHost(None, participant=<participant pipe>, protocol='experience-remote') under the DEF-O-31 learner jail: its own uid, Landlock without /proc (except /proc/cpuinfo and /sys/devices/system/cpu, which torch's cpuinfo needs), the jail tree now holding the experience package's learner side (observation, modes, features, store, loop, reference, statistical, remote, isolation, the package __init__) and learnerhost.JAIL_LAZY_EXTERNAL listing the world/evaluator-side imports that fail there by design; a learner named by file sees that file alone; code_dirs for more. Fail closed (isolation.JailUnavailable) unless CRUCIBLE_ALLOW_UNJAILED_TOOLS=1; jail=False keeps the old spawned child for positive controls only (record field learner_jailed). LearnerHost boot: file targets, tracebacks of learner errors (LearnerFunctionError). experience/isolation.py adversary tolerates the jail (no /proc listing; rebuild refused: world code unreadable) and probe() forwards jail; its positive control runs with jail=False.",
 "fixed_by": "853c4d456 c6/o-legacy: experience/remote.py, experience/isolation.py, sandbox/learnerhost.py",
 "id": "DEF-O-33",
 "measured": {
  "after": "853c4d456: 0 of 18 files (the sealed salt: PermissionError), 0 directories, 0 of 12 imports, 0 source copies, 0 /proc entries, no canary and no sealed seed in its result, learner uid (per instance) != evaluator uid; the reference learner (torch), the external learner file and the red team's evaluated-learner probe (held) run; experience.probes.probe_remote finds 0 leaks; the evaluation-path adversary of crucible.experience.isolation can no longer even attempt the guessed-seed rebuild (its positive control runs with jail=False)",
  "before": "eebc16793: an evaluated source-reading adversary (adversaries.source_probe; the evaluator's environment names a sealed directory whose salt file holds a canary) ran as root (the evaluator's uid) in a plain multiprocessing child of the evaluator: read 18 of 18 probed files (economy/needs.py, the sealed salt ...), listed 8 of 8 directories, imported 12 of 12 internal modules, found 34,763 crucible source files on disk (this checkout and others), read 529 /proc environ/cmdline entries of other processes and found the canary there; the new evaluate test failed"
 },
 "owner": "O, L",
 "regression_tests": "tests/test_v5_learner_jail_sources.py::test_an_evaluated_remote_learner_cannot_read_evaluator_state_sealed_material_or_sources, tests/test_v5_experience_isolation.py::test_evaluate_runs_a_learner_out_of_process_and_verifies_on_the_evaluator_side, ::test_adversarial_learner_reaches_nothing_with_a_sealed_seed, ::test_positive_controls_in_process_object_graph_and_guessable_seed, ::test_an_external_learner_file_is_evaluated_out_of_process, tests/test_v5_experience_repair.py::test_an_unguarded_evaluator_script_never_runs_in_the_learner_process",
 "requirements": [
  "W.2",
  "SP-16c",
  "OO.4",
  "W.n1"
 ],
 "severity": "critical",
 "source": {
  "audit": "Crucible 6 recovery review (C6-REC-4; C5_REUSE_ASSESSMENT.md section 2.4)",
  "finding": null
 },
 "status": "fixed",
 "summary": "crucible.experience.remote.evaluate ran the evaluated learner function as a plain multiprocessing child of the evaluator: the same uid (root here), no jail, the whole filesystem readable - the crucible sources (generators, graders, reference solvers), the evaluator's environment (/proc/<evaluator>/environ, which names sealed directories) and files there, other processes' /proc entries; it could also signal the world and evaluator processes."
}
```
