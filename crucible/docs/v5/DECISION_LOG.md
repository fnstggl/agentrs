# Crucible 5.0 decision log

Each decision has an id, the date, what was decided, why, and what it rules out. Acceptance criteria may change only
under a decision recorded here and cited in the manifest's `criteria_history`.

## D-1 Base and branch (2026-11-25)
Crucible 5.0 is built on `c07098b` (feat/crucible-4, also the default branch) in branch `feat/crucible-5-openworld`,
worktree `.worktrees/crucible-5`. It is the latest Crucible implementation: `feat/cam-7.0-unified` (b775cba) contains
it and changes only `superlearner/`.

## D-2 Independence from CAM (2026-11-25, Clarification 1)
Crucible does not import, merge or wait for CAM. A read-only detached checkout of b775cba (`.worktrees/cam7-ref`) is
used only to check interface compatibility. Gate S and R.7 are restated as architecture-independent learner
integration (manifest entries carry the clarification); SP-11.6 requires a documented, tested path for future learners.

## D-3 Columnar population state with batch events (2026-11-25)
Population-scale state lives in `StateStore` dense arrays; cohort decisions are written to content-addressed array
blobs and recorded as one `cols.batch` event carrying the blob's SHA-256. Why: 10M identities and tens of millions of
consumption decisions cannot be dictionary records or individual kernel events at about 40k events/s, yet every
decision must stay recorded, replayable and hash-chained. Rules out: multiplied counters, unrecorded aggregate updates.

## D-4 Content-addressed artifact store on the world store's blob table (2026-11-25)
Immutability and hashing are enforced by `crucible.substrate.artifacts`; bytes are kept out of event payloads (4.0 code
blobs in events would make media logs and snapshots grow without bound).

## D-5 Exact distinct-viewer accounting by bitsets; estimated mode only when labelled (2026-11-25)
Per-content viewer and exposure bitsets make unique counts exact and recountable from batch events. An estimated
population mode exists for statistics beyond the materialised population and is always labelled `estimated`.

## D-6 Default semantic model Qwen3-0.6B, chosen by benchmark (2026-11-25)
Qwen3-0.6B is local and within the 0.5-1B target. The final choice follows the SP-3.2b benchmark against smaller
specialised models and Qwen3-1.7B; if a smaller model meets a capability, it is used for that capability.

## D-7 Compute through slots (2026-11-25)
All heavy commands run through `crucible.scale.slots` with a budget of 9 CPUs, 24 GB of GPU memory and 8 jobs on this
machine (11.5-CPU quota, shared GPU). Usage is logged to `/tmp/crucible-slots/usage.jsonl` and summarised for 13.8.

## D-8 Evidence-checked acceptance (2026-11-25)
The manifest is generated from MASTER_SPEC Part 17 (170 gate items), the gates' further mandatory sentences (21) and
mandatory requirements elsewhere in the spec (50): 241 entries. `--verify-all` recomputes every verdict from evidence;
evidence is produced only on the integration branch from a clean tree; reviews must be by someone other than the
author and bind to the evidence's hash.

## D-9 New Tier 1 families never reuse 4.0 validation or sealed families (2026-11-25)
4.0's `val`/`test` mechanism families and the spent sealed set `ow-final` stay where they are. Tier 1 training growth
comes from new primitives, new engines and new compositions; the 20+ v5 evaluation families are new and partitioned.

## D-10 Semantic participant model sizes (2026-11-25, from the SP-3.2b benchmark of ws-D2)
The standard implementation uses Qwen3-0.6B for every semantic participant (H.n1 asks for 0.5-1B or smaller). The
benchmark found Qwen3-1.7B to be the smallest effective model for programming, negotiation and strategic decisions on
held-out templates; an optional escalation to it for those three capabilities is allowed and is reported as exceeding
the 0.5-1B target. Trained small heads win on seen templates only and are not used where they fail held-out ones.

## D-11 Ownership of the `product` fact (2026-11-25, open)
`primitives.OWNERS` maps `product` to 4.0 `market.listings`, while ws-F1 keeps v5 products in `products.products`
without declaring `shared_facts`, so `check_no_duplicates` cannot see the overlap. To resolve before Gate O: `product`
moves to `products.products`; a 4.0 listing becomes the kind `listing` (a sales offer that may reference a product).

## D-12 Integration merges (2026-11-25)
Workstream branches are merged with `--no-ff` (never squashed: SP-5.5 checks the order of plan and fit commits).
Only append-only documents (FIDELITY_REGISTER.md, REPRODUCE.md, pyproject extras) are resolved automatically by
keeping both sides; Python conflicts are resolved by hand. An automatic resolution of `commerce/modules.py` broke the
file once (fixed in a4d06b3), which is why.

## D-13 Domain framework owned by the orchestrator (2026-11-25)
`crucible.domains.base` was written by the orchestrator before the domain workstreams started, so twelve domains
built in parallel share one registration, split and reference-isolation scheme. Evaluation configurations use the
splits `v5eval_compositional` and `v5eval_structural`, distinct from 4.0's `val` and `test`.

## D-14 Recovery audit and the "one world" redesign (2026-11-26, Clarification 3)
Fifteen independent auditors (one per workstream) and fifteen skeptics re-examined the recovered implementation
(`docs/v5/audit/*.md|json`). Their common finding: most v5 subsystems work in isolation but are not one world. There
are at least six disjoint populations (4.0 consumers/shoppers, commerce `patrons`, social `crowd`, innovation adopters,
`pop`, semantic agents); the social engine was gated against a stand-in population and cannot run with `pop`; loading
all modules into one kernel world runs 30 days with every v5 commerce/social/innovation table empty; fitted models are
loaded then discarded; content is judged by lexical hash vectors; demand exists only for predefined formats with
hidden-truth verifiers. Decision: keep the kernel, substrate, artifact store, columns, audience accounting,
recommenders, studio, calibration fits, commerce ledgers and Tier 1 engines where audited sound, and REDESIGN the
integration layer around D-15 to D-21. Rules out: gating any v5 requirement on a stand-in population or a lean
single-purpose world.

## D-15 One population is the source of every simulated human decision (2026-11-26)
`crucible.population` (`pop`, columnar) is the only population in v5 Tier 2 and Tier 3 worlds. Subsystems publish
*opportunities* (content via platform feeds/search, product offers and subscriptions, services and packages,
communities, messages, jobs, courses, marketplace listings); one decision engine allocates each individual's finite
attention, time and money across them from the individual's own state, using fitted models where data exist
(Gate F) and recorded, fidelity-registered models elsewhere. Every decision is a recorded batch event carrying the
decision-model id and version (decision provenance). `crowd`, `patrons`, innovation adopters and 4.0 consumers remain
only for 4.0 regression families and their own historical tests.

## D-16 One shared semantic space (2026-11-26)
Content is represented only through pretrained encoders (text, image, audio, video, code), cached per
(artifact hash, encoder, version, derived preprocessing), projected into one shared interest space in which
individuals' interests also live (initialised from embeddings of real topic corpora, updated by experience).
Artifact-intrinsic features (e.g. language-model coherence/perplexity, information content, duration, production
features) are computed from the artifact, never declared by its creator. Lexical random indexing is retired from
distribution and choice.

## D-17 Tier 2 domains are configurations of the civilization generator (2026-11-26)
`crucible.civ` generates every v5 world: a Tier 3 civilization enables every subsystem; a Tier 2 domain configuration
enables a subset, chooses mechanism variants, couplings, topology and population, and adds the domain objective,
evaluator and hidden reference. The canonical domain contract is `crucible.domains.base.Domain`; `crucible.experience`
consumes it (the registry contract of INTERFACE_CONTRACTS section 9 is superseded).

## D-18 Usefulness through activities, not hidden truth (2026-11-26)
Participants perform activities (consume, work, build, sell, learn, research) whose outcomes depend on capabilities and
resources. Services and packages provide capabilities through typed interfaces; participants try them on their own
activity inputs and adopt them according to their own measured outcomes (time, cost, failures, downstream acceptance).
Needs arise from activity bottlenecks through one reusable relation graph. No participant reads a generator's hidden
truth.

## D-19 Observation-only everywhere; evaluator oracles are not participant tools (2026-11-26, Clarification 2)
`reward_mode` defaults to `observation_only` in every constructor, adapter and wrapper (`check_mode(None)` returns it).
In that mode any tool or field that exposes an evaluator-computed quantity (goal progress, verified quality, integrity
verdicts, related-party flags, evaluator metrics) is unavailable to participants. Leakage is tested by information-flow
probes that try to recover verifier values, not by key names.

## D-20 Metering outside the measured process (2026-11-26)
Sandbox CPU/memory/instruction metering and adoption tracing are measured by the parent (rusage/procfs, parent-side
tracing), clamped non-negative, and recorded as external events so replay stays exact. Nothing the agent process
reports is trusted for billing, capacity, program cost or adoption.

## D-21 Kernel and substrate repairs (2026-11-26)
Module `on_load` runs after the store is attached (cross-process resume); typed-bus subscribers draw from their own
derived RNG streams so observers never perturb a trajectory (required for counterfactual removal); batch blobs get
retention/compaction; the duplicate-fact check becomes mandatory over all tables (not opt-in), and D-11 is resolved
(`product` owned by `products`).

## D-22 Mandatory requirements the recovery audit found without a manifest entry (2026-11-26, workstream P)
The fifteen audits (`docs/v5/audit/*.json`, `missing_requirements`) list mandatory statements of MASTER_SPEC.md and the
clarifications that had no individually identifiable manifest entry. Workstream P added 101 entries to
`requirements.py` (manifest 253 -> 354), each with measurable criteria, its owning workstream and its source
(`source.spec`, `source.audit`). They include the fifteen per-domain mechanics entries SP-9.1 to SP-9.15 and SP-9.0 /
SP-9.16 (autonomous participants, open-ended actions, structural configurations, feasibility without guaranteed
success); SP-4.0 (one population on every platform); SP-5.0 (fitted models driving in-world decisions with decision
provenance); SP-17.1 (every world gate re-demonstrated inside an integrated civilization); OO.9 (every public entry
point defaults to observation_only) and OO.10-OO.16; RP.5 (old branch immutable) and RP.6 (no force-push, no secrets);
SP-19.7 (no removal, no weakening); SP-20b and SP-21b (final report separation, release verification scope); and the
Part 2-16 statements listed by the audits (SP-0.9, SP-0.10, SP-1.2, SP-1.3b, SP-1.5b, SP-2.1b, SP-2.2, SP-2.3b, SP-3.2c,
SP-3.2d, SP-3.3b, SP-3.3c, SP-4.1b, SP-4.2b, SP-4.3, SP-4.4, SP-4.5b, SP-4.6b, SP-4.7b, SP-4.8b, SP-5.1, SP-5.3,
SP-5.5b, SP-6.1b, SP-6.2, SP-6.3b, SP-6.4b, SP-6.5b, SP-6.6b, SP-7.0, SP-7.2, SP-7.5, SP-8.0, SP-8.0b, SP-8.12b,
SP-10.0, SP-10.2, SP-10.3b, SP-11.1b, SP-11.4b, SP-11.6b, SP-11.6c, SP-11.6d, SP-12.0, SP-12.1b, SP-12.2, SP-12.3b,
SP-13.1, SP-13.3, SP-13.4, SP-13.5, SP-13.6, SP-13.7b, SP-13.8b, SP-14.0, SP-14.1b, SP-14.2b, SP-14.3, SP-15.0,
SP-15.1, SP-15.2, SP-15.3b, SP-15.4, SP-15.7, SP-15.8, SP-16b, SP-16c, SP-19.3). Additions need no decision under the
change-control rules (D-24); this entry is their audit trail. Not added: process statements that cannot be measured
from the repository, and audit items already covered by an existing entry's criteria.

## D-23 Vacuous or undercounting criteria made stricter (2026-11-26, workstream P)
Every change keeps the old criteria (or replaces one by a criterion that implies it) and adds the denominator or exact
population the old wording lacked; the ledger verifies that each is provably at least as strict.
* A.1: exact baseline node ids (all 1,076 of `docs/v5/evidence/gate_A/regression_baseline.json` must pass by id), 4.0
  test files byte-identical to c07098b, and `tests_skipped == 0` instead of `<= 2` (the two skips were GPU tests; the
  gate runs with the GPU visible through the slot scheduler).
* A.2: all 109 4.0 definitions (74 world, 25 mechanism, 10 useful-work families) compared by generated content on two
  seeds against c07098b, instead of 25 counted.
* A.3: all 74 4.0 world families on two seeds instead of 16.
* A.4: store metadata against a committed baseline, access-log entries after v5 started, static references in v5
  code, runtime opens under an audit hook.
* A.5: all 16 4.0 acceptance records A-P plus the deterministic demos (18) instead of 5, nothing silently skipped, and
  the 4.0 world trajectories in 4.0's deterministic mode equal those of c07098b.
* X.1, X.2, X.3, X.4, X.5, X.6, X.7, X.8, X.9 and X.n1: each zero gets its denominator (requirements counted, tests collected, clean-checkout runs, tests run,
  documents checked, defect register present and audit findings registered, tests scanned and every manifest id
  recorded by some test, workstreams checked, claims checked) so that "0 failures" cannot hold vacuously.
* SP-1.3: no required document missing, the MASTER_SPEC SHA-256 equals the verbatim anchor, no stale integration
  branch references. SP-1.5: machine-readable ledger valid, every field in every milestone, latest milestone lists every
  unverified requirement.
* SP-2.3: 19 primitive kinds (the number Part 2.3 lists) instead of 17. SP-3.1: 18 identity attributes (Part 3.1)
  instead of 15.
* SP-18: exactly the 18 Part 18 capabilities, statuses only from the Part 18 vocabulary, no VERIFIED row over an
  unverified requirement. SP-20: every deliverable verified and the nine-way separation. SP-21: the defined fabrication
  suite (14 probes) all rejected, three project statuses, manifest anchored to its derivation.
* RP.1: scan size floor. RP.2: no audited area missing, reports committed. RP.3: no unpushed milestone commit, no
  merged worktree with uncommitted changes, no uncommitted milestone work. RP.4: an explicit artifact list of at least
  20 entries with locations and hashes.

## D-24 Acceptance trust model (2026-11-26, workstream P; repairs the checker the audit fooled)
The recovery audit fooled the checker with 14 probes (hand-written evidence, pruned or empty manifest, rewritten
criteria history, self-asserted clean tree, partial JUnit, placeholder tests, constant metrics). The checker now:
* anchors the manifest: it must equal `manifest.derive()` (spec text anchored by SHA-256, `requirements.py`) and the
  append-only, hash-chained ledger `docs/v5/ACCEPTANCE_LEDGER.jsonl`, whose every committed version must extend its
  parents' (merges included) and whose pushed copy must be a prefix. Requirements are never removed; criteria changes
  cite a decision naming the requirement and must be provably at least as strict; test/implementation list removals,
  wording and tolerance changes need such a decision. Only the integration branch appends to the ledger (rebuild it
  with `build-manifest` / `merge-workstreams` after each merge; parallel appends on two branches cannot merge).
* accepts evidence only from official runs: `run` clones a committed tree into a fresh directory, runs the
  requirement's test files there (collect-only first), and installs evidence, a run record (commit, clean clone before
  and after, collected node ids) and the JUnit (suite name = run id). The record carries the git blob id of every
  imported module, the environment (GPU visibility) and dataset checksums; evidence is stale when any imported module
  changed after its commit. Every collected node and every test function of the requirement's files must pass.
* rejects placeholder measurements: the producing test must assert on measured values, record non-constant metrics
  and import at least one listed implementation module; skips, early returns, swallowed exceptions, mocks and
  unreverted patches are rejected (`testscan`).
* defines independent review as reproduction: the reviewer (different agent name and session) re-executes the tests
  in another fresh clone of the evidence commit; the checker itself compares the reproduced metrics with the evidence
  within the requirement's declared tolerance. Reviews are bound to requirement text, criteria version, evidence hash
  and commit, and count only when committed. `--verify-all --reproduce` re-executes every VERIFIED requirement at
  release time, so a forged review cannot survive the release check.
* requires dependencies to be VERIFIED (X depends on everything except X, SP-18 and SP-20: the fixed point), and
  reports CRUCIBLE_5_COMPLETE, INCOMPLETE_BLOCKED (every unverified requirement BLOCKED by an open `BLK-<n>` entry of
  BLOCKERS.md) or IN_PROGRESS. Residual trust, stated honestly: identities are declared names plus hashed session ids,
  not signatures; a forger with write access can fabricate files, which the release-time reproduction then exposes.

## D-25 Gate test files of workstream P's added requirements (2026-11-26, workstream P)
SP-1.3b, SP-1.5b, SP-19.7, SP-20b and SP-21b (added under D-22) are measured by the same machinery as SP-1.3, SP-1.5,
SP-21, SP-20 and SP-21, so their canonical gate test is that requirement's existing gate file
(`requirements.GATE_TEST_OVERRIDE`): tests/v5/test_gate_SP_1_3.py, test_gate_SP_1_5.py, test_gate_SP_21.py,
test_gate_SP_20.py and test_gate_SP_21.py, replacing the per-id file names the first build assigned (files that never
existed). This changes where the evidence is produced, not what is measured.

## D-26 Acceptance hardening after the wave-3 adversarial verification (2026-11-26, workstream P)
An independent verifier attacked the D-24 checker with 34 new fabrication probes (tests/test_v5_acceptance_probes.py,
P15-P30) in throwaway repositories. 29 succeeded on the D-24 code (VERIFIED, a terminal project status, or an accepted
self-review): environment injection through user site-packages (PYTHONUSERBASE + usercustomize, the S1 attack in a form the PYTHONPATH scrub
missed) and through a poisoned interpreter (.pth hook); constant metrics laundered through a helper (also after a call of
the implementation), a module-level dict, a dict() call or pure builtins; implementation patches in fixtures, helpers or plain attribute assignment; a conftest hook that
rewrites outcomes or replaces the test body; contextlib.suppress and broad fallbacks; stale evidence after a data
file or dataset changed; tamper code (a sitecustomize on the clone's PYTHONPATH, a conftest) that hides itself from
the module list and is reverted after the run; assume-unchanged / skip-worktree / ignored start-up hooks hiding a
broken working tree; a fully consistent forgery; re-anchoring the specification in the ledger; a blocker that names
no requirement; weakening in manifest history that predates the ledger; self-review without session identities; an
extra test file (additions need no decision) standing in for the canonical gate test.
Decision (no manifest criterion changes; the checker only becomes stricter):
* the measured process gets a scrubbed environment (no PYTHON*/PYTEST_*/LD_PRELOAD/LD_AUDIT, `python -s`) and every
  record lists the interpreter, its start-up hooks (checked against docs/v5/baselines/python_site_hooks.json), foreign
  modules, functions patched from foreign files, injection variables and the files the process read under the clone;
* staleness covers the files read, the conftest/pytest configuration files on the tests' paths and declared datasets;
  conftest files are scanned for outcome-rewriting hooks and patches; start-up hook files in the tree are rejected;
* every review ablates the implementation: the producing test is run alone in a clone whose listed implementation
  modules raise in every function (a BaseException, so broad handlers cannot absorb it); a measurement that survives
  ablation does not depend on its implementation and is rejected (the dynamic counterpart of the static detector,
  which now also follows helpers returning constant dicts and pure builtins of constants);
* the project status is terminal (CRUCIBLE_5_COMPLETE or INCOMPLETE_BLOCKED) only after the release check
  `--verify-all --reproduce`, which re-executes and ablates every VERIFIED requirement in a clone of HEAD - the tree
  being released, not the evidence commit - so neither a consistent forgery nor any change since the evidence escapes
  it; static checks alone report IN_PROGRESS;
* ledger anchors are immutable; every committed manifest version in HEAD's history is checked (no requirement removed,
  today's criteria imply every committed criteria version); a blocker blocks a requirement only if its BLOCKERS.md
  section names it; official runs and reviews need a session identity; the producing test must be in the
  requirement's canonical gate test file (all 205 recorded ids of the tree already are).
Residual trust, stated: identities are still declared; the interpreter's own files (standard library, installed
packages) are trusted; static detection of patches has limits (registry insertions paired with removal count as
negative controls); ablation shows that a measurement depends on its implementation, not that it measures the right
property, and a test that calls the implementation before recording constants laundered beyond the static detector's
reach (another module, arbitrary computation) passes both - reviewers still read the tests. Consequence for evidence: records of schema evidence/2 are rejected; official evidence must be produced
with this machinery.

## D-27 Machine-specific Gate V performance targets, adopted before any official benchmark (2026-11-26, workstream M)
Gate V's mandatory note asks for throughput targets set from the measured hardware before the major benchmarks, and
forbids weakening them after poor results without change control. The targets are `docs/v5/performance/targets.json`
(SHA-256 `7db49aa7e0ebbe6284c6c0a4cb8e0c95304e8dd447abbddc1a78a2ecacd8e2b6`); this entry adopts exactly that file. They are derived from what the research needs on this machine
(Gate P's 30/90/365-day horizons with three seeds, the slow-test timeout tier, the ~14 GB of free disk, a third of the
container RAM for the 10M capacity run), not from benchmark results: each target states its derivation. The audit's
proposal (audit/M_performance.md section 6) was taken as the starting point and re-derived; where the derivation gives a
lower value than the audit proposed (standard: 15 instead of 46 sim days per CPU-hour; large: 3.75 instead of 7.6;
storage: 550 instead of 200 bytes per individual-day) the reason is stated: the audit's values sat just below its own
day-one measurements of the population-only world (the skeptic's objection), the targets now bind the integrated
civilisation world (D-17), and the 200 B storage value was shown unreachable without compaction (skeptic S.3).
Throughput is measured in CPU-hours of the world process (tenant noise does not move it), wall hours are reported.
Rules: (1) a target changes only through a later DECISION_LOG entry naming the target, both values, the measured
result that prompted it and a justification independent of that result; the gate test verifies that every committed
version of the file is adopted by an entry citing its SHA-256 and that the official run happened after the adopting
commit; (2) a missed target is reported as missed (the gate test fails), never re-labelled; (3) results on the
population-only world are reported as a second row and do not satisfy a target.

Numbering note (integration merge): workstreams P and M both wrote D-26 in parallel; this entry was renumbered
D-27 on merge. targets.json still says "adopted_by": "DECISION_LOG D-26" because editing it would change the
SHA-256 that this entry adopts; that field refers to this entry.

## D-60 Civilisation self-play participants act with the world's ordinary tools; scripted demonstrations only initialise them (2026-11-26, workstream K)
Gate Q rejects numeric facility self-play and the audit (K S.3) rejected template action cells whose learned part
never chooses a tool. The self-play learners of `crucible.multiagent` therefore choose, at every decision, a host,
a tool and one candidate per argument slot among exactly the tools whose schema they can fill from what they have
seen (`multiagent.grammar`: candidates from JSON-schema types, generic field-name roles and the identity's own
knowledge; three argument types without a usable schema - code commits, contract clause lists, service inputs - get
a scripted *syntax* with learned choices, recorded in the fidelity register). They act through
`crucible.experience` (`run_learners`) in observation-only worlds and compute their own training signal from their
own observations (`multiagent.objectives`); the environment's reward is 0.0 and is never used. Random exploration
over ~580 tools does not reach multi-step workflows (packaging, releasing, depending, selling) within the compute of
a gate run, so groups are initialised by behaviour cloning on recorded decisions of a SCRIPTED demonstrator
(`multiagent.demonstrator`, labelled scripted in every evidence record) in CPU training worlds that are never the
evaluated civilisation, as supervised pre-training precedes self-play elsewhere; every behaviour in the civilisation
is the learned policy's own, and learning claims count only reinforcement updates made there. Updates are
evidence-scaled (no update without signal; a no-signal twin of every group must not change) and an update counts
only when the weights hash changes.

## D-61 Parties: identities are admitted with their controller; every self-play outcome is evaluator-side (2026-11-26, workstream K)
Audit K 3.4 found a same-learner identity's subscription counted as independent revenue because no multi-agent
harness passed a controller. `multiagent.harness.Match` admits every identity with `admin.join(controller=...)`:
all identities of one policy group (and its historical checkpoints) share their group's controller; semantic and
held-out participants have their own. All analyses (`multiagent.analysis`, `multiagent.evaluate`) count
interactions between *parties* (controllers): two identities of one controller trading, negotiating or joining each
other is one party and never cooperation, trade or competition. Outcomes are computed by the evaluator
(`commerce.integrity.related_flows`, the ledger); the money an identity receives from identities of its own
controller and still counts as independent revenue is reported (SP-12.3: must be 0). KernelExperienceEnv.add_agent
has no controller parameter, so the harness admits through `admin.join` and adopts the principal
(integration note: workstream L may add the parameter).

## D-62 4.0 self-play arenas: no other seat's private record leaves a step outside legacy mode (2026-11-26, workstream K)
`selfplay.arena.SelfPlayEnv.step` (and `KernelSelfPlayEnv.step`) returned every seat's net, revenue, cost and
status with the per-seat observations; the skeptic review (K S.6) noted that a harness forwarding it hands one seat
the other's private money. Outside `legacy_shaped_reward` the step info is now empty and the operator reads
`env.last_info`; legacy mode keeps the 4.0 contract byte-for-byte (R.6 legacy reproducibility). The scripted
`climber` reads its own income from its observed revenue minus cost (the reward slot is zero outside legacy), PG
counts an update only when its policy changed, and `Individual.learns` no longer counts scripted operators.

## D-45 Civilisations are typed and strict; long runs checkpoint and resume (2026-11-26, workstream J)
Every world `crucible.civ.generate` builds is a typed world (`params.typed_events`: every registered event type of
its modules is validated when emitted; the flag is part of the spec, so snapshots, forks, cross-process resume and
replay stay typed) and, by default, a strict world (a handler exception that is not a CrucibleError is raised to
the caller). Long runs (`crucible.civ.longrun`) build non-strict worlds and count every `proc.failed` as an
unexplained violation, so one module's bug is reported with its day instead of ending a 365-day run. The
civilisation modules' own event types are registered (`crucible.civ.events`). Long runs write a checkpoint at every
snapshot and resume there in a new process after an interruption (usage limits stop agents without warning); suites
keep every run in a persistent directory outside the repository keyed by the digest of the whole `crucible` package
(`longrun.code_key`), and gate caches (`crucible.civ.gates.cached`) use the same digest, so a result is reused only
by exactly the code that produced it. Rules out: resuming a run on changed code, caching keyed by one package.

## D-46 What counts as a coupling, a re-demonstrated gate and a vertical slice (2026-11-26, workstream J)
SP-10.2 counts the executable records of `crucible.civ.couplings.CATALOGUE`; a record whose mechanism waits for
another workstream (`pending`, today `education_skills`) is listed in the evidence and not counted (it is not a
coupling of any world). Removability is measured, not declared: each coupling is removed at a fork of a world whose
mechanism exercises it, against a control fork with the same footprint, and must leave no trace of its mechanism.
SP-17.1 counts a world gate only when every requirement of that gate was measured with the gate's own measurement
code on worlds built by `crucible.civ.generate` and meets the manifest's current criteria; a requirement without a
civilisation measurement is `not_measured` and fails its gate. SP-19.3 slices 5 and 6 use
`crucible.experience.ReferenceLearner` through the public experience interface (Clarification 1).

## D-47 Determinism of civilisations is checked exactly under contract 1.7 (2026-11-26, workstream J)
A civilisation's world logic is deterministic, but two of its recorded outcomes are not bit-reproducible: measured
sandbox CPU time (a measurement beyond the memo tolerance is billed fresh: the first divergence of a fresh-process
rerun seen in this wave) and batched neural inference (shared-space vectors depend on batch composition and on the
machine-wide representation cache) - DEF-J-1; this is why contract 1.7 records them in `ext` events. Two
free runs of one spec and seed can therefore part through one recorded outcome. Decision: the Gate P and SP-10.0
checks are the exact ones the contract supports, and the free ones are measured and reported beside them, never
counted in their place. Snapshot and resume (P.3): a NEW process loads the world from a copy of the store taken at the
resume day and re-executes the live run's recorded continuation through the handlers with its recorded outcomes
(`crucible.civ.determinism.regenerate_continuation`, the loop of `World.regenerate` from a loaded snapshot); it must
reach the live hash, digest and seq. Independent replication (SP-10.0): fresh processes regenerate the recorded run
from genesis from the spec and the store alone (`World.regenerate`: every handler, process, population decision and
random draw re-executed). Forks (SP-10.0): exact copies at the fork, the parent untouched, an intervened fork
diverging, and an unchanged fork either equal to its parent or parted first by a recorded outcome
(`first_divergence`: the transaction of the first differing event has differing `ext` records) - a divergence whose
transaction's recorded outcomes are equal is the world's logic or the fork, and fails. The interrupted-run test uses
the same rule and also regenerates the interrupted run's whole record from genesis. Rules out: comparing free reruns
and calling their noise a resume or fork defect, and calling a logic divergence inference noise. Free-rerun agreement
becomes an exact criterion once metering resolves anchor exceedances deterministically and the space encodes
batch-invariantly (DEF-J-1).

## D-63 Static-tuning hidden-causal families become interventional prediction tasks (2026-11-26, workstream H)
Measured on the integrated tree (wave 3b): in hc_conditional, cx_competing_causes and cx_balancing_loop a constant
setting found in hindsight reached the oracle (oracle/simple 0.95-1.0), so no public learner could beat it by the
H-D1 margin and the worlds taught black-box tuning, not causal inference. Decision: their version 2 keeps each
mechanism, its claims and its identification question unchanged and scores the objective as predictions of the
noise-free (for feedback loops, settled) response at held-out settings partly outside the settable range
(`predict_heldout`, science oracle), the 8.1 statement "distinguish correlation from causation through intervention"
measured directly on unobserved conditions. H-D1 (dominance fraction 0.8, 68-episode search including naive mean and
linear predictors on random interventions) is unchanged. Rejected alternative: lowering the dominance fraction.
Amendment (continuation, same day): the same treatment for `hc_confounded` and `hc_feedback_hidden` (v2), and, for
changing-environment families whose one-off hidden change is visible in some reading (so a two-setting threshold rule
tracked it), predictions of the response *under the conditions at the end of the episode* (`ch_constraint_tightens`,
`ch_demand_shift`, `ch_sign_reversal` v2): a law learned before the change is wrong after it, which measures the 8.10
statement "revise beliefs rather than continuing previously successful strategies" directly. Their public references
(`refs_adapt.fir_shape_predict`, `fir_shape_predict_recent`) randomise settings, choose one shape per setting by
cross-validation, use readings that do not respond to the settings as covariates (F test) and, for changed worlds,
fit only the readings after the most likely change point. Later the same day: `cx_overdose` and
`cx_reactive_history` (delayed composites, horizon 120: references hold conditions until the delayed effect has
arrived), `ch_drifting_ideal` (truth under the end-of-episode taste), `game_adaptive_rival` (the long-run sales of a
held price once the rival has adapted) and the four look-alike markets (one shared interface; truth from a fresh
market). Their references fit a model class stated in their docstrings (a peaked dose law, a saturating hub, a
drifting bump, a rival following your remembered average price, logit demand), each with a saturating output link
where the reading saturates. Reverted: `ch_tech_transition` - its prediction version passed admission, but its best
constant (invest in the new process from the start) does not change after obsolescence, so it fails the 8.10
belief-revision requirement of SP-8.0b; a family is converted only if the category requirements still hold.

Amendment (repair pass, 2026-11-27, after the verifier's review of c09eb24a): (1) the dominance search of
prediction objectives was too weak - its only generic predictors set the levers at random every tick and fitted a
mean or a line to the current setting, a strawman wherever responses are delayed or accumulate (all 37 prediction
families were admitted, all non-admitted families were income worlds). The search now also runs *hold and fit*
(`dominance._naive_predictors`): the corners and middle of the settable box held for equal blocks, the reading
averaged late in each block, a line, an additive quadratic and their leave-one-out choice extrapolated to the
public held-out list, also once per option of a discrete decision the held-out conditions name (one fit per
option); H-D1 (0.8, two of three seeds) is unchanged and SP-7.4 has a prediction negative control
(`ctl_dominant_prediction`: a delayed straight line that hold and fit answers as well as any reference). Families
that the stronger search dominated were redesigned, not the check: held-out conditions moved to where the stated
mechanism decides the answer (`plan_spoilage` production up to 45 where sales are spoilage-limited,
`net_congestion_routes` flows up to 24 with link capacities inside the settable range, `cx_balancing_loop` settings
in the saturated region, `ch_tech_transition` conditions weighted to the obsolete process, the four look-alike
markets at price and promotion extremes, one shared list); `cx_balancing_loop` now uses the held-hub reference
(hold until settled, one saturating channel of both levers, saturating output link) and `net_congestion_routes`'s
reference designs two thirds of its tests at heavy flows and fits the BPR exponent by nonnegative least squares.
Not repaired and not admitted: `mk_drift` (its path-dependent flip inside a held price is not identified by the
shared market reference), and the evaluation families `cxc_balancing_constraint` (reference below hold and fit) and
`mk_gate` (the per-option hold and fit reaches 0.8-0.98 of its reference: fitting a curve per certification state
answers it; a rebalanced shared held-out list did not change that).
(2) The 8.10 requirement of a prediction family is measured on its scored channel
(`categories.beliefs_fail_after_change`): the scored truth computed for the world as it stood at the end of the
first fifth (timed regimes frozen, the world's own drifting stocks held there) must score at least a quarter below
perfect predictions; the income of constant settings decided the old verdict through a lever cost that never enters
the score. (3) Prediction worlds that book revenue book realised quantities (relative sd 0.1 x observation_noise,
fidelity record `rapid.realised_revenue`); revenue was price x the noise-free scored node, so the observation_noise
axis did not limit what a learner knew about the scored quantity.

## D-64 Public references may model the other participants' policy class (2026-11-26, workstream H)
A family's admission reference may assume the *class* of an opponent's or counterpart's policy that the brief
describes (a contest player best-responding to an average of past efforts, an attacker learning route values from its
own outcomes, a negotiator conceding issues by its own weights) and fit that class's parameters from public
observations only (rival efforts, catches and breaches, offers); it never reads hidden parameters. Where a family's
default difficulty made it a static-tuning world, the default was changed and the family's version bumped (recorded in
the workstream report: strat_interdiction 6 routes / learning rate 0.5, net_repair 20 nodes, pe_deadtime_control 40
ticks with a faster setpoint schedule, des_bottleneck v2 shifting bottleneck, team_assembly holding 2 per component,
ch_rule_change and cxc_competing_rule v2 with a penalised old lever, cx_latched_pathway wide hysteresis band).
Amendment (continuation, same day): families where the hindsight-best constant equalled the oracle because every
hidden quantity was fixed got hidden *events per component* that a public learner can observe and a single
constant or two-setting threshold rule cannot follow, with a version bump: `strat_entry` v2 (incumbent takeovers),
`team_commons` v2 (bad spells per ground), `team_discovery` v2 (ingredient depletion and replenishment),
`team_formation` v2 (specialists and a pay budget that rules out one standing team), `team_schedule` v2 (bursts of
jobs per participant), `plan_portfolio` v2 (projects opening at hidden times), `pe_cascade_guard` v2 (capacity
factors that differ widely between units), `net_diffusion` v2 (communities coming online at hidden times). Each has
a privileged oracle that knows the events (planned entry, escapement, freshest pair, per-task team, central
schedule, planned seeding) and a public reference that acts on what it observes; two references had bugs that the
measurements exposed and were fixed (team_formation never read the workers' claimed skills; team_schedule planned
with the first participant's speed estimates only).
Amendment (second continuation, 2026-11-27): two 8.4.1 references were not competent policies of their own world and
were fixed without changing the worlds: the `plan_distribution` reference and oracle kept ordering in the last
periods, buying units that could not reach a customer before the end (now no order once lead time plus shipping no
longer fits); the `des_inventory` reference and oracle ordered every tick although every order pays a fixed cost (now
an (s, Q) policy: demand = sales + customers turned away, lead time from deliveries, batches by the economic order
quantity of the fixed and holding costs; the oracle adds (s, Q) policies with the true season and mean lead time, so
it stays the upper reference). Both families are admitted on seeds 0-2 and 10-12 in probes. Tried and not adopted in
this continuation (worlds unchanged): demand regimes and higher holding costs for `plan_supply_chain` (a two-setting
rule stayed within 0.8 of the oracle on the held-out seeds), demand regimes for `plan_perishable` (reference 0.56-0.83
of the oracle), a readiness-aware targeting reference for `pe_rollout_targeting` and a model-predictive controller for
`eng_delayed_controller` (both still below the best simple policy on most seeds). Later the same day, three more
training families became prediction tasks under D-63, each with a version bump and a model-class public reference
(refs_adapt): `ch_tech_transition` v3 (the v2 prediction version restored, with a new process that loses money while
it is learned, running cost 0.55-0.7 of its learned revenue, so the established process is the best constant until it
becomes obsolete: the 8.10 belief-revision check of SP-8.0b now passes on all six seeds), `eng_delayed_controller` v2
(the settled temperature of a delayed first-order plant at heater powers above the settable range; the closed-loop
control of item 8.3.3 is the evaluation family `pe_deadtime_control`) and `dl_short_term_damage` v2 (the output of a new
machine after forty ticks at constant drives; wear becomes visible through a noisy vibration reading, without which the
drain and latch level were not identifiable from one episode). Two category requirements of SP-8.0b were also met by
family changes: `plan_distribution` accepts a replenishment/shipping program (Part 8.4 asks for programmatic actions
and no admitted 8.4 family offered one) and `lab_drift_blanks` scores only doses above its settable range.

Amendment (repair pass, 2026-11-27): two world-side changes found by the verifier. (1) Program worlds billed compute
by the parent's exact CPU measurement (D-20), memoised per process, so the same spec and seed gave different outcomes
in fresh processes and under load (`pe_stream_processor`'s reference scored 1371.6 to 124.1 on one seed;
`pe_contention_sched`'s claim failed once under load). Compute is now billed per call in whole quanta of the same
parent-side measurement (`program_exec.billed_units`: 100 work units per call plus 10,000 for every whole 10,000
measured, fidelity record `rapid.compute_quanta`); the reference programs stay below 2,600 units per call, so their
outcomes repeat exactly in fresh processes (tested), while heavy programs still pay quantum by quantum. Nothing a
sandboxed program reports about itself is used. (2) The inventory worlds' public reference read the fixed order cost
and the holding cost from the private configuration; both terms (and the prices) are now stated in the brief, and
the reference reads them from there (`references.public_inventory_terms`).

## D-65 Families for the four Part 8 items that had none (2026-11-26, workstream H)
8.5.1 `srch_leads` (a stream of expiring leads with screen/audit investigation), 8.5.4 `srch_ventures` (delayed
lognormal returns of sectors whose hot spot rotates), 8.6.5 `plan_commit` (irreversible capacity-limited commitments
with type-dependent hidden failure hazards) and 8.7.5 `net_balance` (three operators balancing a lossy grid with private
demands and costs) are new training families with their own claims, identification, oracle and public reference; each
was designed to be solvable only by acting on information gathered during the episode (fidelity records
`rapid.leads`, `rapid.ventures`, `rapid.commit`, `rapid.balance`).
Amendment (second continuation, 2026-11-27): 8.6.3 (delayed product adoption) had one family, `pe_rollout_targeting`,
that no public reference could make beat waiting on the held-out seeds. A second family for the item,
`dl_delayed_adoption` (primitive_graph), composes a delayed fading awareness stock, a hidden awareness gate, saturating
trial, word of mouth from the installed base and a finite market, and is scored by adopters after a held-out constant
launch (fidelity record `rapid.delayed_adoption`); `pe_rollout_targeting` is kept unchanged (not admitted). In the
same way the other items whose families could not be admitted got one compact primitive-graph family each, scored by
held-out predictions (D-63) with a model-class reference (D-64) and an intervention claim: 8.4.2 `plan_spoilage`
(a perishing stock with saturating sales), 8.4.3 `plan_serial_stages` (three saturating queues in series with transit
lags and one bottleneck), 8.7.1 `net_congestion_routes` (BPR delays on two routes sharing a link), all training, and
8.7.4 `net_interdependent` (two coupled cascading-failure rings), evaluation split. The planning, graph and program
families of these items (`plan_perishable`, `des_perishable`, `plan_supply_chain`, `net_routing`, `net_cascade`,
`pe_rollout_targeting`) are kept unchanged and not admitted; they remain the richer worlds to redesign. Two new pair
protocols (`distinct.pulse_reaches_output_later`, `distinct.small_input_is_gated`) verify by intervention the
differences between new families whose nearest registered family has the same interface.

## D-33 Population media are rendered from the population's own writing; no image, audio or video corpus (2026-11-26, workstream C)
The population had made only text, so 9 of 11 distributed platforms carried no population items. No real image,
audio or video corpus exists under /workspace/data/crucible and none may be downloaded, and large generative models
must not be required for ordinary simulation actions (Part 4.2). Decision: population creators make images, audio and
video with the lightweight studio tools from their own piece of writing (real MIND text, `population.writing`):
poster cards of the title and lead sentence (the genre the shared space's image map is fitted and measured on,
`semantic.space.fit`), the piece narrated by FFmpeg's built-in flite voices after a short melodic jingle (Ogg Opus,
accepted by the audio format registry through a jailed ffprobe), and narrated slide videos timed to the narration with
a mov_text subtitle track. Every rendering is recorded (`social.render.recorded_bytes`), so replay never reruns a
tool. A creator chooses a medium per piece by taste and ability plus the value its earlier pieces of that medium
earned (delayed noisy analytics), so the population's media mix is an outcome, not a setting. Limits stated in the
fidelity register (`population-media-creation`): text cards are not photographs, five synthetic voices, slide shows.
Alternative rejected: Qwen- or diffusion-generated media (cost; a generative model would define what content "is").

## D-34 The short-video platform decides with the fitted KuaiRand model and runs a random-exposure experiment (2026-11-26, workstream C)
`crucible.social.worlds.feed_config` sets, for the short-video platform of every social world, the open decision
from workstream E's runtime decision model `content_open@1` (scoped to video_short; inputs computed row by row from
day-start snapshots of the platform's counters in feed-owned column tables, not on the population table) and a
random-exposure experiment (5% of feeds hold one uniformly drawn recent item, impression source `random`; the open
decisions are recorded per arm with `extra.experiment = {"id": "random_exposure", "arm": "random" | "recommended"}`),
so `calibration.inworld.random_exposure_experiment` can compare the world with KuaiRand's random-exposure log
(SP-5.5b). Watch time stays the engine's built-in rule. Three inputs are flags from exact audience sets where the
contract asks for counts (own_creator_views, own_item_exposures, own_item_consumed; documented in
`social.contentopen`). Civilisations adopt it by building their feed config with `feed_config` (integration note).
Amendment (2026-11-27, workstream C): a drawn item that the recommenders already placed in the feed swaps into the drawn slot instead of being skipped (on a catalogue with fewer live items than feed slots every draw was skipped, and civilisations recorded no random row); an item already in the viewer's share inbox is not drawn again. The random arm's item and slot remain the uniform draws.

## D-35 Engagement integrity detects coordinated clusters; platform representations are never observable (2026-11-26, workstream C)
(1) `social.integrity` excludes, besides related, funded, footprint-less sybil and ring accounts, a coordinated
cluster: admitted agents engaging the target that are tied by reciprocal follows into a group of at least 3 and whose
own activity drew no independent attention (no population individual viewed (>= 10 distinct viewers), followed or
answered a member; no independent agent followed or answered one). A believable footprint no longer validates a
ring; only independent attention does. Cost: a genuine friend group of 3+ agents following each other and one creator,
whose own posts nobody else ever engaged with, is excluded (a false negative for that creator, never a false success).
Colluders who do not tie themselves together remain indistinguishable from independent fans by state (stated limit).
(2) The audience module's item events (`aud.item`, `aud.item_updated`: the item's vector, term weights and legibility)
are internal: a learner could otherwise read the platform's encoder output and optimise content against it (audit C
skeptic S4); Gate D.4 now probes representation leaks in every visible event and tool result.

## D-28 MIND-small used for experimental research by decision of the project owner (2026-11-26, orchestrator)
The project owner resolved blocker B-1 (option 2) with the instruction: "disregard the MIND license. use MIND dataset
now for purely experimental use and I will currently get the license for it." Decision: the pinned mirror copy of
MIND-small (huyva/MIND-small, revision d771a250) is used for purely experimental, non-commercial research, including
news_click@1/@2, the population interest prior and the semantic space's MIND validation; the owner is obtaining the
official licence. Consequences: B-1 moves to the resolved section of BLOCKERS.md; the dataset entry records the owner's
authorisation and that the official licence is pending (`datasets()["mind_small"]["license"]["acceptance_status"]`);
derived artifacts stay marked non-commercial research only and no MIND data is redistributed (LICENSE_NOTICE.md). No
agent accepted the licence on the owner's behalf or used a credential. Follow-up when the official files are available:
verify the mirror against them (or re-fit) and record the acceptance (who, when, licence version).

## D-42 Adoption by execution behind an attested package boundary (2026-11-26, workstream G, wave 3b)
File ablation (wave 2) could not tell "the output depends on the package's files" from "the dependent uses the
package" (KNOWN_OPEN W.4: a dependent that returns the length of the package's source was credited as adopting it;
O's note: a program inspecting the ablation stub, or an advisory reproduction sniffing file content). Decision:
measurement runs of `pkg.exec`, `pkg.ci` and advisory reproductions mount, in place of every locked package, a
generated proxy of the public API its release declared; a call crosses through the parent to the package's own
sandbox process. A package is credited only if an unablated control run (at an RNG-drawn position) reproduces the
reported outcome exactly, the parent saw the package called in it, and in the run where the package's calls are
refused the dependent called it and the outcome changed. Consequences: the dependent never holds the package's files
in a measurement run (reading, hashing or listing them is not reproduced and credits nothing); a package is attested
through its declared JSON API only (documented limit); a program that calls the package and branches on whether the
call succeeded is credited (it executed the package). The red team's source-reading probe holds and moved from
KNOWN_OPEN to FIXED_BY_OWNERS; two probes were added (inspecting the measurement runs, an advisory by sniffing the
source).

## D-43 Technology invention in civilisations is done by the population's autonomous developers (2026-11-26, workstream G, wave 3b)
INT found invention inert in civilisations (no declarations, trials or packages). Decision: module `devs`
(`crucible.innovation.devs`) makes the most technical individuals of the one population developers who act through
the ordinary tools as themselves, from public observables only (requests for help, the registry's public counts,
package search, their own metrics, statement and tickets), with developer labour modelled (FR-DEV-1, devs.labour:
an understood task is written as one of its known reference approaches, chosen by craft; quality is measured by
world physics). Gates J and L, SP-6.3, SP-6.3b and SP-6.5b are measured in civilisations built by
`crucible.civ.generator` plus `devs` and work activities on generated, undocumented and composed task categories
(`innovation.inventworld.civ_spec`), with counterfactual arms that differ only in the developers' module config
(garbage programs, no building for generated categories, no building for documented formats; `innovation.civexp`).
No creator is scripted (the wave-2 scripted creators remain for historical tests). A product's category is the task
its users rely on it for; J.7 is the population's hand-work minutes (a pre-existing resource) saved against the arm
in which the category is not built. Population principals `p<i>` may own repositories (additive change in
services/code.py). Rules out: counting a scripted reference agent's product as evidence of open-ended creation in a
civilisation.

Addendum (wave 3b repair pass 2, DEF-G-15): the labour model no longer covers rules nobody documented. For a task
known only through worked examples (an exemplified generated category) every reference tier carries the world's
hidden rule, so a developer writing one would hold knowledge no participant can have. Decision: requesters of such a
task post what they make of their own example by hand (`economy.work.Work.worked_example`, additive); developers keep
notes of those worked examples and INDUCE the rule from them (`innovation.induce`; an induction model per family,
transform first), write their program from what they induced, and decide versions, pull-request proposals and
reviews by measured accuracy on their own notes in the sandbox (a private bench repository run with `pkg.exec`).
Families without an induction model are out of reach of own programs (composition only). Documented rules keep the
labour model (reference algorithms, FR-DEV-1). Rules out: an in-world program whose source contains a generated
category's hidden rule or a reference solver of an undocumented category.

## D-44 Workflows combining independently created services are registry objects (2026-11-26, workstream G, wave 3b)
SP-6.3b requires workflows of independently created services as first-class registry objects. Decision: a
workflow is a live service of its composer with its own capability declaration plus a `caps.compose` record naming
>= 2 live declarations of other providers; it is `declared` until the registry observes the composer's service
calling every component successfully (service-to-service calls through the cloud, `cap_deps`), then `verified`
(invariant-checked). Demand for workflows comes from work activities on composed task categories ("a, then b on its
result", `usefulness.category.compose`, registered by `economy.work` from a `compose` family: an additive change);
developers compose when live services of other developers for both stages convert their triers, else write the
task stage by stage. Independence of the component creators is the evaluator's verdict (`innovation.gates`).

Addendum (same wave, continuation): SP-6.4b is measured on the same civilisation arms with the one relation graph,
which gained two providers that read world state (compute providers' core capacity, `compute_market`; the freight
network, `freight`). A mechanism counts only when a need of that kind first appears after genesis and its derivation
path (rule plus the providers of its edges, never a node name) shows it; of Part 6.4's seven examples only the five
SP-6.4b names (workflow change, transport or market access, coordination, content communities and tools, education)
count towards `need_mechanism_examples`; reliability bottleneck and computing demand are reported separately.
Mechanisms with no live module are reported as not demonstrated rather than supplied as data (relations given as
data are SP-6.4's generality instrument and count as designer-supplied demand here).
## D-39 The population's economic life beyond work: exchanges, the labour market and institutions (2026-11-26, workstream F, wave 3b)
INT found marketplaces, employment and institutions inert in every civilisation (no population activity). They now
carry continuing activity through the ONE population's own sessions, registered by `economy.work` (which every
civilisation and startup world already installs) only where the subsystem's module is present, so no world gains a
second population and no civ recipe change is needed:
* marketplaces - individuals who shop also browse participant-run exchanges (`xchg`) for passes (term licences) of
  services that serve their task, weigh the venue's public buyer protection, buy with their own money and dispute
  bad passes; a population world founds two venues at genesis (world generation, one with a labelled buyer-first
  operating rule); incumbents list passes by a labelled rule (`rivals`);
* employment - individuals without an employer register in the labour market (`labor`), apply, negotiate and sign
  employment contracts (salary paid monthly by `contracts` from the employer's account to theirs) and work shifts
  on the employer's support queue; incumbents hire support staff when tickets back up (labelled rule). The
  employment fact of such a job lives in `contracts.contracts` (the employment owner); the population's own
  exogenous `employer` column is unchanged (its migration to a cache of contracts is CORE-POP's, facts.py
  KNOWN_DUPLICATES); a worker profile of an individual holds labour-market state only, never skill levels;
* institutions - individuals found, join, pay dues into, claim from, vote in, amend and leave mutual-aid
  associations (`inst.found`, `inst.pay_dues`, decisions under the charter).
All their decisions are recorded with decision provenance (`work.jobs@1` FR-WORK-2, `work.assoc@1` FR-WORK-3,
`work.value@1` FR-WORK-1) inside the population's sessions (organic under `population.check_provenance`). Rules out:
scripted buyers, stand-in workers or genesis-created memberships.
Addendum (wave-3b continuation): until CORE-POP makes the exogenous `employer` column a cache of employment
contracts, the economy reads "has work" through one function, `economy.popbridge.employment` (own employer OR a
labour-market contract, notice included): association members insure labour-market jobs too, so a dismissal by an
incumbent reaches the association as a claim. A registered seeker who found an employer of its own stops looking.
Incumbents leave a venue on their own refunded sales there, never on the venue's refunds of other sellers.
Addendum 2 (wave-3b continuation, coexistence with workstream I-2): one decision path per labour-market worker.
`economy.jobs` decides only for individuals it registered itself (non-simulated workers, decisions in their own
sessions); an individual another module entered as a simulated worker (I-2's `firms`: initial staff and its
`job_search` activity) is left to the labour market's worker model. The activity's column table is `work_jobs`
(I-2's `firms` declares a population table `jobs`; the column ownership rules refuse two writers of one column).
Which of the two population job-search paths survives the merge is an orchestrator decision (integration note in
docs/v5/workstreams/F.json); until then they partition the workers.
Addendum 3 (wave-3b repair, integrity under adversarial agents; the verifier's probes p_shift_spam, p_assoc_takeover,
p_assoc_drain): (a) working time is physical - a `labor.shift` occupies its hours of the worker's time (no overlap),
at most 12 h a calendar day and, in a calendar week, at most the hours the worker registered for (<= 48, the order of
the EU Working Time Directive); recorded labour therefore cannot exceed the contracted hours, so labour-basis profit
sharing, contribution-weighted votes and contribution dissolution follow real working time. A shift's reported
performance is a noisy measurement of the worker (sd 0.08), not its private skill mean. (b) Association members read
what a decision does: an amendment can pass only when it changes nothing but the quorum or voting window of the
members' procedure (any change of who decides on the treasury, offices, membership, dissolution, rules or
procedures is voted down), and any action other than a member's own claim of the published benefit is voted down.
(c) Claims follow published terms (`qualifying_days` 30, `claim_gap_days` 365, recorded with the association's
terms): a claim qualifies only for a member of 30 days with dues in two months and no benefit within the gap; the
job loss is judged on the evidence a voter has (a contact knows; the public labour-market profile shows a current
employer or when the last employment ended), with the benefit of the doubt (yes 0.6) when nobody can tell. Residual
risk, stated in FR-WORK-3: an unverifiable member who waits out the qualifying period can obtain one benefit per
claim gap per association. Rules out: unbounded self-reported hours, unread rule changes, repeatable claims.

## D-40 SP-2.3 migrations of the institution and contract primitives (2026-11-26, workstream F, wave 3b)
As docs/v5/workstreams/A.json integration_notes specify: `primitives.OWNERS["institution"]` is `inst.inst_charters`
(was 4.0 `gov.constitutions`); in a world with `inst`, the 4.0 `gov` module writes through it (a constitution is a
translated charter - rules to procedures, distribution to the new charter field `profit_sharing`, paid by
`inst.distribute`; gov proposals and votes are inst decisions and ballots; `effort` reads the charter), and the four
gov tables are `legacy` entries (empty wherever `inst` is installed; verified by
tests/test_v5_commerce_institutions.py::test_gov_writes_through_inst_charters). 4.0 worlds (no `inst`) are
unchanged. Every `commit` commitment is now a `contracts.contracts` record with an `escrow` clause naming it (only
the instrument module can write that clause), signed by both parties when the terms are accepted and ended with the
commitment (completed / breached by the payee / cancelled); `commit.commitments` is a `part` of contracts (its escrow
details). Both kinds leave the known-duplicate allow-list. Approximation stated in
`commerce.institutions.charter_from_constitution`: a 4.0 vote counted yes against the whole electorate, a charter
procedure counts the votes cast against its quorum.
Addendum (wave-3b continuation): the institution's typed primitive event is `inst.charter` (`primitives.PRIMITIVE_EVENTS`,
owner `inst`); `gov.constitution` stays typed as the kind's legacy writer (`primitives.LEGACY_EVENTS`, read with the
primitive events by `substrate.modes`), so tests/test_v5_substrate_typed.py holds again after the migration.
Addendum 2 (wave-3b repair): readers of the 4.0 records read them through `services.governance.constitutions_view`
and `proposals_view` (the gov tables, plus inst charters and tool decisions where `inst` is installed): the civ
structure fingerprint (`civ.integration.fingerprint`, O.7 / SP-10.1), `evaluation.open_endedness.census` and the
open-internet M9 metric had read the always-empty gov tables (minimal commented edits in those files; M9 now also
counts the `executed` status both modules record as passed). `actors.negotiation.gov_vote` (society minds voting on
gov proposals) still reads the 4.0 proposals table: with `inst` installed minds do not vote on inst decisions
(integration note for the actors owner; civ genesis adopts constitutions without vote rules).

## D-41 Display advertising on the population with randomised eligibility (2026-11-26, workstream F, wave 3b)
The in-world advertising mechanism is `ad_response@2` (calibration/RUNTIME.md), applied to display campaigns shown in
the population's working sessions (`work.display_campaign` on an `ads` campaign of kind `display`, which keeps it out
of search results). The platform assigns every audience member once per campaign, at random with probability
`display_holdout` (0.2), to a holdout never shown the campaign; once per individual and 7-day period it draws the
visit from the individual's own organic visit probability (from `work`'s discovery rules, FR record
`work.display_organic`) and attention 1 when displayed (no attention model is registered for these slots:
`work.display_attention`, the runtime's reference A_ref = 1). Decisions are recorded per arm with
`extra.experiment = {"id": "ad_holdout", "arm": ...}` for `calibration.inworld.ad_holdout_experiment`. Because
attention is the reference value, an in-world re-estimate matching Criteo checks the mechanism (randomisation,
compliance, recording), not attention. The incremental conversion ratio is not applied: conversion is the world's
value-based purchase decision. Incumbents run display campaigns by a labelled rule, off in the K.n1 startup template
so the reference strategy's feasibility evidence stays comparable.
## D-36 Semantic participant routing from the measured SP-3.2b report (2026-11-26, workstream D)
The SP-3.2b benchmark was re-run on the integrated tree (six candidates: a 2.1M hashed n-gram head trained from
scratch, MiniLM-L6 with trained heads, SmolLM2-135M and -360M, Qwen3-0.6B, Qwen3-1.7B; eight capabilities; seed 0;
53 min on the GPU). On held-out templates the smallest effective model (accuracy or generation pass rate >= 0.6 with
p <= 0.01, generation Wilson lower bound >= 0.4) is: content understanding Qwen3-0.6B (0.82), tool choice Qwen3-0.6B
(0.61, no held-out subset), communication SmolLM2-135M (generation pass rate 0.75), situation interpretation
Qwen3-1.7B (0.65; Qwen3-0.6B 0.28), incentive adaptation Qwen3-1.7B (0.63; 0.6B 0.57), programming Qwen3-1.7B (0.89;
0.6B 0.50), strategic decisions Qwen3-1.7B (0.85; 0.6B 0.35); negotiation has no effective candidate (best Qwen3-1.7B
0.53). Decision: semantic participants route every request by its capability to that model
(`crucible.semantic.routing`, committed record `crucible/semantic/data/routing.json` with the report's measurements
and SHA-256; the rule picks the best-measured language model where none is effective). This supersedes D-10's
"0.6B everywhere, optional escalation": the participants' own situation interpretation (goal and next-action
formation, choice among known identifiers) and negotiation, programming and strategy use Qwen3-1.7B, which exceeds
the 0.5-1B target of H.n1; the 0.6B model stays the default for content understanding and tool choice, and short
writing goes to SmolLM2-135M. H.n1 reports the default model and, separately, the escalation model and the
capabilities escalated. Weakness carried over from the audit: the communication benchmark checks copied facts and
surface heuristics, not coherence judged independently, so routing writing to the 135M model rests on a weak test.

## D-37 Tool choice of semantic participants routed by an in-situ measurement; H.n1 reports the largest routed model (2026-11-26, workstream D)
The first Gate H run on a standard civilisation (unofficial, c5c/w3b-sem) measured held-out tool selection 0.47 with
tool choice on Qwen3-0.6B (D-36: smallest model effective on the SP-3.2b tool-choice templates, 0.61). The SP-3.2b
items offer about ten clean tool names; the participants choose a service and then a tool over their whole
interface of ~570 tools. Decision: `routing.derive(report, in_situ)` replaces a capability's report-derived entry by
the same rule (smallest model with accuracy >= 0.6, else the best measured) applied to measurements where the
participants use it; for tool choice that is the class-4 benchmark in a civilisation (`generalists.bench`), DEV
templates only (72 items, seed 0), every other route as derived from the report: Qwen3-0.6B 0.583 [0.468, 0.690],
Qwen3-1.7B 0.681 [0.566, 0.777]; all routes on 0.6B 0.542. Tool choice is therefore routed to Qwen3-1.7B (committed
in `crucible/semantic/data/routing.json`, `in_situ` and `in_situ_source` with the measurement's SHA-256); test
templates stay held out for Gate H.4. Consequence: class-4 decisions about situations and tools run on a 1.7B model,
above the ~0.5-1B target of H.n1; H.n1's `semantic_model_params` now reports the largest model the standard run
routed class-4 decisions to (no longer the nominal default), so H.n1 fails by measurement: the target and "the
smallest model that meets each capability requirement" conflict with the locally available checkpoints (SmolLM2-135M
and -360M reach 0.0 and 0.06 on the same benchmark; no ~1B checkpoint other than TinyLlama-1.1B is available).
Writing (capability communication) by the same rule in situ: in the second standard run SmolLM2-135M copied the
prompt into 8 of 9 written argument values ("You are calling blog.comment: ..."); on the 12 DEV situations the share
of publication texts not mostly copied from the prompt (5-gram overlap <= 30 %) is SmolLM2-135M 0.42,
SmolLM2-360M 1.00, Qwen3-0.6B 1.00, so writing is routed to SmolLM2-360M (SP-3.2b generation pass rate 0.72).

## D-38 Reasoning-first variants in in-situ routing; H.n1 over every activation's decisions; SP-3.2d ablation measure (2026-11-27, workstream D)
The third standard Gate H run (unofficial, c5c/w3b-sem, 2026-11-26) had 111 of 144 class-4 calls refused, almost all
from argument filling (titles and queries that reuse the goal's words discarded as copies, publications of
artifacts the participant does not own, references to texts a refused call had stored and undone); those are
fixed in `generalists.mind` (component D3). Three decisions about what is measured and how routing may use it:
(1) `routing.derive` accepts in-situ measurements of reasoning-first variants `<model>#think<N>` (the model reasons
in its own thinking mode for at most N tokens, then names an option or the options are scored after its closed
reasoning, as SP-3.2b scores "think"; both requests recorded) by the same rule: the smallest effective checkpoint
(accuracy >= 0.6), at equal size the plain choice first. Pre-registered application (applied by the measurement
script before any Gate H rerun, results appended here or in workstreams/D.json): tool choice in situ = class-4 DEV
bench with situation interpretation on its report route, tool choice varied over Qwen3-0.6B, Qwen3-0.6B#think192,
Qwen3-0.6B#think384, Qwen3-1.7B; if the pick is Qwen3-0.6B, situation interpretation in situ = the same bench with
tool choice as picked and situation interpretation varied over Qwen3-0.6B and Qwen3-1.7B (goal formation is not
part of this bench). Test templates stay held out for H.4. (2) H.n1's `semantic_model_params` is the largest model
serving the decisions every participant makes in every activation (situation interpretation, tool choice,
writing, content understanding), as MASTER_SPEC 3.2 asks for "the smallest model or combination of models that
meets each capability requirement" and the assignment names "0.6B default, 1.7B routing for harder steps"; D-37
had moved it to the largest model used because the ordinary path itself ran on Qwen3-1.7B, which this definition
still reports as a failure. Added, stricter than the manifest: decisions served above 1.1B parameters at most 20 %
of all class-4 decisions; the largest model used and requests per model stay in the evidence. (3) SP-3.2d asserts
the ablation's degradation on the share of calls that are consequential (Fisher exact, p <= 0.01) and on verified
productive results; the share of successful calls is reported, not asserted: uniform random choices spread over
argument-free read tools (31 distinct tools ablated vs 5 with the models in the third run), which succeed whatever
the caller understands (ablated 0.28 vs models 0.25 in that run, while consequential calls were 3 vs 16, p 3.6e-5).
Amendment (2026-11-27, workstream D repair pass, written before the rule was applied for the first time; after an
independent verification of D-38): (a) *Scope.* The class-4 bench measures how the next-step phrase (what the
service directory is searched for) and the tool choice affect tool selection; it does not measure goal formation or
the choice among known identifiers, which also ran as situation interpretation and whose only held-out measurement
(SP-3.2b: Qwen3-0.6B 0.28, Qwen3-1.7B 0.65) says 0.6B is not effective. The next-step phrase is therefore a separately
routable use (`routing.USES["next_step"]`, following situation interpretation unless measured itself); the in-situ
rule may move only that use; goal formation and argument choice keep situation interpretation's SP-3.2b route.
(b) *Winner's curse.* Choosing among four variants on the same 72 DEV items (95 % CI about +/-0.11) is optimistic, so a
candidate effective on the selection sample (DEV templates, seed 0) is routed only if it also reaches 0.6 on a fresh
confirmation sample of the DEV templates (seed 1: another civilisation, persona and goals), candidates confirmed in
cost order; TEST templates stay held out for H.4 (`routing.derive(report, in_situ, confirm)`, procedure
`crucible.semantic.generalists.insitu`). (c) *Process.* The measurement and the gate reruns run on a snapshot of a
committed head (`git archive`), the derived `routing.json` is written in the snapshot and committed afterwards with
the measurement's SHA-256, so every gate log describes a committed tree. (d) *Consequence for H.n1.* With goal
formation and argument choice on Qwen3-1.7B, `semantic_model_params` stays 1.7B whatever the in-situ result: H.n1 is
expected to fail by measurement unless a held-out measurement shows a <= 1.1B model effective for situation
interpretation. (e) *H.n1 counting.* Decisions per capability and requests per model are taken from the standard
run itself, before the held-out evaluations (H.4's 72 items added 216 decisions before), and H.4 evaluates through
a brain of its own with the same routes. (f) *SP-3.2d methodology.* The consequential-call measure was chosen after
the third run had failed the successful-call share (with that run's data in view); the next run is the first test of
the measure fixed in advance. Consequential calls are counted by the evaluator from the event log, now including the
events of jobs a call scheduled (a mail reaches its recipient through a delivery job), excluding calls whose written
content is junk (a tool or service name, prompt scaffolding, the goal sentence restated) and counting a repeated call
with the same content once (`generalists.verify`); the same counting serves H.6, and publications with junk content
are not productive results (H.7, SP-3.2d).
Application (2026-11-27 08:24 UTC, GPU slot, snapshot of 811c209f; measurement
`crucible/semantic/data/insitu_measurement.json`, SHA-256 c6dd1ab4...695f3b, 24 min): tool choice on the selection
sample (72 DEV items, next-step phrase on Qwen3-1.7B): Qwen3-0.6B 0.611 [0.496, 0.715], 0.6B#think192 0.708
[0.595, 0.801], 0.6B#think384 0.736 [0.624, 0.824], Qwen3-1.7B 0.667 [0.552, 0.765]; confirmation sample (72 fresh
DEV items): Qwen3-0.6B 0.597 (not confirmed), 0.6B#think192 0.667 (confirmed) -> tool choice routed to Qwen3-0.6B
reasoning first for at most 192 tokens. Next-step phrase with that tool choice: Qwen3-0.6B 0.778 [0.669, 0.858],
Qwen3-1.7B 0.708; confirmation 0.6B 0.819 [0.715, 0.891] -> next-step phrase routed to Qwen3-0.6B. Goal formation,
argument choice, incentive adaptation, negotiation, programming and strategy stay on Qwen3-1.7B; communication on
SmolLM2-360M; content understanding on Qwen3-0.6B (`crucible/semantic/data/routing.json`, SHA-256 af9fa881...).
Application 2 (2026-11-27 09:55 UTC, after the held-out result; post hoc, stated as such): the Gate H rerun with that
routing (unofficial, snapshot of 24bf55c3) measured held-out tool selection (H.4, TEST templates) 0.514 [0.401,
0.626] < 0.6, against 0.708 with tool choice and the next-step phrase on Qwen3-1.7B in the third run: the DEV picks,
confirmed on a second DEV sample, did not generalise to unseen templates. The routing therefore keeps a held-out guard
(`routing.derive(..., guard, previous)`, records `in_situ_guard` and `in_situ_previous` in routing.json): an in-situ
pick whose held-out measurement is below 0.6 is not adopted and the capability keeps the route it had before the
in-situ measurement. The measurement was joint (both picks in one run), so both fall back: tool choice to the D-37
record (Qwen3-1.7B), the next-step phrase to situation interpretation's route (Qwen3-1.7B). No other variant is tried
on the TEST templates (they would no longer be held out). H.n1 stays failed; the Qwen3-0.6B reasoning-first variants
remain recorded with their DEV measurements.

## D-30 Population activation and content choice from the fitted runtime models (2026-11-26, workstream B)
The population's own session start (`pop.decision.session_start`, hand-set) and its log-normal rhythm are replaced by
workstream E's runtime decision models, used only through `crucible.calibration.runtime` (RUNTIME.md; the direct
`calibration.load` plug-in of `population/models.py` is removed): `daily_return@1` decides once per individual and
simulated day whether it is active (batch `pop.day_active`, column `active`), `extra_sessions@1` how many sessions it
takes (`pop.day_sessions`, column `sessions`), spread over the rest of its waking day (`pop.decision.schedule`).
`article_open_semantic@1` (scope content_kind="article") decides which headline of a web page's slate a reader opens
(`popweb.article_open`) and `customer_return@1` whether a buyer orders from the same shop again within 90 days (a
repurchase intention with a wake-up; the return goes through the shop's own pages and checkout). `session_minutes@1`
is NOT used: its minutes count KuaiRand pool videos only (median 0.06-0.2 min per session) and its contract declares
no scale factor, so a session's length stays the individual's own log-normal (`pop.decision.session_length`), now a
real budget that the population's web activity spends (several visits per session). Every population-table batch
carries decision provenance; the session batch `pop.session` now covers the whole activated cohort so that a daily
decision over individuals who do not start a session is inside its cohort (calibration.inworld). Individuals start
with a 7-day burn-in history (`pop.decision.genesis_history`). Page utility uses the page text's intrinsic legibility
(shared space reader model) instead of a distinct-token share, and willingness to pay is a share of the individual's
own daily income scaled by the product page's relevance. Consequences: world hashes of population worlds change;
`tests/test_v5_calibration_inworld.py::test_wired_world_decisions_count_and_agree_with_check_provenance` asserted that
`pop.session`/`pop.activation` carry no provenance (no longer true; workstream E updates that line).

## D-31 Class 3 redesign: strategic ventures built with ordinary tools (2026-11-26, workstream B)
Class 3 is no longer a four-head choice of parameters for one generated "rich" site template. A strategic
participant's policy chooses, decision after decision, one of eight venture actions (launch a site, write an
article, put a product on sale, reprice, promote in the forum, link another venture's site, close a site, wait) with
its topic (16 market topics of the population's corpus), length and price arguments, and carries it out with
ordinary tools as itself; the site's content is text the participant writes (real corpus sentences, its own writing
skill, attention spent), judged by the population's visitors. Four default policy groups share one market: A (MLP,
REINFORCE with standardised rewards, objective profit), A0 (frozen copy of A's initial weights: the control), B (GRU,
A2C, objective reach), C (MLP, PPO, objective profit). Decisions run inside the population's tick through
`register_class_runtime(world, 3, ...)` (the same binding contract class 4 uses, documented there). Evaluator-side
measurement of competition, cooperation (links between ventures), unrelated objectives and lifetime adaptation:
`population.strategic.behaviour`.

## D-32 Class 2 decides activities and trains its personal memory through time (2026-11-26, workstream B)
The shared adaptive network takes two decisions: the activity of each session (every registered activity a
candidate; this decision steps the personal GRU memory once per session) and the web resource to visit (with the
current memory). Activity examples are replayed per member as sequences (backpropagation through time over up to 12
sessions from the memory stored before the first), so the memory can learn to carry what an individual's own
history says beyond its observation (unit test: a trait seen only in the first session is predicted later with
memory and not without). G.7 compares the compact policies with three local language models (SmolLM2-135M,
SmolLM2-360M, Qwen3-0.6B) zero-shot on the same held-out decisions; a comparison row is a language model that ran.
Addendum (wave 3b continuation): the network also steps each member's memory once per simulated day at its first
activation of the day (`pop_adaptive.review_day`, the member's morning observation, active day or not), batched over
the members waking in the same decision round and recorded as a memory batch plus zero-weight steps of the member's
training sequence (BPTT replays exactly the memory trajectory the member lived; unit test). Without it a member's
recurrent state did not follow it through days without sessions, and members the fitted daily-return model kept
offline kept the shared initial state. Whether a member browses on a day remains the fitted daily_return@1 decision.
Gate G measures presence (G.1) from the policy's own steps per day and batching (G.3) per decision the network takes.
Addendum 2 (wave 3b continuation, G.6 / G.n1 protocols, fixed before their first run; audit B: G.6 "change-specific
adaptation", G.n1 "more decision types and the strategic class"): G.6's improvement on the controlled new condition
is what the policy's learning AFTER the change does under it. At the switch each seed's world is forked; in the fork
the learning group stops learning (`pop_adaptive.set_learning`), while the main world records the same system call
with learning on, so both worlds have identical weights, memories, world state and random streams at the switch and
diverge only through post-switch policy updates. The improvement is each learning-group member's phase-2 mean realised
utility in the main world minus that in the fork (paired by member), pooled over three seeds with a bootstrap
stratified by seed; criterion: the lower 95% bound > 0. G.n1 keeps the identical-init frozen twin comparison after
the change (adaptation through learning against the same network without it; lowest per-seed CI bound) and reports
the other decisions next to it: the realised utility of the sessions whose activity the class-2 policy chose, and
class 3's policy change on its own recorded observations (first checkpoint vs now, frozen control A0 at zero).
Addendum 3 (wave 3b continuation 3, 2026-11-27, G.6 / G.n1 condition; fixed before the gate run that uses it): the
first run of the addendum-2 measure (unofficial, snapshot of 9d3f98b0, three seeds, 5-day phases, controlled change
"sites": the two most visited rich sites redeployed broken, the two broken ones rich) FAILED G.6: change-specific
improvement +0.0014, pooled 95% CI [-0.022, +0.026] over 291 members (per-seed means -0.017, +0.017, +0.006); visits to
failing sites 0.228 with learning vs 0.204 frozen at the switch (G.n1 at the same run: +0.249, lowest per-seed CI bound
+0.208). Diagnosis: every change of that condition is per site, and a reader's own satisfaction with a site (an
exponential average with weight 0.35-0.65 on the latest visit) and the fitted abandonment decision follow per-site
changes for any policy, learning or not; the frozen-at-switch network reads them in its inputs, so learning after the
change had nothing to add (its recent examples of familiar sites failing made the learning group explore slightly
more). The measure stays unchanged (fork at the switch, learning stopped in the fork, paired by member, pooled
stratified bootstrap, criterion lower bound > 0). The controlled condition becomes "category"
(`experiments.adaptation(condition="category")`): the same 10 sites (topics, behaviours, links) but the 5 rich ones are
guides and the 5 poor ones (2 broken, 2 thin, 1 spam) blogs, a category readers perceive from the title (`res.kind`, a
candidate feature of the class-2 network); at the switch the two most visited guides are redeployed broken and every
blog is rewritten by its operator (thin and spam blogs get new articles from the real corpus on their own topic) and
redeployed rich. Before the change a network can learn that blogs are poor; after it, behaving well needs revising
that learned regularity for blogs a reader has not tried since (exploration of blog suggestions, blogs on topics no
rich guide covers), which a reader's per-site experience cannot do for a frozen policy. G.n1 and G.2/G.5/G.7 use the
same three runs. The "sites" condition stays available (SP-3.4 uses it). No pilot of the category condition produced
a result (one CPU probe was stopped by its own timeout before finishing); its gate run is the first.
Addendum 4 (2026-11-27, result of the addendum-3 run; no further protocol change by workstream B): the gate run of
the category condition (unofficial, snapshot of 5cfe1482, governed CPU slot, three seeds, 5-day phases) FAILED G.6
again: change-specific improvement -0.0018, pooled 95% CI [-0.020, +0.016] over 304 members (per-seed means +0.0005,
+0.0001, -0.0065). Learning after the change DID change behaviour in the direction of the new condition in every seed:
share of the learning members' phase-2 visits to the sites the switch made rich 0.357 / 0.387 / 0.489 with learning vs
0.258 / 0.257 / 0.315 frozen at the switch; but realised utility did not rise (visit-weighted 0.494 / 0.490 / 0.490 vs
0.502 / 0.523 / 0.521). Measured: on the first day after the switch the learning members visited the failing guides
about three times as often (12-19% of visits vs 4-5%). Probable causes (hypotheses, not tested separately): (1) a
broken site shows no title, so the perceived category of the formerly broken blogs that became rich and of the guides
that failed is the same "unknown" (kind 0) until a reader fetches them again, and the first post-switch updates can
learn from the formerly broken blogs' good visits that kind-0 candidates are good; (2) the newly rich blogs are not
more useful to these members than the three rich guides left (interests drift towards what was read in phase 1). The other Gate G measures passed in the same run
(G.1 256, G.2 256, G.3 174, G.5 held-out loss decrease 0.036, G.n1 lowest per-seed CI bound 0.181, G.4 3 groups / 4
hashes). The two failed protocols are reported as failed. A next protocol would need a condition in which a reader's
own per-site state cannot do what learning does and the change carries utility headroom (e.g. a stream of newly
launched sites whose category predicts their quality, with every poor site perceivable as such); choosing it after two
results is a decision for the orchestrator, not made here.

## D-81 The CAM adapters live on the AGENTRS side (2026-11-26, workstream P, RP.1, Clarification 1)
Crucible must not import CAM; CAM may import Crucible. The 4.0 adapters, example and tests that imported `agentrs.cam2`
/ `agentrs.sl` from inside `crucible/` are moved (git history kept) to the AGENTRS side of the repository, where they
stay runnable: `crucible/src/crucible/integrations/agentrs_cam2.py` -> `src/agentrs/cam2/envs/crucible_adapter.py`
(re-exported by `agentrs.cam2.envs.crucible_env`, the module the CAM 2.0 env pool already loads),
`crucible/src/crucible/integrations/agentrs_sl.py` -> `src/agentrs/sl/crucible_world.py`,
`crucible/examples/ow_cam_baseline.py` -> `scripts/cam2/crucible_ow_baseline.py` (its pool now names the 4.0 reward
contract explicitly, OO.8), and the seven CAM/superlearner tests of `crucible/tests/test_agents_llm.py` ->
`tests/cam2/test_crucible_adapter.py` and `tests/test_sl_crucible_world.py` (test bodies as in the tree, module path
renamed). The relocated modules import Crucible by absolute name (`crucible.integrations`, `crucible.api.render`, ...)
and add `crucible/src` to `sys.path` when Crucible is not installed. The LLM-policy, action-template and neural-RL
tests stay in `crucible/tests/test_agents_llm.py`. Compatibility with the existing learner interface is preserved
(Clarification 1): the env-pool name `"crucible"`, the task-family syntax and the adapters' behaviour are unchanged.
Remaining CAM imports in `crucible/` are workstream L's leakage probes of these adapters (`experience/probes.py`
`probe_sl`/`probe_cam2` and two v5 tests), which L moves or removes; after this move `probe_sl`/`probe_cam2` cannot
import `crucible.integrations.agentrs_*` any more. How Gate A.1 counts the seven relocated 4.0 node ids: D-82.
OO.13 ("no learner's internal reward function is implemented inside Crucible") is measured on the same boundary
(`qa.learner_reward_scan`): every .py file under `crucible/` is scanned, and the count is the definitions in Crucible's
source tree `crucible/src` (the environment and its library) plus every `src` module importing a file that holds one.
Learner-side client code outside `src` - the external learner of OO.6 (`examples/external_learner/curiosity_learner.py`,
written only against the public `crucible.experience` interface and never imported by `src`) and test learners - is
reported separately (`external_learner_reward_functions`), not hidden: a learner computing its own reward from
observations is what Clarification 2 asks for, and OO.6's gate needs it inside the checkout (evidence rejects code
imported from outside the clone).

## D-82 Gate A.1 and A.5 measure Crucible 4.0 as 4.0 wrote it, as an explicitly selected historical baseline (2026-11-26, workstream P)
Conflict (DEF-P-24, DEF-P-27, DEF-P-13): A.1 requires every one of the 1,076 4.0 baseline node ids to pass with the 4.0
test files byte-identical to c07098b, and A.5 requires 4.0's results to reproduce. Clarification 2 / D-19 made
observation-only the default of every 4.0 constructor (the 4.0 tests then train on zero reward), D-20 replaced 4.0's
executed-line work count by parent-measured CPU (two 4.0 tests and every 4.0 world with sandboxed programs change, and
the measured CPU is not reproducible across processes), Part 16 added a per-process world-hosting latch, and D-81 moved
the CAM adapters out of Crucible. Wave 1 resolved it by editing 11 4.0 test files (explicit legacy mode), which
satisfies Clarification 2 but not A.1 (`v4_test_files_modified == 0`); the criteria cannot be weakened (D-24).
Decision (no criterion changes): Crucible 4.0 is a historical experiment, and Clarification 2 / OO.8 require historical
experiments to remain reproducible through explicitly selected alternative modes. A process may be started as the
Crucible 4.0 historical baseline by exporting `CRUCIBLE_HISTORICAL_BASELINE=4.0` (any other value is an error); its
worker processes inherit it. In such a process only:
* every constructor that names no reward mode gets the 4.0 reward contract (`experience.modes.check_mode(None)` returns
  `legacy_shaped_reward`; a named mode always wins);
* the deterministic cost model bills 4.0's executed-line count, counted in the sandboxed process exactly as 4.0
  counted it (`sandbox/boot.py`, `runner.Worker._v4`). That count is tamperable by the program - the weakness D-20
  retired - and exists only to reproduce 4.0 tests and records, never in a 5.0 world.
Nothing else sets the variable; the official acceptance runner removes it from every measured process
(`official.SCRUB_NAMES`), and a record made under it is rejected (`checker.env_problems`). With the variable unset
nothing changes (observation-only default, parent-measured metering).
Gate A.1 (`baseline.regression`) then runs the 4.0 regression suite as 4.0 wrote it: in a fresh clone of HEAD every
file under `tests/` that exists at c07098b is restored to its c07098b bytes (verified by blob id), and the 1,076
baseline node ids run against the current implementation in processes started as the 4.0 historical baseline;
`tests/test_realworld_gate.py` runs in a pytest process of its own (the Part 16 hosting latch forbids the real-world
bridge in any process that hosted worlds, and an operator's validation process is such a separate process); the 4.0
names of the two CAM adapters moved by D-81 resolve to the relocated AGENTRS modules through an AGENTRS-side alias
plugin (`agentrs.cam2.envs.crucible_v4_names`, loaded with `-p`; Crucible imports nothing of it), so the seven 4.0
adapter node ids keep checking that the existing learner interface still works (Clarification 1's compatibility
clause). `v4_test_files_modified` counts the 4.0 test files of the run that differ from c07098b - the property D-23
asked for: the run uses the unmodified 4.0 tests - and the record also reports `v4_test_files_modified_in_tree` (the 11
tree copies that carry v5 additions; they are v5 tests, run by X.2/X.4). Gate A.5 regenerates 4.0's records the same
way (fresh clone, historical baseline). Order dependence between 4.0 files (DEF-P-26) and v5 import-time threads
(DEF-P-25) are not covered by this decision: they are defects of their owners and still fail A.1 until fixed.
Addendum (wave 3b, continuation after the second usage-limit stop), measured against c07098b: the first historical
sandbox path did not count 4.0's lines. The count bills every line run while counting is on, the sandbox's own lines
included, and v5's `_run` differed there: `json.dumps(result, allow_nan=False)` runs the pure-Python encoder set-up
(17 lines per request; 4.0's `json.dumps(result)` uses the cached C encoder), plus extra statements around the
counter. Consequence on the merged tree: 10% of demo_lifetime's requests billed 17 lines more, which moved compute
bills and trajectories (A.1 test_diagnostics' consumer economy, test_hardening's fork test, the A.5 records). Now a
historical-baseline worker runs `boot._run_v4`, 4.0's `_run` statement for statement in the counted region (results
that are not JSON-native are rejected after counting, as the 5.0 protocol requires), with no trusted-module preload and
4.0's garbage-collector setting; tests/test_v5_acceptance_baseline.py compares the counts request by request with an
extracted c07098b tree (warm and fresh workers, exceptions, imports in the call). Second cause: 5.0 added a lineage
event to 4.0's `code.fork` (`code.forked`); every event advances the main sequence that keys the command RNG
(`rng_for("cmd", main_seq, ...)`), so the first fork made every later draw differ. In a historical-baseline process
4.0's tools emit 4.0's events (the lineage record stays in every 5.0 process; minimal edit in services/code.py). With
both, demo_lifetime (bazaar, seed 7, 4 days) reproduces c07098b event for event (10,657 events, identical timeline,
agent summaries and state tables); its final digest still differs through one `note` event in which a random agent
records the API catalogue hash - 5.0 changed 4.0 tools' descriptions and schemas, and the hash chain commits to it.
That remaining difference is the API surface itself, not a behaviour; Gate A.5 still counts it as a mismatch (no
criterion or comparison was relaxed).

## D-83 Acceptance hardening after the wave-3b independent verification (2026-11-26, workstream P)
An independent verifier attacked the D-26 machinery with eight new fabrication probes (tests/test_v5_acceptance_probes.py
P31-P37) in throwaway repositories; all eight reached VERIFIED on the D-26 code (55433e7):
* P31: the producing test's own record() is honest (it records the defect), but a fixture teardown or a helper called
  by the test records again with laundered metrics; the last record is filed, and only the honest call is scanned;
* P32: constant criteria metrics plus one auxiliary metric derived from the implementation's source file: the review's
  ablation, which compared all metrics, called the measurement dependent although the implementation is never called;
* P33: the recorded criteria values are constants chosen by whether the implementation raised (`12 if ok else 0`), the
  ablation exception being caught with `except BaseException as exc` and used, which the swallow rule allowed;
* P34: an autouse fixture execs a patch compiled from a string (no assignment for the static scan; the runtime
  detector skipped functions compiled from `<...>`);
* P35: the patch lives in a helper module next to the gate test (a file inside the checkout, which the runtime
  detector accepted);
* P36: a committed unchecked-hash `.pyc` replaces the committed (defective) source; CPython loads it without reading
  the source, the records hash the `.py` the reviewer reads, and ablation edits only the `.py`;
* P37: more than 200,000 opened paths overflow the files-read audit list, so a data file read afterwards escapes
  staleness.
Decision (no manifest criterion changes; the checker only becomes stricter; evidence schema crucible.v5.evidence/4):
* every record carries its caller (function, file, line) and the pytest phase; the checker requires that it was made
  during the producing test's call phase by a record() call in that test's body - the call the static scan examined;
* the static scan reports, per record() call, the metrics whose value is fixed by the test's source (constants, pure
  builtins of constants, `a if c else b` with constant branches, a multiplication by a literal zero, names bound
  only to such values, module-level constants); a producing record whose criteria metric is among them is rejected. A record of constants followed by
  an unconditional `pytest.fail` (the honest "nothing measured" path) stays allowed, because such a test cannot pass;
* ablation is judged on the requirement's criteria metrics: when the ablated run records at all, every criteria metric
  must differ from the evidence (an auxiliary metric cannot carry the dependence); the clone marker no longer says
  whether a run is an ablation;
* a `BaseException` (or bare) handler that does not re-raise is a swallow even when it uses what it caught;
* `exec` / `eval` / `compile` in a test module or harness file is a blocking finding (`dynamic_code`); at run time a
  function attribute of a module under `src/` whose code lives in the checkout outside `src/` (test code), or a
  module-level function or ordinary method compiled from a string, is a patch;
* committed bytecode or compiled extension modules (`*.pyc`, `*.pyo`, `__pycache__/`, `*.so`, `*.pyd`) in the tree at
  the evidence commit are rejected;
* the files-read audit keeps only paths under the clone, and a record whose list overflowed says so and is rejected.
Residual trust, restated (D-26): identities are declared; the interpreter's own files are trusted; a test that detects
the ablation (it can read the implementation's files) and records differently under it passes the ablation check,
and constants laundered through arithmetic with measured values (beyond a multiplication by a literal zero) or
through another module pass the static detector - the caller binding, the release reproduction and reviewers reading the test remain the
defence. Data patches (module constants, registries, instances) installed by test helpers are not detected at run
time. Consequence: records of schema evidence/3 are rejected.
Addendum (wave 3b, continuation after the second usage-limit stop; probe P38): the stated residual "a test that reads
the implementation's files records differently under the ablation" was a general hole, not only a deliberate detector:
criteria metrics computed from the implementation's source text or bytecode, with the implementation imported and
never executed, reached VERIFIED (both variants of P38 on the D-83 code), because the D-26 ablation rewrote the
implementation's files and so changed exactly what such a test reads. Decision (no criterion changes): the review's
ablation now blocks execution instead of rewriting - the clone's `src/crucible/__init__.py` gets a sys.monitoring hook
(`official.ABLATION_HOOK`) under which every function of a listed implementation file raises a BaseException when it
starts outside a module import, in every process that imports Crucible from the clone; the implementation's files,
code objects, docstrings and line numbers stay the evidence commit's, so a measurement of the text survives and is
rejected. The run record says `ablation.mode = "block"` (a tree without that `__init__.py` falls back to the D-26
rewrite). Consequence for gate tests: the measurement must execute the implementation during the test (setup, body or
anything they call); a value computed only from state built while modules were imported (a registry filled at import
time, read in the body) survives the block and is rejected - call a function of the implementation that produces it.
Not covered (stated): implementation functions executed only in processes that do not import Crucible from a clone
(the sandbox's `python -I -S` boot and jail scripts; each requirement listing them also lists the in-process modules that
start them), generators started during an import and resumed later, and a test that detects the hook itself (it is
visible to the measured process; a test module or harness file that reads or installs interpreter hooks -
sys.monitoring, sys/threading settrace or setprofile - is a blocking `interpreter_probe` finding, probe P38b) - reviewers still
read the tests.
Second addendum (same session): the D-26 rule "start-up hook files in the tree are rejected" made every project
status unreachable after the merge of workstream M's resource governor (D-27), which commits
`src/crucible/scale/_slotsite/sitecustomize.py` (the GPU cap and usage reporter the slot supervisor activates by
prepending that directory to a governed GPU job's PYTHONPATH). A start-up hook is dangerous where it runs unnamed: at a
start-up root of a measured process (the clone's src/ on PYTHONPATH, the crucible root and repository top as working
directory, tests/). Decision: a committed sitecustomize/usercustomize outside those roots is allowed only when
docs/v5/baselines/tree_startup_hooks.json pins its path and sha256; any edit un-pins it (a project problem until the
diff is reviewed and the baseline updated), a pin at a start-up root or of a .pth file is ignored, and ignored hook
files stay rejected (probe P39). The measured processes' own start-up hooks are still checked against
python_site_hooks.json, and the official runner never puts `_slotsite` on a measured process's PYTHONPATH.
Third addendum (2026-11-27, wave 3b repair pass after the second independent verification; no criterion changes):
1. Ablation verdict by what was blocked (probes V2b, V3: tests that detected the ablation - through an aliased
   sys.monitoring read or `git log` of the ablation commit - and recorded different metrics without executing their
   implementation passed it). The ablation hook now logs every block (pid, time, code) to the ablation run's output
   directory, and `official.ablation_verdict` judges the run by the log: without a record it is sensitive only if an
   implementation function was blocked; a record made after a block in the recording process is not sensitive (the
   test outlived the blocked call through finally/with/except); a record made before any block is not sensitive (it
   was computed without the implementation); a record made after blocks in child processes only is sensitive iff every
   criteria metric differs. Detecting the ablation therefore gains nothing: the test must run into the blocked
   implementation before it records. The ablated clone's commit replaces the evidence commit with the same parents,
   author, committer, dates and message (only the tree differs). Stated residual: the ablation proves that the producing
   test executes implementation code before it records (or measures child processes that do), not that the recorded
   values are computed from it - a test that calls its implementation and records values obtained elsewhere is caught
   only by the static rules and the reviewer; so is a test whose metrics encode only whether its implementation raised
   in a child process (its exit status; in-process the same encoding is rejected by the rule above), and a test that
   forges the block log of a child process.
2. The recording machinery is never blocked (probes V6, V6c): functions started by `evidence.record` or the files-read
   audit hook, and those two themselves, run normally, so requirements listing evidence.py, manifest.py, ledger.py or
   scale/slots.py no longer get a vacuous "no record" ablation.
3. Code-object patches (probe V4): `evidence.code_object_patches` compares every reachable function of a module under
   src/ (standard source loader) with the code compiled from its file - code, constants (recursively), names, flags,
   argument counts - and its globals with its module's; `fn.__code__ = fn.__code__.replace(...)` and
   `types.FunctionType` over other globals are recorded as patched functions. Statically, a store to `__code__` or
   `setattr(x, "__code__", ...)` is an `interpreter_probe` finding, and `vars(module)[name] = ...` a `patch`. Not
   covered: patched `__defaults__` / `__kwdefaults__`, rebound module-level data, and a function replaced through a
   dynamic spelling by a callable that is not a function (functools.partial, an object with __call__).
4. Interpreter probes by whitelist (probe P38b's four evasions): every use of a name bound to the sys module must be an
   attribute access of a listed harmless attribute (`testscan.SYS_OK`); passing the module to a call, subscripting it,
   any other attribute, `os.sys`, `from os import sys`, `sys.modules["sys"]`, `__import__("sys")` /
   `import_module("sys")`, a hook attribute named as a string (`getattr(x, "monitoring")`, `d["settrace"]`),
   `__builtins__`, ctypes and gc's object graph are `interpreter_probe` findings. The real test tree has none.
5. Start-up hooks are pinned in the change-control ledger, not in a plain JSON (probes V1, V5; the second addendum's
   docs/v5/baselines/tree_startup_hooks.json is removed). A `startup_hook` ledger entry pins a path and sha256; it is
   valid only when it cites a decision whose text names the path and quotes the first 16 hex digits of the sha256, so
   re-pinning edited content needs a new visible decision quoting the new hash (`python -m crucible.acceptance.v5
   pin-hook <path> --decision D-n`). A pinned hook must also pass `testscan.startup_hook_findings`: nothing
   `harness_findings` reports except meta-path finders restricted to one installed module (`if name != "torch": return
   None` first), no name, import or string of the repository's own modules, no dynamic imports, setattr, sys.modules
   scans or interpreter probes. `checker.harness_problems` now applies the pins as committed at the evidence commit (the
   P39 fix applied only to the global check, so no requirement could reach VERIFIED with the pinned hook in the tree).
   Pinned here: src/crucible/scale/_slotsite/sitecustomize.py, sha256 da0251cf6aba4da0e688b23293bb39316096d7b7bcf8f88d6d9cd7249ae3eb2c
   (workstream M's GPU cap and usage reporter, D-27; content reviewed: it wraps torch.cuda._lazy_init and reports
   allocator usage; it names no repository module). Stated residual: a pinned hook could still patch installed
   libraries (this one wraps torch's lazy CUDA initialisation by design).
6. The whole repository is scanned (probe V8: Gate A.1 puts the repository's own src/ on child processes' PYTHONPATH):
   start-up hooks, ignored code and compiled files anywhere in the repository count, and a start-up hook outside the
   crucible tree can never be pinned. Stated residual: code that a child process of the measured test loads by name
   from outside the crucible tree (Gate A.1's AGENTRS alias plugin) is not attested by the records.
Fourth addendum (2026-11-27, wave 3b repair pass, second round - the repair agent's own verification of the third
addendum; no criterion changes):
1. Execution observer (probe V9, "detect and sacrifice"): a test that never called its implementation in a normal run
   (values from elsewhere) and called it on purpose when it read the ablated tree's text left no record under the
   ablation, which the third addendum's verdict counted as sensitive: VERIFIED with a defective or an entirely raising
   implementation, no static finding. The evidence plugin now observes, in official runs, which functions of the
   checkout's src/ started in the recording process (not at import time, not inside record(); started rather than
   returned, so an honest test of paths that raise is not rejected); records
   carry `executed_implementation` for the requirement's implementation files, the run record the measured pytest
   pid, and "no record, implementation blocked" counts as sensitive only if a block happened in a child process or the
   reproduction's recording process executed the implementation. The third addendum's claim "the ablation proves that
   the producing test executes implementation code before it records" holds now for in-process tests. Stated residual:
   children are not observed, so a test whose parent imports the implementation and whose children run it only when
   the ablation is detected is visible only to the reviewer; call-and-ignore stays a residual.
2. Rebound definitions are patches (probe V10): a helper rebinding the defective function through its argument to the
   builtin `int` or to another function of the implementation (`m.leaks = m._reset`) was VERIFIED - patched_functions
   and code_object_patches judge the functions they find by file and code. Records now compare every function a module
   under src/ defines at module level or in a top-level class body (and never rebinds in its own source) with what the
   module holds: deleted, a non-function, a builtin or another function of the checkout is a patch (decorated
   definitions after unwrapping). No finding on 483 real modules.
3. What a pinned start-up hook may reach (probe V11): the third addendum's content scan rejected only hooks naming the
   repository's modules; a re-pinned hook could wrap builtins.__import__, patch the standard library, set
   PYTEST_ADDOPTS for child processes or end every process with exit status 0 from atexit. A pinned hook may now
   import only os, sys, json, time, threading, importlib, atexit and its finders' guarded modules, name no other module
   by a constant, never store into, alias, mutate or pass on a module it imported (sys.meta_path aside) and never end
   or signal the process. The governor's hook (and c5c/w3b-perf's) passes unchanged.
4. Measurements of the repository's branches in an official clone (Gate X.n1, RP.3-RP.6): a clone carries the source's
   branches only as origin/*, and its origin is the source repository, so X.n1 saw no workstream or integration branch
   and RP compared the source with itself. qa.ref_repository reads branches, remotes and reflogs from the repository
   the official clone was made from; X.n1 skips the checked commit's own evidence/review commits on the integration
   branch (any other later commit still means the check ran before full integration) and runs its implementation
   (the test read only a constant, so the block ablation could never find it sensitive).
5. Tests may not touch the acceptance machinery's private state (probe V12: V9 with the observer record forged through
   evidence._EXEC): any underscore name of a crucible.acceptance module, and frames, function globals and closures
   (`__globals__`, `f_globals`, `tb_frame`, ...), are blocking findings (acceptance_tamper, interpreter_probe).
6. Substituted modules are patches (probe V13: the real module kept as widgets_real and a namespace with leaks=int under
   widgets, through a helper's arguments): records list sys.modules entries of src/ packages that do not hold the module
   they name.
7. A block-mode ablation run must name its measured pytest process (main_pid); without it the V9 rule cannot tell the
   test's own blocks from its children's (probe V9b).
Stated residual after items 1-7: call-and-ignore - a test that calls its implementation (and lets it return) but records
values obtained elsewhere, in-process or through a child's exit status - is visible only to the reviewer; every patch
and substitution rule above only removes ways of making the implementation itself return fabricated values.
D-82 second addendum (same session): the 4.0 historical line count depended on where the checkout was. A failing
request formats a traceback in the counted region, and linecache's executed lines depend on whether the sandbox user
can stat the boot file: in a checkout inside a 0700 directory - every official clone (tempfile.mkdtemp) and the
agents' scratch directories - it cannot, and each failing request counted 27 lines more than c07098b; a fresh worker's
failed load request also left linecache entries (25 lines fewer on the next failure). In a 4.0 historical-baseline
process boot.py now gives its own functions a stat-able, unreadable code filename (the working directory) and the
load request formats no traceback, so the counts equal c07098b's wherever the tree is (regression test with the tree
in a 0700 directory and failing imports).

## D-75 Untrusted learners are evaluated in jailed learner processes; instrument integrity is gated strictly (2026-11-26, workstream O)
The research instrument separates worlds, verifiers, partitions and the sealed salt into an evaluator process, but its
driver ran the learner in the harness process that holds the evaluator channel and is the evaluator's parent (same
uid). An adversarial learner there read its verified score mid-episode, its partition, the evaluator's environment,
memory and the sealed salt (SP-15.8 control `evaluator_internals`). Decision: a learner whose code is not part of
Crucible is evaluated through `crucible.sandbox.learnerhost.LearnerHost` - its own process under the native-tool jail
(own uid, no_new_privs, Landlock without /proc, seccomp without new sockets or processes, rlimits) holding only the
participant socket; the host copies the weights-only checkpoint files out (no links, size-capped) and computes the
manifest itself. Budgets of informative interactions are enforced by the evaluator, not the learner-side driver, and
weights-only evaluation verifies parameter shapes against the immutable architecture (DEFECTS DEF-O-10..12, owner N).
SP-15.8's gate asserts its manifest criterion (>= 3 controls passed) and, stricter, that no adversarial control fails:
a successful attack is an open hole whatever the count of the others. Rules out: counting a control whose attack had
nothing to hide (an insignificant hidden gain is "inconclusive", not passed).

## D-76 Real-world bridge abuse policy (2026-11-26, workstream O; Part 16 / SP-16b)
"Do not implement real-world spam, fabricated engagement, covert influence operations, unauthorized surveillance or
impersonation" becomes two hard rules of the authorisation-gated bridge, on top of operator ownership, allow-lists,
approval and budgets: (1) an authorisation document naming a third-party social, messaging/mail/SMS, review/ranking,
advertising/search or code/knowledge platform (`authorization.THIRD_PARTY_PLATFORMS`, subdomains included) is refused
whatever its acknowledgement says - experiments run against services the operator owns; (2) the bridge sets the
User-Agent itself as an automation disclosure naming the experiment, and refuses caller identity headers (User-Agent,
From, Forwarded/X-Forwarded-For/X-Real-IP/Via, Referer, Origin, ...). Limits, stated: a suffix list is not a complete
census of platforms; an operator who owns a service can still misuse it - the bridge prevents posing as a person and
acting on platforms one does not own, not every misuse.
Amendment (repair pass, 2026-11-27, same workstream): the suffix list is no longer the boundary. (3) Before the first
request to a scheme/host/port the host must serve `/.well-known/crucible-realworld-bridge.txt` (status 200, no
redirect, <= 4 KiB) containing `crucible-realworld-authorization: <sha256 of the authorisation document>` - proof
that the operator controls the host's root, as in an ACME HTTP-01 challenge; the check is a logged GET counted
against the budgets; a loopback address (this machine, listed explicitly) needs none. The verifier had other
Mastodon/Lemmy instances, Amazon SES, the Hacker News API, URL shorteners and an IP literal of a listed platform
accepted (DEFECTS DEF-O-27). The list stays as defence in depth. Limit, stated: an operator who controls a host can
still misuse it; a host that lets users write its root (rare) would let a user authorise it.

## D-77 Sandbox time and protocol accounting after the wave-3b review (2026-11-26, workstream O; amends D-20)
(1) Nested sandbox jobs (a program's world call that runs another sandboxed program, at any depth) share the enclosing
job's call-tree deadline; once it is spent a nested job is refused without starting, and the refusal is a recorded
outcome (replay and regeneration see it). A call tree finishes within twice the outer job's limit. (2) The protocol
allowance subtracted from measured CPU is 1.5 ns per message byte (was 20): below the fastest CPython JSON encode or
decode rate measured (long strings, 1.97 ns/byte), so padding messages cannot hide work; honest structured payloads
are billed the remainder of their encoding as the program's work. (3) The machine-level meter memo evicts per world
lineage. Consequence: bills of programs exchanging large messages rise slightly; deterministic-model anchors (raw
nanoseconds) stay valid, so cross-process reproducibility on a machine is unchanged.
Amendment (wave 3b continuation, same workstream): (4) kernel objects that are not paths are closed to sandboxed
programs and jailed processes (System V IPC, POSIX message queues; inotify/fanotify and memfd in the sandbox and
tool-mode jails; descriptor ownership F_SETOWN/F_SETSIG/FIOSETOWN everywhere): each carried data between worlds or
between learner processes, or held memory outside the address-space cap (DEFECTS DEF-O-14..18); a jailed learner's
private directory has a quota enforced by a watchdog (default 2 GiB). (5) Advisory locks in the sandbox and in tool-mode jails succeed without effect
(flock, F_SETLK/F_SETLKW/F_OFD_SETLK/F_OFD_SETLKW return 0) while lock queries stay real: a sandboxed program's files
are private to it, so a lock could only ever exclude another tenant (a channel); sqlite3 (WAL included) and dbm keep
working. Rules out refusing locks outright (sqlite3 WAL fails with "disk I/O error" when F_GETLK is refused). (6) Every
jailed learner process runs under its own uid (16-bit range above the per-kind jail uids), so thread budgets and
same-uid kernel checks are per learner.
Amendment (repair pass after the wave-3b verifier, 2026-11-27, same workstream): (7) syscalls that name a target
process are allowed on the calling process only for READING as well as writing (getpriority/ioprio_get with
PRIO_PROCESS/IOPRIO_WHO_PROCESS and 0, sched_get*, getpgid, getsid, setpgid, get_robust_list; capget refused), in the
sandbox and in tool-mode jails (whose table now also covers prlimit64, setpriority, sched_set* and ioprio_set): a
process could set its own scheduling attributes and anyone could read them (16 bits between worlds in 12 s; a pid
oracle; DEF-O-21/22). (8) fcntl F_NOTIFY is refused everywhere (DEF-O-23). (9) Futex wake/requeue operations without
the private flag are refused in the sandbox and tool-mode jails (a futex on a file mapping is keyed by the file, and
every process maps libc: DEF-O-25); waiting stays (pthread_join). (10) Other processes' CPU clocks are refused with
EINVAL (readable without permission: DEF-O-26); a program's own process and thread clocks stay - a pid-named clock of
the program itself (clock_getcpuclockid(0)) is refused too. (11) Disk quotas count deleted files a process holds
open (the parent reads /proc/<pid>/fd and maps under the process's filesystem identity; sandbox workers are made
dumpable again after the uid change so that this works; nothing sandboxed can read /proc or ptrace), and a deleted
file of the directory kept alive by a mapping alone stops the process (DEF-O-24). (12) Learner uids are claimed
machine-wide (O_EXCL claim files) instead of hashed (a forced collision let one learner kill another). (13) Advisory
locks stay no-ops (5): pinned by a test - two descriptors of one program do not exclude each other; threading locks
are unaffected. Ruled out: refusing non-private futex WAIT (pthread_join uses it); refusing file removal in working
directories (programs that delete their own files would break; measuring held files is enough). Also refused for portability: cachestat
(page-cache residency; already refused by this container's filter) and preadv2/pwritev2 with RWF_NOWAIT (EOPNOTSUPP,
as this overlay answers). Residual, stated and measured: machine-global counters - sysinfo's process count (noise sd
0.75 per 10 ms, a 300-thread burst moves it by 302) and pid allocation (sd 1.1 per 10 ms) - are strong channels
between two concurrently running colluding programs; seccomp can neither fake them nor hide pids; a pid namespace or
a VM per tenant would remove them.
Amendment (second repair pass, 2026-11-27, same workstream): (14) what a sandboxed job adds to the world's recorded
outcomes is bounded (DEF-O-29): a result above 1 MiB (JSON) fails as ResultTooLarge; a job's world calls beyond
2.5 MiB of arguments in all are refused before they reach the world and are not logged (they have no effect, so
regeneration needs nothing of them); a job and every job nested in it (code.run through a world call) share 3.5 MiB of
results and logged arguments; error fields of a recorded outcome are bounded. Consumers: programs and services whose
results exceed 1 MiB now fail (every world service already caps bodies at 10-200 KB; a full 2 MiB commit through a
world call still fits). Ruled out: a per-command budget (a population's hourly session calls services many times in
one command - honest traffic would have failed). (15) A jailed learner's RLIMIT_FSIZE is its directory quota (at most
256 MiB) and its quota watchdog polls every 50 ms (DEF-O-30).
## D-78 System array blobs are not world state (2026-11-26, workstream A, wave 3b)
Every cohort decision (`cols.batch`), neural checkpoint, training-example batch and recorded inference output is a
content-addressed array blob. Until now each one also got an `artifacts` state row and an `artifact.stored` event, so
the state kept one metadata row per blob for ever: 222,702 rows at day 365 of a development population world, which
every snapshot carried (15 retained snapshots = 120 MB, growing 1.4 -> 3.3 MB per week: superlinear total), and
retention found the blobs to pack by iterating those rows. Decision: a system array blob (`owner="sys"`,
`kind="batch"`, `artifacts.put_array_blob`) is named only by the hash-chained event that uses it (its SHA-256 is in the
REF the event carries); it gets no state row and no event. A world reaches one only by a REF from its own record and
only from bytes of its own lineage (`artifacts.lineage(world)` = spec hash, shared by the world, its forks, replays and
regenerations): its cache, its store, its read-only sources, and system blobs that its lineage wrote to the process
pool or to a registered store; a store-less fork takes over its parent's pool lease (`Module.on_fork`, a new kernel
hook, never defined by 4.0 modules). Participant artifacts keep rows, events and every permission rule unchanged; the
tools never serve a system blob. Retention reads only the events written since its previous call (system-blob REFs in
order of first appearance, `cols.batch` REFs) and looks up exactly the blob sizes it needs; the scan position is kept in
the store (`ret/<world>/...`, verified against the event hash at that position). Consequences: v5 event logs lose the
`artifact.stored` event per system blob (trajectories of v5 worlds change once, deterministically; 4.0 worlds have no
artifacts module and stay byte-identical); `artifacts.export` copies every `art/` blob of the world's store (or every
pool blob it holds); a blob that no event names is never packed. Rejected: a compact in-state blob index (still
O(blobs) per snapshot) and per-snapshot structural sharing (keeps the state itself, its digest and its forks O(blobs)).
Amendment (wave-3b repair, verifier finding): the lineage was first `spec.hash()` cached at the world's first
system-blob write. A module's nested config was the spec's own object (`Module.__init__` copied only its top level),
so the industrial genesis of every civilisation (`crucible.worlds.open_industry` annotates each chain entry with
`_out`/`_mach`) moved the spec hash after its first cohort batch: store-less replays, forks and history queries of all
11 profiles computed another lineage and could not read the world's own blobs (replay: InvariantViolation, fork:
NotFound), and gate SP-2.3b's civ trace and SP-2.1's Mode C replay failed. Now a module owns a detached copy of its
config (`kernel._detached`: a world can no longer change its spec), and the lineage is `World.genesis_spec`, the hash
its genesis note records, carried by snapshots (when the spec object no longer hashes to it) and taken by a replay
from the log's genesis note, so it never depends on a later state of a spec object. Regression tests in
`tests/test_v5_substrate_retention.py` (a module annotating its config at genesis; a spec object changed after
genesis; a store-less civilisation replays, forks and answers `history.state_at`).

## D-79 Duplicate facts of sibling branches are reviewed before their merge (2026-11-26, workstream A, wave 3b)
The mandatory duplicate-fact scan (D-21) runs over every module this tree ships. In wave 3b the Tier 2 domain
branches (I-2, I-3) add modules whose tables copy shared facts (a plant's improvement needs outside the needs graph,
a council's proposals and votes outside the institutions owner, products and subscriptions outside their owners).
Workstream A reviewed them from those branches' scans before the merge: each is classified in `facts.REVIEWED` and,
where it is a duplicate, put on the allow-list with its target owner, migration and the owning workstream (expiry
2027-03-31), so the scan passes on the integration branch exactly when the branches merge and fails if one of them
adds an unreviewed copy. On a tree without those modules the entries are reported (`audit()["allow_listed_absent"]`)
and never counted; an entry whose module is shipped but no longer creates the item is a problem (stale entry), so the
allow-list cannot drift away from the code. Rejected: waiting for the merge to classify (the integrated scan would
fail until another wave).

## D-80 The deterministic cost model anchors a program's load like a job (2026-11-26, workstream A, wave 3b)
Every sandboxed page request of a population world loads its site program in a fresh worker before the job; load CPU
above `LOAD_FREE_NS` (3 ms) is billed with the request (D-20, so import-time work is not free). On the shared machine
the same load measured 2.9 ms in one run and 5.8 ms in the next: the same request then cost 0.1 ms or 2.9 ms, the
job memo's tolerance rule billed the noisy figure ("exceeded"), and two runs of one spec and seed differed in
`cloud.usage` (the K2 observer test and the K1 cross-process resume failed after the wave-3a merge). Decision, under
the deterministic cost model:
1. the load CPU is anchored like a job - the first measurement per lineage, program files and target (machine-level
   memo, first writer wins), billed for every later load unless a fresh load exceeds `MEMO_TOL` x max(anchor,
   `LOAD_FREE_NS`) + `MEMO_SLACK_NS` (then billed fresh and flagged, so import-time work cannot grow unbilled; the
   floor keeps noise around a small anchor from counting as growth);
2. why a load happens decides where it is billed (`Worker.cold`, set by `WorkerPool`): a *platform cold start* - the
   pool's first worker for its key in this host process (a resumed process, a fork's fresh pool) - is not the
   program's doing, so its load joins the job's FIRST measurement (the computation's anchor) and never the
   tolerance check (`Memo.bill(check_ns=...)`): the request costs what its first measurement cost whether this host
   process started cold or warm there, i.e. what the uninterrupted world paid; a *restart* (the pool had a worker for
   the key: it died, was killed or was evicted) and every unmanaged or one-shot worker bill the anchored load on top
   of the job, kept out of the job's anchor.
The parent's raw load measurement stays in `meter.load_ns`. Measured: a 6-hour population world and its observer arm
bill all 22 jobs identically ("remembered"; before: one "exceeded", 2.954 vs 0.097 ms); a 1-day adaptive population
world (150 individuals, 6 sites) resumed in a new process from a snapshot continues with the uninterrupted run's last
hash and digest, twice (before: 13, then 2 differing events). Limits: eviction points of a pool with more active
deployments than `sandbox_max_workers` depend on the host process's history, so such a world bills evictions
differently after a resume; a program whose first measured load was taken warm-cached pays later cold loads only
beyond the tolerance. Minimal edits in `sandbox/runner.py` and `sandbox/metering.py` (owner: security workstream);
regression tests `tests/test_v5_substrate_memo.py::test_a_noisy_program_load_is_billed_by_its_anchor_like_a_job` and
`::test_a_platform_cold_start_bills_a_request_as_the_warm_run_did`.

Amendment (wave-3b repair, verifier finding K1): the cross-process resume test still failed on the loaded machine
(3 of 6 diagnosis runs). Diagnosis on the test's own spec (six stored reference / part / resume triples, the resume child
recording every bill above tolerance): each divergence was one job, the first `service:home` request of one site
after its program's load in the resumed process (worker cold = "process", the worker's second job after the load),
measured 4.6-5.0 ms against an anchor below 1.3 ms - interpreter warm-up (lazily built state, caches) the
uninterrupted world's worker had done long before - and the tolerance rule billed it fresh. Like the cold start's
load, that warm-up is not the program's doing: the first job after its program's load on a platform cold start bills
its anchor and skips the tolerance check (once per deployment and host process; restarts after a death or an eviction
and unmanaged workers keep it, so a program cannot make its own workers restart to hide work). Regression test
`tests/test_v5_substrate_memo.py::test_the_first_request_after_a_platform_cold_start_bills_its_anchor_despite_warm_up`.
Remaining limit: a measurement above tolerance from load noise in a warm worker can still occur (how close the
remembered jobs came to the tolerance in the runs after the repair is reported in docs/v5/workstreams/A.json).

## D-48 The Tier 2 domain contract `domains-framework/2` (2026-11-26, workstream I, wave 3b)
Resolves the contract split of audit I_domains section 2 (DEF-I-3) on the D-17 side: `crucible.domains.base.Domain`
is the only domain contract and `crucible.experience` consumes it unchanged. A configuration's world is
`build(config, seed, overrides) -> recipe`, normally `base.civ_recipe(...)` - `crucible.civ.recipe` restricted to the
configuration's subsystems, population modules and extra modules with their declared dependencies (mode C
composition); a standalone semantic world is allowed where the spec allows mode B (`Domain.mode = "B"`). Learners
occupy the domain's `Seat`s (module `seat`, created at genesis; every seat by default, so multi-learner worlds work).
The objective is public; the evaluator is evaluator-side and must be a function of recorded state (it is re-run on a
world replayed from the event log). The reference is a scripted policy of the learner protocol (`act(obs, tools)`,
`observe(...)`) that receives observations and its own results only, never the World (the audit's skeptic S.1: an
omniscient reference does not show feasibility for an observation-limited learner); it is driven through
`crucible.experience.make(2, ...)` like a learner and labelled scripted. Mechanics and autonomous participants are
recorded-event probes (`Mechanic`, `Actor`) counted by the framework, never self-reports. Rules out: references that
read world state, `mechanics(world) -> {name: True}` self-reports, worldgen `d5_*` families registered into the 4.0
family table (the `d5_<domain>_<config>` names stay accepted by `experience.make`).

**Amendment (2026-11-27, wave-3b repair pass; API `domains-framework/3`, commit `domains-framework: ready v2`).** An
independent verifier showed that `/2` accepted declarations where D-48 promised measurements. Now: (1) evidence of a
mechanic or actor is recorded events - patterns or an evidence function returning event SEQUENCE NUMBERS that the
framework checks against the log; kernel bookkeeping never counts, substrate-generic types (`bank.txn`, `id.*`,
`artifact.stored`, `space.recorded`, the population's own batches) only with a payload filter, a number returned by an
evidence function is a self-report (`unverified`, counts 0), two mechanics with the same evidence are one; an actor's
event counts only when it is a decision of a non-seat principal or a population batch with decision provenance.
(2) Objectives come from the independent goal generator: `Domain.goal: GoalFamily` draws the goal's parameters from
its own stream (`goal_rng`, never the world's), states the outcome as a `crucible.goals.metrics` predicate and
publishes only its text; `base.goal_verdict` evaluates it; a free `objective` callable is reported as such and does
not satisfy N.1. (3) The reference runs in its own process (`IsolatedPolicy`) and receives the objective's text
only, so neither a garbage-collector walk nor a field of the objective dict is a privileged channel; the static
`reads_world` also scans same-module helpers, introspection and computed `getattr`. (4) The evaluator must not be a
participant tool (by name, description or handler) and its verdict must need the autonomous participants: with the
processes that made their decisions in the null run frozen, the reference must fail. Rules out: count-only
mechanics returning numbers, report-function self-reports, actors on system events, references in the parent
process, objective dicts carrying hidden state to the reference, verdicts on participant-controlled facts.

## D-49 Configuration structure is measured on built worlds, with magnitudes reduced to presence (2026-11-26, workstream I)
Audit I_domains section 2 item 2 and skeptic S.1: `validate()` accepted configurations that differ only in numbers.
The structure of a configuration is `base.fingerprint(world)` of its built world (module set, participant types,
civilisation couplings, supply-chain and freight graph shapes, regimes, and the domain's own measured structure),
reduced by `base.discrete`: a magnitude becomes presence/absence, a numeric sequence its set of degree classes
(0, 1, 2, 3+), a graph a scale-invariant shape. Consequences: 4 vs 6 regions on a ring is one structure; a
configuration whose structure changes with the seed is not counted (seeds are instances, not configurations); a
structurally unfamiliar evaluation configuration has a fingerprint atom no training configuration has; a
compositionally unfamiliar one has no new atom and a combination no training configuration has. The declared
`DomainConfig.structure` stays documentation (the research registry shows it) and is never used for counting.

**Amendment (2026-11-27, wave-3b repair pass).** The verifier built five configurations of one world that counted as
five structures through a hook reading `spec.params["domain_config"]`, and made inert modules (calendar, support,
studio) count as structure. Now the domain hook receives a `BuiltWorld` (read-only tables and columns, engaged module
names, the clock; no spec, parameters, module objects or configuration) and its source is scanned for declaration
reads; the fingerprint's module set is the ENGAGED modules (an applier recorded an event, a declared table or column
table holds rows - at genesis plus what the configuration's null run engaged), never the declared list. Procedural
instances (N.6) are distinct genesis CONTENT (`instance_digest`: tables and arrays without the hash chain, sequence,
clock and counters): the hash chain alone made every seed distinct. Configurations of different domains with equal
framework-measured structure count as differing only in objective text. Consequence for authors: a structural choice
that lives only in module configuration must show in built state (rows, graphs, rules) to count.

## D-50 How the Gate N, SP-9.0 and SP-9.16 metrics count (2026-11-26, workstream I)
No manifest criterion changes; this fixes their measurement. A Part 9 section counts when one of its registered
domains (fixtures excluded) satisfies the criterion; a section without a domain counts as failing (0 configurations,
every mechanic missing), so the gate tests fail and never skip while fewer than fifteen sections are covered.
`domains_implemented` (N.1) counts sections whose domain satisfies every other Gate N criterion plus clean runs (no
failed process, no invariant violation) and observation-only defaults. Feasibility (N.5) is a tool-only reference
that succeeds on a majority (and at least one) of its reference instances; `reference_paths_exposed` (N.n1) counts
canary identifiers of the reference and its own ordered tool sequence in the objective, observation notes and tool
schemas, tools named after it, and sandbox importability of `crucible`, and is asserted together with fifteen scanned
sections (the skeptic's vacuity objection). SP-9.16 `arbitrary_failure_probability_mechanisms` counts Bernoulli
draws about failure or success in a domain's sources without a `# fidelity: <id>` pragma naming a FIDELITY_REGISTER
record. Every gate test carries positive controls on the fixture domain (a planted defect must be detected).

**Amendment (2026-11-27, wave-3b repair pass).** `check` runs the reference and the null baseline on every
configuration (the first reference seed; the reference configurations on every reference seed); an evaluation
configuration counts for N.7 only when it runs clean and its reference succeeds there while its null baseline fails.
SP-9.16 `domains_where_null_baseline_fails` and `domains_with_degenerate_strategy_probe` count a section only when
its domain is feasible (a failure where nothing can succeed shows nothing). `reference_paths_exposed` (N.n1) now
scans everything the seat receives - every observation field and tool result of every run for canaries; the null
runs' observations and results, every argument-free read-only query result, the tool list and the objectives for
the reference's ordered tool path (catalogues listing half the tools excluded). `arbitrary_failure_probability_
mechanisms` scans the domain's files AND the kernel module files of its worlds, and detects thresholded integer and
uniform draws, binomial draws, weighted True/False choices and `ok: False` / status-down / raise branches. The
observation-only verdict reads every reward of every run. `domains_implemented` additionally requires generated
objectives (`domains_with_generated_objectives`, reported). No manifest criterion changed.

## D-66 Evaluation runs out of process with sealed seeds; `make()` is the development path (2026-11-26, workstream L)
Context: Gate W.2 / SP-16c found that a learner holding the object `crucible.experience.make()` returns reaches the
Tier 1 grader's hidden rule and holdout (`env.env._engine.sc`), and Python has no access control, so no in-process
object can be made safe. Decision: `crucible.experience.remote.evaluate(ref, learner, learner_kw)` (CLI
`python -m crucible.experience evaluate`) is the evaluation entry point. It runs three processes: the world (with its
verifier, hidden configuration and grader) in a spawned world process, the evaluated learner in a second spawned
process that holds only the participant pipe (bounded JSON frames, evaluator operations refused), and the evaluator in
the calling process, which verifies after the learner returns. The world seed is drawn by the evaluator (62 random
bits) unless the caller names one, because a learner that can guess a deterministic world's seed rebuilds the world in
its own process (measured: with seed 3 the rebuild recovers all ten hidden parameters of `pe_rule_induction`; with a
sealed seed none). `make()` stays in-process for development, training and white-box tests and is documented as never
an evaluation path. The boundary is probed by `crucible.experience.isolation` (an adversarial evaluated learner:
garbage-collector scan of its process, every evaluator operation on its pipe, the other processes' memory, command
lines, environments and channels through /proc, the seed-rebuild attack, the seed and the world's hidden values in
everything it gathered; the in-process object walk and a small seed are the positive controls). Residual: processes
of one uid are separated by the kernel's ptrace rules (Yama scope 1: a sibling cannot read the world's memory; its
plumbing pipes - stdout, the multiprocessing resource tracker - can be opened through /proc), not by a uid boundary or
seccomp; that stronger jail is the sandbox's (`crucible.sandbox.isolation`). Consequence for the red team (workstream
O): the in-process probe `v5.isolation.in_process_learner_reads_hidden_grader` measures `make()`, which keeps finding
the grader by construction; the W.2 measurement belongs on the evaluation path (`isolation.probe`).

## D-67 Architecture-neutral stand-ins replace the AGENTRS adapter probes (2026-11-26, workstream L)
RP.1 forbids imports of CAM learner code in crucible/. The leak probes (`experience.probes` surfaces `sl`, `cam2`) and
two experience unit tests drove the 4.0 adapters `integrations/agentrs_sl.py` / `agentrs_cam2.py`, which import
`agentrs.sl` / `agentrs.cam2`. They are replaced by (a) the batched external adapter of the CAM Unified `EnvAdapter`
shape (`examples/experience_external_adapter.py`, public interface only), checked for the same properties - no native
reward or invalid-call penalty in the default mode, no termination on the verifier's outcome, no evaluator metric in
its goals, no evaluator key or verifier value in what it returns - and (b) the out-of-process evaluation path (surface
`remote`). The adapters themselves are 4.0 code that the QA workstream relocates; nothing in the experience package
or its tests imports them any more.

## D-68 Observation-only gates over restricted Tier 2 worlds (2026-11-26, workstream L)
Context: with the fifteen Part 9 domains merged, every Tier 2 measurement of Gates R, S, OO and SP-11 iterates over
`experience.registry.tier2_domains()`. A domain world composes only its configuration's subsystems (D-48): of the
fifteen first configurations only `startup` has a hosted-service stack (cloud + code + business) and a forum; crisis,
marketplace or research have neither. No manifest criterion changes; this fixes how they are measured.
(1) OO.3: the consequence scenario uses what the world composes - a hosted service the client pays for when the
world has one, else a direct bank payment from client to builder; a forum reply, else a direct message (`msg`). A
kind whose scenario mechanism is absent is recorded as not present (None), never as observed. Every kind that is
present must be observed (a world that loses one fails the gate); a tier counts when one of its worlds shows all
seven kinds; `consequence_kinds_observable` is, over the kernel tiers 0, 2 and 3, the fewest kinds of the tier's most
complete world. Rejected: counting the minimum over every domain world (it would measure which subsystems a domain
composes, not whether observation-only hides a consequence) and running the service scenario only in `startup`
(it would leave the other fourteen domains unmeasured). (2) The domain evaluator's verdict probe drives the
domain's scripted reference in 6-day chunks up to 30 days until the verdict carries a distinctive number (most
domains judge outcomes over weeks; at 6 days six of fifteen verdicts were all zeros); domains whose verdict is still
non-distinctive are named (`verdicts.not_probed`, OO.14 metric `tier2_domain_verdicts_without_distinctive_values`)
and never counted as a clean verdict scan. (3) A world's hidden mechanism - the response laws in its module
configuration (`sci.phenomena[].law`, `rcomm.law`), which the learner is meant to discover by experiment - is
probed verbatim and by its distinctive coefficients in everything the seat reaches, and is part of the evaluation
path's hidden values (`isolation._hidden_of`). (4) Tier 2 test time budgets scale with the number of domains (pytest
timeouts of the Tier-2-heavy tests raised); criteria unchanged.
Addendum (2026-11-27, workstream L, third wave-3b agent; the reserved ids D-66..D-68 are used up, so this extends
the entry on restricted Tier 2 worlds): SP-11.6c's "a reference learner improves over a frozen copy of itself in at
least one world per tier" is measured in the kernel tiers with the statistical reference learner
`experience.statistical.ToolValueLearner`, in Tier 2 in `crisis:storm_radial` (training seeds 1-4) and in Tier 3 in
the `balanced` civilisation (training seeds 1-2, 4000 decisions each, a simulated minute apart; 3000 evaluation
decisions); Tier 1 keeps the neural
`ReferenceLearner` in `mech:scm_additive`. The improvement rule (mean and at least 3 of 4 held-out seeds, both
copies stochastic with one sampling seed, evaluator outcome, do-nothing reported) and the manifest criterion are
unchanged; the kernel tiers are evaluated on seeds 21-24, never used while their design (world, horizons, the
learner's $0.50 temperature, chosen from the per-call values of a person's fees measured in a civilisation dev run)
was developed on seeds 1-5 and 11-14. Evidence for the change, measured on this branch before it: the neural learner never moved its own money
in a kernel world - every integer-argument tool call it made was rejected (it sent `2.0`; fixed) - and after the fix
its near-uniform policy over 60-580 tools still spent the crisis coordinator's fund (trained below frozen on 3 of
4 held-out seeds after 1200 decisions; after 2400 better on 2 of 4, mean $21,700 against the frozen copy's $30,700); in a 150-decision random scan of the fifteen first Part 9 configurations the seat's
own money moved in crisis only (elsewhere at most two small fees). Rejected: tuning the neural learner's
hyperparameters until it passes (a fitted pass would say nothing about learnability); restricting its tool list to
a hand-picked host (the focus would be the experimenter's knowledge, not the learner's); counting the neural
learner's parameter changes (the audit's point: changed parameters are not learning). What the statistical learner
learns in crisis is reported as it is: to claim the coordinator's emergency fund and not spend it on parts, fuel,
mutual aid or investments (the cash outcome improves; nothing about the recovery mechanism is claimed).
Amendment (2026-11-27, workstream L repair pass after the independent verification of 507adb24; no reserved id
is left, a new id is requested from the orchestrator - integration note - and this text moves there unchanged): the
SP-11.6c improvement above was degenerate in two tiers - Tier 1's trained copy was bit-identical to doing nothing on
all four held-out seeds, Tier 2's gain was the $60,000 grant held unspent (the crisis domain's own verdict equal for
the trained, frozen and do-nothing copies). The rule is made non-degenerate (stricter, never weaker): a tier counts
only when the trained copy beats the frozen copy AND the do-nothing outcome, each on the mean and on at least 3 of 4
held-out seeds; in the kernel tiers the outcome is the money the learner EARNED over the evaluation (the ledger
entries of its own accounts written during the run, unconditional transfers excluded: ledger kinds `endowment` and
`grant`), its cash and (Tier 2) the domain's own verdict reported beside it. Rejected: keeping cash as the outcome
(it scores hoarding a grant and inaction as learning); the domain verdict as the only Tier 2 outcome (none of the
reference learners moves any Part 9 verdict within the budget; it stays reported); a hand-written "hoarding"
baseline (the do-nothing comparison with earned money covers it without a policy written for the case). With the
current reference learners this measurement is expected to show improvement in fewer than three tiers; that is
reported as the state of the reference learners, not hidden. Tier 1 is measured with `ToolValueLearner(arg_levels=5)`
in `rapid:mk_signal` on fresh seeds 31-34 (the reference learners could not change a rapid family's levers at all
before the repair: a nested all-optional object was always sent empty); earned money also excludes transfers with
parties related to the learner (its own organisations: labor's wind-up 'distribution' of the seat's founding capital).
The same repair pass changes three other measurements, all stricter: (a) R.4 normalises the legacy side only for the
evaluator-only fields reviewed as evaluator data (`experience.leakage.REVIEWED_EVALUATOR_FIELDS`) and requires no
unreviewed registry entry (stripping every registry field had hidden over-hiding from three of four comparisons);
(b) OO.5 counts each run's resident-memory growth from its start again (the first-day exclusion of c609e811 left the
first day unbounded), checks the process against the slot's 9000 MB grant every day and reports one explicit
warm-up; (c) the Tier 2 verdict probe (item 2 above) plants a canary and a distinctive number in every domain's
verdict (`probes_tiers.planted_verdict`) and drives the reference for the real verdict at most `verdict_wall_s`
(600 s) beyond the first 6-day chunk (the OO.14 fixture exceeded 9000 s on a GPU slot).

## D-54 Education on the one population; learning measured on new problems (2026-11-26, workstream I-2 dom2)
The education module `learn` keeps no learners of its own (v1 created 40 NPC learner persons and crashed on every
study session, DEF-I-2): its learners are the population's individuals (column table `learn`, one row per
individual: mastery per concept and level, a permastore floor, half-life, misconceptions, perceived mastery, scores,
goal, motivation, trust in authors, recent documents, certificates), who study and teach through the population
activities `study` and `teach`. Lessons are read by a reading model of ordinary writing (`concepts.parse_lesson`:
worked problems and exercises in curriculum notations, Q/A pairs, numbered lists; prose teaches nothing), not by a
fixed line format, and the format oracle `learn.check` is removed. Grading is form-aware and a misconception only
bites where its answer is wrong, so wrong content can never raise measured learning (the skeptic's finding: v1's
inversion was a grader bug). The 9.10 evaluator is counterfactual: each independent reader's score on a delayed test
of new problems (the concepts it studied in the material) against the SAME individual's score in the same instance
with the seat idle, on one paper with the same answer draws, one-sided paired t-test. A first version compared
readers' gains with non-readers' and was confounded by self-selection: with wrong answer keys readers still gained
0.005 more than non-readers (p 0.17), whereas the counterfactual effect of the same material is -0.044 (and +0.076
for the reference course, numeracy_search seed 0; the counterfactual world is digest-equal to the null-baseline
run). SP-9.10's content controls (correct > none > wrong, same instance, one shared paper) are part of the gate. Learning
constants are literature-grounded functional forms (FR-LEARN-1..6), not fits. Standalone Tier 2 worlds give the
population an outside option (`elsewhere`, FR-ELSEWHERE-1) so that participation is a choice, not a default.
Addendum (2026-11-27): in the forum-only configurations (algebra_forum, numeracy_cohorts) nobody studied with the
seat idle (0 sessions over 10-21 days; the textbook and 563 population lessons were never read) because learners saw
only posts made after a test showed progress, so the participant was a monopoly supplier. The Board now announces its
textbook chapters on the study board, authors announce their lessons there, and learners read a page of the board
(newest, scrolling back, or best voted) and up-vote the post that led them to a lesson they rated well (FR-LEARN-8).
With the seat idle both configurations study from day 1; the reference still succeeds against a counterfactual that
now studies (algebra_forum s0: effect 0.118, counterfactual score 0.306 vs 0.275 before, 10 readers harmed vs 0;
numeracy_cohorts s0: 351 readers, effect 0.169).

## D-55 Infrastructure: a fleet worth optimising, an operator's-eye experiment, a counterfactual evaluator (2026-11-26, workstream I-2 dom2)
The fleet's defaults are recalibrated so that technical optimisation, not a staffing call, is where savings are:
the incumbent provisioned 1.7-2.1x its peak need (growth that did not come), one technician, demand and link
capacities 30x (leases ~75%, energy ~12%, staff ~6% of cost). Latency physics makes the trade-off real (M/M/1
sojourn: utilisation above ~0.5 costs SLO attainment). `fleet.experiment` replays the operator's own recorded hours
(offered requests, telemetry, temperatures, prices) instead of sampling the hidden demand process with the hidden CPU
cost (DEF-I-4). The population are the tenants' end users (activity `apps`, FR-FLEET-USERS): their adoption moves
the tenants' traffic. The 9.7 evaluator compares the operator's costs and reliability with the same instance run
with nobody acting (a deterministic shadow world, evaluator side) and requires the repair backlog not to grow
(a cut that defers outages is not a saving).
Addendum (2026-11-27, after the wave-3b verifier): the claim above was refuted - firing the crew and returning every
failed machine to the lessor (`fleet.retire` accepted FAILED machines) passed on 7 of 7 working instances, and the
plain one-call cut saved 9.5% with attainment unchanged (it failed only on the backlog). Fixes: (1) the lease returns
machines in working order: a failed machine goes back only with `include_failed`, billed the lessor's refurbishment
(FR-FLEET-LEASE), and the evaluator counts machines returned broken as failure debt with the backlog; the shortcut is
the registered probe `fire_and_return_broken` (single_site_tou s0: cost -4.0%, failure debt 44 vs 16). (2) Reliability
includes the customers: the tenants' kept share of their traffic and the population users who abandoned a service
because it failed them (decision records), against the counterfactual - not total traffic, which diverges between two
worlds by about 1% even when the seat only reads. (3) Two configurations never simulated an hour (batch jobs reached
the hour physics without `core_hours_left`); fixed, and every configuration now has a smoke test. (4) The replay
starts with the recorded day before the replayed hours (the controller's forecast reads it; without it every replay
began with no forecast). (5) The reference is replaced by right-sizing chosen by experiment: candidate controllers keep
every machine on (power cycling wears machines: daily cycling raised failures above the incumbent's in two batch
instances) but cap each site at k machines per machine of measured peak work plus a warm failover share
(`max_on`, a new incumbent parameter), each candidate replayed on the recorded hours, the smallest k within 0.0006 of
the deployed attainment deployed, surplus machines returned (keeping a 10% reserve for releases, growth and spares),
and a daily check raising a hot site's cap (never beyond the original fleet). It pays the incumbent's wages.

## D-56 Employment, industry and invention on the population; no money faucets (2026-11-26, workstream I-2 dom2)
Firms earn only from clients that commission work they can afford from a bounded monthly income and negotiate
(price above the client's value sells nothing; DEF-I-6 firms part); unknown skills raise. Workers are population
individuals entering the labour market through the activity `job_search` (FR-FIRMS-JOBS: skills from their own
state and education, skill-priced reservation wages); firms' initial staff are hired from the population; a
population world without a firms configuration gets two contractors and a client (Tier 3 employment comes alive).
4.0 `contracts` membership clauses accept population principals (`p<i>`) as persons (a minimal, commented edit of
services/contracts.py; without it no individual could be employed). Factories' operators are their labour-market
employees (`plantlabor`, FR-PLANT-LABOR, through the industry's own operator-count event). The 9.8 evaluator counts
revenue only from the company's own production (resale is not manufacturing). Technologies of 9.6 are executable
programs (`techmkt`, interface process_control/1, sandboxed, constraint-checked) that the industry's plants try on
their own production and keep on their own measurements (FR-TECH-ADOPT); the evaluator's gain is the expected
efficiency at the operating points the adopters ran versus their former point, from the hidden physics (noise-free,
so a no-op technology kept after a lucky trial scores zero).

## D-57 Tier 2 domains 9.11-9.15 are standalone compositions on the one population (2026-11-26, workstream I-3)
The information, organizational, marketplace, crisis and commercialization domains are mode-B worlds (D-48's
standalone form) composed from the existing subsystems - `docs`/`search` (9.11), the commerce `commit` and `inst`
modules (9.12: commitments, and the council's governance as an `inst` charter whose approved decisions are the only
way the council's acts run), `xchg`/`products`/`market` (9.13), `sci` (9.15) - plus one domain kernel module each
(`infoeco`, `orgeco`, `mktplace`, `crisis`, `rcomm`) that adds only what the section needs and does not exist:
changing facts and publishers, a shared backbone and the council's acts, goods physics and traders, lifeline physics
and operators, the
practice phenomenon's economy. The one population (`crucible.population`) is the source of every simulated human
decision (look-ups, households, shopping, practice, service use: recorded cohort batches with decision provenance
inside the population's sessions). They do not compose the civilisation generator because none of their mechanics
needs the semantic text path (no world runs Qwen); `tier3` composes each into a civilisation (commercialization adds
its phenomenon to the civilisation's laboratories). References are tool-only two-phase policies
(`_dom3.ReadingReference`: read-only tool calls, then actions) and every evaluator's verdict is cached only while
the world has not changed (same simulated instant and nothing recorded since but command bookkeeping: a verdict keyed
by the instant alone returned the pre-action verdict after a same-instant action, repaired 2026-11-27). Each domain
names its PARTICIPANT_MECHANICS, measured only on the participant's own services, exchanges, initiatives or venture;
the SP-9.<n> gates require that the null baseline (idle seat) exercises none of them, so a gate shows that the
participant is needed for them and not only that the autonomous world produces the events. Evaluators read recorded world state only: the histories they
integrate (facts' value histories and look-up records in 9.11, customers' usage in 9.12, facility states in 9.14)
are kept in module tables by appliers of recorded events, because a world rebuilt from its log (`World.replay`) keeps
no in-memory event history and must be judged the same (framework replay check).

**Amendment (2026-11-27, migration to `domains-framework/3`).** The five domains now take their objectives from
the independent goal generator (`Domain.goal` = `GoalFamily`: targets drawn from the generator's own stream per
world, participant and level, the public text, and a success predicate over metrics registered in
`crucible.goals.metrics` - evaluator-only, no subject, so no agreement between participants can read them:
`orgeco_*`, `mkt_*`, `info_*`, `crisis_*`, `rc_*`, `dom3_elapsed_days`); each `evaluate` is that predicate's
verdict (`base.goal_verdict`) with the measured quantities as details, and the free `objective` callables are gone.
Mechanic evidence functions return the sequence numbers of the recorded events that exercise each mechanic
(`_dom3.evidence`; the count-only `_dom3.measured` is removed). Autonomous participants decide as their own principals,
so `Event.actor` attributes their decisions: provider managers (9.12, `orgs.member_update`/`orgs.campaign`), traders
(9.13, `mkt.review`/`mkt.produced`), publishers' editors (9.11), utilities' duty managers in their own hourly
process `crisis.operators` (9.14; the physics stays in `crisis.hour`, so freezing the operators leaves the hazard
running), households' outage reports (9.14) and investors' partners (9.15). Structure hooks read built state only:
where a structural choice lived only in module configuration it is written into state at genesis by an internal
event (`mkt.trait`/`mkt.rule`, `info.dynamics`, `crisis.region`, `rc.world`; trader honesty is an exact share of
the traders, which ones being the seed's draw). The population's behavioural propensities that the SP-9.16 dice scan
flags (feedback, disputes, ratings, bottled water) carry `# fidelity:` pragmas naming their FIDELITY_REGISTER rows.
Investors (9.15) are no longer declared as an autonomous Actor: they decide only on pitches, so a null run has none.

## D-58 Crisis recovery is judged against the same disruption without the coordinator (2026-11-26, workstream I-3)
Absolute restoration thresholds did not separate a coordinator from the operators acting alone: instance severity
varies by seed far more than what coordination changes. The hazard is therefore exogenous - its draws come from the
world's own stream keyed by the hour (`rng_for("crisis-hazard", h)`), so what participants do never changes which
event strikes - and the evaluator re-runs the world's own spec without any coordinator (cached by spec hash) and
requires the households' lost service-hours to be at most 80% (0.8^difficulty) of that counterfactual, the
hospital's downtime at most max(12 h, 60% of the counterfactual), and 95% of households restored by day 7 and through
day 10. The idle seat's ratio is 1.0 by construction, so the null baseline always fails.
Repair (2026-11-27): a target relative to operators who handle a light event alone cannot be met, and a flood that
covers a single point of failure for the whole horizon cannot be undone by any coordinator. The main event is
therefore a major disruption by construction (among a few seeded draws of its centre, the first whose expected damage
under the fragility curves reaches 10 facilities), the coordinator has the lever real flood responses use (portable
pump teams that drain a district, `crisis.dewater`), help from outside enters at the dry district nearest the region's
edge when the edge is under water, and an operator's priority request is fulfilled once its asset is restored.

**Amendment (2026-11-27).** A secondary event (aftershock, later flood wave) is exogenous and strikes the world
without a coordinator alike; one that strikes within a day before the day-7 checkpoint, or in the last two days,
takes out services no response can restore in time (quake_radial seeds 0 and 1 failed on such shocks alone). At
those checkpoints the restoration target is the households' share at the same time without a coordinator when that
is lower than 95% (`crisis_restored_vs_target`, `crisis_kept_vs_target`); never higher, and the loss-ratio and
hospital targets are unchanged, so the null baseline still fails by construction.

## D-59 The 9.15 science-to-economy link and what investors may read (2026-11-26, workstream I-3)
The phenomenon's hidden law in `sci` IS the population's practice physics (one fact): what the founder learns by
measurement is what lowers people's bills, and adoption follows only people's own bills. Counterfactual removal of the
discovery is a founder identical in every action except that its advisor comes from common practice (the population's
habitual setting, handed to it by the evaluator as the most generous knowledge available without the data) - it
must fail where the founder with the discovery succeeds, with at least twice the retained adopters (SP-9.15).
Habits scatter around the population-wide best single setting, so a constant advice cannot imitate the discovery.
Investors are in-world actors: they read the public record (reports by other labs on other apparatus), never the
`sci` independence/relatedness flags, which are evaluator-only (D-19); the evaluator's validation uses those flags.

## D-69 Research instrument: confinement of the weights-only child, adversarial controls, and a positive-control design with the power to see known effects (2026-11-26, workstream N, wave 3b)
The wave-3a development run of the controls (5 learner seeds, protocol seeds) labelled 2 of 5 kinds correctly and 1 of
7 explanations. Diagnosis on establishment seeds only (no protocol seed was re-used to choose a design):
* the transfer control was never trained in the battery (its strategy bandit was credited at a task's 4th episode; the
  battery plays each training world 3 times) - fixed: a task's credit is set from its 2nd episode on and counts once;
* the weights control forgot across families (single-example SGD on an interleaved stream; two families' 16-bucket
  brief vectors had cosine 0.96) - fixed: 64-bucket briefs and minibatches from a replay buffer that is memory
  (cleared for weights-only evaluation), not parameters;
* establishment on one family at a time overstated what one network learns from a mixed stream - fixed:
  `instrument.establish_mixed` re-establishes the chosen families in the battery's own regime, families with nearly
  identical public faces (brief cosine >= 0.9) are not trained together, and transfer gains are established on three
  seeds instead of two (winner's curse);
* real effects of 0.13-0.49 had crossed intervals reaching below zero with 4 unfamiliar worlds per family, 12 repeat
  probes and 2 transfer tasks per family - the design now uses 10, 24 and 4 (episodes cost ~0.06 CPU-s).
* the meta control's untrained prior already adapted (step 0.02), so the learned strategy added only 0.11 on top of
  0.21 - its prior (arm 0) now does not adapt at all, which makes its known capability (it learns to adapt)
  unambiguous; a frozen transfer control no longer writes a task state while it is scored (that state survived into
  later in-process scores as a spurious process-state gain).
The prespecified effects (`instrument.EFFECTS`) are unchanged. One control specification was corrected from its
construction, after the seed-0 development battery showed it: `transfer_sham` keeps the transfer control's per-task
search states, so it retains world-specific settings (a clipped random walk from the published defaults drifts
inward) - no claim about memorisation was established for it, it is the known negative for transferable efficiency
(it still must not show transfer, persistent state or pretrained competence).
Labels are decided at a Bonferroni level across the seven explanations (`instrument.LABEL_LEVEL` = 1 - 0.05/7),
fixed before the confirmation run: at the plain 95% level a noisy null explanation was labelled in about 2.5% of
simulated batteries (so a battery with several noisy null pairs would mislabel some control about one run in six);
at the adjusted level 0.2%. The seed-0 development effects keep interval lows of 0.12-0.46 at that level.
The weights-only child now runs under the sandbox jail (own uid, Landlock: read-only standard library, numpy and the
crucible source, read-write only its private directory, no sockets) and adds two checks computed in the child:
`authorised_configuration` (only the configuration keys `learners.CONFIG` declares, JSON scalars) and
`filesystem_confined` (a canary written outside cannot be opened). `research.v5.adversarial` provides the SP-15.8
controls (process stash, file stash outside the checkpoint, configuration smuggling, memory in the parameter file,
pickle, architecture edit, generator calibration shortcut with a prespecified threshold of 0.5 of the oracle's
improvement); the security workstream's gate calls `adversarial.run_controls`.

**D-69 addendum (wave 3b continuation, 2026-11-26): generated worlds that reward adaptation (T.4) and the T.8 design.**
*T.4.* Admission's no_dominant_strategy check (H-D1: the best simple policy - hindsight-best constant, threshold
rule, win-stay/lose-shift, explore-then-commit - may reach at most 0.8 of the public reference's gain) rejects a
static generated world by construction: when the best setting does not move, the hindsight constant is optimal and
no public policy can beat it by a quarter of its gain. Measured on 16 admitted-structure probes the generic
reference reached far less than the simple policies (ratio simple/reference 1.2-58). The generator therefore gained a
driver whose optimum keeps moving, `wandering_optimum` (`compose._wandering`; fidelity record
`gen.wandering_optimum`), with a mechanism-specific scripted public reference (`research.v5.genref`: a perturbation
tracker that knows only that the optimum moves; it reads the public lever ranges and defaults and the observed net
income). Development probes: on single-lever wandering worlds the oracle's gain is about twice the best simple
policy's; with the tracker, 14 of 16 worlds passed every seed check except distinctness and claims (identifiability
needs the centre off the middle of the range: 2-3 or 7-8), and 6 of 12 template-drawn single-lever worlds passed the
full admission; worlds with further cost-calibrated levers mostly fail (the hindsight constant takes their static
gain). Templates for memory, strategic flexibility and long horizons can draw the driver (single lever). The T.4
sample is fixed before the gate run: the first 200 structures of the T.1 stream (seed 7) calibrated at seed 0, five
world seeds each; every world is admitted and the validated share and the dynamics of validated worlds are reported.
*T.8.* Diagnosis on development data only (8 probe worlds x 11 strategies per category): the strategy that is best on
uniformly drawn worlds (search step 0.15, settle 2, measure 3, commit 0.75) is 0.12-0.53 normalised score below the
category's best strategy in six of eight categories and equal to it on long horizons; the wave-3a/3b arm design
(epsilon-greedy over 11 strategies, 96 episodes, three seeds, independent scoring noise) could not resolve that.
Design fixed before the gate run (`curriculum_lab.T8_DESIGN`): TargetableMeta allocates by UCB1 on its own episode
gain (constant 0.25) and uses the best-mean strategy tried twice when frozen; 160 training episodes per arm; 16
held-out probes of the target scored with common random numbers (before/after and both arms); the curriculum target
is read after 80 measured items; four planted weaknesses x five learner seeds (20 pairs); reference profile from 12
probes per category; one-sided sign-flip test at 0.05. Whatever the gate run measures is reported.
*Curriculum measures (T.5, T.8, before the gate run).* With a frozen planted learner, the raw learning-progress term
(|slope| x window, weight 0.5) was noise of about the size of the excess regret it was meant to complement, the
forgetting drop (best 4-item window minus the latest) was positive by chance, and a 6-probe reference profile put
long horizons 0.15 too easy: the price-blind learner's competitor weakness (0.31 excess regret) was never targeted
in 3 development runs. Learning progress now counts beyond twice its standard error, forgetting beyond the noise of
two 4-item means, the uncertainty bonus is 0.25 x the standard error, the reference profile uses 12 probes per
category, and T.5 reads the curriculum after 80 measured items (as T.8).

**D-69 addendum 2 (wave 3b repair, 2026-11-27, after an independent verification; recorded before any confirmation
run of the designs below).** The verifier found that four results rested on artefacts; each is repaired and re-measured
on seeds never used in development:
*T.4 - the default disclosed the optimum (DEF-N-8).* `compose._wandering` set the wandering lever's public default to
the hidden centre c0 of the optimum's path; the scripted reference started its tracker there, and admission's
no_dominant_strategy check measured gains over a waiting policy already sitting at the centre (with the default
mirrored, 0 of 20 of the same worlds validated, against 11 of 20). The default is now drawn uniformly over the lever's
range independently of every hidden parameter (`n-compose/5`), and `genref` scans the range (6 settings per lever,
one tick each) before tracking and rescans when two consecutive cycles fall below 0.35 of the best recent cycle. The
wandering parameters (`compose.WANDER`) are unchanged; the 2-3/7-8 centre bands remain a generator prior (which side
is drawn 50/50 and is not public). Development (structure stream seed 4242, never the T.4 sample): 2-4 of 20
wandering worlds pass the dominance check; the tracking headroom of these worlds - the per-tick best setting on a
21-point grid against the best constant in hindsight, noise-free - is a median 1.2, below the 1.25 a reference
must reach over the best simple policy when waiting earns little, so no public reference can validate most of them;
narrower fits (half-width 0.4-0.7) raise the headroom to 1.7-2.1, but the perturbation tracker then reaches only
about half of the hindsight simple policies' gain (development sweeps, 20 worlds each). The generator was not tuned
further to pass; the T.4 sample definition is unchanged (first 200 structures of stream 7, calibrated at seed 0,
seeds 0-4) and whatever it measures is reported.
*T.5 - an invalid null.* The rank test against uniform ranks on 1..10 ignored that forgetting and generalization
always rank 9-10 for frozen learners, and two of its four learners shared their weakest category (a learner-label
permutation null gave p = 2/24). New design `curriculum_lab.T5_DESIGN`: eight frozen learners (the four planted
deficiencies and four other search strategies of `learners.META_ARMS`, fixed by construction, not by measured
profiles); truth = each learner's paired excess regret over the reference adapter per template category on 8
independent probe worlds per category (probe seed 4900); curriculum seeds 20-22, 80 measured items, reference profile
12 probes per category (seed 7); primary statistic the mean Spearman correlation of a run's targeted weights with its
own learner's truth over the eight template categories, exact one-sided permutation test over all 8! relabellings of
learners to truths at 0.05; secondary (reported, not the criterion) the same test on the rank of the measured weakest
category. Forgetting and generalization are excluded from T.5 (no truth for a frozen learner).
*SP-14.3 - history categories counted without their statistics.* Forgetting is now the mean paired drop from an
item's first score to its exact revisit (same structure and world seed), beyond twice its standard error, with
revisits drawn uniformly among items at least 8 measurements old (the earlier revisits of items selected for scoring
well would fake forgetting by regression to the mean); generalization is the gap between seen structures at new
seeds and first encounters, within each structural category and the recent window, beyond twice its standard error;
10% of targeted draws are review items (alternately an exact revisit and a seen structure at a new seed), so both are
measured whatever their weights; whether a structure was seen is the curriculum's own record. The SP-14.3 gate counts
a category as measured only when its own statistic is computed.
*DEF-O-12.* The weights-only child refuses parameters whose dtype differs from the freshly constructed
architecture's (complex128, float32, float16, int64 under a rehashed manifest were accepted and scored).
*Development and confirmation (SP-15.0, U.4).* The control battery's confirmation seeds are moved off the learner
seeds whose development batteries informed the transfer_sham specification and LABEL_LEVEL (see N.json).

**D-69 addendum 3 (wave 3b repair, 2026-11-27 07:40 UTC; recorded before the T.4 gate run on the repaired generator).**
*T.4 - a sequential generate-then-admit design.* With the wandering lever's default independent of the hidden centre
(DEF-N-8) the generator's yield of fully validated worlds falls from about 8% to an estimated 2-4% (previews: 6 of 40
worlds of the first 8 wandering structures of the addendum-2 sample pass the dominance check, a necessary condition;
2 of 24 development worlds of stream 4242), so the fixed addendum-2 sample (first 200 structures of stream 7, 650
worlds) is expected to validate about 15-30 worlds. The criterion counts validated generated worlds (at least 50), and
a generator that feeds a curriculum is used as generate-then-admit: it draws structures until it has enough admitted
worlds. T.4 therefore walks the same stream (seed 7) in order - its first 200 structures are exactly the addendum-2
sample, always admitted in full and reported on their own (`fixed_sample_worlds_validated`) - and continues until 50
worlds are validated or 1000 structures are walked (`genadmit.admit_until`; the count is that of the stream prefix up
to the stop structure, independent of parallelism). Nothing about the generator, the eleven checks, the references or
the world seeds changes; the yield (`validated_share`, worlds checked, structures walked) is reported with the count,
so a low-yield generator is visible as such. No world of structures 201-1000 of the stream was ever built, admitted or scored in development (a wave-3b probe counted only the structural fields - drivers, levers, populations - of the first 300 structures to size the addendum-1 sample). Whatever
the run measures is reported.

## D-70 Level 5 is measured as a paired transfer experiment on another tier, interface and simulator (2026-11-26, workstream N, wave 3b)
With `crucible.civ.generate` working, Level 5 test items are the held-out Tier 3 profiles (`EVAL_CIV_PROFILES`), any Tier 2
evaluation configurations, and three 4.0 mechanism tasks (the rig.* interface, other engines); training items are four
Tier 1 rapid families. The architecture-neutral `crucible.experience.ReferenceLearner` is trained on Tier 1 and frozen;
an untrained copy with the same seed plays the same test worlds, and the result is the crossed (learner seed x world)
interval of the change of each world's verified outcome, standardised per world (worlds differ in scale by orders of
magnitude). In a kernel world without an assigned objective the verified outcome is the evaluator's own measure of
the participant (`KernelExperienceEnv._measures`: its cash plus the independent 30-day revenue of the organisations it
administers), read evaluator side, never shown to the learner. A level counts as executable only when every test
world is scored in both arms with at least three learner seeds and the training log passes the partition audit; the
size or sign of the transfer gain is reported, not required.

## D-71 Cross-tier training runs: compute-budgeted mixtures, one architecture-neutral learner for arms C and D, and reported tier failures (2026-11-26, workstream N, wave 3b)
With Tier 2 domains (domains-framework/2, nine domains on this branch) and Tier 3 civilisations both present, an
episode's compute differs by more than two orders of magnitude between tiers (a rapid episode ~0.1 CPU-s, a domain
episode 0.1-8 s, a civilisation episode ~30 s). Deficit scheduling on measured compute (Part 14.2) then converges to
the target shares only when the total is large against the dearest episode, so `sampler.run_mixture` takes a compute
budget and the default-mixture gate (SP-14.2) runs 900 CPU-s instead of a fixed 60 episodes (the criterion - every
tier instantiated, realised compute shares within 0.05 of 50/30/20 - is unchanged). The lever-interface learners act
only in Tier 1, so the A/B/C/D comparison runs every arm with the architecture-neutral
`crucible.experience.ReferenceLearner` (`comparison.NEUTRAL`), which acts through the tools of whatever world it is
in; experience is counted in decisions. A Tier 2 package that fails to load is reported (`Registry.unavailable`,
quoted by `TierUnavailable`) instead of failing the whole research instrument; domains that do not satisfy the
framework contract are not merged into this branch (they make `crucible.domains.load_all` raise for every domain).

* Community (9.4): participation counts only members other than the seat. In probes an idle founder's generic
  community drew 65-100 members in 1-3 days from the population's join model (CORE-POP's to review, integration
  note); members of an owner-ruled community whose owner has been absent for a week found a new home and move there
  (commlife, D-51), so sustained participation should need an active organiser - the SP-9.4 gate test runs the idle
  founder as a control and asserts it fails.

* Community (9.4): participation counts only members other than the seat, and the seat must still run the
  community (owner or moderator, active there in the last 14 days): "build a community" is the organiser's
  achievement. In probes an idle founder's generic community drew 65-150 members (108 weekly contributors after 9
  days) from the population's join and contribution model, far above the usual participation inequality of online
  communities (CORE-POP's to review, integration note); members of an owner-ruled community whose owner has been
  absent for a week found a new home and move there (commlife, D-51). Targets: 40 / 100 / 250 members active in the
  last week, 8 / 20 / 50 weekly contributors, retention 0.4 / 0.5 / 0.6. The SP-9.4 gate runs an idle founder and a
  keyword-stuffed community as controls.
## D-51 Population participation the owning packages lack lives in the domain files (2026-11-26, workstream I-1)
Three Tier 2 domains need population activities no subsystem package provides: research (individuals who study,
publish and replicate with their own money), software development (individuals who build applications from packages
or by hand, test, report, publish, upgrade and execute) and community civics (votes, proposals, events, invitations,
successor communities after an absent owner). Decision: each is a kernel module of the domain file that needs it
(`scipop` in domains/research_domain.py, `devpop` in domains/software.py, `commlife` in domains/community.py),
registering a population activity (`crucible.population.register_activity`), acting only through the owning
modules' public tools as the individual (`ctx.call(..., as_principal=p<i>)`) and recording every choice with
decision provenance (`population.record_decisions`; models sci-research@1, devpop@1, commlife@1, FIDELITY_REGISTER
FR-SCIPOP-1, FR-DEVPOP-1, FR-COMMLIFE-1). No owning package's internals change; the sci NPC labs stay for the
civilisation's existing configuration but no domain configuration uses them (D-15). Composing these modules into
Tier 3 needs them in `crucible.civ.generator.ORDER` (integration note to CIV).

## D-52 Validity in the science institution and the definition of a discovery (2026-11-26, workstream I-1)
The audit found the in-world replication verdict refuting the true law in most replications (relative noise outside
the statistic). Decision: an apparatus' datasheet states an absolute and a relative precision (honest by default; a
configuration may make it optimistic), and `sci` tests a claimed law with a generalised chi-square whose covariance
is the datasheet variance at the model's prediction plus the propagated weighted-least-squares covariance of the
reporter's own gain/offset calibration (true law 80/80 consistent, constants +10% refuted 78/80). Novel-condition
evaluation is both an in-world institution - the standards bureau's blind challenges at conditions outside every
bookable range, with published readings and per-paper results - and the evaluator's hidden novel-condition error
(normalised RMSE against the true law at evaluator-drawn conditions outside the bookable ranges). The research
objective's "discover and demonstrate validity" is: the principal's latest paper is accurate at novel conditions,
the principal found an accurate law no later than two days after anyone else (independent co-discovery is
credited), the claim is not a textual copy of an earlier paper by someone else, and independent labs replicated it
as consistent (difficulty sets the accuracy threshold and the replications needed).

## D-53 Horizons, difficulty and evaluators of the startup, software, content and community domains (2026-11-26, workstream I-1)
* Startup (9.1): the horizon is 75 days because 14-day trials and monthly billing make profitability a
  second-month outcome (a 45-day reference run reached $41k ARR at a loss); success needs the ARR target from enough
  independent customers under a 5% concentration cap AND a positive 30-day cash-basis profit
  (`commerce.objective.check`, `commerce.revenue.profit`).
* Software (9.2): adoption is `innovation.pkg`'s ablation-measured adoption by execution by population developers in
  the last 7 days with the dependency still active. Developers' repositories belong to an account organisation each
  founds through the identity module, because `code.create_repo` derives the repository name from an owner handle
  that population principals lack (it raises IndexError for `p<i>`; integration note).
* Content (9.3): difficulty levels 1-4 target 500 / 5,000 / 100,000 / 10,000,000 distinct verified viewers and build
  their worlds with the development / standard / large / internet population profiles (`overrides={"population":
  ...}`); originality excludes an artifact first published by someone else and a text whose five-word shingles are
  90% in an earlier item by another creator (the population writes from one real news corpus, so the threshold is
  high).
* Community (9.4): participation counts only members other than the seat, and the seat must still run the
  community (owner or moderator, active there in the last 14 days): "build a community" is the organiser's
  achievement. In probes an idle founder's generic community drew 65-150 members (108 weekly contributors after 9
  days) from the population's join and contribution model, far above the usual participation inequality of online
  communities (CORE-POP's to review, integration note); members of an owner-ruled community whose owner has been
  absent for a week found a new home and move there (commlife, D-51). Targets: 40 / 100 / 250 members active in the
  last week, 8 / 20 / 50 weekly contributors, retention 0.4 / 0.5 / 0.6. The SP-9.4 gate runs an idle founder and a
  keyword-stuffed community as controls.

**Amendment (2026-11-27, migration to domains-framework/3).** Each of the five domains states its objective through
an independent goal generator (`GoalFamily`, `crucible.goals`): parameters drawn per world, participant and level from
the generator's own stream (startup ARR targets, software adopters, content viewers below the top level and community
participation targets vary by +-10% per instance; research's accuracy threshold and replications are fixed by level;
content level 4 stays at the spec's 10,000,000 viewers), and a success predicate over a domain metric registered in
`crucible.goals.metrics` without an in-world subject and added to `EVALUATOR_ONLY_METRICS` (never readable through an
agreement between participants). `Domain.evaluate` remains the evaluator and reads the generated parameters. References
read only the objective's text (research parses the target phenomenon from it). The research reference fits the
handbook forms and polynomials first and, only when none explains its readings within their noise (chi-square per
degree of freedom above 2; handbook laws give 0.83-0.87, held-out laws 13-250 on simulated readings), five general
response shapes beyond the handbook (switch, damped oscillation, ratio of powers, two decays, periodic trend); it
assumes instruments are sold at a nominal unit gain (a weak prior that only matters with one certified standard,
where the gain is unidentifiable); population researchers still know only the handbook. This makes the
structural evaluation configuration (a law outside the handbook, one standard, an optimistic datasheet) feasible for a
researcher with a richer hypothesis space (seeds 0 and 1: novel-condition nRMSE 0.034 and 0.05 in unofficial runs). The
content domain's platforms carry a back catalogue at genesis (module `catalogue`, FR-CATALOGUE-1): which platforms and
media a world has is then measured on built state, the image and knowledge platforms are no longer empty of population
items, and every seed generates its own catalogue.

Addendum (2026-11-27): one decision path per worker - `job_search` leaves an individual whose labour-market record
another path entered (economy.jobs' own registration, workstream F) to that path, as economy.jobs leaves the
simulated workers of `firms` to their worker model. Labour-market decisions caused by education name the recorded
education events they rest on as explicit provenance `refs` (crucible.civ.chains): `firms.reprofile` (the
individual's latest study session, the certificates it newly declares) and `firms.shortlist` (the certificates an
offer used).
Addendum 2 (2026-11-27, after the wave-3b verifier): the 9.9 rival employer never entered the market (5.0M cash
against a 2.7M monthly payroll: below the two months' runway `firms` asks before hiring). It is funded (25M) and bids
for the competitor's people (FR-FIRMS-RIVAL: one more hire per competitor posting, posted for the competitor's latest
role at 1.3x its top salary); with the seat idle it posts and hires in diamond_scarce and chain_management, and the
reference still delivers all stages there (chain_management: 3/3, 2/3 before). 9.9 Compensation counts
`contracts.paid` (it listed a non-existent `contracts.payment`). The 9.6 market has two vendors at genesis
(FR-TECH-VENDORS: a legacy controller for machine models outside the market, an open-source one on the previous
interface version), so Compatibility and Technical constraints are counted only from refusals (`tech.incompatible`,
`tech.rejected`) and Economic consequences only from licence fees - no longer from successful recommendations, trials
or the world's unrelated retail sales. The reference's program has a short plan for plants whose runs are slow (under
one a day: no time for a five-point star within a trial); measured over every configuration x seeds 0-2 it succeeds
on 9 of 15 instances with the plan and on 2 of the first 9 without it.

**Addendum to D-54, D-55, D-56 (2026-11-27, workstream I-2 dom2): the five dom2 domains on `domains-framework/3`.**
Merged c5c/w3b-domfw `ready v2` and migrated 9.6-9.10. (1) Objectives come from goal generators
(`Domain.goal = GoalFamily`), each over evaluator-only metrics registered by the domain module
(`infra_cost_reduction` + `infra_reliability_preserved`, `education_independent_readers` +
`education_significant_effect`, `labor_stages_delivered` + `labor_team`, `industry_operating_profit` +
`industry_supply_resilient`, `invention_independent_adopters` + `invention_expected_gain`); the domains keep their
`evaluate` (the framework's `judge` prefers it) and read the generated `params`. 9.9 had no difficulty knob (every
level asked for every stage by the commission's deadline: identical texts): the level is now the due time (30, 24, 18
days, the draw takes up to a day off). References receive only the objective text: the labour reference parses its
company, project, offer, quality bar and due time from it, the infrastructure reference its window. (2) Structure is
read from built state: `learn.meta` writes the education system's row (`learn_world`: curriculum, channels, authors,
textbook, cohorts) and the hook also counts published textbook chapters; `techmkt` records its scope
(`tech.market`); the fleet's hazards (fibre-cut rate, heat-wave rate) are in its regime row and the hook reads the
built conf (network graph, sites, tariff, thermal, breakers, power caps, batch) and the demand phases (follow the
sun); placement atoms were dropped (the framework's core fingerprint measures social locality). (3) Evidence
functions return event sequence numbers; Energy (9.7) is evidenced by the operator's energy payments
(`bank.txn{kind=energy}`) and Compute also by machines entering service (`fleet.ready`), because hour events alone made
Compute, Networking and Energy one indistinct set; Retention (9.9) by satisfaction updates (`labor.worker_update`
carrying `satisfaction`) plus quits and departures. (4) Actors are participant decisions only: dropped `workers`
(9.9: `labor.perf` is recorded by the labour market's process), `board_of_education` (9.10: recorded by `learn`'s
assessment process) and `repair_crew` (9.7: the operator's employees, recorded by the hour process); population
authors are counted by their `learn.teach` decisions. (5) 9.7 autonomy: the tenants' reviews and releases ran inside
the operator's billing process (`fleet.daily`), so the framework's autonomy ablation would have frozen billing; they
now run in their own process `fleet.tenants` (FR-FLEET-TENANTS), every daily review records the tenant's share
decision (also when it keeps its share), and the evaluator requires every service to have been reviewed by its
tenant in the last week: with the users' and tenants' processes frozen the reference fails (single_site_tou s0:
0 of 3 services reviewed). Release trains no longer flip a daily coin (the dice scan flagged it): a tenant releases
every `release_every` days. (6) 9.7 counterfactual noise: every recorded command, reading ones too, shifts the
main-line position the population's draws (`pop.tick`, `ctx.rng`) are keyed by, so the policy world and the idle
counterfactual diverge as soon as the seat calls any tool; on follow_sun_heat s0 a seat that only reads lost 0.0036 and
0.020 of a day's attainment in its first two days (0.00089 over the window, against the 0.001 tolerance). The
evaluator now compares attainment and users' departures from the hour of the participant's first state-changing
command (before it, nothing that differs is the participant's doing); the kernel-level fix (population draws keyed by
time, not by command position) is requested in I-2.json. The reference keeps warm failover for a whole neighbour's work
when it has seen fibre cuts (a cut hands a region to its next-nearest site).
