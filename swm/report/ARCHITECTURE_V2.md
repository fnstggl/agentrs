# SWM v2: architecture, integration contracts and acceptance tests

Status: **draft 0.5** (2026-12-10; 0.5: §15 round 3, port-first recreation of the NeoCognition loop; 0.4: §9.1 acceptance status after wave 3; 0.3 2026-12-09: 0.3: all wave-1 reports in, §7 E3 decision, sandbox closed; 0.2: §6 rewritten from the skills diagnosis, audit and environment findings folded in), by the Phase II lead architect. Written while the six wave-1 teams were still
running (audit, hermit, skills diagnosis, predictive WM, environments, knowledge repository). As of draft 0.3,
every wave-1 report is in and every section has been filled in from those reports.

Grades follow `ARCHITECTURE_SPEC.md`: **V** verified (ran or source), **S** strongly supported, **I** inferred,
**O** our own design decision. Nearly everything below is **O**. NeoCognition published no code or schemas
(A §1), so v2 is not "NeoCognition's architecture" either.

## 0. Where v2 starts

* **Baseline, frozen.** `swm/src/swm/` at commit `06f7c4e` is *SWM v1*. Its behaviour, results and negative
  findings stay as published: it ties consolidated notes on held-out banking_l2 (−3.4 [−9.1, 2.3]), the F11 exam
  fails, and AutomationBench admitted 0 skills. v1 is one of the comparison conditions (§10). All v2 code lives
  in `swm/src/swm2/`. v1 code is imported, never edited.
* **What v1 is.** A prompt-only structured policy learner: rules with evidence and status, an LLM-free tool map
  and an experiment agenda. All of it is rendered into the executor's prompt. v1 lacks the following:
  1. predictions that could be falsified;
  2. any admitted executable skill, so there is no System 2 → System 1 transition;
  3. learning below the episode level;
  4. retrieval that scales (the top-k rules are rendered every time);
  5. any test that its knowledge, rather than the frozen model, does the work, beyond the (failed) F11 exam.

## 1. Design principles (each traced to evidence)

1. **Knowledge must be falsifiable to be revisable.** v1's rules are prose and are judged by an LLM. In v2, an
   item that can be a predicate *is* a predicate: a transition rule, a skill pre- or postcondition, or a judging
   rule over a trace. It is scored mechanically against logged observations. D §1.5 found in-context rule
   induction inconsistent (S), and recommended mechanical grounding.
2. **Skills are admitted on independent evidence.** A skill's own return value never counts as evidence of
   success. Admission requires the skill to be re-run in an isolated, reset environment and the end state to be
   read back through the environment's read actions. CUAWright replays only answers and never checks side
   effects (J §1.6, V). SkillWeaver counts "raised no exception" as a pass (B §1.4, V).
3. **The repository is files plus code under version control.** This follows hermit's git-tracked world-model
   directory (I; Apache-2.0) and the blog's "structured files and code" (V claim). Every change is a commit with
   provenance. Rollback, history and diff come free, and compression is non-destructive by construction.
4. **Push little, pull on demand.** The executor gets a bounded briefing scoped to the task, plus tools to search
   and read entries, ask the world model for a prediction, and run skills. The whole repository is never placed
   in context.
5. **Learning at four time scales.**
   - **Action**: LLM-free, on every step.
   - **In-task**: triggered by surprise; one cheap call.
   - **Post-task**: the agentic learner.
   - **Consolidation**: periodic.

   Every update is used from the next action on (blog §4, V claim).
6. **Separate the teacher from the executor, and charge for both.** Every condition reports the learner's and the
   executor's tokens and dollars separately (v1 already does this; v2 keeps it).
7. **Never trust learned code.** It runs under OS-level isolation:
   - no network;
   - its own PID and mount namespaces;
   - rlimits on CPU, address space, files and processes;
   - a read-only view of the repository;
   - environment access only through a capability broker that enforces the declared action set.

## 2. Overall structure

```
                    ┌──────────────── World-model repository (git; swm2.knowledge) ─────────────────┐
                    │ map/       per-action transition models (code + YAML), entity schemas          │
                    │ knowledge/ policies, conventions, judging rules, mechanisms, exceptions (md+YAML)│
                    │ skills/    admitted programs + specs + regression cases (py + YAML)             │
                    │ wm/        hypotheses (competing), transition log index, calibration            │
                    │ meta/      docket (open questions / experiments), journal, scope tree           │
                    └─────▲──────────────▲───────────────────▲──────────────────────▲──────────────┘
           brief/search/ │  predict/     │ observe(transition)│ commit(edits, prov)  │ run/admit/regress
           read          │  check_pre    │                    │                      │
 ┌───────────────────────┴──┐   ┌────────┴────────────────┐   ┌┴──────────────────────┴─────────────────┐
 │ Runtime (swm2.runtime)   │   │ World model (swm2.wm)   │   │ Learning engine (swm2.learner)          │
 │ executor LLM + tools:    │──▶│ predict(state, action)  │──▶│ L0 action: surprise → docket (no LLM)    │
 │ env actions, swm.search, │   │ → distribution, rule ids│   │ L1 in-task: hypothesis + probe (1 call) │
 │ swm.read, wm.predict,    │◀──│ observe → surprise score│   │ L2 post-task: agent edits repo, proposes│
 │ skill.run, notes.scratch │   │ competing hypotheses    │   │    skills (tools: repo, sandbox tests)  │
 └───────────┬──────────────┘   └─────────────────────────┘   │ L3 consolidate: merge, abstract, regress│
             │ actions                                         └───────────────▲─────────────────────────┘
 ┌───────────▼───────────────────────┐   ┌────────────────────────────────────┴──────────────────────┐
 │ Env adapters (swm2.envs)          │   │ Skills (swm2.skills) + Sandbox (swm2.sandbox)              │
 │ step-level: AppWorld, AutomationB,│   │ synthesize from traces → static check → sandboxed replay on │
 │ SLB (step), dev sim; block-level: │   │ reset env → independent state checks → regression set →    │
 │ SLB Method adapter (comparability)│   │ admit / repair / compose / deprecate on drift              │
 └───────────────────────────────────┘   └────────────────────────────────────────────────────────────┘
```

## 3. Packages, owners and contracts

Each package belongs to one team. Packages interact only through the contracts in `swm/src/swm2/contracts.py`
(typed dataclasses and `Protocol`s). The contracts are fixed after wave 1 reports, so they can adapt to what the
wave-1 teams actually built.

| Package | Owner | Responsibility | Status |
|---|---|---|---|
| `swm2.sandbox` | hermit team (wave 1, done) | Isolated execution of learned code and tests: namespaces, rlimits, a capability broker | done: 40 tests (P2_hermit §1) |
| `swm2.knowledge` | knowledge team (wave 1, done) | git repository, schema (hermit-derived, attributed), briefing, search, read and recall, versioning, docket, consolidation primitives | done: 76 tests; CONTRACT.md |
| `swm2.wm` | predictive-WM team (wave 1, done) | Entity and state tracking from observations, transition hypotheses (code), prediction, surprise, revision, calibration | done: 37 tests; P2_predictive_wm §4 |
| `swm2.skills` | skills team (wave 2, **running**) | Synthesis, generalization, admission with independent checks, repair, composition, selection, drift handling | design: §6 (from P2_skills_diagnosis §4) |
| `swm2.learner` | integration team (wave 2, **running**) | The L0–L3 loop; engine variants (single-call, tool-using agent, coding-agent Evolver, hierarchical) | design: §7 |
| `swm2.runtime` | lead (done: loop + plugin contract) → integration team | Executor tools, briefing injection, in-task scratch memory, System-1 routing (skill vs LLM) | design: §8 |
| `swm2.envs` | integration team (wave 2, **running**) | Step-level adapters (AB dev, toy env with a drift switch; later AppWorld and tau-bench dev) and the SLB block adapter | environments fixed by P2_environments §4 |
| verification | independent team (wave 3) | Acceptance tests A–J from source and traces | §9 |

### 3.1 Core records (contract summary)

* `Transition(env, task_id, step, action, args, ok, observation, obs_digest, t, state_before_ref, state_after_ref)`.
  This is what an agent sees, and nothing more. `state_*_ref` point to the observable state tracker's snapshots
  (§5.1), never to simulator internals.
* `Prediction(action, args, outcome_dist{ok/error-class → p}, effects[(entity, attr, value, p)], return_shape,
  rule_ids, confidence, source ∈ {rules, llm-fallback, prior})`.
* `Surprise(transition, prediction, score = −log p(observed), kind ∈ {error, effect, return, missing-effect},
  rule_ids_contradicted)`.
* `Entry(id, kind, scope, title, body, predicate?, status, version, provenance[evidence refs], links{supersedes,
  contradicts, refines, uses})`.
* `SkillSpec(name, signature, pre[predicates], post[predicates], effects[declared writes], body(code),
  provenance[source transitions], status ∈ {candidate, admitted, deprecated}, regression[cases], stats)`.
* `Evidence(kind ∈ {transition, feedback, test-run, exam}, ref, polarity ∈ {support, contradict}, t)`.

## 4. The learning loop at four time scales

| Level | Trigger | Who | Cost | What it may change |
|---|---|---|---|---|
| L0 action | every executor step | `wm.observe` (no LLM) | 0 | hypothesis support and contradiction counts; surprise → docket item; observed-state tracker |
| L1 in-task | surprise score ≥ τ, or the same error twice | one learner call (cheap model) | ≈ 1 small call | a scratch hypothesis plus a suggested probe or alternative, added to the executor's next turn; a docket entry |
| L2 post-task | end of task, with the feedback the protocol allows | learning engine (§7) | 1–N calls | repository entries, WM hypotheses, skill candidates (→ admission), experiments for the docket |
| L3 consolidation | every K tasks, or when the repository exceeds a size budget | learning engine + mechanical passes | bounded | merge, dedup, abstraction into mechanisms, contradiction resolution, skill generalization, regression of every admitted skill, a regenerated briefing |

**Targeted experiments.** Docket items carry a hypothesis pair and a proposed discriminating probe. When a probe is
safe (read-only, or allowed on a practice instance), the runtime may schedule it. The order is by expected
information gain: the entropy of the competing hypotheses' predictions on the probe. v1's agenda is the
prose precursor of this.

**SLB block protocol.** The official SLB `Method` sees a block of 12 episodes and returns context, so L0 and L1
cannot run *inside* the official executor. For comparability we keep the block adapter: L2 and L3 run on block
updates, and L0 is replayed over the block's logged trajectories. In-task learning (criterion E) is demonstrated
in step-level environments, where we own the executor loop. This limitation is reported, not hidden.
**Answer (I_hermit §358, P2_hermit §4 #2; S).** The official `Method` interface offers only `context()`. hermit's
pull tool `wm(name,args)` is an *extra tool channel*, added through hermit's own SLB agent wrapper and not
available to leaderboard methods. Our v2 SLB adapter therefore runs **push-only** for the comparable condition.
A pull-tool variant may be reported as a separately labelled arm.

## 5. Predictive world model (`swm2.wm`)

**Prototype result (`archaeology/P2_predictive_wm.md`, V, $0, prequential on SLB dev records; not held-out).**
- Typed-literal rules plus sandboxed program hypotheses are scored against every stored transition. Each is
  weighted as a Bayes factor against a frequency baseline. Prediction is a sleeping-experts mixture that
  abstains below 0.5.
- On retail_l1 it beats the strongest baseline (frequency by signature):

  | | WM | baseline |
  |---|---|---|
  | reward accuracy | 0.895 | 0.836 |
  | reward log-loss | 0.285 | 0.493 |
  | effect accuracy | 0.801 | 0.735 |

- On banking, accuracy equals the baseline and log-loss is better. Shape accuracy is slightly worse.
- Across 33 dev runs, the WM has the best reward log-loss in 29 runs.
- With block-delayed feedback, banking reward log-loss is *worse* than the baseline (0.547 vs 0.481).
- Toy environment: BALD probe selection finds a hidden threshold in 5–13 probes. Random probing has a median of
  30–40.
- Settings fitted on these same dev streams are declared in its §5.2.
- No live check of predictions against the environment yet; no LLM proposer run yet.

The design commitments, O:

1. **Observable-state tracker.** An entity store built only from observations: entity type, id, attributes, and
   the step last seen. Read actions refresh it. Write actions *predict* a delta, and the next read checks the
   prediction. There is no access to simulator state.
2. **Transition hypotheses as small programs.** `applies(state, action, args) → bool` and
   `predict(state, action, args) → outcome`. Two sources propose them:
   - **mechanical inducers (no LLM):** return schema, argument formats, error codes conditioned on argument and
     state features, fields that change;
   - **LLM proposals:** semantic mechanisms written as code.

   Both are scored prequentially on the transition log.
3. **Competing hypotheses are kept**, each with a Beta posterior over its predictive success, and a
   description-length prior that breaks ties toward simpler code. A prediction is a mixture over the hypotheses
   that apply. Its calibration (Brier score, ECE) is tracked per action.
4. **Discrepancy → revision.** A contradicted hypothesis loses weight. A hypothesis contradicted repeatedly is
   retired, but kept in history. Surprises cluster into docket items that drive new proposals. A sudden change
   in surprise rate on an action marks *drift*, and recent evidence then gets more weight than old evidence.
5. **Counterfactual queries.** `predict` runs on any hypothetical state. The executor can call it as a tool
   (`wm.predict`) before an irreversible action, and skills use it for precondition checks.
6. **Business knowledge is predictive too.** Policy and judging rules become predicates over a trace that predict
   feedback (for example, "a refund over X without approval → failure"). They are scored against feedback the
   same way. Rules that cannot be written as predicates stay prose, are marked `predicate: null`, and their
   evidence is judged by an LLM, as in v1.

## 6. Executable skills (`swm2.skills`)

The diagnosis (`archaeology/P2_skills_diagnosis.md`) is done, and its §4 is the pipeline the skills team builds in
wave 2. Its root causes (V):
- the v1 admission gate was **off** in the AB pilot;
- the v1 gate, replayed offline, would have admitted 5 of the 6 skills, but it cannot detect hard-coded literals,
  string-built JSON or different request bodies;
- the skill-tool schema mistyped lists and booleans;
- 4 of the 7 skill-learner calls were silently lost to truncation.

The pipeline, with the diagnosis amendments applied (O):

1. **Capture** full primitive traces (untruncated observations).
   **Discover** LLM-free *effect units*: each successful write plus the backward data-flow slice of the reads whose
   values it uses. A family is the same unit key seen in 2 or more traces. Whole-task candidates are recurring
   sequences of unit keys. On AB, single effects recur heavily (for example 41 of 87 dev tasks send an e-mail), while
   whole-task patterns are rare.
2. **Synthesize** one call per candidate unit, in v1's `call` / `require` / `check` dialect, with dict bodies,
   typed annotations and a JSON-schema output. `finish_reason` is persisted; truncation is retried once and
   otherwise logged as a failure, never dropped silently.
3. **Generalize** by anti-unification over 2 or more instances. A single-instance candidate must pass the
   *literal-provenance check*: every literal copied from a source observation becomes a parameter or a run-time
   read.
4. **Validate** with a ladder; nothing is a tool until admitted.
   - **S** is a static gate: AST, name resolution against the exact runtime namespace, effect extraction,
     catalogue grounding, body fields, literals.
   - **L1** replays on a fresh copy of the source instance. It checks normalized request equivalence plus
     `post` read-backs through the agent's own read actions.
   - **L2** runs on 2 or more *other* dev instances containing the same unit key. On AB there are no true
     re-instances of the same task, so "differs from the source" means other tasks.
   - **Undeclared side effects** are refused *before the fact* by the capability broker, not detected by a diff
     afterwards: write-only services have no diff the agent can observe.
   - **Write-only services:** read-back is available for at most about 94.5% of graded AB effects. For the rest,
     `post_kind = request-equivalence`, and the route is capped at `advise` until L3.
   - **Harness record diffs** are logged as an audit channel, never as a gate.
5. **Repair** gets at most 2 rounds × 2 draws, on the failing case, the broker log and the read-backs. An admitted
   version is never replaced by an unverified one. A version bump resets the evidence.
6. **Compose:** a composite's effects are the union of its components'. Admission re-runs the components'
   regression cases.
7. **Select and route.** Retrieve, then check applicability by testing `pre` on the observable state.
   - `advise` at `admitted_L1`: shown as a suggestion, not a tool.
   - `execute` at `admitted_L2` when `pre` holds.
   - `trusted` after k = 3 successful uses.
   - The executor prompt prints each skill's evidence level. "Tested" is never printed without evidence.
8. **Maintain:**
   - static re-grounding when the API catalogue changes;
   - regression re-runs when the WM reports drift on a touched endpoint;
   - a failure in use → `suspect` → repair → `retired` after the third failed repair (its documentation
     returns to prose knowledge).
9. **Provenance:** the admission API rejects any candidate without learner provenance (`learner_run`,
   `source_transitions`, `llm_call_ids`). The verification team checks the git log of the repository.
10. **Isolation:** skill code runs in `swm2.sandbox` with these properties:
    - a mount-namespace root that is an empty tmpfs, with the root remounted read-only;
    - no network;
    - a separate PID namespace;
    - no capabilities;
    - rlimits plus cgroup limits;
    - a scrubbed environment.

    Every environment action goes through the broker in the parent process, which enforces a per-skill allowlist
    and budget. The audit's escapes (`raw/P2_audit/`) are regression tests.

**Where skills are tested.** ServeLearnBench episodes are single decisions: 836 of 836 banking dev tasks have one
reference write (P2_environments, V). Skills have nothing to compress there. Criteria C and D are therefore
demonstrated on AutomationBench development tasks first, and on AppWorld train/dev second (median 34 API calls per
task, 3 variants per scenario).

## 7. Learning engine (`swm2.learner`)

**Candidate engines** (an O design; the choice comes from measurement, §11.2):

| Engine | Description | Pros | Cons |
|---|---|---|---|
| E1 single-call | v1-style JSON edit per episode | cheap, model-agnostic | v1 shows its limits (no testing, no code) |
| E2 tool-using learner agent | multi-step loop: repository search, read and write, `wm.test(hypothesis)`, `skill.propose / admit`, `sandbox.run` | tests its own claims; model-agnostic through `LLMClient` | more calls per task |
| E3 coding-agent Evolver | hermit-style: an external coding agent edits the repository in a sandbox under a contract | the strongest published SLB result (hermit, claimed; leak L1 possible) | runs here (Claude Code through the `LLMClient` bridge, in `swm2.sandbox`); $0.05–0.40 per block (I); free-form edits, so gated adoption is needed: an optional reviewer, see below |
| E4 hierarchical | E2 at L2, with an E1-style cheap model at L1 and mechanical passes at L0 and L3 | cost scales with surprise | more moving parts |

The default plan is **E4 built on E2**, with E3 as an alternative backend behind the same `LearningEngine`
contract, so they can be compared on equal budgets.

**E3 after the hermit study (`archaeology/P2_hermit.md` §3–§5, V).**
- hermit's MWM test suite passes 16 of 16 on `swm2.sandbox`, with our bwrap-compatible shim built from namespaces.
- Codex cannot be used: its Linux package bundles a bubblewrap binary, and the user has excluded bubblewrap.
- Claude Code reached DeepSeek through a bridge that sends every call through `LLMClient` (ledgered and capped).
  One smoke Evolver session cost $0.0056; a real block is estimated at $0.05–0.40 (I).
- **Decision (O, following the hermit team's recommendation (c)).** hermit's record schema, serving, docket and
  admission discipline are ported (`swm2.knowledge`, Apache-2.0 attribution). Our own `LLMClient` learner (E2/E4)
  is the default. A coding-agent session (E3) is an **optional reviewer** under these conditions:
  - it edits an export of our store, inside `swm2.sandbox`, with no network, model access only through the
    bridge, and no real key;
  - every change it makes is re-parsed into typed operations;
  - those operations are adopted only through hard gates: schema, protected paths, `run_skill` plus replay, the
    repairs counter, and snapshot/restore.
- **Leak L1 (V).** hermit's learner sandbox can import `servelearnbench`, which holds the hidden rules (only its
  existence and importability were checked). Two consequences:
  - Every sandbox for learned code or a learner agent is default-deny: no benchmark package is visible.
  - The "hermit MWM" comparison condition (§10) must run with the benchmark package hidden from its learner.

    hermit's claimed retail_l3 result (45.3) was produced without that guarantee. We do not suggest the leak was
    used; we only note that the setup allowed it.

## 8. Runtime and System 1 (`swm2.runtime`)

* The executor's tools: the environment's actions; `swm_search(query)`; `swm_read(id)`; `wm_predict(action,
  args)`; `skill_<name>(...)` for each *admitted* and applicable skill; `note(text)` (in-task scratch memory).
* The briefing is at most B tokens (default 1,500). It holds scope-selected entries, ranked by relevance ×
  utility (utility = support minus contradictions, and use counts), followed by a catalogue of headings.
* **System-1 accounting:** per task, the actions issued by skills vs by the LLM, LLM calls and tokens, and the
  route decisions. This produces the curve of LLM reliance over experience.

## 9. Acceptance criteria A–J (must pass before any substantial benchmark campaign)

Every test is an **inspectable end-to-end run** on a real development environment. Synthetic environments may add
ground-truth instrumentation, but cannot replace the real-environment test. Each test leaves a trace bundle
`swm/results/p2_dev/acceptance/<criterion>/` (live runs: `<criterion>/ab_live/`, pre-registration `PREREG_live_*.md` beside them). The bundle holds per-step predictions, surprises, edits as git commits,
skill runs and sandbox logs. Pass thresholds are set before running. The independent verification team checks
the bundle and the code paths it exercised.

| | Criterion | Procedure | Pass requires |
|---|---|---|---|
| A | Autonomous knowledge acquisition | empty repository → N dev tasks → repository | ≥ 1 entry of each kind, every one with learner provenance (git author = learner, evidence refs that resolve to logged transitions or feedback); no human-authored content; ablation on a probe set drawn from the dev stream shows the entries carry information (with − without > 0, CI excludes 0) |
| B | Predictive world modeling | prequential next-outcome prediction on held-back transitions of dev tasks | accuracy and log-loss beat (i) a frequency baseline and (ii) the executor LLM prompted without the WM, at equal context; calibration reported; ≥ 1 counterfactual query answered on an unseen state and checked against the real environment |
| C | Executable skill acquisition | learner synthesizes skills from its own traces; admission as in §6.4 | ≥ 3 admitted skills with learner provenance; each applied to ≥ 3 *unseen* instances with success checked by the benchmark's own evaluator or an independent state check; success ≥ the LLM-only rate on those instances, or equal success at lower LLM cost |
| D | Skill composition | — | ≥ 1 admitted skill that calls ≥ 1 other admitted skill, re-validated, and used successfully on an unseen instance |
| E | In-task learning | step-level env; in-task learning on vs off, same task set | the trace shows surprise → hypothesis → changed later action in the same task; on-vs-off success difference > 0 with paired CI, or the per-task mechanism instances, counted and inspected |
| F | Knowledge revision | a stream with a mechanism change (SLB windows carry policy drift; or a dev env with a drift switch) | the contradicted entry is revised (new version, old version kept, link `supersedes`); post-drift predictive accuracy recovers within M tasks; skills that touch the drifted action are re-validated |
| G | Knowledge compression | L3 over a grown repository | size (entries and tokens) falls ≥ 30% while predictive accuracy and the probe-set score stay within the pre-set equivalence margin; every removed item recoverable from git |
| H | Scalable retrieval | repository ≥ 2,000 entries incl. distractors from other envs | briefing ≤ B tokens; recall@k of gold-relevant entries (labelled before the run) ≥ 0.8; task score with the large repository not worse than with the small one (equivalence margin) |
| I | Persistence | kill the process mid-stream, restart from disk | identical briefing, predictions and skill set after restart (byte-level digests); the stream continues with no loss |
| J | Integrated loop | one dev run with all levels enabled | every mechanism A–I fires at least once in a single run, and each event resolves to code paths and commits; the run report lists them |

### 9.1 Acceptance status (as of 01:03 UTC, 2026-12-10)

Evidence kinds: **live** = live LLM on a real dev environment; **fake** = fake LLMs (toy or AB), mechanics only;
**none** = not yet run. Only live evidence can pass a criterion. The independent A–J review (§11) re-checks every
row; until then the verdicts are the teams' own, made against pre-registered rules.

| | Criterion | Best evidence | Verdict | Key number | Next step |
|---|---|---|---|---|---|
| A | Knowledge acquisition | live AB dev, 40 tasks | **FAIL** | predictive ablation 0 (4 WM hypotheses); stream score 0.485 → 0.474 | separately pre-registered task-score ablation (n = 100, ≥ 04:00 UTC) |
| B | Predictive WM | fake toy and SLB dev replay; LLM baseline live | **not met** | beats frequency (toy 0.783 vs 0.905 bits; SLB 66/66); beats LLM on banking, ties retail, **LLM more accurate on toy** | live AB-dev B run |
| C | Executable skills | fake toy | **FAIL** (mechanics) | 2 of the 3 required skills at execute; **toy success 0.27 with skills vs 0.55 without** | second skills review → diagnosis → paid smoke |
| D | Composition | fake toy | **FAIL** (mechanics) | composite admitted, then suspended | after C |
| E | In-task learning | live AB dev, 30 + 30 | **PASS (mechanism)** | 25 chains in 17/30 episodes; ON−OFF −0.071 [−0.218, +0.079], no benefit shown | improve L1 note quality before claiming benefit |
| F | Revision | fake toy; SLB F design pre-registered | **FAIL** (toy) | 0 supersessions (re-checked after the counter bug fix) | SLB drift run (pre-registered) |
| G | Compression | fake toy | pass (mechanics) | −52% entries, −65% tokens | live run |
| H | Scalable retrieval | live AB dev, 2,919 entries | **FAIL** | recall 0.743 < 0.8; briefing ≤ 1,500; large − small +0.112 [−0.046, +0.303] | miss diagnosis; any fix validated on a fresh gold set |
| I | Persistence | fake toy; unplanned live restart | pass (mechanics) plus supplementary live | digests equal after reload; resume extended the checkpoint | planned live I test |
| J | Integrated loop | fake toy | **FAIL** | D did not fire | after C/D |

### 9.2 Recorded revision: criterion G for round 2 (G-R2) (decided 02:30 UTC, written 03:00 UTC, 2026-12-10)

**Reason.** R2.2–R2.4 move compression to write time. Restatements are merged or refused when they are written,
and an entry without support from two episodes is not promoted. The round-1 rule (L3 alone over a grown
repository) therefore no longer measures where the deployed system compresses.
- On toy with fake LLMs, G passed before R2.2 (54 → 26 entries, Verified).
- After R2.2 it fails under both write policies, with either duplicate finder. L3 finds almost nothing to merge,
  because the write path already merged it.

**G-R2, primary (system level).** The deployed system (write policy enforced, plus L3) against a raw-accumulation
counterfactual of the same stream, A-R2's `S[0:40]`.
- **Counterfactual, at $0.** Replay A-R2's logged learner write calls with the write policy off and no L3
  consolidation. L0 records are filed as logged. The world model is the deployed one in both arms.
- **Caveat.** The live learner saw the refusals and adapted to them, so the replayed call log is not exactly what
  a learner without the policy would have written. The counterfactual is an approximation.
- **Size.** Entries and tokens. A pass needs ≥ 30% fewer in the deployed repository on both.
- **Probes.** Both repositories run A's probes `S[52:87]` × 3 repetitions, learner frozen. The deployed arm reuses
  A-R2's learned-arm probe runs.
- **Equivalence.** The cluster CI95 lower bound of deployed − raw must be > −0.10. This margin is set before the
  run.
- **Recoverability.** Every item removed from the deployed repository must be recoverable from git. That covers
  retired, merged and superseded entries (readable at head) and deleted files (readable in history).

**G, secondary (mechanics, $0).** The round-1 rule, kept for continuity: L3 alone over a toy repository grown with
the write policy off.

## 10. Comparison conditions (after acceptance)

1. No learning (frozen executor).
2. Markdown memory (v1 `notes_consolidated`).
3. RAG memory (v1 `rag`).
4. Skills only (v2 skills with no knowledge or WM).
5. Previous SWM (v1, frozen).
6. hermit MWM. It runs here: 16 of 16 MWM tests pass on `swm2.sandbox`, and Evolver goes through the bridge. It must be run with the benchmark package hidden from its learner (leak L1), and its extra tool channel reported.
7. New complete SWM (v2).
8. Parametric baselines: CAM (v1 bridge) and SFT/RL where compute allows **[budget §12]**.

Teacher/executor matrix: DS Flash alone; a DS Pro learner with a DS Flash executor; a frontier learner with a
small executor (OpenRouter) when budget allows. Report every condition with its learner and executor costs.

**Learning-efficiency curves:** test score after 0, 1, 2, 3, 5, 10, 20, 50 and 100 experiences, per environment,
with seeds. **Human curves (P2_environments §6, V/C).** No public human learning curves exist for SLB, AutomationBench,
AppWorld, tau-bench, OSWorld or WebArena. A matched human comparison is feasible only on ARC-AGI-3: 342 public
first-run replays plus per-level human baselines, licence of the replays unknown. Elsewhere the limitation is
documented. Cross-environment transfer: learn on environments X₁..Xₙ, then measure the speed of
learning on an unfamiliar Xₙ₊₁, against a fresh repository.

## 11. Order of work

1. **Wave 1 (running):** audit; hermit reuse and isolation; skills diagnosis; WM prototype; environments;
   knowledge repository.
2. **Wave 2:** skills system, learning engine (E2 and E4), runtime, env adapters, integration. All development
   tests use recorded traces and deterministic fakes first, then cheap live smoke runs under `p2dev_` caps.
3. **Mechanism variants** (§7 engines, WM proposer variants, briefing size) on development environments only,
   under small caps.
4. **Independent acceptance review** (A–J) by a team that did not write the code.
5. **Evaluation campaign** on reserved held-out environments, pre-registered. It starts only after step 4
   passes and the budget in §12 is approved.

## 12. Budget (paid inference)

Estimates from wave 1 (DeepSeek Flash off-peak; ±2× except where measured):

| item | estimate | source |
|---|---|---|
| skills re-synthesis from the 7 pilot trajectories (diagnosis §4.8 item A) | $0.3–1.0 | P2_skills_diagnosis §4.7 |
| skills learning stream plus on/off comparison on AB dev (items C, D) | ≈ $11–13 | same |
| integrated-loop smoke tests (wave 2) | ≤ $0.35 in total | caps set in the wave-2 briefs |
| acceptance runs A–J on AB dev and SLB dev with real LLMs | ≈ $10–20 | lead estimate from the per-episode costs below |
| one learning curve, 0→100 experiences, 2 arms × 3 seeds, 20 test tasks per checkpoint | SLB ≈ $2–5 (measured basis); AB, AppWorld or ScienceWorld ≈ $55–70 | P2_environments §8 |
| full final comparison matrix | ≈ $150–250 | same |
| hermit MWM condition (Evolver) | $0.05–0.40 per block, so SLB banking_l2 (45 blocks) ≈ $2–18 per run | P2_hermit §3.5 |

 DeepSeek has ≈ $1.6 left, which covers smoke tests only. The
asks will be put to the user with an itemized estimate per phase. Development otherwise runs on recorded traces
and fakes, and engineering does not wait on budget.

## 13. Open decisions (to be closed from wave-1 reports)

* **Closed (P2_hermit).** `swm2.sandbox` is the sandbox backend. It is pure kernel primitives:
  - user, mount, pid, net, ipc and uts namespaces;
  - pivot_root onto an empty tmpfs, with the root read-only and idmapped binds;
  - no uid 0 and no capabilities;
  - rlimits plus cgroup pids and memory limits, and death with the parent.

  It passes 40 tests: 21 adversarial and 19 audit-probe regressions. The skill runner is
  `swm2.sandbox.skills.run_skill`, whose broker enforces the allowlist and action budget. The Docker daemon is
  unreachable, so Docker is not used. Remaining caveat: there is no seccomp filter.
* **Closed.** hermit's schema and serving are ported with redesigns (`swm2.knowledge`). The Evolver is an optional gated reviewer (§7).
* **Closed (P2_environments).** The step-level development environments are AutomationBench `AB_DEV` (431 tasks
  plus the 13 of amendment 1), AppWorld train/dev, and tau-bench retail/airline. tau-bench is development only:
  it shares no data with SLB retail, and nothing learned there may be loaded into SLB runs except as a declared
  transfer arm. ServeLearnBench banking_l1, banking_l2 and retail_l1 run through the block adapter. The
  held-out sets are fixed in P2_environments §4:
  - SLB banking_l3, retail_l2, retail_l3 and pitch_*;
  - AB-HO-ID (79 tasks) and AB-HO-APPS (77 tasks after amendment 1);
  - AppWorld test_normal minus one scenario, and test_challenge;
  - 15 ARC-AGI-3 games, and others.

  ARC-AGI-3 is the only environment with matched human first-play data (342 replays), so the human comparison
  goes there or is documented as a limitation.
* The WM hypothesis language and the inducers' coverage **[P2_predictive_wm]**.
* **Closed (P2_skills_diagnosis).** The causes of v1's zero admissions and the corrected ladder are given in §6.
* **Closed (P2_audit).** The audit's P0 items are:
  - real skill isolation;
  - gated admission with state comparison;
  - one integrated loop with in-task learning;
  - logged predicted-vs-actual outcomes and checkable rules;
  - correcting the documentation claims (done; see LEDGER 22:26).

  These are wave 2's order of work.

## 14. Round 2: changes driven by the live A/E/H diagnoses (added 01:25 UTC, 2026-12-10)

Evidence: `archaeology/P2_diagnosis_live_AE.md`, `results/p2_dev/acceptance/H/RECALL_DIAGNOSIS_live.md`,
`archaeology/P2_review2_skills.md`.

The diagnosis shows the main bottleneck is not acquisition or retrieval, but **use**:
- 16 of the 37 failed A tasks had the relevant, correct entry in the briefing and still failed in the same way.
- The "write early" rule was confirmed at t=4 and pushed in every later briefing, yet reads before the first
  write stayed at 24–28 across the stream.
- 20 of 37 failures were never learned. Many failures came from one-off tasks and were not learnable.
- Retrieval reached 73 of 92 entries at least once.

**Integrity boundary for every change below.**
- Each change alters *how the system learns or uses what it learned*. None inserts environment-specific content.
- Anything given to the executor regardless of learning (harness changes) goes to **every** comparison
  condition, including no-learning. Such a change resets the baselines, and it is never credited to learning.

| # | Change | Kind | Evidence |
|---|---|---|---|
| R2.0 | **Protocol fix.** Run the AB executor under the benchmark's own budget: `scripts/eval.py` uses `max_turns=50` and the task prompt says "~50 turns". Our acceptance runs used 20 turns and 40 actions, a cost choice that is a deviation from protocol: 19 of 52 A episodes hit the turn cap. Show the remaining turn and action budget in every observation, for every condition. | harness (all conditions) | diagnosis §1 |
| R2.1 | **Checkable procedural rules.** The learner may write a `procedure` entry with a machine-checkable trigger over the action trace: counts of reads and writes, elapsed budget, values named in the instruction and absent from writes. At run time, L0 evaluates the triggers of retrieved procedures with no LLM call. When one fires, it injects that *learned* rule as a note and logs whether the next actions complied. The system writes no rule itself; it only checks rules the learner wrote. | learning path (use) | 16/37 retrieved but not used |
| R2.2 | **Write-time hygiene.** Reject briefs that contain record or episode ids unless the entry is episode-scoped. Merge semantic duplicates through the docket (7 copies of one rule went undetected). | knowledge | 11/30 episode-bound; 5/30 duplicates |
| R2.3 | **Evidence by episode.** Support counts distinct episodes, not steps. Promotion to confirmed, or to environment-wide scope, needs ≥ 2 supporting episodes and no unresolved contradiction. A contradiction becomes one open question. | knowledge and learner | 93% single-episode (a claimed "confirmed on 9 steps of 1 episode" case is disputed: the knowledge-quality replay finds that entry had 2 episodes when promoted; see P2_round2_knowledge.md) |
| R2.4 | **Outcome-gated lessons.** "What is graded" rules and worked-procedure examples may only come from full-score episodes or from a contrast across episodes. Part-scored episodes produce questions, not rules. | learner | wrong rules learned from 0.75 and 0.83 episodes |
| R2.5 | **L1 gating.** No note on successful reads or on errors whose text already states the cause. Notes diagnose; they do not prescribe writes. Chains are scored by outcome. | L1 | 5 irrelevant, 12 restated and 2 harmful of 25 chains |
| R2.6 | **Measurement.** E and A probes run ≥ 3 repetitions per arm (SD 0.57 over 30 tasks), with cluster bootstrap over tasks. Four dev tasks whose Slack check compares a channel name with an id can never be fully solved. They stay in the stream, since the grader is not modified, and every report flags them. | measurement | noise floor ±0.2 |
| R2.7 | **Retrieval.** BM25 statistics are computed within the query's scope (done, 99ae5f3). | knowledge | H misses |
| R2.8 | **Skills.** Fix the seven blocking defects from review 2, then a third independent review. Item A stays blocked until then. | skills | review 2 |
| R2.8b | **Skills, revised after review 3** (\`P2_review3_skills.md\`). Three review rounds each found new loosenings: syntactic analysis of skill source is not sound against wrong code, whether written by an adversary or by an LLM. The ladder now rests on things the **broker observes and enforces**, not on the skill's source or its own reports: **(i) Runtime effect contract.** Admission records the exact write set seen by the broker on every validation instance (endpoint, method, count bounds, and which arguments come from which parameters). At execution the broker *blocks* any write outside the contract. Hidden branches, aliased \`call\` and loops cannot then produce an unvalidated write (R1, R2). **(ii) Coverage measured by the broker.** Call sites are no longer reported by the child process. **(iii) Parameter perturbation.** Every parameter must be exercised with a distinct non-default value on some validation instance, and must change the observed effect; otherwise it is held (R8, R8s, N1b). **(iv) Read-back judged from broker logs.** A read after the write counts only if its logged response contains the written values (R4). Source analysis stays as a cheap first filter, never as a proof. **(v) Conservative normalisation.** Ambiguous or malformed MIME refuses equivalence; the simulator's parser is not imported (R9). **(vi) Provenance.** Only call-log paths fixed by the library are accepted; legacy v1 and pre-chain records are unverifiable (R10). **(vii)** \`vv_word\` is redesigned so it no longer holds honest controls. A fourth independent review follows, with over-tightening controls. | skills | review 3 |

Round-2 acceptance runs re-run A, B (live AB), E (≥ 3 repetitions), H2 (a fresh app) and the planned I test, all
under the R2.0 protocol. Their baselines are re-run under the same protocol.

## 15. Round 3: recreating the NeoCognition loop with as much working code as possible (added 05:45 UTC, 2026-12-10)

Trigger: after four reviews, no learned skill could run in production, and the user asked for a port-first
recreation of the SWM breakthrough from public code. NeoCognition has published no SWM code (archaeology A,
re-checked by web search on 2026-12-10). The closest working public code:
- **SkillWeaver** (OSU-NLP, MIT, f2a63d6), the only skills work the blog cites;
- **CUAWright skill-factory** (MIT, 35dbcf3);
- **hermit MWM** (Apache-2.0), already the lineage of `swm2.knowledge`.

The system is **inspired by NeoCognition's stated design**: three stores, the work → learn → consolidate → use loop,
one SWM built by a builder model and used by executors, and their AutomationBench protocol. It is **not** their
architecture, which is unpublished.

**Root causes named before round 3 (LEDGER 04:00):**
1. Only one tiny skill-learning run had been done, before the hash-chained call log existed.
2. Execute needs at least 2 natural other instances, which small runs never supply.
3. The learner is starved: $0.0055 per task, against roughly $3 per task for NeoCognition's builder.
4. Advice is not followed (16 of 37 live-A failures), so executable skills and a map are the use channels.

| store or step | round-3 component | ported from | new glue |
|---|---|---|---|
| map of the software | `swm2.map`: an L0 map from the agent's own observations (routes, argument schemas, response shapes, error→fix pairs, read→write data-flow edges); an optional L3 summary; `MapPlugin` adds a ≤ 600-token card to the briefing | SkillWeaver `kb_semantic_update` (prompt); our `discovery` (data-flow edges) | schema, frequency-bounded fold, renderer, plugin (`archaeology/P2_round3_map.md`) |
| business knowledge | `swm2.knowledge` and `swm2.learner` with the round-2 hygiene, procedures and gating | hermit MWM (earlier) | unchanged in round 3 |
| skills | the `swm2.skills` ladder (S → L1 → L2 → trusted) with the broker-enforced effect contract (`CONTRACT_VERSION` 3), plus `swm2.skills.sw_port`: SkillWeaver's explore → practice → refine loop | SkillWeaver `explore.py`, `knowledge_base.py`, `check_success.py`, templates (verbatim prompts); CUAWright input gate, slot filling, regression replay | three evidence classes (§15.1), builder/executor split, NEO wiring (`archaeology/P2_round3_sw.md`) |
| learn → consolidate → use protocol | `experiments/p2/neo_ab`: learn online on 100 dev tasks, freeze, test on 100 other dev tasks; builds by a builder model (ds-pro) and by the same model (ds-flash); test-time component variants | NeoCognition's stated AB protocol (design only) | partition, cached shared baseline, guards, held-out lock (`archaeology/P2_round3_neo.md`) |

### 15.1 Skills: the admission bar is unchanged; the evidence supply is new

- L2 (execute) still needs at least 2 natural other dev instances passing request equivalence under the effect
  contract.
- SkillWeaver's practice loop supplies those instances by running the executor on further dev tasks from a practice
  pool that is disjoint from `test_dev` (`natural`, the only class that counts toward L2).
- SkillWeaver's own LLM-proposed practice with an LLM judge is kept as `practice_judged`. It serves discovery and
  repair, and **never** counts toward L2.
- Re-attempts on stream tasks (`reattempt_outcome`) are diagnostic only.

### 15.2 Threat model, scoped (LEDGER 04:15)

- **Admission's job:** catch *accidental* generalisation errors of learned skills: wrong bindings, hard-coded
  literals, extra or duplicate writes. It is not a proof against deliberately adversarial programs.
- **The safety boundary is isolation:**
  - the sandbox;
  - the broker's capability scope (only contracted writes execute);
  - the simulated benchmark environment;
  - per-execution logs;
  - suspect demotion.
- **Status of known gaps:** review 4's four checker fixes are in. N1 (position, not identity) is documented. Newly
  found adversarial classes are documented limitations, not release blockers.

### 15.3 Status at 05:45 UTC

- **Knowledge.** A pre-registered task ablation showed that knowledge learned by ds-flash raises the score on
  unseen in-scope dev tasks: +0.175, cluster CI95 [+0.081, +0.274]. This is same-model learning, measured under the
  20-turn budget.
- **Skills.** 9 learned skills are production-admissible at L1 (advise), with a verified hash chain. 0 are at L2.
- **NEO pilot.** Mechanics passed. 0 skill candidates came from 10 learning tasks without practice.
- **Main builds** (`swm_pro_1x`, `swm_flash_1x`) are running. The practice extension (`swm_flash_1x_practice`,
  `PREREG_neo_ab_practice.md`) has its pilot at 10:00 UTC.
- **Held out.** `AB_HO_ID` stays locked (`harness.py heldout` always refuses). It is evaluated only under a separate
  pre-registration, after the dev replication and the A–J acceptance review.
