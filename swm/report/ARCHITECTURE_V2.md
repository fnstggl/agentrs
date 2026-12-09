# SWM v2: architecture, integration contracts and acceptance tests

Status: **draft 0.2** (2026-12-09; 0.2: §6 rewritten from the skills diagnosis, audit and environment findings folded in), by the Phase II lead architect. Written while the six wave-1 teams were still
running (audit, hermit, skills diagnosis, predictive WM, environments, knowledge repository). Sections that wait
on a wave-1 report say so with **[pending: P2_x]**. They will be filled in from that report; nothing in them is
guessed.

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
| `swm2.sandbox` | hermit team (wave 1) → skills team | Isolated execution of learned code and tests: namespaces, rlimits, a capability broker | **[pending: P2_hermit]** |
| `swm2.knowledge` | knowledge team (wave 1) | git repository, schema (hermit-derived, attributed), briefing, search, read and recall, versioning, docket, consolidation primitives | **[pending: P2_knowledge]** |
| `swm2.wm` | predictive-WM team (wave 1) | Entity and state tracking from observations, transition hypotheses (code), prediction, surprise, revision, calibration | **[pending: P2_predictive_wm]** |
| `swm2.skills` | skills team (wave 2, **running**) | Synthesis, generalization, admission with independent checks, repair, composition, selection, drift handling | design: §6 (from P2_skills_diagnosis §4) |
| `swm2.learner` | learning-engine team (wave 2) | The L0–L3 loop; engine variants (single-call, tool-using agent, coding-agent Evolver, hierarchical) | design: §7 |
| `swm2.runtime` | integration team (wave 2) | Executor tools, briefing injection, in-task scratch memory, System-1 routing (skill vs LLM) | design: §8 |
| `swm2.envs` | integration team (wave 2) | Step-level adapters and the SLB block adapter | **[pending: P2_environments]** |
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
**[pending: P2_hermit — does SLB's interface admit a method-provided tool, as hermit's `wm(name,args)` suggests?]**

## 5. Predictive world model (`swm2.wm`)

**[pending: P2_predictive_wm]** for the prototype's measured behaviour. The design commitments, O:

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
| E3 coding-agent Evolver | hermit-style: an external coding agent edits the repository in a sandbox under a contract | the strongest published SLB result (hermit, claimed) | needs a coding-agent CLI and its model, so cost and isolation are open questions **[pending: P2_hermit]** |
| E4 hierarchical | E2 at L2, with an E1-style cheap model at L1 and mechanical passes at L0 and L3 | cost scales with surprise | more moving parts |

The default plan is **E4 built on E2**, with E3 as an alternative backend behind the same `LearningEngine`
contract, so they can be compared on equal budgets.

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
`swm/results/p2_acceptance/<test>/`. The bundle holds per-step predictions, surprises, edits as git commits,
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

## 10. Comparison conditions (after acceptance)

1. No learning (frozen executor).
2. Markdown memory (v1 `notes_consolidated`).
3. RAG memory (v1 `rag`).
4. Skills only (v2 skills with no knowledge or WM).
5. Previous SWM (v1, frozen).
6. hermit MWM **[pending: P2_hermit, runnable here?]**.
7. New complete SWM (v2).
8. Parametric baselines: CAM (v1 bridge) and SFT/RL where compute allows **[budget §12]**.

Teacher/executor matrix: DS Flash alone; a DS Pro learner with a DS Flash executor; a frontier learner with a
small executor (OpenRouter) when budget allows. Report every condition with its learner and executor costs.

**Learning-efficiency curves:** test score after 0, 1, 2, 3, 5, 10, 20, 50 and 100 experiences, per environment,
with seeds. Human curves will be used where a published dataset exists, or the limitation documented
**[pending: P2_environments]**. Cross-environment transfer: learn on environments X₁..Xₙ, then measure the speed of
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

**[pending: wave-1 estimates]** for the numbers. DeepSeek has ≈ $1.6 left, which covers smoke tests only. The
asks will be put to the user with an itemized estimate per phase. Development otherwise runs on recorded traces
and fakes, and engineering does not wait on budget.

## 13. Open decisions (to be closed from wave-1 reports)

* The sandbox backend: `unshare` + `prlimit` capability broker vs Docker, if its daemon works **[P2_hermit]**.
* Whether to reuse hermit's repository schema and Evolver directly, adapt them, or only borrow ideas
  **[P2_hermit, P2_knowledge]**.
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
