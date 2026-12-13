# SWM architecture specification (evidence-graded)

Status: draft v0.7 (2026-12-09). Written after archaeology teams A–J and L reported (Team I, hermit, included), and
after the full ServeLearnBench streams on banking_l1 (development) and banking_l2 (held out, pre-registered).
v0.7: §4.13 added (held-out verdict with working learners). v0.6: §4.12 added (learner budget exhaustion confounds the DeepSeek comparisons). v0.5 changes: §4.8 updated, and §4.9–4.11 added from the held-out result. v0.4: §4.5–4.6 resolved, §4.7–4.8 added.

Grades used for every claim:
- **V (Verified):** shown in public source code, or stated directly by the authors (blog text or figure data).
- **S (Strongly supported):** several pieces of public evidence point to it.
- **I (Inferred):** a plausible reconstruction that is not confirmed.
- **O (Original):** our own design decision.

**What this is not.** NeoCognition published no code, prompts, DSL, schemas or datasets (A §1, V). Our system is
therefore *not* NeoCognition's architecture. It is the closest reconstruction the evidence supports, assembled
from public components.

## 1. What NeoCognition's SWM is, as far as public evidence shows

| Aspect | What is known | Grade | Source |
|---|---|---|---|
| Three parts: map of the software, knowledge of the business, programmatic skills | stated | V | blog §2; A §3 q1 |
| Stored as "structured files and code" outside the weights, auditable by the customer | stated | V | blog §2, §6 |
| Map organised per screen / record type, holding procedures and constraints | entry names in the video (Bill form, Notices, Vendor record, Purchase order, Bills list); Fig. 9 Software answers | S | A §2.2, q2 |
| Knowledge entries with provenance (task numbers, dated notices) and dated versions of changing facts | Fig. 9 answers cite tasks and dates; tax rate kept as three dated versions | S | A q3, q11 |
| A review failure becomes a rule that is applied in the next task | video: "Who signs off" added after task 1 fails, applied in task 5 | V | A §2.2 |
| Skills = "executable programs in a DSL" with processes, exception handling and pre/postconditions | stated; no example published | V (claim) / unknown (form) | blog §2; A q7–8 |
| Skills written mid-task; skill runs replace reasoned actions (74+5 → 3+14 → 0+17) | video | V | A §2.2 |
| Lineage of the skill format: SkillWeaver (Zheng et al. 2025) | cited | V (citation); I (actual format) | A §2.7 |
| Update granularity: "every experience … used from the next action on" | stated | V (claim); unknown (mechanism) | blog §4 |
| Retrieval, consolidation and contradiction algorithms | not described | unknown | A q9–11 |
| Shared expert-phase SWM built by Opus 5.5 | Fig. 6/8 data: one learning run, identical checkpoints in the Qwen and DeepSeek panels | S | A q16; G §1 |
| A small model *building* an SWM | never shown | unknown | A q15; G F2 |

## 2. Public components and how they map to the SWM

| SWM component | Public repos (commit) | Exact files / functions | Status upstream | Compatibility with frozen-LLM API agents | Our use | Licence |
|---|---|---|---|---|---|---|
| Environment map (actions, args, effects, errors, dependencies) | none builds one (C, D V). Closest: EarlyExperience `f39f970` per-state probe records (endpoint, call, response, outcome class); AppWorld's 457-endpoint typed catalogue; AutomationBench `api_search` endpoint index | EE: `iwm_rollout.py`, `run_probe_full.classify` (C §) | transitions recorded; no map abstraction | high (JSON transitions) | **O:** our `MapEntry` per action key (an endpoint for API envs), filled LLM-free from call statistics, plus one batched LLM summary per novel action or unexpected error. **I (from EE):** outcome classes for error modes | EE MIT |
| Experience collection / exploration | EarlyExperience (`f39f970`): restore expert state → K alternatives → (s, a, s′) | `iwm_rollout.py`, `build_iwm_sft.py` (C) | runs on CPU (tau-bench, BFCL, AppWorld) with no RL | high; frozen LLM can consume it | optional task-independent exploration for the OSWorld-style protocol; not used in the main online protocol (R8 exploration parity) | MIT |
| Curriculum | ACuRL success-rate bands (>70% harder task, 30–70% variant, <30% prerequisite) | no licence file → re-implement only (C) | tied to verl/vLLM/Ray | design only | not needed for fixed benchmark streams; parked | none |
| Business knowledge (policies, judging criteria, exceptions) | no public implementation (E: HippoRAG is a passage index, with no consolidation, conflicts or versioning) | HippoRAG `d5c8329` `HippoRAG.py:2008-2218` (PPR recipe) | retrieval only | low as a knowledge store | **O:** typed `Rule` items (kind, when, then, tags, evidence±, confidence, status, version, supersedes, domain, valid_from) with write-time conflict resolution; BM25 retrieval (E recommends typed keys plus lexical/embedding retrieval at our scale). **S:** provenance per item for retraction | MIT |
| Contradiction handling / versioning | none upstream (E) | — | — | — | **O:** edits `support` / `contradict` / `revise` / `merge` / `retire`; status lifecycle hypothesis → supported → refuted/retired; superseded items kept with pointers; `valid_from` for dated changes (A §4.2 S) | — |
| Executable skills | SkillWeaver `f2a63d6` (B); CUAWright Skill Factory `35dbcf3` (J); ASI `377abe0` (CC BY-SA, design only); AWM `8c0ff8c` (text workflows); hermit tested programs (pending I) | SW: `KnowledgeBase` (AST merge, versions, test counts), `codegen_do` executor, `explore.py` propose→practice→judge→synthesise→test (B §2.2-2.6); CUAWright: `SF/library.py`, replay gate `strict`/`shape`, `replays.json` regression set, `route` run/adapt/skip (J §2) | SW core runs outside WebArena with a ~35-line adapter, but its eval harness is broken as released (B V, ran); SW has no pre/postconditions and bans `try`, and its "test" is "raised no exception" (B V); CUAWright gates admission by replay, but `--verify off` (the default) can overwrite a verified skill and side effects are never checked (J V, ran) | high for the library logic (duck-typed executor, JSON env worked in B); prompts are Playwright-bound | **O, kept:** our restricted-Python skills with `call()`/`require()`/`check()` are the stronger *representation* (B §1.4, J §1.5). **S (from J, ASI):** add the missing *admission discipline*: a replay gate (re-run the skill on the source task in a reset environment and compare end state), a regression set per skill, and an "adapt" route (skill shown as a prior, not executed) as fallback. **I (from B, J):** synthesise only from ≥2 consistent successes. Upstream code is not vendored | SW Apache-2.0; CUAWright MIT; ASI CC BY-SA 4.0 |
| Predictive model / exam | WebDreamer: stateless LLM simulation plus judge, no persistence, no licence (D) | — | — | pattern only | **O (D recommendation):** mechanical grounding: predictions cite stored transitions and are checked by replay; exam asked with and without the SWM, with notes- and retrieval-based baselines (G R14) | — |
| Trajectory judges | Mind2Web-2 rubric tree (MIT); WebJudge (MIT) | D | runs text-only | medium | only if a benchmark lacks an official evaluator (all our benchmarks have one) | MIT |
| Benchmarks | ServeLearnBench `57aa919` (F1 V, ran: official runner works with DeepSeek unchanged; Blind W0 banking_l1 reproduces the paper's pattern, H 0.0 / F 95.8); AutomationBench v1.0.6 `4a8e106` (usable, F2 V, ran); AppWorld (usable via CAM2 adapter, F2 V); OSWorld 2.1 and WebArena (infeasible here: no KVM / ~400 GB, F2 V); ApprenticeBench (unreleased, A V) | `swm/src/swm/adapters/servelearn.py` (official `Method` subclasses), `swm/experiments/run_slb.py`; `swm/src/swm/adapters/automationbench.py` | — | — | **ServeLearnBench primary**: hidden, drifting policies; scalar-only feedback; frozen test windows with a Hidden vs Fully Specified split; published DeepSeek-Flash scores for Blind/RAG/CH/Prime/Oracle. AutomationBench secondary (≈$0.05 per test task at peak) | Apache-2.0 / see repo |
| Closest public analogue of the whole SWM | Infini-AI-Lab/hermit "MetaWorld Model" `95164814` (pending I) | pending | pending | pending | candidate baseline or implementation base | Apache-2.0 |

## 3. Our architecture (v0, implemented in `swm/src/swm`)

```
             ┌────────────── SWM (persistent; swm.json + changelog.jsonl + snapshots) ─────────────┐
             │ map: action key → MapEntry   rules: id → Rule   skills: name → Skill (code)          │
             └──────▲──────────────────────────────▲───────────────────────────────▲────────────────┘
       LLM-free stats│ + batched summary            │ edits (add/revise/merge/      │ synthesise from
                     │ of novel actions/errors      │ support/contradict/retire)    │ successful episodes;
                     │                              │ + periodic consolidation      │ validate by use
  ┌──────────────────┴──────────────────────────────┴───────────────────────────────┴──────────────┐
  │ Learner (learner.py): after each episode, with outcome + feedback (same feedback as baselines) │
  └──────────────────▲──────────────────────────────────────────────────────────────────────────────┘
                     │ episode trace, surprises (map-predicted vs observed), outcome
  ┌──────────────────┴──────────────────────────────────────────────────────────────────────────────┐
  │ Agent (agent.py): frozen LLM; prompt = task + rendered SWM digest (retrieved rules, map, skill  │
  │ signatures); tools = primitive actions + skill__<name> (executed by SkillRuntime; NOT a sandbox*)│
  └──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Design decisions, each graded:
1. **Compressive by construction (O).** The rule learner must emit *edits* against the existing rules. Explaining
   an observation with an existing rule strengthens that rule rather than adding a note. Consolidation runs every
   K episodes, or when the number of active rules exceeds a cap. Tested against append-only notes and
   consolidated notes (G R4).
2. **Evidence-based status (O, motivated by E and G).** A rule is "supported" only after later passing episodes in
   which it was followed. It is contradicted or refuted after failing episodes in which it was followed. LLM
   output alone never validates a rule. *Correction (P2 audit §6.3): this is the design, not the implementation.
   In code, the status flips once the learner LLM cites passing episodes (servelearn.py:526-530,
   learner.py:344-348). Whether the rule was followed in those episodes is never checked. The citations
   themselves are accurate (2 of 207 cited episodes had failed). \*`SkillRuntime` is an AST whitelist plus a
   line budget, not an isolation boundary (P2 audit §4).*
3. **Surprise-driven map learning (O).** The map predicts error modes per action. Unknown actions and unmatched
   errors are surprises, and only surprises cost an LLM call. The per-step cost is therefore ~0 once the map
   covers the environment. This is our concrete reading of "learning gets cheaper" (A q14, I).
4. **Skills as the System-2 → System-1 path (V claim / O form).** Skills are exposed as tools, so one model step
   can execute many actions. We measure reasoned actions vs skill calls per task (A §4.5).
5. **Domain scoping and validity dates (S, from A q11).** Rules and skills carry `domain` and `valid_from`, for
   retention and changing-mechanism experiments.
6. **Same harness for every condition (G R6, O).** One agent loop, one observation limit and one feedback stream;
   only the memory differs.

## 4. Decisions taken after B, F1 and J, and what is still pending

1. **ServeLearnBench learner = prompt-only SWM (O), plugged into the official `Method` interface (F1 V).**
   `context()` returns a rendered digest of the SWM and is pure (the same frozen text for every episode until
   the next `update()`). `update()` receives each block of 12 served episodes with their scalar scores. It runs
   one LLM call that emits typed rule *edits* with evidence (stream positions) and an *experiment agenda* (open
   questions: situation, choices that already failed, the next untested alternative). The map (tool argument
   names, return keys, error strings, successful action sequences) is LLM-free. Cheat fences (F1 §8): `setup()`
   keeps only the domain name and tool names, and drops the bundle; task ids, `phase`, `window` and block
   boundaries are never used; test episodes are never seen.
2. **Policy change is represented explicitly (S from A q11; O form).** A `revise` with `changed=true` keeps the
   old rule (retired, with a `superseded_by` pointer) and adds a dated new one (`valid_from`). Thresholds are kept
   as intervals bracketed by evidence. This targets ServeLearnBench's drifting rules and AutomationBench-style
   dated facts.
3. **Exploration is explicit (O, motivated by the ServeLearnBench paper's finding that the number of distinct
   answers tried predicts Hidden reward).** The agenda tells the acting agent which failed choice not to repeat
   and which alternative to try. Ablation: `swm_noexp`.
4. **Skills on ServeLearnBench (O).** Banking and retail episodes are 3–8 tool calls, so executable skills have
   little to compress. On ServeLearnBench the SWM is map + rules + agenda, and executable skills are evaluated on
   AutomationBench, where tasks need 50–70 actions.
5. **Skill admission (S, from J and ASI; implemented, opt-in):** a candidate skill is replayed in a fresh copy of the
   environment of the episode it came from. It is admitted only if the replay runs, succeeds by the skill's own
   postconditions (never the grader) and makes no write the source episode did not make
   (`learner.py::_replay_gate`, `harness.py::Run._replay`, unit-tested). Paired synthesis from two successes with
   overlapping action sets (Jaccard ≥ 0.3). Conditions `swm_gated` and `notes_skills_gated` on AutomationBench.
6. **hermit (Team I, `archaeology/I_hermit.md`): source of ideas, not a baseline or a base (O).** Running its MetaWorld
   Model needs bubblewrap (install denied here) and a coding-agent learner session per block. Two ideas were
   adopted: "last confirmed at t" stamps on every rule, and an explicit "applies when / does not apply when"
   scope. Its docket of open cases converges independently with our experiment agenda.
7. **Failure mode found in a full stream: misattributed change claims (V, our runs; LEDGER 03:23).** With
   GLM-5.3-Flash as learner, one serving failure was read as "the old decision now scores 0". The acting agent had
   in fact taken a different decision, an approval without a region check. The learner retired a correct rule,
   and test accuracy on that policy fell from 12/12 to 0/4 for a window. The prompt-level requirement
   (same-situation earlier pass and later fail) did not prevent it. **Candidate fix (O, `swm_v2`, evaluated
   separately from the pre-registered comparison):** a change claim must cite the failing episode and the
   decision taken there. It is accepted only if that episode's parsed actions (LLM-free) contain the decision
   and the old rule prescribed it. Otherwise it is logged as `rejected_change` and counts as evidence against the
   rule.
8. **Compression (V, our runs; provisional n = 2).** On banking_l1 the SWM's injected memory stays at ≈1,000–1,500
   tokens (rules + agenda + map). Consolidated notes oscillate between ≈1,200 and ≈3,100 tokens (append, then
   rewrite every 4 blocks). Hidden accuracy is equal (95.2 each, GLM builds and executes). Lower test-time tokens
   per task for the SWM is the only measured advantage so far (`figures/slb_banking_l1_glm-flash/`).
   v0.5: with DeepSeek-Flash building, the final injected memory is again smaller for the SWM (1,669 / 1,620 vs
   1,875 / 2,412 tokens). On banking_l2 the SWM ends larger than the notes (1,986 / 1,565 vs 1,429 / 1,327) because
   its agenda grows with the number of open situations.
9. **The agenda is unsafe as rendered (V, our runs; held-out banking_l2, `results/analysis/slb_b2_ds_heldout.md`).**
   - Agenda items are free text ("When jewelry \$345.18, overseas merchant … try: escalate(daily_cap)"), and the
     whole agenda is shown on every episode. The acting agent applies a suggestion far outside the situation it was
     written for.
   - On banking_l2, 43% and 67% of the SWM's fully specified test failures use a reason code an agenda suggestion
     proposed at the time, against 10% and 18% of fully specified successes. SWM scores −13.4 [−19.9, −7.0] below
     consolidated notes on fully specified tasks; notes are no worse than Blind there.
   - The ServeLearnBench paper's finding (more distinct answers tried, higher Hidden reward) motivated the agenda.
     It holds only if exploration stays inside the situation where the documented answer failed.
   - **Required change (O, not yet implemented or tested):**
     - situations become machine-checkable constraints over map fields (e.g. `category = jewelry ∧ region =
       overseas`);
     - `context()` renders only the agenda items and rules whose constraints match the current case;
     - the "try next" list is generated from the map's vocabulary of (action, reason) pairs not yet tried, not from
       free text. This also closes the banking_l1 gift-card gap (`results/analysis/slb_b1_ds_failures.md`): the one
       untried pair was never proposed.
10. **Documents first (O, from the same result).** The renderer currently says SUPPORTED rules override the
    documents. Over-general supported rules caused most of the remaining fully specified failures. A rule should
    override a document only for the situations where scored evidence contradicts that document, and should be
    rendered with that scope.
11. **Held-out verdict for this version (V).** With DeepSeek-Flash building and executing, the pre-registered banking_l2
    comparison against consolidated notes is +3.0 [−4.8, 11.0] on Hidden test tasks: no difference. Both learners
    gain only 8–11 points over Blind, far below the published CH and Prime. The +42.3 on banking_l1, the
    development scenario, did not generalise. §4.9–4.10 are the design changes this points to. They are post hoc and
    need a scenario that none of our analyses has touched.
12. **Learner budget is part of the method (V, found 09:10; `results/analysis/slb_learner_truncation.md`).**
    - With thinking enabled, the DeepSeek learner often spends its whole token budget on reasoning and returns
      nothing, so that block's update is lost.
    - Blocks without an update:
      - SWM learner (12,000 tokens): 7% on banking_l1, 67–82% on banking_l2;
      - notes learner (6,000 tokens): 54–84%.
    - Every DeepSeek comparison in §4.11 and §4.8 is therefore confounded. The §4.11 verdict compares two mostly
      stale memories, and the banking_l1 +42.3 compares a learner that updated in 93% of blocks with one that
      updated in 43–46%.
    - **Required:**
      - the same learner budget for every method compared;
      - the no-update rate reported for every run (`scripts/slb_learner_truncation.py`) and kept near 0 before a
        comparison counts;
      - a failed update is retried or carried to the next block, not silently dropped. The retry is implemented as
        an opt-in (`run_slb.py --learn-retries N`, every learning method alike, recorded in the manifest and per
        block as `retries`). Its default of 0 keeps every registered run reproducible; no reported run uses it yet.
    - The agenda leak (§4.9) and over-general rules (§4.10) were observed in memories built under this failure.
13. **Held-out verdict with working learners (V; pre-registered equal-budget replication, REPORT §4.2b).**
    - Setup: banking_l2, DeepSeek-Flash builds and executes, 32,000 tokens per learner call for both methods,
      2 + 2 runs, 2 of 180 blocks without an update.
    - **Accuracy:** SWM − consolidated notes on test Hidden −4.3 [−10.2, 1.6]: no difference. Both are about
      60 points above Blind. A third run per method (registered robustness check) gives −3.4 [−9.1, 2.3] over
      3 + 3 runs: the same conclusion.
    - **Fully specified:** SWM 99.0 and 100, so the harm attributed to §4.9 and §4.10 does not appear when the
      learner works. Those changes remain sensible safeguards, but they are no longer needed to explain a measured
      loss.
    - **Cost:** SWM learned for about 37% less and acted for about 24% less (32% and 20% over 3 + 3 runs).
    - **Knowledge (exam, F11):** on the same memories the world-model exam gives SWM 72.2 vs notes 72.0 on
      hidden-policy questions (+0.2 [−12.2, 12.0]), and neither memory hurts questions the documents answer. The
      structure does not make the memory hold more correct knowledge.
    - **Development scenario (banking_l1), same equal budgets:** SWM is more accurate, +9.5 [1.2, 18.5] (2 + 2,
      pre-registered) and +10.7 [3.6, 17.9] (3 + 3). Most of it is one hidden rule (gift cards) that notes keep
      missing. The design was developed on this scenario, so the held-out result above is the one that bears on
      the architecture; the difference between the two is itself a finding: the advantage did not transfer.
    - **Conclusion for this version:** as a prompt-only memory (map + rules + agenda), the SWM's structure buys
      cost, not accuracy, over well-fed consolidated notes. An accuracy advantage, if there is one, has to come from
      parts not tested here: executable skills (§4.7 of the report: none admitted yet) or retrieval of only the
      relevant rules.
