# SWM architecture specification (evidence-graded)

Status: draft v0.3 (2026-12-09). Written after archaeology teams A, B, C, D, E, F1, F2, G, H, J, L reported.
Team I (hermit) is pending; the rows it affects are marked.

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
  │ signatures); tools = primitive actions + skill__<name> (executed by SkillRuntime sandbox)      │
  └──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

Design decisions, each graded:
1. **Compressive by construction (O).** The rule learner must emit *edits* against the existing rules. Explaining
   an observation with an existing rule strengthens that rule rather than adding a note. Consolidation runs every
   K episodes, or when the number of active rules exceeds a cap. Tested against append-only notes and
   consolidated notes (G R4).
2. **Evidence-based status (O, motivated by E and G).** A rule is "supported" only after later passing episodes in
   which it was followed. It is contradicted or refuted after failing episodes in which it was followed. LLM
   output alone never validates a rule.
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
5. **Skill admission (S, from J and ASI):** replay-in-reset-environment gate, regression set, and ≥2-success
   synthesis. Not implemented yet; tracked in `TODO.md`.
6. **Pending (I):** whether hermit's MetaWorld Model is a baseline, an implementation base, or a source of
   components.
