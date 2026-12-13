# Research ledger (append-only, dated)

## 2026-12-09
- Started track. Branch: `claude/laughing-fermat-i2q85b` (the session's designated branch; all work
  confined to `swm/` so CAM and Crucible are untouched).
- Read research-depth skill (vtrivedy/skills @ 0bfbf8cbc5f4f3d91c00c9a6d037879c20c8265b, 34 lines): benign
  methodology advice, no executable content. Adopted: one idea, depth before breadth, let negative results falsify.
- Compute: no GPU locally; 4 CPU cores; DeepSeek ($28.95), OpenRouter (~$8.29), Vast.ai ($11.63) credentials
  configured. Caps in BUDGET.md.
- 02:40 UTC — Team G critique landed (`archaeology/G_critique.md`). Adopted its controls R1–R18 and **pre-registered
  falsification criteria F1–F12 (§7 of that file) as of 2026-12-09, before any controlled run.** Decision rule: the SWM
  idea is "supported" in our setting only if F1–F5 all pass; "cost-only / distillation" if F1 passes only on cost and F2
  fails. Main corrections to our reading of the blog (Verified from the figure data embedded in the page):
  (a) Fig. 1 compares each model's own notes vs one shared SWM built most likely by Opus 5.5; at a fixed builder (Fig. 5
  data) the SWM gain for DeepSeek is ~+20 points and 4.7x cheaper, not +47 and 90x;
  (b) the $0.14/task excludes the $312 learning run;
  (c) the "notes learning cost rises" curve is one May→June step coinciding with feedback becoming monthly;
  (d) the exam's "without SWM" arm is closed-book.
  Consequences for our design: builder×executor matrix (R1), strongest-notes baseline incl. consolidation and
  notes+scripts (R4), full cost ledger with amortised learning (R7), sealed split with seen / recombined / unseen
  mechanisms (R9), retention tests (R10), ≥3 learning runs where affordable (R11), no SFT/RL claim (R16).
- Team L (lineage) landed: none of the 72 OSU-NLP-Group repos (Aug–Dec 2026 pushes included) implements an SWM-like
  learner; no public NeoCognition code. Two close public analogues outside the org:
  **Infini-AI-Lab/hermit** ("MetaWorld Model", Apache-2.0, same lab as ServeLearnBench; claims retail_l3 45.3 vs
  28.7 best paper method — unverified) and **microsoft/CUAWright Skill Factory** (MIT; co-authors incl. Yu Su,
  Huan Sun). Launched dedicated audits Team I (hermit) and Team J (CUAWright). Note: EarlyExperience
  `refs/pull/1/head` contains `envs/appworld/.env` — not opened, must not be opened (possible credentials).
  GitHub REST API returns 403 for non-configured repos in this session; public `git clone` works.
- Team D (world models) landed: no audited repo (WebDreamer, Mind2Web family) has a persistent/learning world model;
  WebDreamer = stateless LLM simulation + judge (no licence file → re-implement pattern only). Reusable: Mind2Web-2
  rubric tree (MIT). Recommendation adopted: make grounding mechanical — rules/predictions cite stored transition ids and
  are checked by replay against stored transitions; exam asked with and without SWM. Team D DeepSeek spend $0.0047
  (separate ledger raw/teamD).
- Team A (NeoCognition) landed: no SWM code/prompts/DSL/schemas/datasets published; ApprenticeBench unreleased (only
  route: email apprenticebench@neocognition.io; no form, paper or GitHub org — "Neocognition" GitHub org is an unrelated
  company). Verified: all figure data extracted from the page JS (raw/A/neocog_blog_swm_figures.json). Fig. 2 is an mp4:
  entry names only — Map {Bill form, Notices, Vendor record, Purchase order, Bills list}; Knowledge {Company policies,
  Who signs off, Bill conventions, Vendor documents}; Skills {Look up bills, Message and follow up, Draft a bill,
  Verify vendor documents}. Strongly supported: shared SWM built by Opus 5.5; entries carry provenance + validity dates
  (exam answers cite task numbers and dated rate versions). Decision: ApprenticeBench is out of scope (blocked:
  unreleased); primary public testbeds = ServeLearnBench, AutomationBench.
- Team F2 (benchmarks) landed. AutomationBench v1.0.6 (`4a8e106`, MIT, needs Python 3.13): usable; 1398 tests pass;
  47 simulated SaaS APIs / 758 endpoints, 600 public tasks (6 domains x 100); agent tools = `api_search` + `api_fetch`;
  end-state assertion scoring. Smoke with ds-flash: 1/3 pass, ~$0.075/public task at peak (~1.6M prompt tokens,
  97% cached, 28–32 calls) — costly for our budget; ~1/3 of calls are endpoint discovery (a map can remove this).
  No state persists across tasks; NeoCognition's 100/100 split is not public → seeded domain-stratified split
  `raw/F2/automationbench_split_seed0.json`. AppWorld usable on CPU (CAM2 adapter works with env vars set).
  OSWorld 2.1 public but infeasible (no KVM, 15 GB image). WebArena infeasible (~400 GB). Merged F2 ($0.158) and
  Team D ($0.005) spend into results/cost_ledger.jsonl.
- Team E (memory) landed: HippoRAG 2 (`d5c8329`, MIT) ran on CPU with ds-flash + MiniLM (93 tests pass) but is a
  passage index with untyped triples: no consolidation, conflicts, versioning, scope or executable knowledge; a
  correction became a second conflicting triple and the reader hallucinated. Its own ablations show graph/PPR gains
  are small on simple factual lookup at 4k–23k passages. **Decision: do not use HippoRAG as the SWM store**; keep
  typed rules + lexical retrieval, resolve conflicts at write time (supported by OSU's LLM-Knowledge-Conflict finding
  of confirmation bias under mixed evidence); adopt its per-source provenance for retraction. Spend ~$0.02 merged.
- Team C (exploration/curriculum) landed: EarlyExperience pipeline code exists only in commit `f39f970` (MIT; AppWorld,
  tau-bench, BFCL adapters); its exploration (restore expert state → try K alternatives → record transitions) needs
  no RL and ran here on CPU for tau-bench (6,340 probes) and BFCL. Neither repo builds an environment map. ACuRL has no
  licence file → re-implement its success-band curriculum only. tau-bench does not enforce its own policy in the env
  (policies only via judge). AppWorld data must stay encrypted when redistributed → never commit AppWorld-derived
  logs in plaintext.
- Team B (SkillWeaver `f2a63d6`, MIT) landed: pipeline propose→practice→LLM-judge→synthesise Python→static check→
  "test" (= no exception) traced; library/executor/retrieval/LLM wrapper are generic and ran against a toy JSON tool env
  via a ~35-line adapter with ds-flash; full live loop ran on a toy site with headless Chromium. **No pre/postconditions or
  verification** ("tested" = no exception; a half-applied change was left behind). Defects: code failing validation 10x
  still merged; semantic knowledge never written; embedding retrieval never called; upstream WebArena eval broken
  (missing module) and WebArena infeasible here. ASI (CC BY-SA) idea worth re-implementing: replay the task with the new
  skill and revert it if the judge fails. Decision: keep our sandboxed skill format (adds require/check pre/post
  conditions, budgets, composition) and adopt SkillWeaver's propose/practice + ASI's replay-admission ideas; do not
  depend on SkillWeaver code (browser-coupled prompts/validator). Spend $0.142 merged.
- Team F1 (ServeLearnBench `57aa919`, Apache-2.0, arXiv 2610.07792) landed: installed, 38 tests pass, `slb verify` OK,
  official runner works unmodified against DeepSeek. Method interface = `context(task)->str` (system-prompt text only)
  + `update(results)` per block of 12 served episodes; feedback = scalar score only (binary Retail/Banking). 9 scenarios,
  53 windows, hidden policies change at window starts. Paper DS V4.1 Flash Avg.H: Blind 14.4, RAG 44.3, CH 53.3,
  Prime 60.3 (best), Oracle 95.6. Smoke: Blind banking_l1 W0 H 0.0 / FS 95.8; RAG after 24 serves H 16.7 (n=6).
  Cost: Blind ≈ $0.001/banking test episode off-peak; RAG all 9 ≈ $70 (too expensive); banking l1–l3 B/O/RAG ≈ $14.
  Cheat vectors fenced (setup bundle, task object fields, task ids, block/window timing, result rows, dataset files).
  Spend ≤ $0.38 merged (worst case incl. killed episode). **Decision: ServeLearnBench (banking first) is the primary
  testbed for the knowledge component; AutomationBench (cost ~$0.05/task) for map+skills at small scale.**
- Team J (CUAWright Skill Factory, MIT): replay-gated admission + regression replay on update; template grouping of ≥2
  solves; no framework pre/postconditions; several holes found (unverified overwrite in default mode). Adopt: replay
  gate, regression re-runs (window-tagged for drifting envs), ≥2-episode alignment before skill synthesis.
- Team I (hermit "MetaWorld Model", Infini-AI-Lab/hermit `95164814`, Apache-2.0) landed (`archaeology/I_hermit.md`):
  MWM = a git folder the acting agent reads through a `wm()` tool (dated, scoped, sourced markdown entries with
  `last_confirmed_t`, drift lines, a docket of open cases, tested stdlib-only programs, a 30K-char briefing), rewritten
  after every block of 12 episodes by a sandboxed coding-agent session (Codex / Claude Code / Pi) under a 20K-char
  contract; an edit is kept only if programs' tests pass. Claimed SLB retail_l3 (GLM 5.3 Flash, 1 run, no cost):
  H 45.3 vs best leaderboard 28.7. Learner could NOT run here (bubblewrap install was denied; not retried). Host side ran
  on DeepSeek (9 episodes, $0.0268). Leak risks found in hermit's setup: its learner can probably read the installed
  `servelearnbench` package (hidden-rule schedule; prompt-only fence), its prompt-only baseline sees task ids, MWM gets an
  extra tool channel the leaderboard methods lacked. Bug: `wm trace` pads record ids to 3 digits, SLB uses 4.
  **Decision: not our base and not run as a baseline (needs bwrap + a coding-agent learner, est. $10–40/run, plus a
  leak audit); port ideas only** — last-confirmed stamps and explicit "when NOT" scope (now in our SLB learner and
  renderer), docket ≈ our experiment agenda (independent convergence), program admission (test, count repairs, retire
  after 3rd failure) for our skills. Our SLB learner is a plain LLM call with no tool or file access, so the L1 leak
  cannot apply to it. Spend $0.028 booked (upper bound).
- 2026-12-09 ServeLearnBench learner implemented as official `Method` subclasses (`src/swm/adapters/servelearn.py`) and
  a capped wrapper around the official Runner (`experiments/run_slb.py`). Pilot (truncated: banking_l1 W0, 36 of 84
  serving, 20 seeded test tasks; dev run, not a result): SWM H 70.0 (n=10) / F 100 (n=10), $0.10 at peak. The learner
  bracketed the electronics limit (546.93–724.86 vs documented 500) from scalar scores alone and inferred two members of
  the unpublished restricted-payee roster. It also over-generalised once (gift cards "unlimited") and revised it the
  next block, mislabelling the correction as a policy change; the prompt now requires same-situation earlier-pass /
  later-fail evidence before a change is claimed.
- 2026-12-09 03:12 UTC — First full-stream results (banking_l1, official runner/verifier, executor GLM-5.3-Flash):
  Blind H 0.0 / F 93.6 and Oracle 100 / 100 reproduce the paper's GLM cells (0.0 / 95.7; 100 / 100).
  **SWM built by GLM-5.3-Flash itself (learner = executor = GLM-5.3-Flash), seed 0: H 95.2 / F 98.9** (paper GLM best
  = Prime 94.0 / 98.9; CH 53.6 / 63.8; RAG 69.0 / 95.7). Learning spend $0.036 for 28 blocks; final memory ≈1,000
  tokens (3 compressed rules + 1 open question + tool map) stating all four hidden policies, with the electronics limit
  bracketed to [640.83, 669.54) (truth 650). Per window H: 75 / 100 / 100 / 100. n = 1 run → provisional until the
  second seed and the DeepSeek replication finish (G R11/F12). Exam on its memories: adapt 90.0 / general 97.5; all
  errors are restricted-payee membership questions (roster not yet observed at W0; examinee misapplication at W3).
  DeepSeek-Pro as learner at effort=high spent all 12k tokens on reasoning and returned nothing; at effort=medium with
  32k tokens it works ($0.024/block off-peak). Spend guard: run meters now also re-read the shared ledger.
- 2026-12-09 03:17 UTC — banking_l1 GLM, both seeds and the baseline done. SWM (GLM → GLM) seed 1: H 95.2 / F 98.9
  (per-window H 100 / 100 / 80 / 100), learn $0.051. **Consolidated notes (GLM → GLM): H 95.2 / F 98.9 as well**
  (per-window H 75 / 100 / 100 / 100). On banking_l1 with this executor both learners are at ceiling (80 of 84 adapt
  test tasks each), so banking_l1 cannot separate them. Exam (adapt questions): SWM s0 90.0, s1 91.7, notes 87.5:
  a 2–4 point gap, inside run-to-run noise at n = 1–2.
  **Pre-registration for the held-out scenario.** banking_l1 was the development scenario: the learner prompts were
  revised on its pilots, and I read its hidden rules to write the exam. banking_l2 (and retail_l1) are held out. The
  learner and renderer code is frozen at commit `bcfaed8` (`src/swm/adapters/servelearn.py`, `experiments/run_slb.py`)
  and is not changed after I read banking_l2's hidden rules to build its exam. Planned comparison on banking_l2
  (DeepSeek-Flash builds and executes): SWM vs consolidated notes, 2 seeds each, plus official Blind / Oracle; starts
  04:00 UTC (off-peak). The claim "SWM beats notes" needs a hidden-slice difference whose paired 95% CI excludes 0,
  pooled over seeds; otherwise the result is reported as no difference.
- 2026-12-09 03:19 UTC — **Incident (mine), recovered.** To check that my exam refactor left the banking_l1 questions
  byte-identical, I ran `git stash` / `git stash pop`. That replaced files that three running processes held open:
  `slb_b1_g_rag_s0/rows.jsonl`, both chains' `p1_banking_l1.jsonl`, and the notes chain's `stdout.log`. Their later
  writes now go to the unlinked inodes. No data is lost: a holder process keeps those inodes open and writes the full
  content back to the original paths when each writer exits. Those runs compute `summary.json` from the visible
  (stale) file, so their summaries are recomputed afterwards from the restored rows with the official scorer
  (`scripts/slb_resummarise.py`, which records the old values under `rescored`). Rule from now on: no `git stash` or
  checkout while runs are live. The banking_l1 exam check passed (question-set hash unchanged).
- 2026-12-09 03:23 UTC — **Failure analysis, banking_l1 GLM** (`scripts/slb_failures.py`, adapt test tasks failed /
  total per family and window). Blind fails every adapt task. SWM s0 misses 4/6 restricted-payee tasks at W0 (roster
  not yet seen). Notes misses 4/4 gift-card tasks at W0. **SWM s1 misses 4/4 overseas-jewelry tasks at W2 after 0/12
  at W1: a false change claim.** At serving t=228 the acting agent approved an overseas jewelry charge without
  looking up the merchant region and scored 0. The GLM learner logged this as "deny_case(corridor_blocked) scored 100
  earlier but 0 at t=228 (policy change)", superseded the correct rule and opened an experiment for alternatives; the
  correct rule came back at t=312 (W3). The learner misattributed the action, since no deny was taken at t=228. The
  prompt's same-situation requirement does not prevent this. A mechanical check would: accept a change claim only if
  the cited later episode's parsed actions contain the old decision (the LLM-free map already parses actions). This is
  NOT applied to the frozen learner used in the held-out banking_l2 comparison. It is a candidate v2 to be tested as
  a separately named variant afterwards.
- 2026-12-09 03:33 UTC — **Retention chains stopped by me (budget).** Retail_l1 costs ≈$0.0017 per episode on GLM
  (1,104 episodes), so both chains would have hit their $1.6 caps about 60% into retail_l1, before the banking re-test.
  Both chains also tested *domain-scoped* memories (SWM, scoped notes). Neither can overwrite banking content while
  learning retail, so their retention result was predictable by construction. The informative baseline is unscoped
  consolidated notes (one notebook rewritten across domains). Their banking_l1 phases are complete streams and count
  as extra runs: SWM H 100 / F 98.9; scoped notes H 95.2 / F 92.6. GLM banking_l1 totals: SWM 95.2, 95.2, 100 (mean
  96.8) vs consolidated notes 95.2, 95.2 (scoped). Retention (F5) moves to DeepSeek: SWM vs unscoped consolidated notes,
  with a shorter interference phase. OpenRouter spend $3.50 at 03:32; remaining committed: GLM RAG (≈$0.4) and the
  GLM-executor half of the DS-Pro builder run (≈$0.3).
- 2026-12-09 03:38 UTC — **Post-hoc finding on banking_l1 (GLM builds and executes), and a pre-registered secondary
  metric.** Test scores tie (SWM 96.8 over 3 runs vs consolidated notes 95.2 over 2; paired Hidden diff +1.6, 95% CI
  [−4.0, 7.1]). Performance *while serving* differs: mean reward over the 114 hidden-dependent served episodes is
  SWM 89.5 vs notes 78.5, paired per served episode (the same stream for every method): +11.0 [4.5, 18.4]. On the 222
  fully specified served episodes: +7.8 [3.5, 12.3] (`scripts/slb_stats.py --phase serving --include-chains
  --merge notes_consolidated_scoped@glm-flash=notes_consolidated@glm-flash`; scoped and unscoped notes are the same
  method on a one-scenario stream). Most of the gap is in W0 (SWM 68–77 vs notes 32–50, `scripts/slb_serving.py`):
  the SWM adapts faster. Notes also lose fully specified served cases, i.e. their notes sometimes override correct
  documentation. I found this after seeing the data, so on banking_l1 it is exploratory. **Pre-registered now, before
  any banking_l2 or DeepSeek banking_l1 result exists:** secondary metric = served-episode mean reward (hidden,
  fully specified), paired per served episode, seeds pooled. "SWM adapts faster online" is claimed only where its CI
  excludes 0. The primary metric is unchanged (test Hidden).
- 2026-12-09 04:02 UTC — **Container restart at 04:00:02; everything relaunched 04:01.** The restart killed all launchers.
  The two DeepSeek retention chains had started 2 s earlier and had written only their config lines; their empty
  directories were deleted and the chains restarted (unmetered spend from those 2 s: < $0.01). Its log is kept as
  `results/slb_chain/wave_chain_ds.aborted_by_container_restart.log`. No other run had started. Running from 04:01,
  off-peak, all with the learner code frozen at `bcfaed8` (diff to the code they loaded: 0 lines):
  - banking_l1 on DeepSeek, 7 runs: blind, oracle, swm ×2, notes_c ×2, swm built by DS-Pro.
  - banking_l2 held-out on DeepSeek, 6 runs: blind, oracle, swm ×2, notes_c ×2.
  - 3 transplants: GLM-built memories → DS executor.
  - 2 retention chains: banking_l1 → retail_l1 W0–1 → re-test, swm vs unscoped notes_c.

  Then, after they had loaded: **`swm_v2`** (opt-in, separately named) was added, with change claims verified
  against the cited episode's parsed actions; the unit test also asserts that default `swm` behaviour is
  unchanged. `--provider-margin` was also added, and the GLM banking_l2 runs (swm, notes_c; GLM builds and
  executes) were launched with the OpenRouter guard at $5.50 ($3.93 spent).
- 2026-12-09 04:28 UTC — **Second container restart (≈04:24; the VM was replaced).** It interrupted 15 runs mid-stream.
  Finished before it: DS banking_l1 blind, oracle, swm ×2; DS banking_l2 blind, oracle; the 3 transplants. Rows
  files were intact (every line valid JSON). All 15 were resumed at 04:28 with the official Runner's `--resume`
  (`experiments/slb_resume.py`; chains gained `--resume`). What resuming means for a learner: the resumed
  learner starts empty and rebuilds its memory by replaying `update()` over the recorded served episodes, block by
  block, then continues the stream. Test rows recorded before the restart were produced with the pre-restart memory,
  which is kept in `memory_pre_restart_0424/`. Later windows use the rebuilt memory. The rebuild re-runs the learner
  model on identical inputs, so it is a second sample of the same learner, not a different method. Every resumed run
  is marked "resumed" in EXPERIMENTS.md, and the analysis reports with and without resumed runs where it matters.
  Unmetered spend lost at the restart (the ledger flushes every 40 calls): at most ≈$0.02 per run.
  **GLM banking_l2:** these episodes cost ≈$0.0015 each (≈$1.35 per full run, twice my estimate), so both full
  runs do not fit under the OpenRouter cap ($4.71 spent). Both were resumed with run caps of $0.45 and one shared
  guard that stops OpenRouter at $5.65. They will stop at about the same point, and they are compared only on
  windows both completed (labelled truncated).

## 04:47 — DS banking_l1 learners complete
- swm s0/s1 hidden 97.6 / 84.5, FS 96.8 / 96.8. notes_consolidated s0/s1 hidden 46.4 / 51.2, FS 91.5 / 95.7 (both notes runs resumed after the 04:24 restart: windows after the resume point use a memory rebuilt by replaying update() over done serving rows).
- Paired bootstrap (tasks × runs), test phase: Hidden +42.3 [31.0, 53.6], FS +3.2 [-2.7, 9.0]. Serving phase (secondary, pre-registered 03:38 for l2; post-hoc here): Hidden +38.6 [28.1, 49.1], FS +1.8 [-1.6, 5.4].
- slb_stats.py fix: between_run_sd skipped runs with no rows in a category (transplants have no serving rows) — previously ZeroDivisionError.
- Spend at 04:47: DeepSeek $9.92 / 20, OpenRouter $5.32 / 6.

## 05:41 — third container restart (~05:30); resume by RESTORING learner state (no re-learning)
- All 9 live DS runs and both GLM runs died. The GLM l2 runs had already stopped at their run caps ($0.45 each; planned truncation, OpenRouter at $5.61 / 6), so they are not resumed.
- New opt-in resume path (`--restore-memory`, `_RestoreMixin` in the SLB adapter): the official Runner still replays the completed serving blocks, but blocks the learner's own learning_log records are fast-forwarded with NO LLM call; at the last logged block the learner's saved state (SWM: the per-block snapshot + experiments.json; unscoped notes: the logged context text) is loaded and must render exactly the logged context text, or the run stops. Blocks the rows hold but the log does not are learned normally. Tests: tests/test_servelearn_adapter.py (restore fast-forwards without learning; mismatched replay refused). The learner algorithm is unchanged.
- Why: the 04:28 resumes used the official replay, which RE-RUNS all learning (re-rolled memory + learner cost charged again). From now on a restart does not change what a run has learned. Runs resumed at 04:28 keep the memory rebuilt then (documented as a limitation).
- First SWM attempt failed safely (no LLM calls): learner-call error lines in learning_log ("block": "t348") were read as block records; fixed (only integer blocks), relaunched.
- slb_resume.py: cap now computed from the ORIGINAL cap (max over all manifests) minus ledger spend (before, a second resume would subtract earlier spend twice); `--restore` (backup copy of memory, kept in place); `--not-before HH:MM`.
- Launched now (off-peak until 06:00): b2 swm s0/s1 (31 / 30 blocks restored), b2 notesc s0/s1 (38 / 45 restored). These are the pre-registered held-out comparison.
- Deferred to 10:00 UTC (DeepSeek off-peak; peak price is 2x): b2 swmv2 s0/s1, b1 swm_pro_s0, both chains. Dry-run check (scripts/slb_restore_check.py: scratch copy, LLM disabled, stop at first new episode) passed for all five.
- Chains: remaining cap raised to $0.45 each (original 1.20 − ~$0.97 booked, part of it the 04:28 replay re-learning); still far inside the $20 DeepSeek limit.
- Spend at restart: DeepSeek $12.69 / 20 (ledger flushes every 40 calls, so up to 40 calls per killed run may be unbooked), OpenRouter $5.61 / 6.

## 05:54 — exam on DS banking_l1 memories; loader bug fixed first
- Bug found before running: three readers of learning_log.jsonl (exam memory loader, TransplantMethod, site builder) took every line with a "block" key, including learner-call error lines ("block": "t348"). For logs with error lines this shifts which block's memory is used per window. Fixed (integer blocks only). Not affected: every earlier exam and transplant (their GLM source logs contain 0 error lines). The DS swm logs contain 2 each, so the fix mattered for this exam.
- Exam (examinee glm-flash, 240 q): adapt swm 94.2 / 76.7, notes_c 43.3 / 25.0; general 97.5 / 90.8 / 96.7 / 70.0. Cost $0.048 (OpenRouter now ≈ $5.66 / 6).
- b2 notes_c s0 / s1 finished (restored at 05:39): W4 test 61.2 / 58.8.

## 06:19 — PRE-REGISTERED held-out result (banking_l2, DeepSeek builds and executes): no difference; SWM harms fully specified tasks
- Test Hidden (primary): SWM 32.3 / 36.6 vs consolidated notes 34.9 / 28.0; paired SWM − notes **+3.0 [−4.6, 10.8]**. CI includes 0 → by the pre-registered rule, **no difference**.
- Served Hidden (secondary): +7.6 [−0.6, 15.7] → no claim.
- Fully specified (test): SWM − notes **−13.4 [−20.1, −7.2]**, SWM − Blind −14.7 [−21.4, −8.0]; notes − Blind −1.2 [−7.2, 4.7]. SWM makes documented cases worse; notes do not.
- Both learners are barely above Blind on Hidden (+11.3 and +8.3) and far below the published CH 61.8 / Prime 70.4.
- So the banking_l1 DeepSeek advantage (+42.3) did not replicate on the held-out scenario. F1 fails on held-out data.
- Analysis (`results/analysis/slb_b2_ds_heldout.md`): the experiment agenda's free-text "try:" suggestions leak into cases they were not written for. 43% / 67% of SWM's FS test failures use a reason code an agenda suggestion proposed at the time, vs 10% / 18% of FS successes. Plus over-general rules that the renderer says override the documents.
- Families no method learned: overseas electronics, the multi-leg fallback families (F_batch / F_limit / F_transfer), B_cap at W4.
- swm_v2 (post-hoc; resumes 10:00) looks better on completed windows. Exploratory only, so no claim from it.
- Figures: `figures/slb_banking_l2/` (swm_v2 drawn from partial runs until they finish).

## 06:21 — AutomationBench pilot scheduled (10:00 UTC, off-peak)
- `ab_pilot_swm_s0`: SWM (map + rules + restricted-Python skills), DS-Flash builds and executes, 12 learning + 12 test tasks (frozen checkpoints at 0 and 12), cap $0.90, 4 workers. Launcher: `experiments/ab_pilot_launch_1000.sh`.
- Purpose: a feasibility pilot only. Does the learner admit any skill on AutomationBench, and what do learning and test tasks cost? n = 12 cannot support a claim about learning (F8 stays untested).
- Budget check: DeepSeek $14.14 now + ≈$1.9 for the deferred ServeLearnBench runs + ≤$0.90 here ≈ $16.9, within the $20 limit with room for unbooked calls.

## 06:35 — exam on banking_l2 memories (held out)
- Adapt: SWM 28.7 / 52.0 vs consolidated notes 64.7 / 64.0. General: SWM 66.7 / 70.0, notes 96.7 / 88.0, no memory 90.7.
- F11 fails on held-out data (SWM below notes). The SWM memory makes the examinee worse on questions the documents answer, which confirms the fully-specified harm (§4.2) independently of acting.

## 08:59 — runs started at peak on the user's request; learner-cap bug on resume found and fixed; chains repaired
- At 08:50 the user asked to start the queued runs now instead of at 10:00 (about $2.2 extra at peak). Started: swm_v2 s0/s1, swm_pro_s0, both chains (cap $0.80 each), and the AB pilot (cap raised to $1.50 for peak prices).
- **Bug (mine).** `run_slb*.py` gave the learner's LLMClient `run_cap_usd = --cap`, but the client checks the run's WHOLE ledger history while the Meter counts only the current process. After a resume, where --cap is the remaining budget, the learner's calls were refused ("cap reached") and the executor kept serving: learning stopped silently.
- Impact (searched every log for refused learner calls):
  - GLM banking_l2 swm and notes, from W2 on. Already a no-claim, truncated pair; only W0–W1 are reported now (the notes W2 figure was removed).
  - SWM chain, blocks 46–47 (retail W1). Block 45 also failed (IncompleteRead) at the 05:30 restart.
  - Notes chain, blocks 40–42 (after its 08:51 resume).
  - No other run. swm_v2 and pro were stopped pre-emptively before their learners hit the limit. Two "cap $" hits in swm_v2 s1's log are rule text about banking_l2's approvable cap, not errors.
- Fix: on --resume the learner's cap = --cap + the run's booked spend. Same meaning as the Meter.
- Repair:
  - Each chain's log was cut back to its last good block (SWM 44, notes 39); the removed lines are kept in `memory/learning_log.removed_blocked_learner_0900.jsonl`.
  - The SWM chain's retail W1 test rows (64) and its banking W3 re-test, both taken with the blocked memory, were moved to `*.blocked_learner_0900.jsonl`. They will be REPORTED alongside the rerun, not dropped. Blocked version: retail W1 70.3, re-test banking W3 100.
  - The chains were resumed with restore (dry run passed: 44 / 39 blocks, context verified). The affected blocks are re-learned from the same served episodes, and the tests run fresh.
- swm_v2 s0/s1 and pro were resumed with restore (42 / 38 / 24 blocks) and the fixed cap.

## 09:10 — finished runs; learner budget exhaustion found (DeepSeek comparisons confounded)
- Finished: swm_v2 s1 (H 70.4 / F 93.5), pro builder (banking_l1 H 78.6 / F 87.2), both DS chains (re-test banking W3: SWM 100 → 100, notes 89.6 → 89.6).
- swm_v2 vs SWM on banking_l2 hidden: +30.1 [22.0, 37.6] (post hoc). Its verifier rejected only 0 and 4 change claims, which cannot explain that. Counting learner errors led to the cause.
- **Finding.** DeepSeek learner calls often spend the whole token budget on reasoning and return nothing, so the block teaches nothing. Budgets I set: SWM 12,000, notes 6,000 (unequal, never checked). Blocks without an update:
  - DS notes: banking_l1 54–57%, banking_l2 82–84%, chain 57%.
  - DS SWM: banking_l1 7%, banking_l2 67–82%, chain 6%.
  - swm_v2: 29–31%.
  - GLM: 0–3%, except the resume-bug runs.
  (`scripts/slb_learner_truncation.py`, `results/analysis/slb_learner_truncation.md`.)
- **Consequences.** Confounded:
  - every DS SWM-vs-notes comparison (banking_l1 +42.3, banking_l2 pre-registered +3.0, the swm_v2 gain);
  - the DS exam comparisons;
  - the DS learning-cost comparison.
  The earlier reading "DS is a weak notes builder; SWM structure makes it a better builder" is withdrawn. The pre-registered banking_l2 result stays recorded as run but did not test learning as intended. The only clean SWM-vs-notes comparison is GLM banking_l1: +1.6 [−4.0, 7.1] test, no difference.
- Fix (code only; old runs reproduce): `NotesMethod(learn_max_tokens=...)`; `run_slb.py --learn-max-tokens` applies one budget to every method and the manifest records it.
- Next: an equal-budget pilot (banking_l2 W0, swm and notes, 32,000 tokens each, off-peak after 10:00) to check the no-update rate. A full rerun needs budget beyond the $20 DeepSeek limit, so I will ask before starting it.
- Ledger at 09:13: DeepSeek $17.00, OpenRouter $5.73.

## 09:24 — AutomationBench feasibility pilot finished
- `ab_pilot_swm_s0`: 12 learning tasks, then the same 12 test tasks frozen at checkpoint 0 and checkpoint 12. Success 3/12 → 5/12; mean partial score 0.38 → 0.72. Paired: 2 fail → pass, 0 pass → fail (exact p = 0.5). There is no repeat of checkpoint 0 to measure variance, so this is not evidence of learning.
- Skills: 6 proposed, 0 admitted by the replay gate; 1 skill call in 12 test tasks. The skill learner hit its 8,000-token budget on 4 of 7 calls (3 returned nothing). Memory reached 26.8k tokens, 17.8k of it map.
- Cost $1.22 (act $1.02, learn $0.20), under its $1.50 cap. F8 stays untested (REPORT §4.7).

## 09:36 — DeepSeek limit raised to $26 (user approval)
- The user approved raising the DeepSeek limit ($20 → $26) for an equal-budget SWM-vs-notes comparison on an untouched scenario. `PROVIDER_CAPS["deepseek"] = 26.00`.
- Correction to my estimate: retail_l2 has 810 served + 765 test episodes, 1.8× banking_l2. That puts it at ≈ $2–2.6 per learning run, ≈ $10 for 2 × 2 runs plus Blind, which does not fit. Counted with `wc -l` only; no content read.
- Candidates that fit: pitch_l2 (324 / 144) or pitch_l1 (216 / 96). Both are untouched, from a domain our learner prompts were never tuned on. I'll choose after the 10:01 pilot gives learner cost per block at a 32,000-token budget, and pre-register here before any run on it.

## 10:21 — equal-budget pilot passed; PRE-REGISTRATION of the equal-budget banking_l2 replication
**Pilot** (`slb_pilot_b2w0_eq32k_{swm,notes_consolidated}`, banking_l2 W0 only, 20 test tasks):
- No-update blocks: 0/9 for both, with a 32,000-token budget each. Largest call: notes 26,038 tokens, SWM 18,164.
- Learner cost per block: SWM $0.0072, notes $0.0104. Executor $0.0012 per episode (off-peak).
- Test (n = 20, not a result): H 44.4 / 44.4, F 90.9 / 63.6.

**Scenario choice.**
- retail_l2 (≈ $10) and banking_l3 (≈ $7.4, leaving no margin under the $26 limit) do not fit.
- pitch is graded by an LLM judge on OpenRouter ($0.27 left there), and it involves no tool use.
- So: a **corrected replication of the 03:38 pre-registered banking_l2 comparison**. It is not untouched data: I
  analysed banking_l2's failures at 06:00. But the learner prompts and code have not changed since the freeze at
  `bcfaed8`. `git diff bcfaed8 HEAD` on the adapter shows only:
  - the opt-in swm_v2 path (not used here);
  - restore;
  - error-line filtering;
  - the learner budget parameter.
  Only the budget differs from the 03:38 runs.

**Pre-registered design (fixed before any run):**
- Runs: `slb_b2eq_swm_s0/_s1`, `slb_b2eq_notesc_s0/_s1`.
- Setup: banking_l2 full official stream (500 served / 387 test). DeepSeek-Flash builds and executes (executor
  effort high; learner thinking on, effort high). `--learn-max-tokens 32000` for both methods. Seeds 0 and 1.
- Code: the commit that carries this entry.
- **Primary:** test Hidden, SWM − consolidated notes, paired bootstrap over tasks × runs (`scripts/slb_stats.py`,
  unchanged). A claim needs a 95% CI that excludes 0.
- **Secondary:** served Hidden (same rule). Test FS difference reported; harm is claimed if its CI lies below 0.
- **Validity:** every run must have ≤ 10% blocks without an update (`scripts/slb_learner_truncation.py`).
  Otherwise the comparison is reported as invalid, not dropped.
- **Budget:** cap $1.75 per run; provider margin 0.5, so the global stop is at $25.50. If any run stops on a cap,
  only windows completed by all four runs are compared, and that is stated. Expected total ≈ $5.8, which takes
  DeepSeek from $18.09 to ≈ $23.9.
- Reference arms: the existing banking_l2 Blind (23.1 / 90.5) and Oracle are reused. Same executor and stream.

## 10:24 — pre-registered replication launched; bootstrap ordering bug fixed (CIs recomputed)
- Launched at commit 35145c1, as pre-registered above: `slb_b2eq_swm_s0/_s1`, `slb_b2eq_notesc_s0/_s1`. Learner budget 32,000 for both, cap $1.75 each, provider margin 0.5.
- **Bug (mine) in `scripts/slb_stats.py`.** The bootstrap resampled runs per task while iterating a Python `set` of task ids. Set order depends on the per-process hash seed, so identical inputs gave slightly different CIs from one invocation to the next. Example: banking_l2 primary [−4.6, 10.5], then [−4.8, 10.2]. Fixed by iterating in sorted order: CIs are now identical across hash seeds (checked with 3).
- All saved stats were recomputed (`results/slb_stats_*.json`). New `--only <prefix>` flag selects run directories so the replication does not pool with the old runs. Statistics unchanged. Every interval moved by ≤ 0.6 points; no CI changed sides of 0. Values now reported:
  - banking_l1 DS: test H +42.3 [31.0, 53.0], FS +3.2 [−2.7, 9.6]; serving H +38.6 [28.5, 48.7].
  - GLM: test H +1.6 [−4.4, 7.1]; serving H +11.0 [4.4, 18.6].
  - banking_l2 primary: +3.0 [−4.8, 11.0]; FS −13.4 [−19.9, −7.0]; serving H +7.6 [−0.9, 15.7].
  - swm_v2 − SWM: +30.1 [22.3, 38.2].
  REPORT, spec, EXPERIMENTS and the analyses now carry these values. Earlier LEDGER entries keep the values as computed then.
- The pre-registered analysis of the replication will use the fixed script with `--only slb_b2eq_`. Neither change touches how the comparison is computed.

## 11:53 — RESULT of the pre-registered equal-budget banking_l2 replication
All four runs finished and are valid. Blocks without an update: SWM 2/45 (both unparseable output, not budget) and
0/45; notes 0/45 and 0/45. Analysis exactly as registered (`slb_stats.py --only slb_b2eq_ slb_b2_blind slb_b2_oracle`).

| | SWM (s0, s1) | notes (s0, s1) | SWM − notes [95% CI] |
|---|---|---|---|
| **test Hidden (primary)** | 83.3, 77.4 (80.4) | 79.0, 90.3 (84.7) | **−4.3 [−10.2, 1.6]: no difference** |
| test FS | 99.0, 100 (99.5) | 99.5, 96.0 (97.8) | +1.7 [0.0, 4.2]: no claim (the CI does not exclude 0) |
| served Hidden (secondary) | 70.6 | 71.5 | −0.9 [−7.6, 6.1]: no difference |

- Both methods are far above Blind (23.1 Hidden): SWM +57.3 [49.7, 64.8], notes +61.6 [54.0, 68.8].
- Both are above the paper's DS-Flash CH (61.8) and Prime (70.4) on Hidden. That comparison is indicative only:
  it is our run of the official harness, not the paper's.
- The fully-specified harm seen in the starved runs (−13.4) is gone. SWM FS is 99.0 and 100, so the agenda leak
  did not show up with a working learner.
- **Cost (off-peak, metered).**
  - SWM learning $0.225 / $0.236 vs notes $0.406 / $0.324: SWM 37% cheaper.
  - SWM acting $0.68 / $0.77 vs notes $1.04 / $0.85.
  - Whole run: SWM $0.90 / $1.00 vs notes $1.45 / $1.18.
  - Test cost per task (re-priced off-peak): SWM 0.68 / 0.80 vs notes 1.16 / 0.90 ×10⁻³, ≈ 0.72×. Not ≤ 0.5×.
- **Learning cost per block,** last third vs first third: SWM −32%, −17%; notes −8%, −17%.
- **Memory at the end:** SWM 1,739 / 2,080 vs notes 2,064 / 1,726 tokens. Mixed.
- **Verdict.** With equal, adequate learner budgets, SWM and consolidated notes reach the same accuracy on the
  held-out scenario. SWM gets there for less money. F1 (SWM beats notes) is **not supported**. This agrees with the
  one earlier clean comparison (GLM banking_l1, +1.6 [−4.4, 7.1]).
- DeepSeek spend $22.61 of $26.

## 13:18 — third seed for the equal-budget banking_l2 comparison (robustness, within the $26 limit)
- Why: F12 asks for ≥ 3 runs per arm, and the registered comparison has 2 + 2. The user asked why nothing was running. This run fits the remaining DeepSeek budget ($3.39).
- Runs: `slb_b2eq_swm_s2`, `slb_b2eq_notesc_s2`, seed 2. Settings identical to 10:21: learner budget 32,000 for both, same code. The learner code is unchanged since 35145c1; the later commits touch only stats and figure scripts and docs.
- Caps: SWM $1.15, notes $1.55, provider margin 0.4, so the global stop is at $25.60. Worst case $25.31.
- Reporting rule, fixed now:
  - The registered 2 + 2 result (−4.3 [−10.2, 1.6]) stays the primary result.
  - The 3 + 3 result is reported next to it as a robustness check, whatever it shows.
  - Same validity rule (≤ 10% blocks without an update).
  - If either run stops on its cap, both seed-2 runs are reported only on the windows both completed.

## 13:22 — opt-in learner retry (code only, no spend)
- What: `run_slb.py --learn-retries N` asks a learner call again, up to N times, when it fails or returns no usable
  answer. A usable answer is parseable JSON for SWM and a non-empty answer for notes. It applies to every learning
  method alike (SWM and its ablations, all notes variants) and is recorded in the manifest, in `config()` and per
  block as `retries`.
- Default 0 = the behaviour of every run so far. The seed-2 runs started at 13:18 had already loaded the old code and
  run with retries 0 as registered.
- Also: `--learn-max-tokens` now reaches the SWM ablations (`swm_rules`, `swm_noexp`, `swm_map`). Before, they
  always used 12,000; their default is unchanged.
- Tests: 4 new (retry off loses the block's update, as before; retry 1 recovers it), 28 pass.

## 14:32 — third-seed result (robustness check registered 13:18)
- Runs: `slb_b2eq_swm_s2` (\$0.99) and `slb_b2eq_notesc_s2` (\$1.16). Both finished all 5 windows under their caps
  and are valid under the registered rule: 0/45 blocks without an update each, no learner call at its 32,000-token
  budget.
- Seed 2 alone: SWM H 75.3 / FS 98.0; notes H 76.9 / FS 99.0.
- 3 + 3, paired bootstrap (deterministic; same script as 11:53):
  - test Hidden −3.4 [−9.1, 2.3];
  - FS +0.8 [−1.2, 2.8];
  - serving Hidden −0.8 [−6.8, 5.2].
- As registered, the 2 + 2 result (−4.3 [−10.2, 1.6]) stays primary and the 3 + 3 is reported beside it. They agree:
  no detectable accuracy difference.
- Cost over 3 + 3: SWM learned for 32% less and acted for 20% less. Learning + 100 test tasks was cheaper for SWM in
  all three pairs.
- Spend: DeepSeek \$24.76 of \$26 (global stop \$25.60); OpenRouter \$5.73 of \$6. Nothing else is running.
- Files: `results/slb_stats_banking_l2_ds-flash_eqbudget3{,_serving}.json`,
  `results/analysis/slb_b2eq_learning_cost3.json`, `figures/slb_banking_l2_eqbudget3/`. The learner-budget figure
  was refreshed. REPORT §0, §4.2b, §4.8, §5 (F1, F3, F12) and spec §4.13 updated.

## 14:35 — exam budget exhaustion found; PRE-REGISTRATION of the F11 exam on the equal-budget banking_l2 memories
- **Finding (mine, evaluation side).** The world-model exam gives the examinee 8,000 tokens per batch of 20
  questions. Some calls spent all of it on reasoning and returned no answers, which the grader scores as wrong.
  Unanswered questions per exam file:
  - banking_l2: SWM s0 60/300, SWM s1 20/300, no memory 20/300; notes s0 / s1 and oracle 0.
  - banking_l1: DS notes s1 40/240, DS notes s0 2/240.
  - The GLM-built banking_l1 memories and every other file: 0.
- Consequences:
  - The GLM exam comparison (F11 "fails under GLM", +2.5 to +4.2) is unaffected.
  - The DS exam comparisons were already marked confounded (learner budgets, §4.0). On answered questions only, the
    old banking_l2 SWM memories still score below notes: adapt 37.4 / 54.5 vs 64.7 / 64.0; general 80.0 / 76.6 vs
    96.7 / 88.0. The gap was inflated, not created.
- Fix: `run_slb_exam.py --max-tokens` (default 8000 keeps old results reproducible; a non-default value is added to
  the file name); every result now records `max_tokens` and `unanswered`. New `scripts/slb_exam_stats.py`.
- **Pre-registration (before any of these exam calls):**
  - Subjects: the six equal-budget banking_l2 memories, in this order: `slb_b2eq_swm_s0`, `slb_b2eq_notesc_s0`,
    `_swm_s1`, `_notesc_s1`, `_swm_s2`, `_notesc_s2`. After them, the no-memory baseline, if budget remains.
  - Exam unchanged: the same 300 questions (seed 0, 150 adapt), examinee glm-flash (thinking, effort high),
    batches of 20, same grader. The only change is an examinee budget of 32,000 tokens per call for every subject.
  - Primary: adapt accuracy, SWM (3 memories) − notes (3 memories). The CI is a two-level paired bootstrap
    (`scripts/slb_exam_stats.py`: memories within group, questions paired; 10,000 draws, seed 0).
  - F11 passes against notes only if SWM ≥ notes + 10 and the CI excludes 0. The retrieval and live-access arms F11
    also names are not run, so a pass would be partial.
  - Secondary: general accuracy (does the memory hurt questions the documents answer?).
  - Validity: unanswered ≤ 2% per subject. Above that, the subject is reported with an answered-only sensitivity.
  - Budget: `--cap 0.22` (OpenRouter is at \$5.73 of its \$6 limit; expected ≈ \$0.15). If the cap stops the run, I
    report only the seeds where both memories were examined.

## 15:11 — F11 exam result on the equal-budget banking_l2 memories (registered 14:35)
- All six memories examined (examinee budget 32,000 per batch), then the no-memory baseline, as registered.
  Cost \$0.16; OpenRouter \$5.90 of \$6.
- Adapt: SWM 66.7 / 79.3 / 70.7, notes 64.7 / 82.7 / 68.7, none 2.0. General: SWM 87.3 / 100 / 93.3, notes
  92.0 / 98.7 / 97.3, none 96.0.
- **Primary: SWM − notes on adapt +0.2 [−12.2, 12.0]. F11 fails against notes** (needs ≥ +10 with the CI above 0).
  General −2.4 [−10.4, 5.3].
- Validity:
  - SWM s0 has 20/300 unanswered, above the registered 2% bound. One window-0 batch came back as a 159-token reply
    with no reasoning and no parseable answers; this is a malformed reply, not budget exhaustion. All others: 0.
  - As registered, it is reported with the answered-only sensitivity (140 questions per slice): adapt +2.9
    [−9.3, 14.5], general −0.7 [−7.1, 6.0]. Same conclusion.
- The general-question harm of the earlier banking_l2 exam does not appear with working learners. REPORT §0, §4.5
  and F11, spec §4.13 and EXPERIMENTS updated.
- Not done: re-asking a batch that returns no answers. It would be a sensible exam fix, but it was not registered,
  so it is not applied to this result.

## 20:06 — DeepSeek limit raised to \$31 (user approval); PRE-REGISTRATION of the equal-budget banking_l1 rerun
- The user approved raising the DeepSeek limit from \$26 to \$31 and rerunning banking_l1 ("yes raise deepseek limit
  and rerun banking l1"). DeepSeek spend now \$24.76 by the ledger.
- **The account holds less than the new limit.** DeepSeek's balance endpoint reports \$4.07. The account started
  with \$28.95, and the ledger shows \$4.19 left, so the ledger under-counts real spend by about \$0.12 (3%).
  - `PROVIDER_CAPS["deepseek"]` is therefore 28.95, the account's total, not 31. With provider margin 0.4 the global
    stop is at a ledger total of \$28.55, which is ≈ \$3.9 of real spend, under the \$4.07 balance.
  - The design below was sized to this, before any run, from 3 + 3 runs to 2 + 2.
- Why: every DeepSeek banking_l1 SWM-vs-notes number (+42.3 on test Hidden) is confounded by unequal learner
  budgets (12,000 vs 6,000; notes made no update in 54–57% of blocks; LEDGER 09:10). This rerun gives the development
  scenario a valid comparison.
- **Pre-registered design (fixed before any run):**
  - Runs: `slb_b1eq_swm_s0/_s1` and `slb_b1eq_notesc_s0/_s1`: 2 + 2, as in the primary banking_l2 replication.
    3 + 3 (F12's minimum, ≈ \$4.0) does not fit the balance.
  - Setup: banking_l1 full official stream (336 served / 178 test). DeepSeek-Flash builds and executes. Executor
    effort high; learner thinking on, effort high. `--learn-max-tokens 32000` for both methods, `--learn-retries 0`.
    Seeds 0, 1. Everything is as in the banking_l2 replication (10:21) except the scenario.
  - Code: the commit that carries this entry. Since the banking_l2 replication's commit (35145c1), the learner code
    changed only by the opt-in retry (7b1e40c), which is off here.
  - **Primary:** test Hidden, SWM − consolidated notes, paired bootstrap over tasks × runs (`scripts/slb_stats.py
    --only slb_b1eq_ slb_b1_blind slb_b1_oracle`, unchanged). Two-sided; a claim needs a 95% CI that excludes 0.
  - **Secondary:** served Hidden (same rule). The test FS difference is reported; harm is claimed if its CI lies
    below 0.
  - **Validity:** every run must have ≤ 10% blocks without an update (`scripts/slb_learner_truncation.py`).
    Otherwise the comparison is reported as invalid, not dropped.
  - Reference arms: the existing DS banking_l1 Blind (0.0 / 95.7) and Oracle (100 / 100) are reused. Same executor
    and stream.
  - Caveats, stated now:
    - banking_l1 is the development scenario. I built and debugged the learners on it and analysed its failures,
      so this is not held-out evidence.
    - Under GLM both methods were near ceiling there (95.2 / 95.2), so a small difference is expected to be hard
      to detect.
  - **Budget:** cap \$0.80 per SWM run and \$1.05 per notes run, provider margin 0.4, so the global stop is at
    \$28.55. Expected ≈ \$2.65 (SWM ≈ \$0.57, notes ≈ \$0.75 per run, scaled from the banking_l2 runs by
    episodes and blocks). Worst case \$3.70 → \$28.46.
    - If a run stops on its cap, only the windows completed by all four runs are compared, and that is stated.
  - Timing: off-peak (DeepSeek peak is 01–04 and 06–10 UTC). All four runs start together now.
  - Not planned: an exam on these memories. OpenRouter has \$0.10 left, which is less than the ≈ \$0.15 an exam of
    six memories costs. A third seed per method would need a DeepSeek top-up.

## 20:43 — equal-budget banking_l1 result (registered 20:06); third seed registered as a robustness check
**Result (primary, as registered; 2 + 2 runs, all valid: 0/28 blocks without an update in every run):**

| run | Hidden | FS | per-window Hidden | cost (learn + act) |
|---|---|---|---|---|
| SWM s0 / s1 | 85.7 / 100 | 98.9 / 100 | 75 / 100 / 80 / 83; 100 / 100 / 100 / 100 | \$0.375 (0.104 + 0.271) / \$0.318 (0.077 + 0.241) |
| notes s0 / s1 | 82.1 / 84.5 | 100 / 97.9 | 75 / 71 / 80 / 100; 69 / 67 / 100 / 100 | \$0.552 (0.191 + 0.361) / \$0.470 (0.174 + 0.296) |

- **Primary, test Hidden, SWM − notes: +9.5 [1.2, 18.5].** The CI excludes 0, so by the registered rule SWM is
  better on banking_l1 with working learners.
- Secondary, served Hidden: +14.5 [6.6, 22.8]. FS: +0.5 [−2.1, 3.2], no harm.
- Against Blind: SWM +92.9, notes +83.3.
- Cost: SWM learned for 50% less (\$0.09 vs \$0.18), acted for 22% less (\$0.26 vs \$0.33), and the whole run cost
  32% less.
- **Caveats, as registered at 20:06:**
  - banking_l1 is the development scenario, so this is not held-out evidence.
  - Between-run SD on Hidden is 10.1 for SWM (100 vs 85.7) and 1.7 for notes, comparable to the 9.5 difference.
  - With 2 runs per arm, the bootstrap barely samples run-to-run variance.
  - The held-out banking_l2 result (−4.3 [−10.2, 1.6]; 3 + 3: −3.4) shows no SWM advantage. F1, defined on
    held-out data, stays failed.
- Spend: DeepSeek ledger \$26.47 (+\$1.71 for 4 runs); DeepSeek reports a \$2.40 balance.

**Third seed (robustness; registered before it runs).**
- Runs: `slb_b1eq_swm_s2`, `slb_b1eq_notesc_s2`, seed 2, settings identical to 20:06.
- The 20:06 design was cut from 3 + 3 to 2 + 2 only because of the balance. The 4 runs cost less than expected
  (\$1.71 vs ≈ \$2.65), so the third pair fits the balance the user approved spending.
- Reporting rule, fixed now:
  - The 2 + 2 result above stays primary.
  - The 3 + 3 result is reported next to it as robustness, whatever it shows.
  - Same validity rule.
  - If a cap stops a run, only the windows both completed are compared.
- Caps: SWM \$0.55, notes \$0.70, provider margin 0.4, so the global stop is at \$28.55. Worst case \$1.25:
  ledger \$27.72, real spend under the \$2.40 balance.

## 21:12 — banking_l1 third seed (robustness, registered 20:47)
- Runs: `slb_b1eq_swm_s2` H 97.6 / FS 100 (\$0.345); `slb_b1eq_notesc_s2` H 84.5 / FS 97.9 (\$0.448). Both are valid
  (0/28 blocks without an update) and finished under their caps.
- 3 + 3, paired bootstrap:
  - test Hidden **+10.7 [3.6, 17.9]**;
  - FS +1.1 [−1.1, 3.9];
  - serving Hidden +12.9 [6.4, 19.9].
- Between-run SD on Hidden: SWM 7.7, notes 1.4.
- As registered, the 2 + 2 result (+9.5 [1.2, 18.5]) stays primary. The 3 + 3 agrees: on banking_l1 SWM is more
  accurate than notes with working learners. Every SWM run (85.7, 100, 97.6) scores above every notes run (82.1,
  84.5, 84.5).
- Again mostly the gift-card rule. The seed-2 notes run misses it in all four windows (4 / 4 / 3 / 1 of 4); seed-2
  SWM misses it only in W0 (2/4).
- Cost over 3 + 3: SWM learned for 47% less (\$0.09 vs \$0.17), acted for 20% less, and the whole run cost 29% less
  (\$0.35 vs \$0.49).
- Spend: DeepSeek ledger \$27.27; DeepSeek reports a \$1.61 balance. OpenRouter \$5.90 of \$6. Nothing is running.
- Not established: why SWM finds the gift-card rule more often. A plausible mechanism is that its explicit
  experiment agenda tries other (action, reason) pairs after a failure, where notes keep repeating a failed choice.
  I did not test this; a check would compare, per failed gift-card episode, the next choice each learner prescribes.


## 22:26 — Phase II started; the independent audit corrects Phase I claims (P2_audit.md)
- Phase II, directed by the user ("SWM Phase II"): v1 (`src/swm/`, commit 06f7c4e) is frozen as the baseline. New code
  goes in `src/swm2/`. The draft architecture is in `report/ARCHITECTURE_V2.md`. Six wave-1 teams were launched:
  audit, hermit, skills diagnosis, predictive WM, environments, knowledge repository.
- **Corrections from the audit. The texts are amended in place, each marked "Correction (P2 audit …)".**
  1. The 09:24 entry above says "0 admitted by the replay gate". **The gate was off** in `ab_pilot_swm_s0`
     (`replay_gate=False`; there is no `skill_gate` record). The 6 skills were stored ungated and exposed as tools.
     Correct reading: 6 stored without a gate, 0 validated by use, 1 executed (in a failed task).
  2. `skills.py` is **not a sandbox**. Local probes showed validated skills can write files, run subprocesses,
     open sockets, read the environment, evade the line budget and rewrite the in-memory SWM. In Phase I, LLM-written
     skill code therefore ran in-process without OS isolation. That happened in the AutomationBench pilot, with one
     skill call. No harm is known, but it did not meet the requirement that generated skills must not get
     unrestricted system access. Phase II runs all learned code under namespaces + rlimits (`swm2.sandbox`).
  3. Spec §3.2, "LLM output alone never validates a rule", describes the design only. In code, a rule's status flips
     when the learner cites passing episodes, and adherence is not checked.
  4. On ServeLearnBench, `SWMMethod` never calls `learner.py`, `agent.py` or `skills.py`. Every held-out SLB result
     comes from the prompt-only rule learner.
- **Audit incident.** A probe testing whether a user namespace protects the filesystem created an empty
  `/usr/evil` on the real filesystem: inside `unshare --map-root-user`, uid 0 is the real root. The auditor
  deleted it at once, and I verified it is gone. Consequence for the sandbox design: the host filesystem must be
  remounted read-only inside the sandbox, with only a private tmpfs writable.
- Spend: $0 (the audit made no LLM calls).

## 22:58 — Phase II wave 1: environments and skills-diagnosis reports in
- `archaeology/P2_environments.md`.
  - ServeLearnBench episodes are single decisions: 836 of 836 banking dev tasks have one reference write. Skills
    (criteria C and D) must therefore be shown on AppWorld or AutomationBench.
  - tau-bench is safe as a development environment but not as a held-out one, because it shares design but no
    data with SLB retail.
  - Reserved held-out sets are fixed in §4 of the report. The AutomationBench reservation is in
    `raw/P2_env/ab_reservation.json` (sha256 a33aabc5…).
  - Matched human learning data exists only for ARC-AGI-3.
  - The full final matrix would cost about $150–250.
- `archaeology/P2_skills_diagnosis.md`.
  - Zero skills were admitted because the gate was off. Offline, the Phase I gate would have admitted 5 of the 6
    skills, but it is too weak.
  - The diagnosis lists 14 defects in 6 categories.
  - A namespace + rlimit capability broker (proof of concept) runs all 6 skills unchanged, allowing only the
    endpoints each skill declares.
- **Reservation amendment 1.** Before the reservation was committed, the skills team analysed assertion statistics,
  as aggregate counts only, for 13 seed-0 learn tasks. Those tasks ended up in AB-HO-APPS. I removed them from the
  held-out set: AB-HO-APPS now has 77 tasks (`raw/P2_env/ab_reservation_amendment_1.json`), and the 13 are
  development tasks.
- Spend: $0.

## 23:10 — Phase II wave 1 complete; wave 2 running
- Reports in (all in `archaeology/`; see ARCHITECTURE_V2 draft 0.3):
  - **P2_knowledge**, $0. `swm2.knowledge` has 76 tests. It is a git-versioned, transactional repository with
    scoped retrieval. On a synthetic repository of 2.7k entries, scoped P@1 is 0.62 against 0.105 for
    whole-repository search; at 9.7k entries it is 0.657 against 0.030. Briefings always stay within budget.
  - **P2_predictive_wm**, $0. `swm2.wm` has 37 tests.
    - Prequential on SLB dev records: retail_l1 reward log-loss 0.285 against 0.493 for the frequency baseline.
    - Banking: accuracy equal to the baseline, log-loss better, but worse under block-delayed feedback.
    - BALD probe selection takes 5–13 probes against 30–40 at random.
    - These are dev data with declared tuning, so they are not held-out evidence.
  - **P2_hermit**, $0.0056 (`p2dev_hermit_smoke1`).
    - `swm2.sandbox` has 40 tests, 19 of them the audit's escapes, which all fail inside the sandbox.
    - hermit's MWM tests pass 16 of 16 on our shim.
    - One Claude Code Evolver session ran through the `LLMClient` bridge.
    - Codex cannot be used (it bundles bubblewrap).
    - **Leak L1 is verified:** hermit's learner sandbox can import `servelearnbench`, which holds the hidden rules
      (only importability was checked). Our sandboxes are default-deny, and the hermit comparison condition must
      hide the package.
- Wave 2 launched: the skills team (`swm2.skills`, smoke cap $0.15) and the integration and learning-loop team
  (`swm2.core`, `swm2.envs`, the acceptance harness; smoke cap $0.20, off-peak only).
- Spend: DeepSeek ledger +$0.0056. The account balance was $1.61 at 21:12, so ≈ $1.60 is left.

## 23:38 — skills team (wave 2) finished: first learned skill admitted at L2 on development tasks
- `swm2.skills` implements diagnosis §4 stages 1–13. Tests: 40 pass under the AB venv; 31 pass and 1 is skipped
  under the swm venv. Every free §4.6 acceptance test passes. All 6 sandbox escapes fail inside skills, and a
  skill without learner provenance is refused.
- Paid smoke `p2dev_skills_smoke` (ds-flash, cap $0.15), spend **$0.0274**.
  - 4 synthesis calls; 2 were cut off at the token limit. One unit, gmail.drafts.create, was lost to reasoning
    tokens even at 24k.
  - Initial verdict: 0 skills at L1, 0 at L2. Two validation bugs held both synthesized skills: grounding against
    escaped JSON, and agent-written text misread as observation.
- After fixing those bugs, the same LLM-written skills were revalidated at no cost in a new library:
  - `send_gmail_message` → **admitted_L2** (passed on 3 *other* dev instances; the audit channel agrees 5/5);
  - `notify_slack_of_asana_task` → admitted_L1. It needs an argument proposer to bind a channel name to an id.
- **Caveat, to be checked by the independent review (task #13).** These results come from fixing validation code
  and re-running on the same data. Two fixes *tighten* the gate: an L2 failure now blocks promotion, and literals
  copied from observations are held across instances. The other two (agent-text classification, and
  generated-id tokenization in the reference) must be checked line by line for any loosening. Until that review,
  the L2 admission counts only as a development observation.
- Nested git repositories created by the runs (the skills smoke libraries) are archived as `*.git.bundle`; their
  `.git` directories were moved out of the tree. Per-run knowledge repositories under
  `results/p2_dev/live_smoke/*/knowledge/` are git-ignored until the integration team finishes.
- Spend since 23:10: skills smoke $0.0274; integration smoke so far $0.0281 (cap $0.20).

## 23:42 — DeepSeek top-up for Phase II (user approval)
- The user topped up the DeepSeek account (balance $71.49 at 23:42) and approved **$30** for Phase II. The cap in
  `swm/llm.py` `PROVIDER_CAPS["deepseek"]` goes from $28.95 to **$57.35** ($27.35 ledger spend + $30).
- Allocation plan (development, not campaign):
  - skills re-synthesis, pre-registered item A: ≤ $1, after the independent review of the validation fixes;
  - integration smoke and acceptance runs A–J on AB dev and SLB dev: ≈ $10–20;
  - a skills learning stream plus a skills on/off comparison on AB dev: ≈ $11–13.
- The evaluation campaign (≈ $150–250, P2_environments §8) is **not** covered and needs separate approval.
  OpenRouter is unchanged ($5.89 of $6). The Vast.ai cap is unchanged: no answer yet on repurposing it.

## 23:49 — integration (wave 2) finished; wave 3 launched; live acceptance E, A, H approved
- `swm2.core.SWMv2`: one system with a knowledge repository, the world model, a skills slot, a journal and
  per-episode traces. The learning loop runs at four levels:
  - L0: world-model observation and the docket;
  - L1: in-task learning, one cheap call when surprise or an error streak triggers it;
  - L2: post-task learning with the E1, E2 or E4 engines, where every write cites logged evidence;
  - L3: consolidation.
  Environments: a toy env with a drift switch, and AB dev. The acceptance harness covers A–J. Tests: 69 pass,
  2 skipped (swm venv); AB tests 2 pass.
- **Toy mechanics runs with scripted fakes (not evidence), thresholds fixed in code first:**
  - pass: E (5 complete surprise → hypothesis → note → changed-action chains), G (entries −52%, tokens −65%,
    accuracy unchanged, 28/28 removed items recoverable), H (2,826 entries, briefing ≤ 1,486 tokens, recall 0.89),
    I (kill and restart give identical content digests);
  - fail: A (ablation CI lower bound is 0), B (log-loss worse than the frequency baseline), F (the fake L2 never
    superseded an entry), J (C and D did not fire);
  - blocked: C and D (skills not wired into the slot).
- Live smoke on 5 AB dev runs: /bin/bash.048. Run 2 showed L1 firing live: the note reached the executor and its next
  action changed, but that action also failed. Fixes were applied between the two smoke runs (lenient rule
  parsing, an error-streak trigger); this was development, not a registered run.
- **Approved now: live acceptance E, A and H on AB dev.** Cap .50. ds-flash is both executor and learner. The
  code is frozen in a snapshot. Thresholds are as committed in 51b3429. A pre-registration file
  (`results/p2_dev/acceptance/PREREG_live_E_A_H.md`) is written before the first call.
- Wave 3 launched:
  - skills integration (C, D, J; smoke ≤ $0.50);
  - world-model fixes (sandboxed program hypotheses, calibration on load, the toy log-loss failure, the
    LLM-without-WM baseline for B; ≤ $0.60);
  - SLB v2 block adapter (push-only, equal learner budgets, F on drift windows; W0 pilot ≤ $1.00);
  - knowledge fixes (per-transaction git author, head-preserving crash recovery, docket overflow policy,
    content digest; $0).

## 00:10 — independent skills review: the 23:38 "admitted_L2" is RETRACTED; the admission ladder has holes
- `archaeology/P2_review_skills.md`. The reviewer did not write the code; $0 spent.
  - The reviewer reverted the post-smoke validation changes one at a time and re-ran.
  - C11 is a genuine bug fix. C9 (literal-origin ranking) and LT1 (default-filling in L2) are **loosenings**.
  - On the fresh pipeline, the four recorded smoke outputs give `send_gmail_message` → **admitted_L1 only**.
    Its L2 needed LT1 plus a revalidation shortcut that kept an old signature.
  - The smoke library also holds an undocumented in-place promotion to L2 (23:28), made while an L2 case was
    failing.
  - **The 23:38 entry's "admitted_L2" is retracted.** What holds: the skill reproduces to/cc/bcc/subject/body on
    3 other dev tasks.
- **Adversarial results.** The ladder rejects many bad skills: altered body, extra write, never acting, swallowed
  failures, dynamic host, undeclared writes (the broker refuses them), and fake call ids. It **accepts** these:
  - a Slack skill that does nothing when the channel is missing reaches **admitted_L2/execute**, because an L2 case
    with no reference and no writes counts as a pass;
  - memorized From/Reply-To headers, a forced HTML content type, an extra boolean field, and vacuous
    `check(True)` posts reach L1/L2;
  - reversed rows or columns and swapped channels reach L1 (lists are compared sorted);
  - a hand-written skill with a hand-appended call-log line reaches **admitted_L1**. Provenance is not verified
    against the cost ledger.
- **What holds.** The sandbox adapter's isolation is equivalent to `swm2.sandbox`. No admission path reads hidden
  state. The dev-only rule matches an independent re-implementation on 800 tasks.
- **Actions.**
  - Fixes 1–7 go to the skills-integration team, which now owns `swm2/skills`.
  - Its paid smoke is blocked until the fixes are in and the reviewer's adversarial candidates pass as
    regression tests on the fresh pipeline.
  - Admission goes only through the fresh pipeline; paid-run libraries are never mutated.
  - Skills re-synthesis (item A) stays on hold until a second review of the fixed ladder.
  - **Criteria C and D have no valid evidence yet.**

## 00:32 UTC (2026-12-10) — container restart; live A result
- Container restarted ~00:30 UTC. Files survived; background jobs were killed (live E launcher, A→H waiter, monitor, and the three wave-3 team agents). All four teams resumed from saved transcripts at 00:32.
- **Live A (p2acc_live_A_20261209): FAIL** per its pre-registration. 40 AB dev tasks; repository has every required kind (fact 53, rule 20, question 46, example 17, mechanism 2, episode 40); learner provenance 1.0; evidence resolves 1.0; no non-learner authors. The ablation pass rule fails: predictive with − without = 0 (CI [0,0]) on 336 probe transitions, because the repository held only 4 WM hypotheses. Task-score ablation not run (cost estimate requested). Success rate 0.275. Spend $0.5486 (cap $0.75).
- **Live E (p2acc_live_E_20261209) interrupted** at on 27/30 and off 26/30, spend $0.5419. Resume from checkpoint with the same order and seeds is to be recorded as a pre-registration deviation. The unplanned kill and resume is reported as supplementary I evidence only.
- **Live H partial** (22 calls, $0.011, 0 episodes) is discarded; its ledger rows are kept. H restarts fresh, deferred to ≥ 04:00 UTC if the peak-hour cost would exceed about $0.30.

## 00:39 UTC (2026-12-10) — WM team wave 3 done ($0.137, run p2dev_wm_llmbase, off-peak)
- Program hypotheses now run only in the swm2.sandbox worker (no network, read-only root, scrubbed env, nproc=1, rlimits/cgroup, per-call CPU timer, request timeout); escape probes rejected. Calibration and proposal counts restored on load (byte-identical round trip). Optional `is_read` hook. Checkpoint format swm2.wm/2.
- Toy B log-loss fix (fallback predictor consistent with the weighting; no threshold tuned): WM 0.783 vs frequency 0.905 bits (was 0.923 vs 0.894); SLB dev log-loss better on 66/66 runs; accuracy within ±0.3 pt; ECE 0.018 → 0.020.
- **LLM-without-WM baseline (pre-registered): mixed.** The WM beats the LLM on log-loss on banking_l1 (+0.14 [0.02, 0.37] nats) and banking_l2. It ties on retail_l1. On toy the LLM is MORE accurate (+0.083 [0.017, 0.15]). Criterion B part (ii) is therefore not met on toy, and has no AB-dev evidence yet.
- LLM proposer, retail_l1: 151 proposals, 12.6% pass the gate, 3 programs accepted; effect log-loss 0.389 → 0.137.
- Verified by lead: 83 tests passed (wm + baselines).

## 00:42 UTC (2026-12-10) — SLB team wave 3 done ($0.2175 ledgered + ≤ $0.03 unledgered, off-peak)
- Built `SWMv2Method`: push-only context (equal to the official Method interface); learner caps 32k per call and 32k per block; restore uses v1 semantics. Also the runner (refuses held-out scenarios, pins the cost ledger), `slb_stats_v2` and the F measurement. Pre-registration `results/p2_slb/PREREG_slb_v2.md` (3 deviations recorded). Verified by lead: 51 tests passed (servelearn venv).
- Stats dry run reproduces v1 swm vs notes_consolidated exactly (+10.7 [3.6, 17.9] banking_l1; −3.4 [−9.1, 2.3] banking_l2).
- **banking_l1 W0 pilot (1 seed, n = 41): Hidden 100.0, fully specified 92.0.** For orientation only: v1 W0 Hidden was 75 / 100 / 87.5. This is a pilot, not a comparison. The container restart killed it after block 4; it resumed with `--restore-memory` and digests verified.
- Attempt 1 was aborted because the snapshot's ledger path was broken: ≤ 63 executor calls are unledgered, booked in BUDGET.md at ≤ $0.03.
- Caveats:
  - The learner budget is equal in caps, not in spend: v2 learner output is about 2.8× v1 per block.
  - The executor uses about 1.7× v1's output tokens per episode.
  - L2 stopped at the 20-tool-call cap in 4 of 7 blocks.
  - L1 and skills do not apply on SLB.
- Full comparison estimate: ≈ $0.89 per banking_l1 run and ≈ $1.94 per banking_l2 run, so 2+2 ≈ $5.7 and 3+3 ≈ $8.5. Not started.
- Bug found: `experiments/p2/acceptance.py` crit_F counts op "supersede", but the repository writes "supersede_new"/"supersede_old". The supersession count is therefore always 0, which voids the earlier toy F "no supersede" finding until it is re-measured.

## 00:56 UTC (2026-12-10) — live acceptance E/A/H on AB dev finished ($1.3946 of $2.50 cap)
Frozen snapshot dd21e40; ds-flash as both executor and learner; thresholds unchanged; no peak-hour calls; no API-error endings.

| Criterion | Pre-registered verdict | Primary result | Secondary result |
|---|---|---|---|
| **E: PASS (mechanism)** | pass | 25 surprise → note → changed-next-action chains in 17/30 ON episodes (26 L1 calls) | ON−OFF score −0.071 [−0.218, +0.079]; no benefit shown, and 2 of the 25 changed actions still failed |
| **A: FAIL** | fail | every kind present; provenance and evidence 1.0; predictive ablation 0 (4 hypotheses) | stream score first 20 0.485 vs last 20 0.474. The authorship check passes only trivially: all 162 commits are "unattributed" because the snapshot predates per-writer identities |
| **H: FAIL** | fail | recall 0.743 < 0.8 at 2,919 entries; briefing ≤ 1,500 tokens (cap 1,500) | large − small score +0.112 [−0.046, +0.303]: the margin rule passes |

- The restart deviation is documented in `RESULTS_live_E.md`. In-flight OFF ep0027 discarded ($0.0004, its ledger row kept). Resumed with the same order and pairing. Supplementary I evidence holds, with one limit: the killed process did not record its own digests.
- H partial run ($0.011) is in `H/ab_live_partial_20261209_DISCARDED/`. H re-ran fresh as p2acc_live_H_20261210.
- Toy F re-check: the old toy-F journal holds 0 supersede ops, so its "no supersede" finding stands. It was **not** caused by the counter bug (which is now fixed). This corrects the 00:46 note that called the finding void.
- Open: toy-fake H recall falls from 0.894 to 0.628 with the current WM code (b1cded8), traced to more promoted rules (17 vs 4). The live H run used the snapshot.
- H raw system dirs (~90 MB) are committed as `*.tar.gz`; the raw dirs are git-ignored.

## 01:01 UTC (2026-12-10) — skills integration wave 3 done ($0)
- Review fixes 1–7 and AppWorld protocol items 1–4 are implemented. The reviewer's adversarial candidates are now regression tests. `swm2/skills/CHANGES.md` maps each change to file:line, a test and a label.
- **One change is flagged as a loosening (L-1):** an L2 argument whose field is missing takes its declared default, though the field is still compared. Three smaller changes are also flagged. All need the second review.
- Fresh-library replay of the recorded smoke, production mode: `send_gmail_message` reaches admitted_L2 (advise), and only because of L-1. `notify_slack_of_asana_task` reaches admitted_L1 (advise). **Not a claim of acquired skills** until the second review rules on L-1.
- `make_component` wires skills into SWMv2. It stays dormant (= NullSkills) until `bind()`. Skills live in the single knowledge repository; logs are append-only.
- **Toy C/D/J (fake LLMs, mechanics only, pre-registered): all FAIL.**
  - C: 2 skills reached execute, 3 are required.
  - **Toy episode success on unseen instances was 0.27 with skills vs 0.55 without (unexplained).**
  - D: the composite was admitted, then suspended when a component went suspect.
  - J: D did not fire.
- Tests: swm2 116 passed, 8 skipped, 1 failed (AppWorld test expects the pre-fix-7 meaning of "readback"); AB venv skills 69 passed.
- Paid smoke is still blocked pending the second independent review.

## 01:07 UTC (2026-12-10) — toy-H recall regression diagnosed ($0, WM team)
- The trigger is the WM predictive fix, not the weighting and not calibration on load. Reverting only the predictive change reproduces recall 0.894. The WM is less wrong under ground truth: p = 0.20 vs 0.10 on a certain failure.
- Mechanism: the surprise fell to 2.33 bits, under L1's fixed 3.0-bit gate. No L1 note was written, the scripted toy executor failed, and the fake L2 promoted 10 wrong carve-out rules (only 7 of 17 promoted reward rules are correct). The promotion rule itself is unchanged: on the same stream, old and new WM yield identical candidates (70/70, 80/80).
- Recall fell because **BM25 statistics are computed over the whole repository**. 2,700 out-of-scope entries re-rank the in-scope ones; no distractor reaches the catalog. Diagnostic only: scope-local statistics give recall 0.942 (current) and 0.941 (old).
- Fixes needed outside the WM:
  - knowledge: lexical statistics computed within scope, and collapsing of rule refinements;
  - learner: L1 fires on any mispredicted error rather than at a fixed bit gate;
  - fake L2: no one-counterexample carve-outs.
  - Any retrieval fix must be validated on a fresh gold set.
- Scripts copied to `archaeology/raw/P2_wm_Hregression/`.

## 01:08 UTC (2026-12-10) — live H miss diagnosis ($0) and A ablation queued
- Live H: all 10 misses were outranked by same-environment ab/sales entries and then cut by the catalog budget; none was outranked by a distractor. Cause: global BM25 statistics (out-of-scope entries changed IDF and average document length, 108 → 31). With the small repository's statistics, recall is 0.975 (diagnostic only; the live H verdict stays FAIL at 0.743). This agrees with the WM team's independent toy finding.
- **H pre-registration deviation found:** the probe slices were S[55:60] and S[60:72], not S[52:57] and S[57:69]. Recorded in RESULTS_live_H.md.
- Fix assigned at $0: scope-local BM25 statistics. A new live H test will use a fresh gold set on a different AB app.
- A task ablation: pre-registered (065d7be). Launcher started detached at 01:07:53 and sleeps until 04:00:30 UTC. Design: 35 unseen sales tasks × 3 repetitions, learned vs fresh system, cap $1.40.

## 01:13 UTC (2026-12-10) — AppWorld test updated for skills fix 7 ($0)
- The fix 7 meaning of "readback" is confirmed correct for AppWorld. Only the test was changed: AppWorld venv 22 passed; swm venv 8 passed, 2 skipped.
- Limitation: a delete verified only by a failing read counts as request-equivalence (capped at advise). A later list read counts as readback. This affects 24 AppWorld "gone after delete" writes, to be handled when AppWorld skills learning starts.

## 01:18 UTC (2026-12-10) — retrieval fix: scope-local BM25 statistics ($0)
- IDF, document count and average length are now computed over the entries eligible for the query's scope, cached per scope and invalidated on commit. `bm25_stats="global"` is kept for comparison only.
- Adding 200 or 2,000 out-of-scope entries leaves the in-scope ranking identical. The knowledge suite passes, 96 tests (verified by lead).
- Benchmark, scoped P@1: 2.7k entries 0.620 → 0.6575; 9.7k entries 0.657 → 0.663. Job-level queries at 2.7k fell 0.579 → 0.540, while leaf queries rose 0.630 → 0.685. Warm search p50 0.38 ms at 10.3k entries.
- Toy-fake H recall: 0.9418 (global 0.6275); mechanics only. **The live H verdict stays FAIL at 0.743.**
- Draft `PREREG_live_H2.md`: AB dev app hr (no overlap with held-out, checked by lead), gold labelled and committed before distractors, cap $1.00. Not run.

## 01:22 UTC (2026-12-10) — second independent skills review: ladder NOT clean ($0)
- **Verdict: the ladder still has known loosenings. Item A (paid re-synthesis) stays BLOCKED.** Report: `archaeology/P2_review2_skills.md`.
- All 25 first-review adversarial candidates are now rejected at their intended stage.
- New candidates that still pass:
  - admitted_L2:
    - N1b, an ignored parameter (via L-1);
    - N3, a hidden Cc header;
    - N3b, a shadowed Content-Type;
    - N9, an unexercised extra send;
    - N10a, a vacuous `check(len("sent")>0)`;
    - N10b, a pointless read after the send (route execute);
  - admitted_L1:
    - N2, an id-ordinal swap;
    - N4, a memorised substring;
  - accepted provenance forgeries: N6b, N7a, N7b.
- **The honest positives shrink:** on the strict reading, gmail and slack are both admitted_L1 only. Gmail's L2 is an artefact of L-1 and the L2 slot cap; it fails 3 of the 6 derivable instances (Date, MIME-Version, Content-Type).
- Blocking defects, owned by the skills team:
  - L-1 default-fill (learner_tools.py:252-257);
  - `parse_mime` keeps the last copy of a duplicate header (ab.py:133);
  - id tokens depend on creation order (equivalence.py:136-143);
  - provenance:
    - llmlog reads `meta.response_sha256` but the ledger writes a top-level field with another formula, so the check never runs;
    - pre-chain records have no integrity;
    - ledger claims are counted only for successful calls;
  - vacuous checks wrapped in a call, and any read after a write counting as read-back (dialect.py);
  - the declared-write exemption is per catalogue id, not per call site (admission.py:436-441);
  - literals inside varying values and identifiers taken from the instruction are not held (static_gate.py and discovery.py).
- **Criterion C has no valid evidence.** A third review is required after these fixes.

## 02:00 UTC (2026-12-10) — skills team: review-2 blocking defects 1–7 fixed ($0)
- L-1 now default-fills only absent fields, and every derivable L2 instance is run. **Gmail control is now admitted_L1 (L2: 3 pass, 3 fail)**, as the review predicted.
- Other fixes:
  - `parse_mime` follows the simulator, and a repeated singleton header is never equivalent;
  - id tokens are named by a digest of the creating request, not by creation order;
  - provenance accepts only the top-level ledger `response_sha256`; pre-chain records are "unverifiable", so production mode now refuses the smoke's legacy calls;
  - constant checks are flagged even inside builtins, and a read-back must read and compare the written object;
  - write coverage is per call site;
  - instruction identifiers and embedded literals are held, including AppWorld accounts at 15/15 and 9/9.
- 17 new regression tests. Team report: swm venv 146 passed, 0 failed. AB venv 190 passed, 1 failed in core (`test_ab_dev.py::test_ab_task_through_system`, "repeated error should trigger L1"). The team says it fails with the skills rollback too. Likely cause: R2.5 L1 gating; owner is the integration team.
- Toy-C diagnosis (`archaeology/raw/P2_skills_int/diagnosis_toyC.md`): not a ladder defect. Skill-internal reads feed the WM and tip an L3 knife-edge, and the sign varies by seed.
- Open gaps, recorded in CHANGES:
  - N1b has no L2 case;
  - post analysis is syntactic;
  - the call site is self-reported by the skill's process;
  - Date, MIME-Version and Content-Type are left strict;
  - an unmatched memorised word is not held.
- Next: a third independent review before item A or any paid skills run.

## 02:04 UTC (2026-12-10) — Round 2 knowledge hygiene R2.2–R2.4 done ($0)
- `knowledge/hygiene.py` adds:
  - an identifier check on briefs;
  - evidence counted by episode;
  - promotion that needs ≥ 2 episodes and 0 unresolved contradictions;
  - write-time duplicate detection by claim signature;
  - an outcome gate: "what is graded" and worked examples only from full-score episodes or a contrast across episodes.

  A contradiction becomes one linked question. The policy is **opt-in per repository (`write_policy: "enforce"`)**, so round-2 runs must enable it. Tests: knowledge 112, core 49, write policy 11.
- **Replaying A's 90 writes (diagnostic):** 20 refused by the outcome gate, 9 for identifiers, 0 merged; the 7 budget-rule copies were refused, not merged (similarity 0.08–0.41).
- **Over-tightening risk:** the refusals include 2 of the 3 entries the diagnosis graded wrong, but also 7 entries it graded correct. The outcome detector misreads domain words such as "scoring" and "rubric".
- **Still open:**
  - semantic duplicate detection (embedder hook untested at $0);
  - identifier recall 10% vs the diagnosis's 55%;
  - envs need task-family scopes;
  - retrieval should receive the episode;
  - L3 should use `method="signature"`;
  - the L2 prompt should explain the refusal tags.
- ARCHITECTURE_V2 §14: the "confirmed on 9 steps of 1 episode" evidence is marked disputed.

## 02:23 UTC (2026-12-10) — round 2: write policy integrated; PREREG_round2 reviewed and approved (cap $12.00)
- The integration team wired R2.2–R2.4 into core: `SWMConfig.knowledge_write_policy` enforced in every round-2 arm; episode context passed to retrieval; L3 uses `method="signature"`; the L2 prompt names the refusal tags. Tests: 0 failures (AB venv 215 passed; system 170 + knowledge 112 + wm 78 + sandbox 40).
- **Lead decisions on PREREG_round2:**
  - H fixture distractors bypass the learner write path, with author `fixture:H` and generated statuses kept. The conform variant is secondary only.
  - G-R2 is added. Primary is system-level: deployed (enforce + L3) vs a raw-accumulation counterfactual of the A-R2 stream; size ≥ 30% smaller; probe equivalence margin −0.10, set now. Secondary is the round-1 L3-only rule on toy. This revision goes into ARCHITECTURE_V2 §9 with its reason.
  - The plain-executor baseline is included.
  - **Total cap $12.00**, within the $30 Phase II allocation (about $3 spent so far, plus the ablation's ≤ $1.40).
  - Off-peak only. Peak is 01–04 and 06–10 UTC on weekdays.
  - Freeze after 0 failures in both venvs; the snapshot is committed before the first paid call.
- Round 2 has no C/D/J. Skills await the third independent review (running).

## 02:33 UTC (2026-12-10) — third independent skills review: ladder still NOT clean ($0); incident note
- **Verdict: loosenings remain. Item A and all paid skills runs stay BLOCKED.** Report: `archaeology/P2_review3_skills.md`.
- All earlier candidates are rejected, except N1b, which stays at admitted_L1 because it has no L2 case.
- **New candidates at admitted_L2/execute:**
  - R1 (an aliased `call`) and R2 (a write inside a loop): both send a hidden extra post when run through the real plugin path;
  - R4 (an always-true read-back);
  - R8s (a Slack redirect behind an unvalidated parameter).
- R10: a hand-written skill with forged v1 provenance is accepted in production mode.
- **Over-tightening:** the `vv_word` rule holds honest controls (C4 Sheets; review 1's G8a control).
- **Honest positives: zero learned skills are admissible in production mode.** The smoke's calls are pre-chain, so they are "unverifiable". In mechanics mode, gmail and slack reach admitted_L1.
- **Incident:** during the review, a grep printed about 20 lines of `automationbench/domains/sales/tasks.py` into the *reviewer's* context. That file may include AB_HO_ID sales tasks. The lines were not analysed, stored or committed, and they never reached any learner, executor or knowledge store. No learning-path exposure. Recorded for transparency.
- The lead's assessment is in ARCHITECTURE_V2 §14 R2.8, revised: per-candidate patching does not converge, so the ladder moves to **runtime-enforced effect contracts**.

## 02:54 UTC (2026-12-10) — round 2 FROZEN and pre-registration committed before any paid call
- Snapshot `/home/user/swm_ext/p2_snapshots/r2_940c21a3f880` (read-only), built from 005e4e1 plus the integration team's frozen files, committed here. Tree hashes: swm/src 940c21a3…, experiments/p2 fd0f65f4…, tests 4db516e4…. `files.sha256` 5d976277… is checked by `round2_launch.sh` before every run.
- swm2/skills is taken from HEAD; the skills team's in-progress R2.8b edits are excluded (SNAPSHOT.txt). Round 2 has no skills criteria.
- On the frozen trees, 0 failures: AB venv 217 passed; system 171 + knowledge 112 + wm 78 + sandbox 40.
- Caps (total $12.00 binds first):

  | | A + plain | B | E | G-R2 | H2 | I |
  |---|---|---|---|---|---|---|
  | cap | $4.65 | $0.27 | $3.15 | $1.32 | $2.51 | $0.20 |

  Central estimate $9.15. G-R2's revision is in ARCHITECTURE_V2 §9.2.
- Schedule, off-peak only:
  - I-R2 at about 05:05, after the ablation;
  - A-R2, E-R2 and H2-learn at 10:00 UTC;
  - B and G-R2 after A;
  - H2-measure only after the lead commits gold.json.
- Not verified at $0: that live mode refuses in peak hours. The integration team's attempt was denied by the session's permission classifier, so the check rests on code reading only.

## 03:15 UTC (2026-12-10) — skills R2.8b implemented ($0); fourth review next
- New `contract.py`: a runtime effect contract built from the broker logs of every passing case. `EffectBroker` refuses out-of-contract writes before they execute, and a violation makes the skill suspect, with no recovery. A writing skill without a contract never executes.
- Other changes:
  - coverage is counted by the broker; the child's self-reported call site is removed;
  - unexercised parameters are pinned or held, and the rest are perturbation-tested;
  - read-back requires a logged read showing the write *and* a counterfactual run that fails;
  - malformed or duplicate MIME is refused;
  - v1 artefacts are unverifiable in production;
  - the literal rules are reworked.
- Team-reported candidate outcomes:
  - R1 and R3 are rejected at S;
  - R2 and R8s are admitted, but their hidden or redirected writes are **blocked by the broker at use**, and the skill goes suspect;
  - R4 is limited to advise;
  - R5 and R9 fail L1; R6, R7, R7b and N1b are held; R10 is refused.
  - Controls: C1 admitted_L2/execute; C3, G8a, C4, R11, C2 and C2b admitted_L1, so the over-tightening is resolved.
- Team-reported tests, 0 failures: AB venv 236 passed; swm venv 167 passed. Declared loosenings are listed in CHANGES §9.
- Fourth independent review launched. Paid skills runs stay blocked until it passes.

## 03:40 UTC (2026-12-10) — fourth independent skills review: no wrong execute write demonstrated ($0)
- Report: `archaeology/P2_review4_skills.md`. Through the real plugin and broker, every earlier execute candidate's out-of-contract write is blocked at use or limited to advise:
  - R2: the hidden second post is refused ("exceeds the validated bound"); the skill goes suspect and cannot recover;
  - R8s: the redirect parameter is pinned;
  - R4: limited to advise.

  No broker bypass found (precheck, read-back probes, composites, counterfactual).
- No new over-tightening. Controls: C1 execute; C2, C2b, C3, C4, C5, R11 and G8a admitted_L1.
- **Two checker-level gaps** (Verified at checker level; not reachable to execute on current dev data):
  - an `observed` field is checked for membership, not identity (contract.py:142-153, 287-288);
  - list element counts are a multiset, not a bijection (contract.py:103-109, 269-274).

  Both must be fixed before any data with lookup-derived targets.
- **Honest positives:** in mechanics mode, gmail and slack are admitted_L1/advise. **In production, 0**: legacy logs are unverifiable. No learned skill reaches execute.
- Next: fix the two gaps, with targeted verification by the review-4 reviewer. The paid smoke (≤ $0.50) and item A re-synthesis (≤ $1.00) are then released, so that hash-chained provenance can yield production-admissible skills.

## 03:57 UTC (12-10): round 3 "port first" started ($0 engineering)
- Trigger: the user asked why no learned skill runs in production and asked for a port-first recreation of the NeoCognition SWM loop from working public code.
- Facts re-checked:
  - NeoCognition published no SWM code; a web search found none either.
  - The closest working public code is SkillWeaver (OSU-NLP, MIT; cited by the blog), CUAWright skill-factory (MIT) and hermit MWM (Apache-2.0).
- Root causes named:
  - (1) Only one tiny skill-learning run ($0.027, 6 units) has ever been done, and it predates the hash-chained call log.
  - (2) Execute needs at least 2 natural other-instance passes, and the run was too small to supply them.
  - (3) The learner is starved: live A spent $0.0055 per task, against roughly $3 per task for the NeoCognition builder.
  - (4) Advice is not followed (16 of 37 failures), so executable skills and a map are the use channels.
- Brief: `archaeology/P2_BRIEF_port_first.md`. Teams:
  - SW: SkillWeaver loop onto AB, three evidence classes, and no change to the admission bar;
  - MAP: `swm2/map/` from L0 observations plus SkillWeaver semantic update;
  - NEO: AB protocol harness (learn 100 dev, freeze, test 100 other dev; arms none/notes/SWM-pro-built/SWM-same-model) with a held-out guard.
- All new files. The skills team keeps its files. The round-2 schedule is unchanged.

## 04:02 UTC (12-10): user approved $30 more DeepSeek (cap 87.35) for round 3
- User guidance (paraphrased): spend mostly on new SWM approaches; if we already know where plain DeepSeek lands, do not rerun that baseline without a change.
- Policy adopted:
  - the no-memory arm runs once per (task set, protocol, executor) and is cached and reused by every SWM variant;
  - existing no-memory episodes under the same protocol are reused where the task sets overlap;
  - the remaining spend goes to SWM variants: builder model, map on/off, skills on/off, learning budget per task.
- The skills team closed the two review-4 contract gaps (37be35f); the review-4 reviewer re-checks them.

## 04:14 UTC (12-10): review-4 re-check verdict and lead decision
- The reviewer (§8 of `archaeology/P2_review4_skills.md`, e805bbe) says: do not release execute.
  - Each gap fix closes its own probe but not its class.
  - A hand-written adversarial skill (it posts to the last channel when given more than 2) reaches admitted_L2 and execute and posts end to end. Other probes (N2–N5, N10) also reach execute at checker level.
  - Four fixes are suggested.
  - Old candidates, controls and honest positives are unchanged, and nothing is over-tightened.
- Decision 1: the item-A resynth is released now, off-peak, from a frozen snapshot, with the PREREG updated and committed first. Reason: it runs no live episodes and no production routing, and its admission is $0 and re-runnable.
- Decision 2: the skills team implements the four fixes ($0). The paid smoke waits for them and a narrow re-check.
- Decision 3: threat model scoped.
  - Admission catches accidental generalisation errors of learned skills; it is not a proof against deliberately adversarial programs.
  - The safety boundary is isolation: sandbox, broker capability scope, the simulated benchmark env, per-execution logs, suspect demotion.
  - After one narrow re-check, newly found adversarial classes are documented limitations, not release blockers.

## 04:25 UTC (12-10): A task ablation result (pre-registered; `results/p2_dev/acceptance/RESULTS_live_A_taskablation.md`)
- Design: 35 unseen in-scope sales dev probes × 3 reps. The learned arm used the repository that live A built with ds-flash, which was both learner and executor; the fresh arm used an empty repository. Run under the round-1 budget of 20 turns.
- Primary result: learned − fresh score **+0.1748, cluster CI95 [+0.0813, +0.2736]**.
- Secondary: success +0.152 [+0.038, +0.286] (0.371 vs 0.219). Pair-bootstrap sensitivity: +0.1748 [+0.089, +0.258].
- Completeness: 105 of 105 pairs, 0 API errors, 0 stopped by the cap. Spend $1.3009 (3,688 calls), 0 peak calls.
- Reading:
  - The knowledge A acquired raises task scores on unseen in-scope dev tasks. It is same-model learning: no stronger model built it.
  - Criterion A's FAIL verdict (predictive ablation and authorship) stands, because this is a separate analysis.
- Caveats:
  - Development data only, one domain (sales), and a 20-turn cap (about half the episodes hit it).
  - A-R2 re-measures under the 50-turn protocol.
- Committed: summary, rows, logs, and traces as a tar.gz (the traces directory is git-ignored).

## 04:33 UTC (12-10): I-R2 passed live (round 2)
- Run: marketing M[0:10] from the frozen snapshot, under the R2.0 protocol with the write policy enforced.
- Restart test: the stream was SIGKILLed inside ep0005's L2 session, then resumed from the checkpoint at position 4 and completed 10 of 10.
  - All 7 digests are equal at restart.
  - The uncommitted partial L2 work was reset and kept at a discard ref.
- Spend: $0.1011 (224 calls), 0 peak calls.
- Write policy: 2 of 39 learner writes refused.
  - 1 [outcome] refusal, as designed.
  - 1 [ids] refusal, a likely false positive: "RFC-2822" was read as a record id. Reported to the knowledge-quality team, not tuned.
- Bundle: `results/p2_dev/acceptance/round2/I/ab_live/`, with `system/` archived as tar.gz.
- Next: A-R2, E-R2 and H2-learn at 10:00 UTC.

## 04:41 UTC (12-10): Team MAP done (round 3, $0)
- Built `swm2/map/`: an L0 map from the agent's own dev observations, plus an optional L3 summary ported from SkillWeaver `kb_semantic_update` (MIT, f2a63d6). `MapPlugin` and the `SWMConfig` map flags are off by default.
- Quality fixes applied: keys bounded by frequency, other-route fixes accepted only within the same API, unknown hosts refused.
- Replay over 112 dev episodes:
  - 11 services, 93 routes, 18 error→fix pairs, 258 data-flow edges;
  - card median 590 tokens at the 600 cap;
  - 98.4% of E's routes covered by the A map;
  - leak check 0.
- Tests: AB-venv swm2 suite 297 passed, 4 skipped, 0 failed; map tests 25.
- Note: WIP commit 03a5b25 holds a broken `l0.py`. 07ef587 and later are good.
- The map pilot is folded into the NEO pilot as a test-time variant (knowledge+map vs knowledge).

## 04:49 UTC (12-10): Teams NEO and SW done; NEO pilot learning launched off-peak
- Team NEO ($0):
  - Built `experiments/p2/neo_ab/`: a seeded, stratified partition (learn 100, test_dev 100, practice_pool 240, exclude 4; sha `6498ad8f…`).
  - The shared no-memory baseline runs once and is cached; round 2's plain episodes are imported.
  - Builds `swm_pro_1x` and `swm_flash_1x` always include the L0 map. Test variants: kn, kn+map, kn+skills, all.
  - Guards: pinned ledger, off-peak only, committed final PREREG hash, held-out always refused.
  - Report: `archaeology/P2_round3_neo.md`.
- Team SW ($0):
  - Built `swm2/skills/sw_port/`, the SkillWeaver explore → practice → refine loop (MIT f2a63d6, prompts verbatim), with CUAWright's input gate, slot filling and regression replay (MIT 35dbcf3).
  - Three evidence classes: only natural instances count toward L2; `practice_judged` never does.
  - Builder and executor are split, with hash-chained logs. 17 tests.
  - Hooks requested from the skills team: `lift_l2` and a public `bind_args`.
  - Report: `archaeology/P2_round3_sw.md`.
- `PREREG_neo_ab_dev.md` finalised and committed (2443057, sha `cfed7cac…`). Lead decisions:
  - stream executor = the builder model;
  - map L3 off;
  - no optional arms at commitment;
  - 30% variance threshold.
- Snapshot `/home/user/swm_ext/p2_snapshots/neo/r2_806963498841`, with `swm2/skills` taken from HEAD.
- Snapshot test check: 118 passed, 46 skipped, 3 failed, 2 errors. Every failure comes from the snapshot's location (fixtures under `archaeology/raw`, the ledger under `results/`), not from the code. Note: `results/p2_dev/neo_ab_pilot/snapshot_tests_note.md`.
- 04:48:44: pilot learning launched, `swm_pro_1x` (cap $1.10) and `swm_flash_1x` (cap $0.30), total cap $2.00.
  - If the 06:00 peak guard stops them, they resume from checkpoint at 10:00.
  - Tests start only after both builds are complete, off-peak.

## 05:09 UTC (12-10): item-A resynth result; checker fixes; NEO pilot builds; pilot tests running
- Resynth `p2dev_skills_resynth_s0`: production provenance (hash chain 50/50), $0.3457.
  - 13 unit keys produced 36 records: 26 passed S, 12 passed L1, 9 admitted_L1 (all advise), **0 at L2**.
  - The pre-registered success criterion (at least 3 skills at L2) is **not met**.
  - Causes: 8 of 9 have no bindable other instance (7 keys have a single trace). gmail v2 passes 3 other instances but fails 3 on MIME headers (any failing L2 case blocks promotion).
  - 14 of 50 calls truncated; 12 recovered.
  - The $0 recompute with the fixed checker is identical (deviation 7: 16-hex id masking in one repair prompt).
- **First genuinely learned skills that are production-admissible:** 9, at advise. This closes the "predates the call log" blocker. Execute still needs natural other instances.
- Checker fixes (CONTRACT_VERSION 3) close N2–N5, N9, N10 and the adversarial `elem_e2e`; N1 (position, not identity) is documented.
- SW hooks: `lift_l2` (stricter: counts only this run's L2 passes; accepted) and a public `bind_args`. Suites: 298 and 226 passed, 0 failed.
- NEO pilot builds:
  - `swm_pro_1x`: $0.501, 10 tasks, 65 entries, map of 11 services and 58 routes, **0 skill candidates**.
  - `swm_flash_1x`: $0.100, map of 14 services.
- Amendment 1 (93d28ce): pilot tests run now. Snapshot copy `neo_a1` differs only in the PREREG. A 05:55 stop is armed.
- Next: Team SW wires the practice loop into NEO as a new build `swm_pro_1x_practice` ($0 engineering). This is the lever for natural L2 instances.

## 05:15 UTC (12-10): NEO pilot go; main learning started (amendment 1 §2)
- Pilot tests: 50 of 50 units, 0 errors, snapshots read-only, $0.0060–0.0076 per episode. Pilot spend $0.9394 of the $2.00 cap.
- Go/no-go: **go** (`results/p2_dev/neo_ab_pilot/go_no_go.md`).
- Pilot outcomes are mechanics only. The spread between identical configurations (no skills, so all = kn+map) was 6 vs 3 out of 10.
- 05:15: main learning launched from `neo_a1`: `swm_pro_1x` (cap $10.80) and `swm_flash_1x` (cap $2.50), total cap $25.
  - A 05:55 stop is armed, with a resume at 10:00:40 (scratchpad scripts `neo_stop_0555.sh` and `neo_resume_1000.sh`).

## 05:36 UTC (12-10): SkillWeaver practice extension pre-registered and armed
- Team SW round 3b ($0):
  - The practice loop is wired into NEO as a new build `swm_<b>_1x_practice`, adding 4 natural pool, 1 re-attempt and 2 synthetic episodes per stream task. Existing builds are unchanged.
  - The stream outcome bit sits in its own module, for stream refs only.
  - Cost estimate (`practice_cost.py`): with a ds-pro stream the full practice build is $20 central (too costly); with ds-flash, $7.4 central.
- Lead fixed NEO's launcher test for a final PREREG. NEO tests: 40 passed.
- `PREREG_neo_ab_practice.md` (final, 64883d0, sha `9162221f…`):
  - same-model build `swm_flash_1x_practice` vs `swm_flash_1x` (a clean practice contrast);
  - primary HP1 = `all` difference in success on `test_dev`;
  - pilot go/no-go: 10 of 10 tasks, at least 1 natural episode, 0 reserved or test_dev tasks touched, provenance verified, cost per task ≤ $0.12.
  - It is a separate file so the main PREREG (and the 10:00 resume) stay unchanged.
- Snapshot `/home/user/swm_ext/p2_snapshots/neo_a2/r2_4a9c707ae729`.
- Fake dry run through the launcher: 10 of 10 tasks, practice stepped on every task (2 synthetic each; 0 pool, since the fake stream never succeeds).
- The practice pilot is armed for 10:00:50 UTC (`results/p2_dev/neo_ab/logs/neo_practice_pilot_1000.sh`), cap $1.50.

- **10:08** — 10:00 launches confirmed. NEO main learning resumed from checkpoint at 10:00:41 (from neo_a1, PREREG c4f916b3): swm_pro_1x continues at pos 25, swm_flash_1x at pos 46. Practice pilot (swm_flash_1x_practice, --pilot --pilot-pool, date 20261210q, cap $1.50) started 10:00:50 from neo_a2; practice PREREG hash checked (working == HEAD == 9162221f). Round 2 A/E/H2-learn running (integration team) from r2_940c21a3f880 since 10:00:36.

- **10:30** — Practice pilot `20261210q` ended rc 1 at 10:20:53 during task 4 ($0.1772): a native-synthesis record named unlike its code's function made `parse_function` raise inside the sw_port admission ladder (outside the learner engine's tool-error wrapper, so the main builds are unaffected). Practice touched 0 test_dev / reserved tasks. Fix 7147da9 (record named after the code's function; gate turns a dialect error into a rejection; ladder logs `ladder_error` and goes on; 3 tests; skills+map+NEO 227 passed). Amendment P2 (cc191de, sha 3a64b90d), snapshot `neo_a3/r2_5c9586a49701` (differs from neo_a2 only by the fix, its tests and the practice PREREG). Pilot rerun `20261210r` started 10:29:54 → `results/p2_dev/neo_ab_practice_pilot2/`, cap $1.50; hash checked (working == HEAD == snapshot).

- **00:28 (12-11)** — Session resumed after a container restart (no live processes; `/home/user/swm_ext` intact). Recovered: NEO main builds `swm_pro_1x` and `swm_flash_1x` complete (100/100, ended 12:20 and 10:52 on 12-10); practice pilot rerun `20261210r` complete rc 0; round 2 A, B, E, H2-learn, H2-label rc 0; round 2 G interrupted at 12:21 ($0.44 of its $1.32 cap; the integration agent stopped on a Claude usage limit). DeepSeek ledger $44.45 of the $87.35 cap; `p2neo_live` $7.49 of $25. Pilot rerun go/no-go: **GO** (10/10, 26 natural pool episodes, 0 test_dev/reserved of 53 instances, 6/6 provenance, $0.058/task; first L2 skill `s-mark-gmail-message-read-v2`). NEO `import-round2` (+105 rows; 19 test_dev tasks × 3) and `variance-check` (15/35 discordant = 42.9% ≥ 30% → **2 reps** for the baseline and the primary) done at $0.

- **00:32 (12-11)** — Round 2 H2 gold committed before H2-measure: `H2/ab_live/gold.json` sha256 fe5a64ed03d825f5f422b3bf5b3cbd0b17697b3b7434eed3f19947a17ade4df4 (equals label.json's gold_sha256; 10 recall probes; hr task names and entry ids only), with learn.json and label.json. G-R2 decision: the frozen driver cannot resume (Bundle resume=False wipes the bundle; no per-unit resume), so G restarts in full; the interrupted run (53/105 raw probe execs, $0.4429) is moved aside and reported. **Deviation (lead):** G-R2's cap is raised from $1.32 to $1.45 on the same run id ($0.4429 already spent; restart estimate $0.82–0.88), because the interruption, not a result, consumed the margin; the round-2 total cap ($12.00; $6.17 spent) is unchanged. Phase III launched: brief `archaeology/P3_BRIEF.md`; teams J (state/manifest), A (acquisition), B (knowledge-to-action), C (skills), D (predictive WM), G (learning curve) started at $0.

- **00:48 (12-13)** — Container session resumed (the container died ~00:40 UTC 12-11 after the Claude usage limit stopped every subagent; nothing ran in the container 12-11 00:40 → 12-13 00:44). Merged 15 remote commits from the parallel Phase III session (`1f8e612`..`3bb5164`: Team A/B/C/D engineering, A-R3/B-R3/A-R4 acceptance reruns, map24 smoke, p3x_dev/p3x_slb exploratory runs, NEXT_SESSION.md). Local round-2 outputs of the 12-10 run (A, B, E, G_interrupted) moved to `/home/user/swm_ext/recovered_local_20261213/round2/` (the remote committed a different run's `round2/A/ab_live` at the same path). Ledger reconciled: 155 local-only rows ($0.0734, practice build 12-11 00:33–00:40) appended. **Merged DeepSeek spend $70.39 of $87.35 → $16.96 left**; OpenRouter $5.89/$6.00; Anthropic $8.00 (no cap entry in llm.py). Untracked Team B's extracted trace copies (210 .json.gz duplicating A_taskablation/traces.tar.gz). Relaunched at 00:46:50 (Sunday, off-peak): NEO main test phase (12 shard runners, caps 2.30/2.90/5.80; expected ≈$6.7) and at 00:47:46 the practice build (resumes at task 3, cap $8). **Coordination:** the container's planned spend (NEO tests + practice build ≈ $13–15 central) uses most of the remaining $16.96; other sessions should not start DeepSeek runs until this is re-reconciled.
