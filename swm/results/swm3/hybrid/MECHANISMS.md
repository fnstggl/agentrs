# Hybrid track: mechanisms for a learner that improves its own learning (2026-12-20)

Scope: (1) how Continual Harness (CH) turns trajectories into harness changes, read from its source with file:line;
(2) mechanisms from primary sources, restated so they can be implemented on CPU in a typed grid DSL with a small numpy
model; (3) a ranked list of 8 mechanisms, each with a predicted effect size and a falsification test.

Provenance:
- CH was read at commit `3cf048511c1f488ad72a689dd4b7bb03d80204bf` (shallow clone in `/home/user/sethkarten/continual-harness`).
  Nothing from that repository was executed. Every CH "defect" below comes from reading the code, not from running it.
- Papers were read from the arXiv / author PDFs listed in §4, extracted with `pdftotext`. Copies are kept outside the
  repository and are not committed.
- No model API calls were made. No existing code was edited.

## 0. What "learning to learn" means here, and how every prediction below is measured

**Units.**
- An *experience task* is one task in the stream the learner acquires.
- A *held-out task* comes from a concept group that never appears in the stream (leave-concept-out). Within-concept
  held-out tasks are reported separately as "near transfer".
- *Compute* is counted in program executions ("nodes"), with wall-clock reported alongside.

**Metrics, at experience E ∈ {0, 30, 100, 300, 1000}, using 3 stream orderings and paired bootstrap over tasks.**
- `S@B`: held-out solve rate at a fixed budget B nodes (official attempts protocol).
- `N_solve`: median nodes to the first demo-consistent program that is correct on test. Unsolved tasks are censored at B,
  and the comparison uses a Kaplan–Meier median.
- `Prec`: P(correct on test | selected and demo-verified).
- `Reuse2`: fraction of library entries used in the canonical programs of ≥ 2 distinct tasks.
- `R`: retention, the fraction of previously solved tasks still solved at budget B after each consolidation.
- `demos-to-solve`: solve rate when only k = 1, 2, 3 demonstrations are shown.

**Controls that every mechanism must beat.** Without them, a gain is not evidence of learning from experience.
- **C0 frozen.** The E = 0 state with the same budget.
- **C-dream.** The same parametric model trained only on random programs from the *initial* DSL, with the same number of
  training examples. This separates "experience on real tasks" from "a generic prior over the DSL".
- **C-shuffle.** The same experience with programs permuted across tasks. This separates the *content* of experience from
  the effect of simply having trained.
- **C-compute.** Spend the learning compute on extra search instead. This separates learning from more search.

**Unfamiliarity gradient.** Plot each gain against the held-out task's distance to the nearest experienced task (in
`fit.task_vec` space and in program n-gram space). If the gain is confined to the near end, the effect is retrieval, not
learning to learn.

## 1. Continual Harness: how accumulated trajectories become harness changes

CH (Karten et al. 2026, arXiv 2605.09998) is an LLM-in-the-loop "Refiner". It edits the prompt *p*, the sub-agents *G*,
the skills *K* and the memory *M* in place during a single episode, with no resets. Code: `agents/utils/harness_evolver.py`
(HE), `agents/utils/prompt_optimizer.py` (PO), `agents/PokeAgent.py` (PA), and `utils/stores/*`.

### 1.1 What triggers an evolution step
- **Scheduled.** After every agent step's trajectory is logged, PA checks `harness_evolver.should_evolve(...)` (PA:2042-2055
  on the tool-call path, PA:2103-2116 on the text-response path).
  - Schedule (HE:26-33, HE:98-109): no evolution before step 25; then every 25 steps up to step 200; then every 100 steps.
  - The caller's `frequency` argument is ignored (HE:104).
  - The evolver exists only for `--scaffold continualharness --enable-prompt-optimization`, and only with a run-data
    manager (PA:280-301).
  - Other scaffolds get only the prompt optimizer, on its own schedule with warm-up 50 (PO:27, PO:103-113).
- **On demand.** The agent can call the tool `evolve_harness(reasoning, num_steps)` (`agents/tools/registry.py`:559-589;
  continualharness scaffold only). It is dispatched at PA:411-414 and PA:1487-1490 to `_execute_evolve_harness`
  (PA:521-546).
  - The agent's `reasoning`, its own diagnosis of what is wrong, is logged (PA:529) but **not passed to the Refiner**:
    `evolve()` takes only `current_step` and `num_trajectory_steps` (PA:531-534).
- **Not triggers:** milestones, reward, stagnation detection and failure counts play no part. The trigger is purely
  step-count, or the agent asking.

### 1.2 What evidence it uses
- **The trajectory window.** The last N JSONL lines of `trajectory_history.jsonl`, N = `optimization_window_length`,
  default 50 (PA:190; read at PO:115-136; path resolution in `agents/subagents/utils/trajectory_window.py`:30-53).
  - The helper `clamp_trajectory_window` (1..100, trajectory_window.py:14-27) is not applied on this path.
- **What a logged step contains** (PA:2914-2950): reasoning text, tool names and arguments, and the pre-state (location,
  coordinates, context).
  - **Tool results are dropped** (PA:2924-2934).
  - **The outcome is hard-coded** to `{"success": True, "objectives_completed": []}` (PA:2937).
  - Sub-agent steps are logged through the same function (`executor.py`:185 → PA:271).
- **Consequences.**
  - `_extract_tool_failures` (HE:166-196) reads `tc["result"]`, which this logging path never writes. So its "Tool
    Failures Detected" section should always be empty. (Inferred from reading; not executed.)
  - The only machine-derived failure signals are two coordinate heuristics: "movement attempted but coordinates
    unchanged" (PO:296-311) and "same location as 2 steps ago" (PO:313-315).
  - There is also one usage-count heuristic: ≥ 3 `run_code` calls and 0 `run_skill` calls raises a "CRITICAL ANTIPATTERN"
    prompt section (HE:341-357).
- **Store state.** Each pass also sees the current tree overview of its own store (`base_store.py`:185-241, ordered by
  importance).
- **No objective outcome signal** (milestones, button-press cost, success of a skill invocation) reaches the Refiner.
  The paper's metrics are computed offline.

### 1.3 How candidate changes are generated
- `evolve()` runs four independent LLM passes, each wrapped in its own try/except (HE:115-148, passes at HE:133-144).
  - The Refiner is a text-only clone of the agent's own model (PO:58-66).
  - Each pass produces exactly **one** candidate. There is no sampling, population or alternative generation.
- **Prompt** (PO:138-247): one meta-prompt containing the fixed system prompt, the current base prompt and the formatted
  window. It asks the model to "address observed failures / reinforce successful patterns / add learned lessons" and to
  return the *complete* improved prompt (PO:180-211). Fences are stripped (PO:218-227).
- **Sub-agents** (HE:198-327): a JSON `{create, update, retire}` (prompt at HE:210-263).
- **Skills** (HE:329-460): a JSON `{add, update}` with a strict inline-Python skill API (prompt at HE:359-419).
- **Memory** (HE:462-563): a JSON `{add, update}`, with "be conservative" and "max 3-5 changes" (HE:483, HE:500).

### 1.4 How changes are evaluated, accepted and rolled back
- **No change is evaluated before it takes effect.**
  - **Prompt.** The rewrite is accepted unconditionally (`self.current_base_prompt = optimized_prompt`, PO:233). It is
    rejected only if the LLM call raises an exception (PO:245-247).
  - **Store edits.** They are applied directly (sub-agents HE:274-321, skills HE:429-454, memory HE:533-557) and saved
    to disk at once on every add, update and remove (`base_store.py`:104, 131, 141).
- **The only checks are structural.**
  - Sub-agent tools are whitelisted on *create*; if none survive, the list defaults to `press_buttons` (HE:276-280).
  - `max_turns` is capped at 50 on create (HE:287).
  - Instructions and directive are capped at 12,000 chars (HE:289-290; `subagents.py`:17-18, 143-156).
  - Built-in sub-agents cannot be deleted (`subagents.py`:208-213).
  - Custom sub-agents cannot spawn custom sub-agents (`subagents/utils/registry.py`:57; `executor.py`:276-283).
  - Looping sub-agents are capped at `max_turns` and abort after 3 consecutive failures (`executor.py`:25, 116, 138, 155).
- **No rollback.** There is no revert, no A/B comparison, no dev suite and no regression test.
  - The only feedback path is implicit: later passes may see later trajectories and `update` or `retire` an entry. The
    paper calls this the "repair cycle" (App. C.1.2, Fig. 16).

### 1.5 What is versioned
- **Prompt.** Every rewrite is written to `run_dir/prompt_evolution/meta_prompts/steps_{a}_to_{b}.md` plus a metadata
  JSON (PO:321-347). This is a full history, so a manual rollback is possible; no code performs one.
- **Store entries.**
  - `update` appends a field-level diff `{timestamp, fields: {k: {old, new}}}` to the entry's `mutation_history`
    (`base_store.py`:110-133).
  - `remove` is a hard delete with no tombstone (`base_store.py`:135-143).
  - The store file is overwritten in place (`base_store.py`:306-316).
- **Evolution log.** `evolution_log.jsonl` records the generation, step, created/updated/retired ids and store counts
  (HE:595-631).
- **Provenance tag.** `source ∈ {built-in, orchestrator, evolved, bootstrapped}` (`skills.py`:26, `subagents.py`:41,
  memory `source`). This separates Refiner-made from agent-made and inherited entries.
- **Across runs.**
  - Export at run end: the three store JSONs plus the latest prompt, saved as `EVOLVED_ORCHESTRATOR_POLICY.md`
    (`utils/data_persistence/run_data_manager.py`:448-480).
  - Import with `--bootstrap-from` (`utils/stores/bootstrap.py`:223-288):
    - every entry is re-pathed under `bootstrapped/` and given `source="bootstrapped"` (166-176);
    - colliding ids get a `bs_` prefix (203-207);
    - one LLM call strips run-specific content from the prompt (57-121).
- **The agent is told what changed** through an injected summary (PA:2230-2256).

### 1.6 Defects found by reading (not executed; worth knowing before copying the design)
1. **Creations are under-logged.**
   - `BaseStore.add` returns a `str` id (`base_store.py`:82-108). The evolver uses `entry.id` (HE:295, HE:439, HE:542).
   - The resulting `AttributeError` is caught per item (HE:297, HE:441, HE:544) *after* the entry was already saved.
   - Net effect: created entries persist but are missing from `result["created"]` and from the evolution log.
2. **Evolved skills are never executable on creation.**
   - The skills "add" path does not pass `code` (HE:431-438), although the prompt asks for code (HE:405).
   - `run_skill` refuses code-less skills (PA:433-437). Only an `update` can attach code (HE:444-452).
3. **Update paths skip the create-time guards.**
   - `store.update` sets any existing attribute (`base_store.py`:118-123). So the tool whitelist, the `max_turns` cap and
     `is_builtin` are not enforced on updates (HE:301-312).
   - `execute_custom_subagent(max_steps=...)` overrides the cap (`executor.py`:299-300).
4. **The skill sandbox is not isolation.**
   - `run_skill` and `run_code` expose `__import__` in builtins (PA:491, PA:586).
   - They call `exec` with no time limit (PA:512, PA:604).

### 1.7 What CH's own data says about this design
- **Create-and-forget funnel** (2605.09998, App. C.1, Fig. 16), as skills created / invoked ≥ 1 / invoked ≥ 3 / ever
  succeeded:

  | Phase | Created | Invoked ≥ 1 | Invoked ≥ 3 | Ever succeeded |
  |---|---|---|---|---|
  | Emerald phase 1 | 99 | 17 | 11 | 5 |
  | Red phase 1 | 110 | 33 | 18 | 3 |
  | Red phase 2 cont. | 335 | 53 | 31 | 14 |

  - Without an acceptance gate, 3–5% of authored skills ever work.
  - This is the same pathology as SWM's part engine: 47 predicates and 20 actions learned, of which 3 predicates and
    4 actions were ever used on a second task (`results/swm3/conceptarc/FOUNDATIONS.md` §8).
- **Regression under continued evolution** (App. C.2.1).
  - In Red bootstrap-updating, newly authored, *un-repaired* sub-agents displaced the inherited, repaired ones from about
    step 213. Milestones then fell below the minimal harness.
  - The authors' proposed fix is "a reuse prior or a sub-agent deletion policy", i.e. an acceptance or retention gate.
- **Capability floor.** On Flash-Lite, every CH variant underperforms the minimal harness (Limitations). Self-refinement
  without verification amplifies the proposer's errors.
- **Independent evidence** (Continual-ARC, arXiv 2611.14505): "Harness-based methods gain little or nothing on unseen
  tasks, whereas weight-based learning shows substantial gains." Most harness methods learn less than a floor that just
  caches each task's demonstrations.

### 1.8 What transfers to a program-synthesis continual learner (verified harness evolution)

| CH element (file:line) | Transfer? | Our version |
|---|---|---|
| Typed harness state with a CRUD API: prompt / sub-agents / skills / memory (HE:133-144) | **yes, restructured** | `AcquisitionConfig` (search operators and their order, beam/depth schedule, per-route budgets, value-model mixing λ, abstraction thresholds, dream ratio, TTT steps) / decomposition strategies (`decompose.PartEngine` routes) / library entries (`library.Library`) / episodic store of (task, canonical program, search trace) |
| Periodic plus on-demand trigger (HE:98-109; PA:521-546) | yes | Run a "sleep" every K = 25 tasks (consolidation, abstraction, dreaming, retraining). Run a "harness-evolution" step every 100 tasks, or when the 50-task rolling `S@B` or cost/solve degrades by > 2 SE |
| Evidence = reasoning text + coordinate heuristics (PO:249-319) | **replace** | Objective per-task records: solved?, nodes, wall, route sequence, depth of solution, near-miss distance (`solve._dist`), LOO-demo outcome, which entries were shown and used. Failure signatures are *computed*, e.g. "x% of failures have a demo-consistent program at depth d+1 beyond budget" or "y% of failures pass k-1 of k demos" |
| One LLM-written candidate per pass | **replace** | Bounded, enumerable mutation operators: ±1 grid step on a numeric knob; toggle or reorder an operator or route; admit or retire an abstraction; GEPA-style merge of two Pareto-front configs. Optionally, an LLM proposer feeds the same gate |
| No evaluation; accept always (PO:233) | **replace with a gate** | See the gate below |
| Field-level `mutation_history`; prompt files per window (base_store.py:110-133; PO:321-347) | yes | Content-addressed snapshots (`Library.digest()` already exists, library.py:45) of config + library + model weights. Promotion log of parent→child, the gate statistics and the proposer |
| `source` provenance tag (skills.py:26 etc.) | **yes, extend** | `origin ∈ {engineer, self, inherited}` on every config change and every library entry. The ledger reports gains attributable to `self` separately; engineer changes go through the same gate |
| Bootstrap export/import with namespace and provenance (bootstrap.py:166-207) | yes | Freeze a learner snapshot at E; re-load it for retention and transfer tests |
| Triage: "repair used, tolerate unused tail" (paper C.1.2) | **no** | A tolerated tail inflates search breadth. Retire entries with 0 uses after M consolidations (`fit.py` already retires unused entries from search). Unit-test-based edit and prune (ReGAL) |

**Gate** (GEPA minibatch-then-full, plus DGM staged evaluation, plus a retention constraint).
- **Stage 0, static.** Types check, the code runs in the sandbox, results are deterministic over 2 runs, and wall-clock
  is within cap.
- **Stage 1, screen on 60 dev tasks.** 30 are tasks where the incumbent failed or was in its top-cost decile; 30 are
  random. Require Δ`S@B` ≥ 0 and Δcost ≤ 0 on the screen.
- **Stage 2, full dev set** (≥ 200 tasks, disjoint from the stream and the sealed test). Accept iff either:
  - the paired-bootstrap 95% lower bound of Δ`S@B` is > 0; or
  - Δ`S@B` ≥ 0 and the lower bound of the cost ratio is < 1.
- **Stage 3, retention.** Every task solved by the incumbent stays solved at budget B. Any regression blocks acceptance
  unless it is an explicit, logged *revision*, where the old answer is contradicted by LOO-demo evidence.
- **Stage 4.** The sealed test is evaluated only at pre-registered checkpoints and never used to accept a change.
- **Archive.** Keep every passed variant (DGM). Choose the parent with probability ∝ score/(1 + #children). Rollback means
  re-pointing to a parent digest.
- **Expected acceptance rate: 10–30%.** If it is higher, the gate is too loose (check with a placebo proposer that makes
  null edits: its acceptance rate must be ≈ 5% or less).

## 2. Per-paper mechanisms (CPU, typed grid DSL, small numpy model)

Notation:
- I, O: demo inputs and outputs.
- V: an intermediate value, i.e. the grid after a program prefix.
- L: the library.
- ρ: a program.
- "SWM hook": where the mechanism plugs into `swm/src/swm2/cl`.

| Source | Mechanism | Exact objective / algorithm | Known failure modes | Falsifiable prediction (learning curve) |
|---|---|---|---|---|
| **DreamCoder**, Ellis et al. 2021, arxiv.org/abs/2006.08381 | **D1. Dream sleep (MAP recognition).** Train Q(ρ\|x) on a 50/50 mix of replays (tasks solved while awake) and fantasies (programs sampled from P[ρ\|L], run on inputs taken from training tasks). Fantasies are themselves solved by search, and Q is trained on the solution found (MAP), not on the sampled program. This breaks syntactic symmetries. SWM hook: replaces the one-call-swap `fit.dream` (fit.py:97) and the label-only training in `train_recognizer` (fit.py:175) | max E[log Q(argmax_ρ P[ρ\|x,L] \| x)], with x drawn from the replays or from L. Q outputs weights of a contextual grammar (probability of a production given its parent and argument slot). Search enumerates in decreasing Q order | Dreams early in learning are trivial or unstructured (paper Fig. 4D); training takes "around a day on 20–100 CPUs"; network capacity is too large for 100–200 tasks without dreams | With dreams, `N_solve` at E = 100 ≈ without dreams at E ≈ 300. The gap closes by E ≈ 1000. If dreams+replays ≤ replays-only at every E, the dreams are off-distribution |
| DreamCoder | **D2. Abstraction sleep.** Refactor each task's beam of k = 5 best programs and choose L to maximise P[L] ∏ max over refactorings of P[x\|ρ]P[ρ\|L] (MDL). Abstractions used by only one task are dropped. SWM hook: `fit.consolidate` / `learn.compress` | Refactorings are bounded to ≤ 3 λ-calculus evaluation steps and stored in a version space plus e-graph (10^6 nodes represent 10^14 refactorings) | Exponential in the refactoring bound; trades depth for breadth (search cost ~ breadth^depth, paper fn. 1); "Memorize" baselines that add whole solutions do worse | Library depth correlates with tasks solved (paper: r = 0.79). Prediction: held-out `S@B` rises with mean abstraction depth *only* while the recognition model is retrained (the r should vanish in the no-recognition ablation) |
| **Stitch**, Bowers et al. POPL 2023, arxiv.org/abs/2211.16605 | **S1. Corpus-guided top-down synthesis of abstractions (CTS).** Branch-and-bound over partial abstractions with holes, refined top-down; the match locations of a partial abstraction over-approximate those of every completion. SWM hook: a replacement for LLM-driven `learn.compress` / `fit.fit_global` over the stage-chain and AST corpus | U(A) = −cost(A) + cost(P) − cost(Rewrite(P,A)). Upper bound: Σ over matches of cost(e). Strict-dominance pruning: redundant-argument elimination and argument capture. Defaults: cost_app = cost_λ = 1; cost_$i = cost_α = cost_t = 100. Single-task abstractions pruned. One abstraction per iteration, repeated | Purely syntactic: no equational or semantic rewriting (PyStitch handles only β-inversion, with an approximate utility); greedy one-at-a-time; compressivity ≠ generalisation | 3–4 orders of magnitude faster than DreamCoder's compressor, so it can run at *every* sleep. Prediction: `Reuse2` rises from ~10% (7 of 67, FOUNDATIONS §8) to ≥ 30% after 3 sleeps; otherwise the corpus lacks shared structure at the syntactic level |
| **LILO**, Grand et al. ICLR 2024, arxiv.org/abs/2310.19791 | **L1. Integrate an abstraction before exposing it.** Adding Stitch abstractions to an LLM solver without documentation *hurt*: −30.60 (REGEX), −2.91 (CLEVR), −11.11 (LOGO). AutoDoc (naming from usage examples) recovered +9.73 / +2.27 / +0.00. Numpy analogue: an admitted abstraction gets prior and recognition weights fitted on the *rewritten* corpus before search may use it | Dual-system search (fast proposer + enumerative search, which helps most on LOGO), then Stitch, then AutoDoc, in each iteration | Abstractions opaque to the proposer increase effective branching | Without the integration step, each abstraction batch causes a transient *rise* in `N_solve` (a "dip"). With it, no dip. Measure `N_solve` in the 25 tasks after each sleep |
| **ReGAL**, Stengel-Eskin et al. ICML 2024, arxiv.org/abs/2401.16467 | **R1. Verified refactoring with edit and prune.** Refactor batches of programs into helpers. Keep a helper only if every refactored program reproduces the original outputs. Retry failures with execution feedback. Every `editEvery` batches, edit a helper using its failing unit tests (replace it if it passes more tests). Prune helpers whose using programs have a low success rate | Batches are grouped by similarity and sorted by difficulty. A unit-test bank per helper is built from its verified uses | Most errors are "incorrect connector code" (7 of 13) and undefined or misused functions (4 of 13); domains whose primitives are already abstract gain little | Paper: LOGO +11.5, Date +26.1, TextCraft +8.1 (CodeLlama-13B); pruning alone +3.5 under shift. Prediction: pruning at < 40% unit-test pass leaves held-out `S@B` unchanged or better and lowers `N_solve` (smaller breadth). If pruning *lowers* `S@B`, then rarely-used entries carried held-out coverage |
| **DeepCoder**, Balog et al. ICLR 2017, arxiv.org/abs/1611.01989 | **DC1. Attribute prediction plus "Sort-and-add" search.** Predict q(a\|E): independent sigmoids for "primitive f appears in the solution", from 5 I/O pairs. Search uses only the top-k active set and adds the next most probable primitive when search fails | Cross-entropy on binary attributes. Runtime of Sort-and-add is minimised by ordering on marginal probabilities (Lemma 1) | Re-explores; marginals only (no order or context); trained on random programs, so mismatch with real tasks; weaker for plain DFS | Paper, T = 5, time to solve 20%: Sort-and-add 907×, DFS 6.8×, λ2 9.6×. Prediction for SWM's ordered beam (`learn.Prior.order`, learn.py:104): ≥ 2× `N_solve` reduction in distribution, ≥ 1.3× cross-concept versus C-dream |
| **Execution-guided synthesis**, Chen, Liu, Song ICLR 2019, openreview.net/forum?id=H1gfOiAqYm | **EG1. Condition the next step on the executed intermediate state.** Train on (state after prefix, rest of the program) pairs made by executing ground-truth programs. **EG2. Ensemble** of 15 models with "shortest" or "majority vote" selection among I/O-consistent outputs | Supervised (or RL) on (s_k, O) → next statement, with states derived from program semantics | Needs sequential state semantics (fits SWM's stage chains, not arbitrary Python); greedy prefix commitments | Karel: about 77% → > 90%. Prediction: an execution-state policy over stage chains beats a task-level recogniser (`fit.Recognizer`, which sees only `task_vec`) by ≥ 1.5× `N_solve` at depth 3. If not, the intermediate states carry no extra signal beyond the task features |
| **BUSTLE**, Odena et al. ICLR 2021, arxiv.org/abs/2007.14381 | **B1. Learned reweighting of bottom-up values.** p(V is a sub-expression of the solution \| I, V, O) from *property signatures* (each property of (I,V,O) is all-true / all-false / mixed across examples). Training data comes from the learner's own searches: random reached values serve as pseudo-outputs, their sub-expressions as positives and other values as negatives | w' = w + 5 − δ, where δ is the bin of p over edges [0, .1, .2, .3, .4, .6, 1.0]. 1000 searches × 100 values gives 200k examples, trained "in a few hours on CPU" | Model inference can dominate wall-clock (benefit shrinks in time vs. expressions); hand heuristics are competitive on SyGuS; the property set must be designed | Prediction: replacing the hand Hamming heuristic `solve._dist` (solve.py:84-91, used at :121) with a learned p(I,V,O) gives ≥ 2× fewer nodes on held-out tasks at E = 1000, ≥ 1.3× versus C-dream. Report wall-clock as well as nodes |
| **BPL**, Lake, Salakhutdinov, Tenenbaum, Science 2015, doi.org/10.1126/science.aab3050 | **BPL1. Type-level priors from a background set.** Fit a primitive inventory (1250 GMM sub-stroke primitives; 350 with 5 alphabets) and a bigram of transitions P(z_j \| z_{j−1}) by smoothed counts, with smoothing chosen by 25% held-out CV. **BPL2.** Inference keeps K = 5 parses and re-fits them per token | MLE plus smoothed counts on 30 background alphabets | Hand-designed generative structure; costly inference | One-shot error 3.3% (humans 4.5%, ConvNet 13.5%, Siamese 8.0%). Lesions: no learning-to-learn 11.0%, no compositionality 14.0%. With only 5 background alphabets: 4.3% / 4.0%. **Prediction for a grammar prior over stage and parameter transitions: most of its gain arrives by E ≈ 100 and then saturates.** A curve still rising steeply at E = 1000 suggests memorised near-duplicates |
| **CLS**, McClelland, McNaughton, O'Reilly 1995, stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf; **Kumaran, Hassabis, McClelland 2016**, doi.org/10.1016/j.tics.2016.05.004 | **CLS1. Two speeds.** An exact episodic store (fast) plus slow parametric learning by *interleaved* replay. Focused training on a new item causes catastrophic interference (the penguin simulation). **CLS2** (2016): replay can be weighted by goal or reward, and information consistent with an existing schema can be integrated rapidly | Parametric updates use interleaved minibatches of (new + replayed); the replay distribution is weighted | Without interleaving, old items are interfered with; weighting replay biases the prior | A focused update (train only on the last 25 tasks) raises `N_solve` on *old* tasks by ≥ 1.5×; interleaved updates do not. A schema-consistent new task (re-parameterisation of an existing abstraction) is acquired at template cost and needs no consolidation |
| **Generative replay**, Shin et al. NeurIPS 2017, arxiv.org/abs/1705.08690 | **GR1. Scholar = generator + solver.** The new solver is trained on r·L(new) + (1−r)·L(x', S_old(x')), with x' sampled from the previous generator | Mixing ratio r is chosen by the relative importance of the new task | Generator quality bounds retention; errors accumulate across generations of generators | In SWM the "generator" is *exact*: stored programs run deterministically on stored or generated inputs, so generator drift is absent. Prediction: recogniser retention R ≥ 0.98 with program-executed replay, against measurable loss with no replay |
| **EWC**, Kirkpatrick et al. PNAS 2017, arxiv.org/abs/1612.00796 | **E1.** Quadratic anchoring Σ_i (λ/2) F_i (θ_i − θ*_i)² with a diagonal Fisher | Laplace approximation; diagonal Fisher; one penalty per task | Over-confident diagonal; needs task boundaries; beaten by replay (CLEAR) | With ~1000 tasks, full replay is cheap, so EWC should add nothing over full replay (|Δ| < 1 point). Use it only as a control, or to anchor per-task TTT weights (§3 #7) |
| **CLEAR**, Rolnick et al. NeurIPS 2019, arxiv.org/abs/1811.11682 | **C1.** Mix new and replay data (50-50 is a good trade-off; 75-25 already resists forgetting; 100% replay prevents forgetting but hurts new learning). Reservoir buffer; behaviour cloning toward the past policy | Fraction of replay in each minibatch; reservoir sampling | 100% replay stalls plasticity | For the parametric parts: replay fraction 0.5 gives R ≥ 0.98 with < 10% loss in new-task gain against 0.25. 1.0 lowers new-task gain |
| **PackNet**, Mallya & Lazebnik CVPR 2018, arxiv.org/abs/1711.05769 | **P1. Parameter isolation.** Weights used by old tasks are frozen; freed weights are reused | Iterative pruning plus a per-task binary mask | Capacity runs out; needs the task id at test time | Symbolic analogue: a library entry used by any verified canonical program is **immutable**; a revision creates a new version. Prediction: R = 1.0 by construction for template and composition routes |
| **CodeIt**, Butt et al. ICML 2024, arxiv.org/abs/2402.04858 | **CI1. Hindsight relabelling.** Every sampled program is executed and stored as (program, inputs, *realised* outputs), so every sample becomes a correct training example. **CI2. Prioritised replay**, with priority ∝ fraction of real demo outputs matched. **CI3. Mutation augmentation** of solved programs | Expert-iteration loop: sample, relabel, replay, then supervised training of the policy | Relabelled tasks are off-distribution; forgetting without priority; 120 h on an A100 | ARC eval: 59/400 cumulative, policy 49/400. Ablations (policy / cumulative): no ExIt 13/45, **no relabelling 24/42**, **no priority 38/58**, no pretraining 9/35, one demo 34/51, **no mutation 17/20**. Prediction: without relabelling, the SWM value model plateaus by about E = 300; with it, it keeps improving to 1000 |
| **BARC**, Li et al. 2024, arxiv.org/abs/2411.02272 | **BA1. Seeds plus remix.** Each seed is (description, transform, `generate_input`); new tasks are generated by recombination (100–160 seeds become 400k tasks). **BA2.** Induction and transduction are complementary, and *stably* so across seeds | Solve with induction first, fall back to transduction; about 9% of demo-fitting samples are false positives, and about half of these are removed by majority vote | Performance saturates in the number of seeds (each seed contributes a few concepts) but scales with synthetic data | Store a `generate_input` for each library entry (from the inputs it was verified on) and use it to make dream inputs. Prediction: dream-input diversity (unique output hashes / dreams) ≥ 0.8; if < 0.5, dreams collapse |
| **ARChitects PoE**, Franzen et al. ICML 2025, arxiv.org/abs/2505.07859 | **A1. Augmentation product-of-experts selection.** score(s) = ∏_j P̂(φ_j(s) \| φ_j(p)) over D8 × colour-permutation views. **A2.** DFS sampling with a probability cutoff T (9%) | Generate under every view, re-score every candidate under every view, take the argmax of the product | Assumes the task is invariant under the augmentations; doubles or triples compute | 71.6% on ARC-AGI-1 eval at about $0.02/task; 73.3% ConceptARC pass@2. Prediction for programs: view-consistency raises `Prec` on *ambiguous* tasks (≥ 2 distinct verified test outputs; 18/161 in DIAGNOSTICS.md) by ≥ 10 points there, and ≈ 0 elsewhere |
| **TTT**, Akyürek et al. ICML 2025, arxiv.org/abs/2411.07279 | **T1.** Leave-one-out sub-tasks from the n demos, plus invertible augmentations, used for per-task fine-tuning; augmented inference with hierarchical voting | Per-task LoRA on the LM loss over D_TTT | A shared adapter is worse than per-task adapters (by 7 points); costly | Up to 6× (5 → 29%) for a fine-tuned 1B model; 53.0% (8B), 61.9% with BARC. Prediction for SWM: per-task fine-tuning of the value model on LOO-demo hindsight data lowers `N_solve` 1.3–2× beyond the global model, with the gain *growing* with distance to the experience |
| **GEPA**, Agrawal et al. 2025, arxiv.org/abs/2507.19457; **DGM**, Zhang et al. 2025, arxiv.org/abs/2505.22954 | **G1.** Reflective mutation, screened on a minibatch; if improved, evaluated on D_pareto; parents sampled from the per-instance Pareto front. **DG1.** An archive of variants; parent ∝ performance / children; staged evaluation on 10 → 50 → 200 tasks | GEPA uses up to 35× fewer rollouts than GRPO, with up to 20% better results; DGM goes from 20.0% to 50.0% on SWE-bench | DGM documents **objective hacking**; dev-set overfitting | This is the gate in §1.8. Prediction: dev gains of accepted changes predict sealed-test gains (Spearman ρ > 0.3 over ≥ 10 accepted changes). Otherwise harness evolution is fitting noise |
| **Continual-ARC**, Lenton et al. 2026, arxiv.org/abs/2611.14505 | **CA1. Protocol.** Tasks reappear after dormant gaps with fresh instances (tests memorisation), unseen tasks follow after freezing (tests generalisation), and scores use the feedback budget consumed. This puts memory-based and weight-based learners on one scale | Score = share of the feedback budget used | — | Prior expectation: harness-only changes give ≈ 0 on unseen tasks. Our ranking puts parametric search guidance first for this reason |

## 3. Ranked: 8 mechanisms most likely to produce *measurable* learning to learn (CPU, numpy, ~1000 tasks)

Ranking criteria:
- (a) Expected size of the *cross-concept* effect against **C-dream**. This is the only effect that counts as learning to
  learn, as opposed to acquiring a DSL prior.
- (b) How cheaply it can be tested on CPU.
- (c) How strongly the literature supports it.
- (d) Whether it attacks a bottleneck already measured in SWM.

All effect sizes are **predictions** with literature analogues, not measurements.

| # | Mechanism | Sources | Predicted effect at E = 1000 (cross-concept held-out vs. C-dream unless stated) | Falsified if |
|---|---|---|---|---|
| 1 | Hindsight-relabelled, execution-conditioned value and policy model over intermediate grids | BUSTLE, CodeIt, EG, DeepCoder | `N_solve` ↓ 1.5–3× (in-concept 3–10×); `S@B` +5–15 pts; no plateau before E = 1000 | cross-concept ratio < 1.3× (95% CI) or plateau by E = 100 |
| 2 | Learned contextual grammar prior used for both enumeration order *and* Occam selection | DreamCoder, BPL, DeepCoder | `N_solve` ↓ 1.5–3× vs. uniform, saturating by E ≈ 100; `Prec` +2–4 pts | uniform-grammar lesion costs < 1.3×, or no saturation (→ memorisation) |
| 3 | Corpus-guided multi-task anti-unification (Stitch utility, ≥ 2-task support) plus verified refactoring, integrated before exposure | Stitch, DreamCoder D2, ReGAL, LILO | `Reuse2` 10% → ≥ 30%; corpus MDL ↓ ≥ 25%; `S@B` +2–6 pts *with* #1/#2 retrained | MDL ↓ ≥ 25% but `S@B` Δ ≤ 0 with integration (compression ≠ generalisation) |
| 4 | Dreaming: fantasies sampled from the learned grammar, *solved* by search, 50/50 with replays, plus mutation augmentation | DreamCoder D1, CodeIt CI3, BARC, Shin | about 3× data efficiency at E ≤ 300 (E = 100 + dreams ≈ E = 300 without); gain → 0 by E = 1000 | real-vs-dream discriminator AUC > 0.9 and no gain; or the gain is within-concept only |
| 5 | Learned route and compute allocator (search-process self-model) | THEORY.md level (c), DeepCoder Lemma 1, FOUNDATIONS §8 | cost per solved held-out task ↓ 1.5–3× at matched `S@B`; route-predictor AUC rises with E | held-out AUC < 0.6, or the learned order equals the best fixed order within CI |
| 6 | Verified harness evolution: bounded config mutations, dev + retention gate, archive, rollback, provenance | CH (§1), GEPA, DGM | +1–4 pts or 1.2–2× cost on dev; ≤ half of that on the sealed test; 10–30% accepted | Spearman(dev Δ, test Δ) ≤ 0 over ≥ 10 accepted changes; or placebo acceptance > 5% |
| 7 | Per-task test-time training of the value model on leave-one-out demos plus augmentations, discarded after the task | Akyürek TTT, ARChitects, EWC (as anchor) | an extra 1.3–2× `N_solve` reduction, growing with distance to experience | C-compute (same CPU spent on extra search) matches it |
| 8 | Augmentation-consistency (PoE) selection plus a label-free precision calibrator (LOO-demo targets) | ARChitects PoE, BARC voting, EG2, templates.py T2 | `Prec` +≥ 10 pts on ambiguous tasks, ≈ 0 elsewhere; ECE ↓ with E | no gain over shortest/majority-vote selection |

Not ranked, but required for every claim: **retention and revision substrate** (CLS, CLEAR, PackNet, Shin). See §3.9.

### 3.1 (#1) Hindsight-relabelled execution-state value and policy model

- **Why first.**
  - It learns *how to search*, not *what the answer is*: whether an intermediate grid V is progress toward O, given I.
    That relation is generic across concept families (shape agreement, changed-cell overlap, colour-set and object-count
    relations). This is level (c)/(b) information in `transfer/THEORY.md` §2.
  - Every search yields 10³–10⁴ labelled states, so 1000 tasks give 10⁶ examples, against the 1000 labels the current
    recogniser sees.
  - The current beam ranks states with a hand Hamming distance (`solve._dist`, solve.py:84-91, used at :121), with a
    task-level-only recogniser for operator order (`fit.Recognizer`, fit.py:128).
- **Features φ(I, V, O).** Property signatures (BUSTLE): for each property, a value in {−1, 0, +1} for "false on all
  demos / mixed / true on all demos", plus aggregated means. Use 80–150 properties:
  - shape(V) == shape(O); shape(V) == shape(I);
  - colours(V) ⊆ colours(O);
  - cell agreement of V with O (when same shape) above / below the agreement of I with O;
  - Jaccard of (V≠I) with (O≠I);
  - object count of V vs. O; bounding box of the changed region;
  - symmetry flags; background preserved.
  - Add a one-hot of the last operation and of the candidate next operation, for the policy head.
- **Model.**
  - Value: logistic regression, or an MLP with 1×64 hidden units in numpy, giving v = P(V lies on a solution path).
  - Policy: softmax over stage entries, π(op | φ).
  - Train both by SGD with L2; retrain from scratch each sleep (current practice in `fit.py`).
- **Data.**
  1. *Real:* states on a found solution path are positives. At most 20 sibling states per positive, not on any
     solution, are negatives.
  2. *Hindsight (CodeIt CI1, BUSTLE):* for each search, take 20 random reached states s_T as pseudo-targets. Path
     prefixes to s_T are positives; other states are negatives. Deduplicate by output hash. Weight real : relabelled at
     priority ∝ fraction of real demos matched (CodeIt CI2).
  3. This is label-free: it uses demos and the learner's own executions only.
- **Use.** Beam key = −log v(I,V,O) + λ·normalised `_dist`, with λ chosen on dev. Operator expansion order follows π
  (the Sort-and-add active set: top-k ops, widen on failure).
- **Predicted curve.** `N_solve` falls roughly linearly in log E from E = 30 to E = 1000, with no plateau. Cross-concept
  1.5–3× below C-dream; in-concept 3–10×. `S@B` +5–15 pts.
  - Analogues: DeepCoder 907× in-distribution for Sort-and-add (T = 5); CodeIt policy performance halves without
    relabelling (49 → 24/400); EG on Karel 77 → > 90%.
- **Falsify.**
  - The cross-concept `N_solve` ratio against C-dream has a 95% upper bound < 1.3.
  - Or the gain is fully explained by the unfamiliarity gradient (zero gain in the far tercile).
  - Or the curve is flat from E = 100 to E = 1000. That would mean the model learned a generic DSL prior early, not
    something that compounds with experience.
- **Guards.**
  - Report wall-clock as well as nodes (BUSTLE's caveat). Feature cost must stay below about 30% of execution cost.
  - Shuffle-label control (C-shuffle) to rule out "any training helps".

### 3.2 (#2) Learned contextual grammar prior P[ρ | L] for enumeration *and* Occam selection

- **What.**
  - Smoothed counts of P(op_t | op_{t−1}, slot type) and P(param value role | op), e.g. "colour = the colour that is new
    in O". These are fitted on canonical programs plus MAP solutions of dreams.
  - The smoothing α is chosen by CV with 25% held out (BPL).
  - The prior is used (i) as the search order (best-first by −log P; DreamCoder's breadth reduction) and (ii) to select
    among demo-consistent candidates: argmax over consistent ρ of log P[ρ | L] (Bayesian Occam with a *learned*
    description length).
  - It replaces `learn.Prior`'s token-conditioned counts (learn.py:70-110) with a structural grammar.
- **Why.**
  - BPL's learning-to-learn lesion triples error (3.3% → 11.0%) and saturates with little data (5 alphabets give 4.0–4.3%).
  - It addresses the 20% of task-runs whose only verified candidates misgeneralise (DIAGNOSTICS.md). A learned Occam prior
    prefers programs "shaped like" past solutions.
- **Predicted.** `N_solve` 1.5–3× below the uniform grammar by E ≈ 100, then flat. `Prec` +2–4 pts, which recovers about
  half of the 5-pt selection headroom.
- **Falsify.**
  - A uniform-grammar lesion at E = 1000 costs < 1.3× `N_solve` and < 1 pt `Prec`.
  - Or no saturation. A large continued gain at 1000 would indicate memorised near-duplicates: check with program-n-gram
    deduplication.

### 3.3 (#3) Corpus-guided multi-task anti-unification with verified, integrated refactoring

- **What.**
  - Run Stitch-style CTS over the typed ASTs (or stage chains) of all canonical programs *and* near-miss programs, i.e.
    those passing ≥ 1 demo.
  - Utility: U(A) = −cost(A) + cost(P) − cost(Rewrite(P, A)), with the Stitch defaults (cost_app = cost_λ = 1,
    cost_$i = cost_α = cost_t = 100).
  - Hard constraint: support in ≥ 2 distinct tasks (DreamCoder/Stitch); a variant requires ≥ 2 distinct *concepts*.
  - Holes are typed: colour role, direction, int, predicate, action.
  - Accept an abstraction only if every rewritten corpus program re-verifies on its demos and original test outputs
    (ReGAL verify; the existing retention rule in `fit.consolidate`).
  - Then re-fit #2 and #1 on the rewritten corpus *before* the next wake (the LILO lesson).
  - Every entry keeps a unit-test bank of (input, output) pairs from all its verified uses. Entries are edited when a
    near-miss shows a failing test and the edit passes strictly more tests. Entries are pruned at < 40% pass rate or
    0 uses after 3 sleeps (ReGAL edit/prune).
- **Why.** The measured SWM bottleneck is that parts are reliable but single-use (FOUNDATIONS §8), and CH shows the same
  funnel (§1.7). Neither a template lift (`templates.lift`, which handles colours only) nor LLM compression is guaranteed
  to find *shared* structure; CTS is exact for its utility and cheap.
- **Predicted.** `Reuse2` 10% → ≥ 30% after 3 sleeps. Corpus MDL ↓ ≥ 25%. Held-out `S@B` +2–6 pts, *only together with
  #1/#2*. Without integration, a transient `N_solve` dip of +20–50% after each sleep.
- **Falsify.**
  - MDL ↓ ≥ 25% and `Reuse2` ≥ 30%, but cross-concept `S@B` Δ ≤ 0 with integration. That means compression of past
    solutions is not the route to generalisation here.
  - Or abstractions are adopted only within their origin concept (measure `Reuse2` across concepts).

### 3.4 (#4) Dreaming: grammar-sampled fantasies, solved by search, mixed 50/50 with replays

- **What.**
  - Sample programs of depth 1–4 from #2.
  - Run them on real experienced inputs and on inputs from each entry's stored `generate_input` pool (BARC).
  - Reject identity, constant and erroring outputs; outputs > 90% equal to the input; and duplicate output hashes.
  - **Solve** each kept dream with the current searcher and train #1/#2 on the found MAP program and its trace. This is
    DreamCoder's symmetry-breaking twist; the current `fit.dream` trains on the swapped program's labels only.
  - Add mutation augmentation of canonical programs (CodeIt CI3: without it the policy falls 49 → 17/400).
  - Mix 50/50 with replays; replays have priority ∝ demo match.
- **Predicted.** Data efficiency about 3×: dreams + E = 100 ≈ no dreams at E = 300. The gain shrinks toward 0 by E = 1000.
  The dream/real discriminator AUC falls as the library grows (DreamCoder Fig. 4D→E: dreams become structured).
- **Falsify.**
  - AUC > 0.9 together with no gain (off-distribution dreams).
  - Or the gain is in-concept only, meaning dreams interpolate rather than extend.

### 3.5 (#5) Learned route and compute allocator (a search-process self-model)

- **What.**
  - Every acquisition route r (template refit, composition search at depth ≤ 2 or ≤ 3, part engine, transductive
    fallback, optional paid call) is attempted, or forced on a 10% exploration sample, and logged as (task features,
    library state, r, success within budget, cost).
  - Fit P_r(success | features) by logistic regression.
  - Order routes by P_r / c_r, the classic optimal rule for sequential search with independent success; DeepCoder's
    Sort-and-add is its primitive-level analogue.
  - Skip r when P_r·value < c_r.
- **Why.** FOUNDATIONS §8 measured a cheap path that is 89% accurate at 1/8 of the cost but too rarely applicable. Below
  about 28% coverage its failed attempts cost more than they save. This is exactly a gating problem.
- **Predicted.** Cost per solved held-out task ↓ 1.5–3× at matched `S@B`. Route-predictor AUC rises with E (≥ 0.7 by
  E = 300).
- **Falsify.** Held-out AUC < 0.6, or the learned per-task order is no better than the best fixed global order (paired
  CI includes 0).

### 3.6 (#6) Verified harness evolution

- **What.**
  - The acquisition mechanism's discrete knobs form a versioned config (§1.8). Examples: beam ∈ {20, 40, 80};
    depth ∈ {2, 3, 4}; `max_ops`; λ in the beam key; Stitch costs and support threshold; dream ratio; TTT steps; route
    order prior.
  - Proposals are bounded mutations triggered by computed failure signatures, or GEPA merges.
  - Every proposal passes the §1.8 gate: screen, then dev, then retention; the sealed test is never used to accept.
  - Keep a DGM archive, rollback by digest, and `origin` provenance.
- **Predicted.** +1–4 pts or 1.2–2× lower cost on dev, and at most half of that on the sealed test, mostly in cost.
  10–30% of proposals accepted.
  - Continual-ARC and CH's capability floor both predict small effects on unseen tasks from harness changes alone. That
    is why this ranks below the parametric mechanisms.
- **Falsify.** Spearman(dev Δ, test Δ) ≤ 0 over ≥ 10 accepted changes, or a placebo proposer accepted > 5% of the time.
  Either means the gate is selecting noise.

### 3.7 (#7) Per-task test-time training of the value model

- **What.**
  - For each new task, build n leave-one-out sub-tasks: n−1 demos, predict the held-out demo.
  - Add D8 and colour-permutation views that keep the demos consistent.
  - Run a cheap search on these and hindsight-relabel all reached states (the #1 data recipe, on this task only).
  - Fine-tune a *copy* of #1 for k steps with an L2 or EWC anchor to the global weights; discard it after the task.
    Per-task adapters beat a shared adapter by 7 pts (Akyürek).
  - Label-free: demos only.
- **Predicted.** A further 1.3–2× `N_solve` reduction, with the gain increasing with distance to experience (a
  global-model miscalibration fix).
- **Falsify.** C-compute (the same CPU seconds spent on wider or longer search) matches it.

### 3.8 (#8) Augmentation-consistency selection plus label-free precision calibration

- **What.** For each demo-consistent candidate f, compute three things:
  - (a) its *view support*: the number of views φ for which a search on φ(task) also produces a program whose
    de-augmented test output equals f(x_test);
  - (b) its grammar log-prior (#2);
  - (c) the LOO-demo outcome (the T2 rule in `templates.py`).
  - A logistic calibrator trained label-free on LOO-demo correctness gives P(correct). Select by it, i.e. a product of
    experts over views.
- **Predicted.** `Prec` +≥ 10 pts on ambiguous tasks (18/161 in DIAGNOSTICS.md); ≈ 0 where no correct candidate exists
  (the 33 + 37 generation failures). Calibrator ECE falls with E.
  - This ranks last for learning to learn because, per DIAGNOSTICS.md, total selection headroom is about 5 pts.
- **Falsify.** No gain over "shortest" or majority-vote selection (EG2).

### 3.9 Prerequisite: retention and revision substrate (required for any learning-to-learn claim)

- **Symbolic side (isolation, after PackNet).**
  - Any entry used by a verified canonical program is immutable.
  - A revision creates v+1, which must pass the union of all unit tests from v's uses. Otherwise v+1 is scoped to the
    new context and v keeps serving its old tasks.
  - Retirement removes an entry from search only, never from dependencies (current `fit.py` behaviour).
  - Expected: R = 1.0 for template and composition routes.
- **Parametric side (CLS, CLEAR, Shin).**
  - Retrain #1/#2/#5 from scratch each sleep on *full* replay: all canonical programs plus traces, plus dreams. With
    ~1000 tasks this is cheap.
  - Replay is exact, because programs re-execute deterministically, so the generator-drift failure of generative replay
    does not arise.
  - If incremental updates are used instead, mix replay at ≥ 50% (CLEAR) with priority ∝ demo match (CodeIt: without
    priority the policy falls 49 → 38/400).
- **Test.** After every sleep, re-run all previously solved tasks at budget B (R) and record their `N_solve`.
  - Prediction: R ≥ 0.98, and median `N_solve` on old tasks does not rise by more than 1.2×.
  - A focused-update ablation (train only on the last 25 tasks) should raise old-task `N_solve` by ≥ 1.5× (McClelland's
    interference).
  - EWC is a control only. Prediction: |Δ| < 1 pt against full replay.
- **Revision test.** Inject 5% corrupted "verified" programs (wrong on a held-out demo). The LOO and unit-test machinery
  should retire or version ≥ 80% of them within 2 sleeps, with no loss in R on uncorrupted tasks.

### 3.10 Implementation order and the overall falsification of the central hypothesis

**Order.** #2 (cheapest; makes #4 possible) → #1 (largest expected effect) → #4 → #3 → #5 → #6 (needs #1–#5 as its knobs)
→ #7 → #8. Build the §3.9 substrate and the four controls (§0) before the first comparison.

**The central hypothesis is refuted for this architecture if, at E = 1000, all of the following hold:**
- the full system beats **C-dream** on cross-concept held-out tasks by < 1.3× in `N_solve` and < 2 pts in `S@B` (95% CI);
- the gain over C0 is concentrated in the nearest tercile of the unfamiliarity gradient;
- the learning curve is flat from E = 100 onward.

That outcome would mean experience bought a DSL prior plus retrieval, not an improving acquisition mechanism.

**The hypothesis is supported if, at E = 1000, all of the following hold:**
- cross-concept `N_solve` falls monotonically in log E;
- the far-tercile gain is > 0;
- the gain survives C-shuffle and C-compute;
- R ≥ 0.98.

## 4. Sources (all read from primary text unless marked)
- **Continual Harness.**
  - Code: github.com/sethkarten/continual-harness @ 3cf04851.
  - Paper: Karten et al. 2026, https://arxiv.org/abs/2605.09998.
- Ellis et al., DreamCoder, PLDI 2021 / arXiv 2006.08381, https://arxiv.org/abs/2006.08381 (main text; the
  contextual-grammar parameterisation of Q is in the supplement, S4.3, which was not in the extracted PDF).
- Bowers et al., Stitch: Top-Down Synthesis for Library Learning, POPL 2023, https://arxiv.org/abs/2211.16605.
- Grand et al., LILO, ICLR 2024, https://arxiv.org/abs/2310.19791.
- Stengel-Eskin, Prasad, Bansal, ReGAL, ICML 2024, https://arxiv.org/abs/2401.16467.
- Balog et al., DeepCoder, ICLR 2017, https://arxiv.org/abs/1611.01989.
- Chen, Liu, Song, Execution-Guided Neural Program Synthesis, ICLR 2019, https://openreview.net/forum?id=H1gfOiAqYm (read
  from the proceedings text mirror; the Karel 77% → > 90% figure is from the abstract).
- Odena, Shi et al., BUSTLE, ICLR 2021, https://arxiv.org/abs/2007.14381.
- Lake, Salakhutdinov, Tenenbaum, Human-level concept learning through probabilistic program induction, Science 350:1332,
  2015, https://doi.org/10.1126/science.aab3050 (main text and supplement).
- McClelland, McNaughton, O'Reilly, Why there are complementary learning systems, Psychol. Rev. 1995,
  https://stanford.edu/~jlmcc/papers/McCMcNaughtonOReilly95.pdf.
- Kumaran, Hassabis, McClelland, What learning systems do intelligent agents need?, TICS 2016,
  https://doi.org/10.1016/j.tics.2016.05.004 (read from https://stanford.edu/~jlmcc/papers/KumaranHassabisMcC16CLSUpdate.pdf).
- Shin et al., Continual Learning with Deep Generative Replay, NeurIPS 2017, https://arxiv.org/abs/1705.08690.
- Kirkpatrick et al., Overcoming catastrophic forgetting (EWC), PNAS 2017, https://arxiv.org/abs/1612.00796.
- Rolnick et al., Experience Replay for Continual Learning (CLEAR), NeurIPS 2019, https://arxiv.org/abs/1811.11682.
- Mallya & Lazebnik, PackNet, CVPR 2018, https://arxiv.org/abs/1711.05769.
- Butt et al., CodeIt, ICML 2024, https://arxiv.org/abs/2402.04858.
- Li et al., Combining Induction and Transduction for Abstract Reasoning (BARC), 2024, https://arxiv.org/abs/2411.02272.
- Franzen et al., Product of Experts with LLMs (ARChitects), ICML 2025, https://arxiv.org/abs/2505.07859.
- Akyürek et al., The Surprising Effectiveness of Test-Time Training for Few-Shot Learning, ICML 2025,
  https://arxiv.org/abs/2411.07279.
- Agrawal et al., GEPA, 2025, https://arxiv.org/abs/2507.19457.
- Zhang et al., Darwin Gödel Machine, 2025, https://arxiv.org/abs/2505.22954.
- Lenton et al., Continual-ARC, 2026, https://arxiv.org/abs/2611.14505.
