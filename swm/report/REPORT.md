# Symbolic world models as a substrate for continual learning: reconstruction and test

Status: **draft, results incomplete** (2026-12-09). Sections marked *[pending]* are filled from `results/` as runs
finish. Every number here comes from a run listed in `EXPERIMENTS.md`, including failed and stopped runs.

## 0. Question and answer so far
NeoCognition's blog ("Continual learning is world modeling", Dec 2026) claims that an agent which keeps a
**symbolic world model (SWM)** learns on the job better and more cheaply than one that keeps memory notes. The SWM
has three parts: a map of the software, business knowledge, and executable skills. NeoCognition published no code,
prompts or data (`archaeology/A_neocognition.md`). We reconstructed the idea from public components, built it, and
tested it on public benchmarks with official evaluators, under controls fixed in advance (`archaeology/G_critique.md`
§7, F1–F12).

*[pending: headline once banking_l1 DeepSeek replication and second seeds are in]*

## 1. What is verified about NeoCognition's SWM, and what we added
See `report/ARCHITECTURE_SPEC.md`. That file grades every component V/S/I/O and maps it to public code at a pinned
commit (`third_party.lock`). The short version:
- **Verified:** three parts (map, business knowledge, programmatic skills); stored as files and code outside the
  weights; a failed review becomes a rule applied later; skills replace reasoned actions.
- **Unknown:** the DSL, the retrieval, consolidation and contradiction algorithms, and which model built the shared
  SWM in the headline figure. The figure data points to Opus 5.5 (G §1).
- **Ours (original):**
  - rule edits with evidence and status;
  - dated supersession for policy change;
  - an explicit experiment agenda (situation, choices that already failed, next alternative);
  - an LLM-free map;
  - restricted-Python skills with pre/postconditions and a replay admission gate;
  - per-domain scoping.

## 2. System
- `swm/src/swm/` (stdlib only):
  - `store.py`: the SWM (map, rules, skills, changelog, snapshots).
  - `learner.py`: per-episode learner (AutomationBench / generic).
  - `adapters/servelearn.py`: ServeLearnBench `Method`s.
  - `skills.py`: sandboxed skill runtime.
  - `agent.py`: tool-calling agent.
  - `harness.py`: conditions and runs.
  - `llm.py`: client with the cost ledger.
- On ServeLearnBench the SWM is prompt-only: after each block of 12 served episodes, one LLM call reads the episode
  records and their scalar scores and edits the rules and the agenda. `context()` renders the memory into the
  acting agent's system prompt. The acting agent, verifier and stream are upstream code, unchanged.

## 3. Protocol and controls (what makes a comparison fair here)
- **Official harness.** ServeLearnBench `57aa919` Runner, agent loop, prompts, verifier and block schedule are used
  unchanged. Methods differ only in `context()`/`update()`.
- **Isolation (F1 §8, tested in `tests/test_servelearn_adapter.py`).** Learners never touch the bundle's hidden
  rules, tasks, test sets or task ids. `context()` is a pure function of learned state. Learners see only
  `EpisodeResult` records and scalar scores, plus the documentation text the agent itself read.
- **Same inputs for every learner.** Notes baselines get exactly the records, scores and documents the SWM learner
  gets, from the same learner model.
- **Teacher fixed (G R1).** Builder (learner) and executor are reported for every run. "Small model learns" is
  claimed only when the small model is both.
- **Cost (G R3).** Every API call is metered at list price for the tariff in force. Learning and acting are booked
  separately. Comparison tables re-price tokens at off-peak list prices so runs made at different hours compare.
- **Seeds (G R11, F12).** Several runs per learning condition; paired per-task bootstrap CIs (`scripts/slb_stats.py`).
- **Exam (G R14, F11).** A counterfactual world-model exam (`src/swm/eval/slb_exam.py`). It sits on the evaluation
  side only and is graded against the hidden policy; no learner ever sees it.

## 4. Results
### 4.1 ServeLearnBench banking_l1, executor GLM-5.3-Flash *[partial]*
| condition (builder → executor) | runs | Hidden | Fully Specified | $ total | memory tokens |
|---|---|---|---|---|---|
| Blind (official) | 1 | 0.0 | 93.6 | 0.11 | 0 |
| Oracle (official) | 1 | 100 | 100 | 0.06 | — |
| SWM, GLM → GLM | 1 of 2 | 95.2 | 98.9 | 0.27 | ≈1,000 |
| *[pending]* RAG (official), consolidated notes GLM → GLM, SWM seed 2, SWM DS-Pro → GLM | | | | | |
| paper, GLM-5.3-Flash: Blind / RAG / CH / Prime / Oracle | — | 0.0 / 69.0 / 53.6 / 94.0 / 100 | 95.7 / 95.7 / 63.8 / 98.9 / 100 | | |

### 4.2 ServeLearnBench banking_l1, executor DeepSeek-V4.1-Flash *[pending: waves 1–2, started 04:00 UTC]*
### 4.3 Builder × executor (F2) *[pending]*
### 4.4 Retention: banking_l1 → retail_l1 → re-test banking_l1 W3 (F5) *[pending]*
### 4.5 World-model exam (F11) *[partial: none 0.0 / oracle 100 on adapt questions; GLM-built SWM 90.0]*
### 4.6 Ablations: no experiment agenda, no map *[pending]*
### 4.7 AutomationBench: map + skills, System-2 → System-1 (F8) *[pending]*
### 4.8 Cost and compression (F3, F6, F7) *[pending]*

## 5. Pre-registered criteria F1–F12 *[pending]*

## 6. Limitations
- Benchmarks: OSWorld and WebArena are infeasible here (no KVM, ~400 GB images). ApprenticeBench, NeoCognition's own
  benchmark, is unreleased. Our evidence comes from ServeLearnBench (hidden drifting policies, scalar feedback) and
  AutomationBench (API workflows).
- ServeLearnBench banking tasks take 3–8 tool calls, so executable skills have little to compress there. Skills are
  tested on AutomationBench.
- hermit's MetaWorld Model was not run as a baseline: its learner needs bubblewrap (install denied here) and a
  coding-agent session per block (`archaeology/I_hermit.md`).

## 7. Reproduce
See `README.md` and `scripts/fetch_upstream.sh`. Each result directory holds `manifest.json` (argv, git commit,
models, caps), the official `rows.jsonl(.gz)`, `memory/` (SWM json, changelog, per-block snapshots,
`learning_log.jsonl` with the exact injected text) and `summary.json`.
