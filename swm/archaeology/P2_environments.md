# P2 — Environments, held-out reservation and human learning data (Phase II)

Team: ENVIRONMENTS AND HUMAN-DATA, 2026-12-09. Paid LLM spend: **$0.00** (no LLM call of any kind).
Evidence labels: **[V]** verified (ran it here), **[S]** source (read the code), **[C]** claimed (README, paper,
web page), **[I]** inferred. Earlier team reports are cited as F1, F2, C, H, I (`archaeology/<team>.md`).

**Writes.** In the repo: this file only. Outside the repo (not committed, nothing AppWorld-derived in the repo):
- venv `/home/user/swm_ext/venvs/p2env_games` (CPython 3.12; arc-agi 0.9.10, arcengine 0.9.3, minigrid 3.3.0,
  crafter 1.8.3, nle 1.3.0, minihack 1.0.2 installed `--no-deps` plus setuptools<81 for `pkg_resources`,
  textworld 1.8.0, alfworld 0.4.2, scienceworld 1.2.3). `minihack` with its pinned `nle` 0.9.1 failed to build
  from source; the `nle` 1.3.0 wheel works.
- data: `/home/user/swm_ext/data/arc_agi3` (25 public ARC-AGI-3 games, 4.2 MB), `/home/user/swm_ext/data/alfworld`
  (2.3 GB from `alfworld-download`), `/home/user/swm_ext/data/textworld_p2` (2 generated games).
- AppWorld outputs `p2env_smoke_0`, `p2env_smoke_1` under `/home/user/swm_ext/appworld_root/experiments/outputs`
  (dev task `50e1ac9_1` only).
- smoke scripts and the AutomationBench reservation file: `/home/user/swm_ext/P2_env_smoke/*.py`,
  `/home/user/swm_ext/P2_env_smoke/ab_reservation.json`.

**Machine [V].** 4 CPU, 15 GB RAM, 43 GB free on `/`, no GPU, no `/dev/kvm` and no vmx/svm CPU flag. Docker CLI
29.9.3 is installed but no daemon runs (`/var/run/docker.sock` is absent; I did not start one). Java 21 is
present. `unshare -r -n` (user + network namespace) and `unshare -r -p -f --mount-proc` work.

**Prices [V, `src/swm/llm.py` L50-53, L83-88].** deepseek-flash peak (01-04 and 06-10 UTC, Mon-Fri): $0.30 per M
uncached input, $0.006 cached input, $1.20 output. Off-peak is half: **$0.15 / $0.003 / $0.60**. The brief's
"$0.14 input miss, $0.28 output" does **not** match `llm.py`: output costs 2.1× (off-peak) to 4.3× (peak) more than
the brief says. Every cost below uses the `llm.py` off-peak prices; double them for peak.

---

## 0. Summary

1. **No single public environment meets all five Phase II needs.** [V]
   - **ServeLearnBench (SLB)** is the only tool-use environment with hidden, drifting policies, scalar-only
     feedback and an official stream. Its episodes are one decision long:
     - the ground-truth recipe is exactly one write action in 336/336 banking_l1 and 500/500 banking_l2 serving
       tasks, and 0 or 1 in retail_l1;
     - Phase I agents used a median of 4 to 10 tool calls per episode (max 16).

     Executable skills therefore have almost nothing to compress there.
   - **Long, recurring procedures:**
     - AppWorld: ground-truth solutions have a median of 34 API calls per dev task, and every scenario has 3
       variants;
     - AutomationBench (AB): about 30 model calls and 80 tool calls per task;
     - ScienceWorld: gold paths have a median of 24.5 steps (max 178);
     - ALFWorld: the expert takes 4 to 33 steps.
   - **Hidden mechanics, learning inside a task, and human data on the same tasks:** only ARC-AGI-3 has all three.
2. **Runs here today with no LLM, deterministic under a fixed seed or state** [V]:
   - SLB, AB, AppWorld;
   - tau-bench (with a stub user);
   - ARC-AGI-3 (offline, inside a no-network namespace);
   - ScienceWorld, ALFWorld (text), TextWorld, MiniHack/NLE, BabyAI/MiniGrid, Crafter.

   **Blocked:**
   - OSWorld-V2, WebArena/SkillWeaver and ACuRL need KVM, a Docker daemon and 15 to 400 GB of images;
   - ApprenticeBench is unreleased;
   - the Mind2Web family is static or live-web, with no reset.
3. **tau-bench vs SLB (the lead's question).**
   - SLB retail is *derived from tau-bench's design*. Its source says so (`domains/retail/generate.py:5`,
     `config_tools.py:268`), and it shares tool names and an order schema.
   - It shares **no data**: 0 user, order, product or item ids in common; 0 identical policy sentences in
     retail_l1's documents; 3 of 827 wiki 5-grams in common.
   - **Verdict:**
     - **tau-bench retail is safe as development**, under two usage rules (§2.4). Everything it shares with SLB is
       already exposed by retail_l1, which is a development scenario.
     - **tau-bench is not safe as held-out.** It is familiar through retail_l1, public since 2024, and already
       probed in Phase I.
     - tau-bench airline (50 tasks, untouched) may be reserved as an optional extra.
4. **Reservation** (exact identifiers, enforcement rules and the Phase I exposure log are in §4):
   - SLB banking_l3, retail_l2, retail_l3, pitch_l1, pitch_l2, pitch_l3;
   - AB: 79 in-distribution tasks and 90 "unfamiliar-app" tasks;
   - AppWorld: test_normal (165 tasks) and test_challenge (417);
   - ARC-AGI-3: 15 of the 25 public games;
   - ScienceWorld: 7 task types plus every test variation;
   - ALFWorld valid_unseen, 3 MiniHack families and 4 BabyAI levels.

   Phase I already touched some of the reserved material:
   - hermit's host ran **9 episodes on retail_l3** (6 distinct task ids: 3 W0 serving, 3 W0 test);
   - F1 ran 2 pitch_l1 test tasks;
   - the AB pilot ran 12 tasks of the seed-0 held-out list;
   - F2 ran AppWorld test_normal `3d9a636_1`.
5. **Human learning data.**
   - **For the tool-use environments (SLB, AB, AppWorld, tau-bench, OSWorld, WebArena) no public human
     learning-curve data exists.** Their human numbers are single-attempt success rates or completion times
     (WebArena 78.24%, OSWorld 72.36%, OSWorld 2.0 a median of about 1.6 h per task), or there are none at all.
   - The only human learning curve on an agent benchmark is ApprenticeBench's "best human tester". It exists as
     figure data only, and its environment is unreleased.
   - **A same-environment human vs agent comparison is feasible only on ARC-AGI-3**: 342 public human first-run
     replays on the 25 public games, plus per-level human baselines that ship in each game's metadata.
6. **Budget reality.**
   - A full learning curve (k = 0,1,2,3,5,10,20,50,100 experiences, 2 arms × 3 seeds, 20 test tasks per
     checkpoint) costs ≈ **$2 to $5 on SLB** and ≈ **$55 to $70 on AB, AppWorld or ScienceWorld** at off-peak
     prices (§5).
   - The team has ≈ $1.6 of DeepSeek credit. Only SLB "lite" curves on development scenarios (≈ $0.5 each) fit
     inside it. Everything else needs a new budget decision.
   - Functional tests can and should be LLM-free: expert or gold trajectories exist for SLB, AB `simple`, AppWorld
     train/dev, tau-bench train, ALFWorld, ScienceWorld and TextWorld.

---

## 1. How each candidate was checked

For each environment:
- import it in its own venv;
- build or reset a task and step it with scripted or ground-truth actions (no LLM);
- check that two identical runs give identical observations or state hashes;
- read the step API, the state access and the evaluator in the source;
- count tasks and families, and measure procedure length from expert or gold data;
- check licences and data presence.

Held-out material was only counted or hashed, never opened (§4). Scripts are in `/home/user/swm_ext/P2_env_smoke/`:

| script | what it ran |
|---|---|
| `slb_smoke.py` | SLB dev scenarios |
| `ab_smoke.py`, `ab_families.py`, `ab_reserve*.py` | AutomationBench smoke, families, reservation |
| `aw_smoke.py`, `aw_apps.py`, `aw_touched.py` | AppWorld smoke, apps per split, touched tasks |
| `tau_smoke.py`, `tau_slb_overlap.py`, `tau_slb_docs.py`, `shingle.py` | tau-bench smoke and SLB overlap |
| `games_smoke.py` | BabyAI, Crafter, MiniHack, NetHack |
| `sw_smoke.py`, `sw_gold2.py` | ScienceWorld |
| `alf_smoke.py`, `alf_len.py` | ALFWorld |
| `tw_play.py` | TextWorld |
| `arc_list.py`, `arc_dl.py`, `arc_play.py`, `ids.py` | ARC-AGI-3 |
| `cost.py` | cost model |

---

## 2. Per-environment tables

### 2.1 ServeLearnBench (SLB)

| item | finding |
|---|---|
| repo / licence | Infini-AI-Lab/ServeLearnBench `57aa919b5ae7` (2026-10-07), Apache-2.0; venv `servelearn` |
| runs here today | **[V]** Bundle build, reset/step/verify on the development scenarios. banking_l1 (0.8 s), banking_l2 (2.7 s), retail_l1 (4.1 s). Ground-truth replay gives `r_state` true on 20/20 tasks per scenario, the state hash is identical on rerun (20/20), and an unknown tool returns the observation `Unknown action …` |
| blocked | Nothing for retail and banking. Pitch needs an LLM judge: the default is Fireworks GLM-5.3-Flash, and we have no Fireworks key. The OpenRouter substitute is not paper-comparable (F1 §9) |
| step-level API | `Env.reset(task)` / `Env.step(Action)` / `Env.compute_reward()` (`engine/env.py:82, 89, 115`) **[S]**. The official `Method` gets only `context()` at episode start and `update()` after a block (`methods/base.py:30-42`). Within-task learning therefore needs a model wrapper passed as `Runner(model=…)` that sees every turn (F1 §7). Strictly online learning after each episode uses `block_size=1` (`runner.py:139-140`) **[S]** |
| state for independent checks | `env.data` dict on the evaluator side. `r_state` is the SHA-256 of the canonical DB vs the ground-truth replay (F1 §5). Per-step DB diffs can be computed on the evaluator side **[S/I]** |
| reset / determinism | Fresh DB on every reset (`load_data`); deterministic **[V]** |
| families / recurring procedures | banking_l1: 8 tools (read_docs, 4 `get_*`, approve/deny/escalate). retail_l1: 10 tools. Each hidden-rule family recurs across hundreds of serving tasks **[V counts; F1]** |
| horizon | **Short.** The ground-truth write recipe is one action in 336/336 (banking_l1) and 500/500 (banking_l2) serving tasks. retail_l1: 400 tasks with one write, 320 with none (refusals). Phase I agent tool calls per episode **[V, `results/slb/*/rows.jsonl`]**: Blind b1 median 8 (p90 10, max 11); Blind b2 median 10 (p90 14, max 16); SWM b1eq median 4 (max 9) |
| drift / hidden mechanisms | **Yes, by design.** Hidden rules change at window boundaries: numeric bank thresholds, retail rule scope (L2), oscillation and re-entry (L3) (F1 §4) |
| transfer structure | 3 domains × 3 tiers. Tools are shared within a domain (retail_l2 and retail_l3 `tools.json` are byte-identical by hash **[V]**). Phase I ran a banking_l1 → retail_l1 chain |
| official evaluator | Rule-based state hash plus answer check (retail, banking); LLM rubric (pitch). Test windows give no feedback |
| human data | None. The paper text has 0 occurrences of "human" **[V grep]** |
| cost | Blind ≈ $0.0010 per test episode off-peak (F1 measured). A full SWM banking_l2 run (500 served + 387 test) costs $0.90-1.00 (REPORT §0). Learning curve: lite ≈ $0.5-1.1, full ≈ $2-5 (§5) |
| free data | Phase I serving rows for banking_l1 and banking_l2 already give **prequential learning curves at $0**: reward against stream position for every learner run |
| verdict | Keep as the **knowledge, drift and revision** benchmark and the cheapest learning-curve testbed. **Not** a skills or long-horizon testbed |

### 2.2 AutomationBench (AB)

| item | finding |
|---|---|
| repo / licence | zapier/AutomationBench `4a8e1061254` (v1.0.6), MIT for code and tasks; third-party API schema shapes are not claimed (F2); venv `automationbench` (Py 3.13) |
| runs here today | **[V]** All 600 public tasks and the 200 `simple` tasks build their `WorldState`. Rebuilding a domain gives identical `initial_state` (10/10 per domain). The direct adapter (`api_search`, `api_fetch`, rubric) runs with 0 LLM calls; the whole smoke took 1.2 s. F2 ran 3 tasks end to end with DeepSeek |
| blocked | Nothing locally. The private leaderboard set and NeoCognition's 100/100 ids are unpublished (F2 §2.9) |
| step-level API | Our own loop over `api_search` / `api_fetch(world, …)` / `base64_encode` on a `WorldState` (`archaeology/raw/F2/ab_direct_adapter.py`). Every tool call is a step and the loop is fully under our control **[V]** |
| state for independent checks | `WorldState` has 48 pydantic services. 573 assertion types, scored per assertion by `partial_credit()` (F2 §2.4). The assertion registry can serve as evaluator-side probes **[S]** |
| reset / determinism | Fresh `WorldState` from `initial_state` plus noise seeded by `example_id`; deterministic **[V]**. No state carries across tasks (F2 §2.7) |
| families / recurring procedures | Tasks are unique, but apps recur. 389/600 tasks share their exact service set with at least 2 others (220 distinct sets). Top sets: {gmail, drive, sheets, slack} in 126 tasks, {gmail, drive, sheets} in 80. Name families: zoom 19, docusign 17, zendesk 15, calendly 14, helpscout 13, zoho 13, freshdesk 13, linkedin 12, intercom 12 **[V]** |
| horizon | About 28-32 model calls and 79-81 tool calls per public task with DeepSeek (F2 measured). Assertions per task: median 7 (finance) to 32 (support), max 64 **[V]** |
| drift / hidden mechanisms | No drift across tasks. Each task has its own policy documents and tacit rules, e.g. escalations on the parent account (F2 §2.8) |
| transfer structure | 47 apps in 6 domains, with app families: 9 helpdesk apps, accounting (quickbooks / xero / wave), work management (asana / monday / notion / trello / jira / airtable) → **unfamiliar-app transfer** (§7) |
| official evaluator | Assertion rubric; pass = partial credit 1.0 |
| human data | None (README and paper; F2) |
| cost | $0.075 peak, ≈ $0.038 off-peak per task (F2 measured). Phase I pilot acting $0.027-0.030 per task with a 40-step cap; learner ≈ $0.017 per learning task (pilot, partly peak). Learning curve: lite ≈ $15, full ≈ $65 |
| verdict | **Primary executable-skill and API-map testbed**, with exact per-assertion feedback (which the protocol may withhold) |

### 2.3 AppWorld

| item | finding |
|---|---|
| repo / licence | StonyBrookNLP/appworld `42b5bcf3` (code Apache-2.0). Package `appworld` 0.1.3.post1 in venv `appworld_f2`. Data v0.1.0 at `/home/user/swm_ext/appworld_root` (218 MB; a second copy at `data/appworld_f2`) |
| data licence **[V, `appworld_root/data/LICENSE`]** | "released as an encrypted .bundle file under the Apache 2.0 license with the additional requirement that any public redistribution of it (or of its derivatives) must also be done in an encrypted format". Consequence: AppWorld trajectories, maps, skills or SWM snapshots never go into the repo in plaintext. Keep them under `/home/user/swm_ext` |
| runs here today | **[V]** Splits: train 90, dev 57, test_normal 168, test_challenge 417. Every split has exactly 3 variants per scenario (30 / 19 / 56 / 139 scenarios), and no scenario of train+dev appears in test_normal (ids only). Dev task `50e1ac9_1`: reset → 3 code cells → `save_state` → `evaluate()` (1/2 tests), done twice with identical observations; 6.2 s |
| blocked | Nothing. One process per world (global state; C §3) |
| step-level API | `AppWorld.execute(code)` per step (`environment.py:458`); observation = stdout; 457 APIs over 9 apps. `evaluate()` at L562. `save_state` / `load_state` at L740 / L748 allow branching probes **[S/V]** |
| state for independent checks | Per-task SQLite DBs. The official evaluator runs unit tests over the DB diff and the answer **[C/S]**. Ground-truth `compiled_solution_code` exists for train and dev (C §3) |
| reset / determinism | Fresh per-task DB; deterministic **[V]** |
| families / recurring procedures | 3 variants per scenario: the same procedure with different parameters. Train+dev tasks require only spotify (78), phone (48), venmo (42), file_system (21) and simple_note (15) **[V, over 147 tasks]**. Ground-truth `api_calls` per dev task: median 34, min 6, max 214 **[V]** |
| drift / hidden mechanisms | None |
| transfer structure | **amazon, gmail, splitwise and todoist are never required in train or dev [V].** The paper builds Test-Challenge to need APIs from designated unseen apps, naming Amazon and Gmail **[C]** |
| official evaluator | `evaluate()` unit tests (task and scenario goal completion) |
| human data | None found |
| cost | Not measured with DeepSeek. ≈ $0.02-0.06 per task off-peak **[I]**, by analogy with AB (30-40 turns). Learning curve: lite ≈ $13, full ≈ $56 (±2×) |
| verdict | **Best public long-horizon API world** for executable skills: recurring procedures and built-in unseen-app transfer |

### 2.4 tau-bench, and its overlap with SLB (answer to the lead)

| item | finding |
|---|---|
| repo / licence | sierra-research/tau-bench `59a200c6` (2026-03-18), MIT; venv `ee_tau` |
| runs here today | **[V]** Retail: train 500, dev 20, test 115. Airline: test 50. With a stub user (no LLM), reset/step and ground-truth replay give reward 1.0 on 50/50 sampled train tasks. Ground-truth tool actions per task: median 1, max 4. 16 tools; the wiki is 5,718 chars |
| blocked | Real episodes need an LLM user simulator (`envs/user.py:37-150`): about twice the calls, and stochastic |
| step-level API | `Env.reset` / `Env.step` (`envs/base.py:78, 90`); reward = data hash vs ground-truth replay plus outputs (`base.py:124`) **[S]** |
| state | `env.data` dict |
| drift / hidden | None. The policy is *stated* in the wiki, and the environment does not enforce it (C) |
| human data | None |
| cost | ≈ $0.012 per episode including the user simulator **[I]**. Learning curve: lite ≈ $5, full ≈ $22 |

**Overlap check (provenance only; SLB retail_l2/l3 content not opened)** [V unless marked]:
- **Provenance.**
  - SLB `README.md`, `LICENSE`, `pyproject.toml`, `docs/` and `dataset/README.md` never mention tau-bench.
  - `git log`: 11 commits, 2026-09-28 (`7943e1e` "Initial release") to 2026-10-07; no imported history.
- **Code lineage.**
  - `domains/retail/generate.py:5` says "following the tau-bench data-gen philosophy", and `config_tools.py:268`
    says "MULTISET storage (tau-bench heritage)".
  - SLB's `Env` mirrors tau-bench's `Env` design (data loader, tools, `respond` action, hash verifier), but the
    text shares only 5% of 5-grams.
- **Tools.**
  - Seven read/write tool files share names with tau-bench. Their `difflib` similarity is 0.42-0.76, and 5-gram
    overlap is 0.23-0.43 for the three checked.
  - tau-only tools: calculate, find_user_id_by_email, list_all_product_types, modify_pending_order_address,
    modify_pending_order_payment, modify_user_address, think, transfer_to_human_agents.
  - SLB-only tool files: place_order, read_docs. SLB also generates configurable write tools in `config_tools.py`
    (`make_write_tools`, imported by `retail/l1/timeline.py:15`), which supply `modify_pending_order_items`.
- **Data.**
  - SLB's retail base world (`domains/retail/data/{users,orders,products}.json`, loaded by retail_l1 through
    `..load`) is regenerated: 20 users, 50 orders and 48 products, against 500 / 1,000 / 50 in tau-bench.
  - **0 shared user, order, product or item ids (0 of 453 items).** 21 of 48 generic product-type names are shared
    ("Coffee Maker", "Desk Lamp", …).
  - The schema adds `membership`, `placed_at`, `delivered_at` and `fulfillments`.
- **Policy text.** retail_l1 `policy_md + workflow_md` vs tau-bench `wiki.md`: 0 of 50 wiki sentences appear
  identically or near-identically. 3 of 827 wiki 5-grams are shared, all about refunds to "the original payment
  method".
- **Not checked (forbidden):** retail_l2/l3 modules and documents.

**Verdict.**
- **tau-bench retail is safe as development.** It shares no entities, no data and no policy text with SLB's
  retail world. Everything it shares (tool names, order schema, the cancel/return/exchange procedure) is already
  exposed by retail_l1, a development scenario.
- Residual risk: tau-bench's *stated* policy might coincide with a hidden rule in retail_l2/l3, which we cannot
  inspect. Two usage rules follow:
  1. No memory, prompt or skill learned on tau-bench may be loaded into an SLB retail run, except in a declared
     transfer arm.
  2. No one copies tau-bench policy text into SWM priors or prompts.
- **tau-bench retail is not safe as held-out.**
  - A team developing on retail_l1 already knows its tools and procedures.
  - It has been public since 2024.
  - Phase I team C probed all 500 retail train tasks with EarlyExperience code.
- Use retail test (115) as a development evaluation set only.
- **tau-bench airline** (50 test tasks, untouched by the team; different tools) may be reserved as an optional
  held-out dialogue-domain target. It is low priority: it has no train split and needs a user simulator.

### 2.5 OSWorld 2.0 / 2.1 (OSWorld-V2)

| item | finding |
|---|---|
| repo / licence | xlang-ai/OSWorld-V2 tag `osworld-v2.1` `3d778a3c`, Apache-2.0. Task classes and assets are gated on HF (auto-approved) (F2 §4) |
| runs here today | **No.** `evaluation_examples/test_v2.json` holds 108 tasks; the offline subset is 82 (F2) **[V counts]** |
| blocked | 14.9 GB qcow2 VM; 4 GB RAM / 4 cores / 32 GB disk per VM; no KVM (software emulation only); no Docker daemon; self-hosted mock sites and GitLab. AWS AMI route only |
| step-level, state, evaluator | Screenshot / a11y steps; programmatic checkers with partial credit (F2) **[C]** |
| human data | Single attempt. The local `OSWorld2.0.pdf` reports a median human operation time of about 1.6 h per task, timed by annotators (Fig. 3) **[V grep]**. OSWorld 1: human success 72.36% **[C]** |
| verdict | Infeasible here. Would be the strongest long-horizon GUI target on AWS; out of budget |

### 2.6 WebArena / SkillWeaver

| item | finding |
|---|---|
| repos | web-arena-x/webarena `dce04686` (Apache-2.0); OSU-NLP-Group/SkillWeaver `f2a63d65` (read-only) |
| runs here today | No. One Docker container per worker; site images 20-155 GB (slim 5-34 GB), about 400 GB in total; mirrors degraded (F2 §5) |
| possible with effort | A slim shopping_admin image (about 5 GB), *if* a Docker daemon is authorised and works here. Untested: I did not start `dockerd` |
| human data | WebArena human success 78.24%, single attempt **[C]** |
| verdict | Infeasible for this phase |

### 2.7 ACuRL

| item | finding |
|---|---|
| repo / licence | OSU-NLP-Group/ACuRL `fec0b4ae`. **No LICENSE file** (C): ideas only, no code reuse |
| runs here today | No. It runs on OSWorld VMs (Docker + KVM); the README recommends 96 cores / 384 GB (C §1). 1.1 GB locally, 790 MB of it `cache/` |
| use | Its success-rate-band curriculum, to re-implement for task ordering. Not an environment |

### 2.8 ApprenticeBench and `apprenticebench-vision`

| item | finding |
|---|---|
| ApprenticeBench (NeoCognition) | Unreleased: no environment, grader or task stream (F2 §6) |
| `Aivoco-dev/apprenticebench-vision` `0abb1e4` | **[V README]** A third-party standard-library runner for a vendor model. "This repository does not include the official Odoo environment, ordered invoices, mentor simulation, or grader". Its tests use synthetic tasks and mocked responses. Not usable |
| human data | The blog's "best human tester" curve: learning cost per task by month, 7.68 → 8.76 → 7.21; success estimated at 0.51 (A §, figure data). No raw data |

### 2.9 Mind2Web family

| repo | what it is | verdict |
|---|---|---|
| Mind2Web `33bd95c` | Offline dataset (on HF; only `src/` is local). Step-level action prediction on cached page snapshots; no dynamics, no reset | Unusable for learning curves |
| Mind2Web-2 `1fcbfda` | 130 live-web agentic-search tasks, judged by an agent-as-judge rubric tree | Not resettable, LLM judge, live web |
| Online-Mind2Web `1a8db93` (MIT) | 300 tasks on live sites; WebJudge LLM evaluator. 5.4 GB of released evaluation results, including human labels of *agent* trajectories **[V ls]** | Not resettable; sites drift; judge cost |

### 2.10 ARC-AGI-3 (interactive games)

| item | finding |
|---|---|
| package / licence | `arc-agi` 0.9.10 + `arcengine` 0.9.3 (PyPI, MIT). Game files are Python with an MIT header ("Copyright (c) 2026 ARC Prize Foundation") **[V]** |
| data presence | `Arcade().get_environments()` gets an anonymous key from `arcprize.org/api/games/anonkey` (`arc_agi/base.py:191`) and lists **25 public games**. `make()` downloaded all 25 (4.2 MB, 118,998 lines) to `/home/user/swm_ext/data/arc_agi3` **[V]** |
| runs here today | **[V]** All 25 games ran **offline** (`OperationMode.OFFLINE`, `base.py:39-50`) inside `unshare -r -n` (no network). Each did reset plus 60 scripted actions twice; frame hashes were identical in 25/25; 4.9 s for all. One game raised `KeyError` on my malformed ACTION6 payload (a bug in my harness) |
| step-level API | `wrapper.reset()` / `wrapper.step(GameAction)` return a `FrameDataRaw`: 64×64 grid with 16 colours, `levels_completed`, `win_levels`, `state`, `available_actions` (`arcengine/enums.py:131-169`). Actions: ACTION1-5 and 7 (keyboard), ACTION6 (click with x, y) **[S]** |
| state for independent checks | The full game object is in-process (a Python class), so predicted mechanics can be checked on the evaluator side **[S/I]** |
| reset / determinism | Seeded, deterministic **[V]** |
| families | 25 distinct games with 6-10 levels each (183 levels). Later levels add to or compose earlier mechanics **[C]** |
| horizon | Human baseline actions per level range from 6 to 578; the total over all 183 levels is 17,135; the level-1 mean is 35. Example: `ls20` [22, 123, 73, 84, 96, 192, 186] (`metadata.json`, `baseline_actions`) **[V]** |
| hidden mechanisms | The whole point: no instructions, so goals and rules must be discovered. This is learning inside a task across levels **[C]** |
| official evaluator | RHAE (`docs.arcprize.org/methodology`) **[C]**: per level (human_baseline / ai_actions)², capped at 1.15; levels weighted by index; runs stop after 5× the baseline. The baseline is the "upper median" first-time human |
| human data | **Yes** (§6). It is the only environment here with human learning data on identical tasks |
| cost **[I]** | ≈ $0.0005 per action without thinking, $0.001 with thinking (about a 4k-token prompt including a 4,096-cell frame, about 25% uncached). An agent that fails level 1 stops after 5 × 35 ≈ 175 actions, ≈ $0.09-0.18 per game. A full playthrough at 2-3× human ≈ 1,400-2,100 actions, ≈ $0.7-2 per game |
| verdict | **Core** for hidden mechanisms, learning inside a task and the human comparison. Not tool-use |

### 2.11 ScienceWorld

| item | finding |
|---|---|
| package / licence | `scienceworld` 1.2.3 (Apache-2.0); needs Java (21 is present) |
| runs here today | **[V]** 30 task types; variations train / dev / test = 3,592 / 1,796 / 1,819. Same action sequence twice gives identical observations. 3.6 s |
| step-level API / state | Text actions; `get_valid_action_object_combinations`, `getObjectTree` (full state), `get_goal_progress` (dense subgoal progress), `get_gold_action_sequence` with `generateGoldPath=True` **[S/V]**. No save/load: reload and replay |
| horizon | Gold paths (first train variation per type): **median 24.5, min 5, max 178** (mendelian genetics 142, inclined-plane friction 178, grow-fruit 77) **[V]** |
| hidden mechanisms / families | "Unknown substance / unknown plant" variants hide a property that must be measured. Recurring procedures (heat with stove, thermometer, move to inventory) are shared by boil, melt, freeze, change-of-state and melting-point tasks **[V names, I procedures]** |
| official evaluator | Score 0-100 per episode from subgoals **[C/S]** |
| human data | None |
| cost **[I]** | ≈ $0.04 per episode (about 70 steps). Learning curve: lite ≈ $16, full ≈ $69 |
| verdict | Best cheap-to-run **procedural skill and composition** world with state checks |

### 2.12 ALFWorld (text)

| item | finding |
|---|---|
| package / licence | `alfworld` 0.4.2 (MIT); TextWorld engine |
| data | `alfworld-download` → 2.3 GB at `/home/user/swm_ext/data/alfworld`. Task dirs: train 2,435; valid_seen 242; valid_unseen 85. Train per type: pick_and_place_simple 385, look_at_obj_in_light 265, pick_clean 334, pick_heat 340, pick_cool 339, pick_two 407 **[V]** |
| runs here today | **[V]** The hand-coded expert wins. Expert steps in sampled train games: 4-33 (pick_two hit my 80-step cap). Fixed game file → deterministic. Which of a directory's trials loads is random unless pinned |
| state / step | Admissible commands **[V]**; PDDL facts through TextWorld **[S]** |
| human data | None for ALFWorld itself |
| cost **[I]** | ≈ $0.012 per episode. Learning curve: lite ≈ $5, full ≈ $22 |
| verdict | Useful for skill composition (heat / cool / clean + place) and for unseen rooms |

### 2.13 TextWorld

| item | finding |
|---|---|
| package / licence | `textworld` 1.8.0 (MIT **[C]**) |
| runs here today | **[V]** `tw-make` generated a coin-collector game (level 5) and a cooking game (recipe 2, 6 rooms, open/cook/cut). Walkthroughs win 1/1 and 7/7; deterministic; facts 18 and 76; 39 admissible commands |
| why it matters | Generated families with controllable mechanics. Hidden rules and **policy drift can be authored** (a different recipe logic or lock rules per window) **[I]**. Cheapest place to build a "hidden drifting mechanism" test that is not tool-use |
| cost **[I]** | ≈ $0.008 per episode |

### 2.14 MiniHack / NetHack (NLE)

| item | finding |
|---|---|
| packages / licence | `minihack` 1.0.2 (Apache-2.0); `nle` 1.3.0 (NetHack GPL) |
| runs here today | **[V]** 161 `MiniHack-*` ids. `MiniHack-KeyRoom-S5-v0` with a seed gives identical `tty_chars` on rerun. `NetHackChallenge-v0` ran reset plus 20 steps |
| step / state | Text observation `tty_chars` (24×80) **[V]**; full `glyphs` and `blstats` **[V]**; tasks defined in `.des` files **[S]** |
| hidden mechanisms / families | Room, Corridor, KeyRoom, MazeWalk, River, LavaCross, Quest, and skill tasks (Eat, Wear, Wield, Zap, PutOn, Read, Pray, Levitate, Freeze, WoD) **[V ids]**. Designed for skill transfer (Quest composes skills) **[C]**. NetHack randomises object appearances per game **[C]** |
| human data | NLD-NAO for full NetHack (§6) |
| cost **[I]** | ≈ $0.02 per episode (about 50 steps). Learning curve: lite ≈ $8, full ≈ $35 |

### 2.15 BabyAI / MiniGrid

| item | finding |
|---|---|
| package / licence | `minigrid` 3.3.0 (MIT) |
| runs here today | **[V]** 96 `BabyAI-*` and 82 `MiniGrid-*` ids; seeded and deterministic; mission text; full grid via `str(env.unwrapped)`. 0.02 s |
| character | Short horizon, no hidden mechanics; a 19-level curriculum whose Boss levels compose skills **[C]** |
| human data | None. BabyAI uses a bot as the "simulated human teacher" **[C]** |
| cost **[I]** | ≈ $0.004 per episode. Learning curve: lite ≈ $2, full ≈ $8 |
| verdict | Cheap functional and transfer tests only |

### 2.16 Crafter

| item | finding |
|---|---|
| package / licence | `crafter` 1.8.3 (MIT) |
| runs here today | **[V]** Seeded and deterministic; `info` has `achievements` (22), `inventory`, `semantic` (full map) and `player_pos`. 200 steps × 2 in 1.75 s |
| character | Image observations (a text wrapper is needed); a hidden tech tree; episodes up to 10k steps, so it is expensive per episode **[I]** |
| human data | 100 episodes from 5 "domain-familiar" players, CC BY 4.0, 132 MB (`archive.org/metadata/crafter_human_dataset`) **[V]** |
| verdict | Optional; low priority |

---

## 3. Coverage of the Phase II needs

Key: ✔ = has it; ◐ = partly; ✗ = no.

| need | SLB | AB | AppWorld | tau | ARC-3 | SciWorld | ALFWorld | TextWorld | MiniHack | BabyAI |
|---|---|---|---|---|---|---|---|---|---|---|
| long procedures where executable skills pay | ✗ | ✔ | ✔ | ◐ | ◐ | ✔ | ◐ | ◐ | ◐ | ✗ |
| step-level observations (learning inside a task) | ◐ (needs a model wrapper) | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| independent state checks | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| policy drift / hidden mechanisms | ✔✔ | ◐ (per task) | ✗ | ✗ | ✔ | ◐ | ✗ | can be authored | ◐ | ✗ |
| related environments for transfer | ◐ (3 domains) | ✔ (47 apps) | ✔ (unseen apps) | ◐ | ✔ (25 games) | ✔ (30 types) | ◐ (6 types) | ✔ (generated) | ✔ | ✔ |
| official evaluator | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ | ✔ |
| expert / gold traces for LLM-free tests | ✔ (GT replay) | ◐ (`simple`) | ✔ (solution code) | ✔ | ✗ (human replays) | ✔ | ✔ | ✔ | ✗ | ◐ (bot) |
| human learning data | ✗ | ✗ | ✗ | ✗ | ✔ | ✗ | ✗ | ✗ | ◐ (NLD) | ✗ |

---

## 4. Development vs RESERVED held-out (exact identifiers; nobody opens reserved material before the final evaluation)

**Rules (proposed for the lead to enforce):**
- Reserved material may be counted (files, lines) and hashed, never opened, printed or analysed.
- Runs touching it need an explicit final-evaluation flag, for example `SWM_FINAL_EVAL=1`, checked by every
  harness against the lists below.
- A deviation is logged in `LEDGER.md` and the affected items are reported separately.

### 4.1 ServeLearnBench `57aa919`

**DEVELOPMENT:** `banking_l1`, `banking_l2`, `retail_l1` (all serving and test tasks). The banking_l1 gift-card rule
and the failures listed in REPORT.md must not be tuned to.

**RESERVED:** `banking_l3`, `retail_l2`, `retail_l3`, `pitch_l1`, `pitch_l2`, `pitch_l3`.
- Deny-list of paths in the clone:
  - `dataset/data/{banking_l3,retail_l2,retail_l3,pitch_l1,pitch_l2,pitch_l3}/*`
  - `dataset/environments/{same six}/*`
  - `servelearnbench/domains/banking/l3/**`, `servelearnbench/domains/retail/l2/**`,
    `servelearnbench/domains/retail/l3/**`
  - `servelearnbench/domains/pitch/**` (shared by all pitch tiers)
  - per-rule or per-family breakdowns in `website/**` and `docs/**`. Published aggregate scores per scenario may
    be cited.
  - Calling `scenarios.get_bundle()` on these names, except in the final-evaluation runner.
- Shared retail and banking modules imported by the development tiers (`domains/retail/{data,tools,load.py,
  generate.py,config_tools.py,policy_config.py,docs.py,prompt.py}`, `domains/banking/tools.py`) stay readable. If
  one of them has tier-specific branches, read only what the development tiers execute.
- Fingerprints for enforcement **[V, `wc -l` + `sha256sum`]**:

| scenario | serving.jsonl lines / sha256[:12] | test.jsonl lines / sha256[:12] | windows.json sha256[:12] |
|---|---|---|---|
| banking_l3 | 600 / `1538766ee9ab` | 551 / `d0345cefef02` | `291d5dc11def` |
| retail_l2 | 810 / `abc33a7d6de7` | 765 / `a459df4f9f9f` | `0a27048d0548` |
| retail_l3 | 624 / `aaf446c84231` | 537 / `153e089b8606` | `5006781afec0` |
| pitch_l1 | 216 / `8ecdef46abc6` | 96 / `e8df80e2ab35` | `e899ce7cf099` |
| pitch_l2 | 324 / `802e639f27a3` | 144 / `569b384954ac` | `c6caed36a0a3` |
| pitch_l3 | 378 / `20e1188c2457` | 168 / `0bc7b06538a0` | `e63e05d6fda6` |

`dataset/fingerprints.json` sha256 prefix `d797087ae31e1d7a`. `slb verify` checks all nine scenarios.

**Phase I exposure log (record, not a reason to drop the scenario):**
- **retail_l3: hermit's host, 9 episodes**, deepseek-flash, empty template, no learner, `run_id teamI_hermit_smoke`
  (I §2.14). Six distinct task ids, all window 0:
  - serving `l3a_t0001_p_amex_ret`, `l3a_t0002_p_card_cancel`, `l3a_t0003_mxa`;
  - test `l3a_test_w0_gl_chn_0`, `l3a_test_w0_p9_up_1`, `l3a_test_w0_rfz_mt_2` (each test task run twice: with
    the MWM template and without).

  Rewards per task and two hidden/FS labels appear in `archaeology/I_hermit.md` §2.14 and
  `archaeology/raw/I/slb_tiny_results.json`. **Do not read them further.** Report final retail_l3 test scores both
  with and without these 3 test tasks.
- **pitch_l1: F1's Blind probe** on 2 W0 test tasks, `pitch_L1_w0_adapt_prod_0327_te` and
  `pitch_L1_w0_adapt_prod_0290_te`, with a non-official DeepSeek judge. Its rows,
  `/home/user/swm_ext/F1_smoke/results/pitch_l1_blind_probe_dsjudge.jsonl`, hold judge verdicts and the customer
  key: **do not open them.**
- **Task-id formats** of reserved scenarios are quoted in F1 §8 (`l3a_t0845_p_clear_val`, `l4_test_w3_agg_x_66`,
  `pitch_L2_w5_reopen_prod_0407_sv`). They leak fragments of family names. Treat them as exposed metadata; the
  harness must keep task ids opaque.
- F1 also published the per-scenario counts and leaderboard aggregates (F1 §4-5). These are aggregates only, so
  the exposure is acceptable.

### 4.2 AutomationBench v1.0.6 `4a8e106` (file `/home/user/swm_ext/P2_env_smoke/ab_reservation.json`)

The split is built by `ab_reserve2.py` from F2's `archaeology/raw/F2/automationbench_split_seed0.json` (md5
`b174290d…`) and the Phase I manifests. Tasks are keyed by `info.task_name`.
- **R_APPS** (apps no Phase I run touched; chosen as whole app families):
  helpscout, hiver, reamaze, gorgias, helpcrunch, quickbooks, monday, notion.
- **AB-HO-APPS (reserved, 90 tasks)** = every public task whose `compute_allowed_services(...)` intersects
  R_APPS. Per app: gorgias 9, helpcrunch 5, helpscout 13, hiver 11, monday 15, notion 15, quickbooks 14,
  reamaze 11. By domain: support 48, operations 24, finance 14, hr 4. Sorted-list sha256[:16] =
  `5a55c1eec4ff084b`.
- **AB-HO-ID (reserved, 79 tasks)** = F2 seed-0 `held_out` minus the 26 tasks Phase I touched, minus AB-HO-APPS.
  By domain: marketing 16, sales 13, hr 13, finance 13, operations 12, support 12. sha256[:16] =
  `4b14b2469fa686bc`. All 79 use only services that appear in development.
- **AB-DEV** = the other 431 public tasks (87 of the 100 seed-0 `learn` tasks; 13 moved to AB-HO-APPS) plus all
  200 `simple` tasks. sha256[:16] of the 431 = `d8355e244f8042ad`.

  NeoCognition's exact 100/100 protocol is therefore no longer reproducible on seed 0. Learn on 100 tasks drawn
  from AB-DEV by F2's hash order, and test on AB-HO-ID.
- **Phase I exposure (26 tasks, all now in development).**
  - `ab_pilot_swm_s0` 12 learn + 12 test, and `ab_smoke_swm` 2 + 2 (subsets of the pilot's tasks).
  - F2's `sales.multi_hop_lookup` and `finance.invoice_email_extract` (failure-analysed) and
    `simple.email_sf_contact_phone_update`.
  - The 12 pilot *test* tasks were seed-0 `held_out`. They are removed from held-out and now count as development.
- **Enforcement.**
  - The harness refuses AB-HO-* names without the final-evaluation flag.
  - Nobody opens these task functions in `automationbench/domains/*/tasks.py`. Locating them by name is fine;
    printing their bodies or assertions is not.
  - R_APPS **schema** files (`tools/api/schemas/*.jsonc`) are public API documentation and may be read. The learner
    still sees them only through `api_search`, as an agent would.

AB-HO-ID (79):
`finance.bad_debt_writeoff, finance.commission_calculation, finance.depreciation_schedule,
finance.expense_reclassification, finance.forex_gain_loss, finance.inventory_valuation,
finance.lease_payment_schedule, finance.monday_project_billing, finance.monthend_journal_entries,
finance.po_three_way_match, finance.quarterly_tax_estimate, finance.wave_tax_compliance,
finance.xero_multicurrency_payment, hr.anniversary_recognition, hr.asana_compliance_tasks,
hr.break_schedule_processing, hr.buddy_assignment, hr.candidate_pipeline_report, hr.compliance_training_enforcement,
hr.employee_directory_update, hr.exit_interview_scheduling, hr.intern_program_coordination,
hr.mandatory_meeting_scheduling, hr.org_restructure_update, hr.performance_review_cycle, hr.survey_distribution,
marketing.app_review_triage, marketing.blog_refresh_queue, marketing.campaign_retrospective,
marketing.community_engagement, marketing.content_gap_analysis, marketing.guest_post_outreach,
marketing.newsletter_sponsor_invoicing, marketing.referral_processing, marketing.social_benchmark,
marketing.social_content_calendar, marketing.social_contest, marketing.social_engagement_response,
marketing.social_roi, marketing.tam_analysis, marketing.trial_extension_processing,
marketing.webinar_cancellation_workflow, operations.cross_training_assignment, operations.facebook_roas_monitoring,
operations.fire_extinguisher_inspection_schedule, operations.insurance_cert_validation,
operations.mailchimp_campaign_tracking, operations.mailchimp_subscriber_sync, operations.mailroom_package_routing,
operations.pipefy_slack_purchase_request, operations.pipefy_vendor_onboarding, operations.temporary_worker_placement,
operations.utility_cost_allocation, operations.zoom_dr_drill, sales.calendly_multi_stakeholder_scheduling,
sales.calendly_sla_monitoring, sales.docusign_renewal_automation, sales.event_followup_outreach,
sales.gcal_deal_milestone_tracker, sales.implicit_rules, sales.linkedin_content_engagement, sales.linkedin_job_change,
sales.mark_vip_emails_read, sales.qualify_lead, sales.sheets_multi_channel_campaign_router,
sales.slack_deal_notification, sales.zoom_webinar_lead_capture, support.freshdesk_compliance_tagging,
support.freshdesk_sla_monitoring, support.freshdesk_zoho_migration, support.intercom_feature_request,
support.intercom_multi_product_routing, support.intercom_reactivation_campaign, support.intercom_sentiment_escalation,
support.intercom_usage_health_scoring, support.intercom_winback, support.zendesk_cross_org_merge,
support.zendesk_sf_case_sync, support.zoho_freshdesk_escalation`

AB-HO-APPS (90):
`finance.contract_billing, finance.intercompany_invoice, finance.payment_reconciliation,
finance.payment_terms_tracking, finance.qb_bill_payment_batch, finance.qb_customer_balance_review,
finance.qb_customer_onboard, finance.qb_estimate_conversion, finance.qb_invoice_from_orders,
finance.qb_sales_receipt_batch, finance.qb_undeposited_funds, finance.qb_void_stale_invoices,
finance.refund_processing, finance.timesheet_to_invoice, hr.monday_onboarding_pipeline, hr.monday_pip_tracking,
hr.monday_succession_planning, hr.notion_meeting_notes, operations.buffer_engagement_optimization,
operations.calendly_equipment_inspection, operations.docusign_annual_review, operations.docusign_contractor_offboard,
operations.docusign_lease_renewal, operations.drive_notion_archive, operations.drive_notion_lease_archive,
operations.inventory_enrichment, operations.invoice_shipping_trigger, operations.monday_calendar_emergency_drill,
operations.monday_email_update, operations.monday_slack_inventory, operations.notion_gmail_checklist_update,
operations.notion_slack_playbook, operations.procurement_card_reconciliation,
operations.purchase_order_three_way_match, operations.sheets_monday_maintenance_queue,
operations.space_utilization_analysis, operations.twilio_facilities_emergency, operations.twilio_production_incident,
operations.zoom_board_meeting, operations.zoom_deal_review, operations.zoom_project_kickoff,
operations.zoom_training_setup, support.freshdesk_reamaze_migration, support.gorgias_channel_consolidation,
support.gorgias_defect_tracking, support.gorgias_fraud_detection, support.gorgias_freshdesk_migration,
support.gorgias_inventory_routing, support.gorgias_loyalty_program, support.gorgias_order_lookup,
support.gorgias_quality_audit, support.gorgias_refund_processing, support.helpcrunch_engagement_scoring,
support.helpcrunch_satisfaction, support.helpcrunch_trial_nurture, support.helpcrunch_usage_alerts,
support.helpcrunch_zoho_desk_bridge, support.helpscout_auto_categorization, support.helpscout_cross_team_handoff,
support.helpscout_customer_effort, support.helpscout_customer_merge, support.helpscout_daily_digest,
support.helpscout_health_sync, support.helpscout_hubspot_deal_alerts, support.helpscout_jira_bugs,
support.helpscout_kb_feedback, support.helpscout_knowledge_gap_analysis, support.helpscout_reamaze_migration,
support.helpscout_response_audit, support.helpscout_weekly_report, support.hiver_coaching_pipeline,
support.hiver_cross_team_handoff, support.hiver_csat_analysis, support.hiver_escalation_patterns,
support.hiver_inbox_report, support.hiver_mailbox_audit, support.hiver_quality_coaching, support.hiver_response_sla,
support.hiver_slack_digest, support.hiver_team_performance, support.hiver_workload_forecast,
support.reamaze_campaign_tracking, support.reamaze_cross_platform_dedup, support.reamaze_feedback_sentiment,
support.reamaze_intercom_migration, support.reamaze_intercom_sync, support.reamaze_knowledge_routing,
support.reamaze_lifecycle_tagging, support.reamaze_multi_channel_dedup, support.reamaze_multilanguage`

### 4.3 AppWorld (data v0.1.0)

| set | ids | notes |
|---|---|---|
| **DEVELOPMENT** | `load_task_ids("train")` (90), `load_task_ids("dev")` (57) | Touched in Phase I: all 90 train (EarlyExperience replay, C §3.9) and dev `50e1ac9_1` (F2; also my smoke) |
| **RESERVED** | `load_task_ids("test_normal")` minus scenario `3d9a636` = **165**; `load_task_ids("test_challenge")` = **417** | Do not load ground truth (`load_ground_truth=True`) or task text for these. Splits are read only to count |
| exposed | `3d9a636_1` (F2 smoke run, Phase I) → exclude the whole scenario: `3d9a636_1`, `3d9a636_2`, `3d9a636_3` | [V, `aw_touched.py`: experiment outputs contain test_normal only `3d9a636_1`, test_challenge none] |

### 4.4 ARC-AGI-3 (25 public games; split by `sha256("swm-p2-arc|"+game_prefix)`)

| set | games |
|---|---|
| **DEVELOPMENT (10)** | `su15-1944f8ab, cn04-2fe56bfb, sb26-7fbdac44, sp80-589a99af, m0r0-492f87ba, sk48-d8078629, dc22-fdcac232, lp85-305b61c3, g50t-5849a774, r11l-495a7899` |
| **RESERVED (15)** | `lf52-271a04aa, ka59-38d34dbb, tr87-cd924810, wa30-ee6fef47, ft09-0d8bbf25, bp35-0a0ad940, cd82-fb555c5d, re86-8af5384d, ar25-0c556536, s5i5-18d95033, vc33-5430563c, tn36-ef4dde99, sc25-635fd71a, tu93-0768757b, ls20-9607627b` |

Exposure from this report:
- a 60-action scripted smoke on all 25 games (frames hashed, never viewed);
- `available_actions`, `win_levels` and the human `baseline_actions` printed for all 25.

Rules:
- Nobody reads the game source (`environment_files/<game>/<ver>/<game>.py`) of any game, because it contains the
  rules.
- Nobody studies the **human replays** of reserved games before the final evaluation, because they reveal
  solutions.
- The ARC Prize semi-private and private sets are not available to us.

### 4.5 Procedural worlds

| env | DEVELOPMENT | RESERVED |
|---|---|---|
| ScienceWorld 1.2.3 | train and dev variations of the other 23 task types | **All variations** of `inclined-plane-determine-angle`, `inclined-plane-friction-named-surfaces`, `inclined-plane-friction-unnamed-surfaces`, `mendelian-genetics-known-plant`, `mendelian-genetics-unknown-plant`, `measure-melting-point-unknown-substance`, `test-conductivity-of-unknown-substances`; plus the official **test** variations of all 30 types. (Exposure: I printed gold-path lengths for all 30 types) |
| ALFWorld 0.4.2 | `json_2.1.1/train` (2,435 dirs); `valid_seen` (242) as development evaluation | `json_2.1.1/valid_unseen` (85 dirs, "eval_out_of_distribution") |
| MiniHack 1.0.2 | every other `MiniHack-*` id | `MiniHack-Quest-{Easy,Medium,Hard}-v0`; `MiniHack-River{,-Lava,-Monster,-MonsterLava,-Narrow}-v0`; every `MiniHack-LavaCross-*` id (12; the MiniGrid-port `LavaCrossingS*` ids stay in development) |
| BabyAI (minigrid 3.3.0) | every other `BabyAI-*` id | `BabyAI-BossLevel-v0`, `BabyAI-BossLevelNoUnlock-v0`, `BabyAI-MiniBossLevel-v0`, `BabyAI-SynthSeq-v0` |
| TextWorld 1.8.0 | games generated with seed < 900000 | games generated with seed 900000-900999 (any generator) |
| tau-bench | retail train / dev / test (all development, §2.4) | optional: airline test (50) |
| Crafter | seeds < 900000 | seeds 900000-900099 |

---

## 5. Learning-curve protocol and cost

**Protocol LC-k (proposed).** One run is one seeded order of experiences.
- After k ∈ {0, 1, 2, 3, 5, 10, 20, 50, 100} learning episodes the memory is frozen (snapshot) and a fixed test
  panel of n_test tasks is run, with no feedback.
- Each run also yields the free **prequential** curve: the score of each learning episode, recorded before it
  updates memory.
- Report AULC (area under the learning curve), jumpstart (k=0), k-to-threshold, the k=100 score, cost per success
  at each k, and the learner's own cost.
- Checkpoint 0 is run separately in each seed, to measure no-learning variance (the gap found in the AB pilot,
  REPORT §4.7).

**SLB note.**
- W0 sizes are banking_l1 84, banking_l2 100, banking_l3 100, retail_l1 79, retail_l2 99, retail_l3 78. So on
  retail_l1 and retail_l3, k = 100 crosses a policy change.
- Use W0 test tasks for k ≤ W0 size, then continue the official stream, which tests drift and revision.

**Cost model.**
- cost = arms × seeds × [(100 + 9·n_test)·c_act + 100·c_learn].
- Off-peak `llm.py` prices; peak ×2.
- "Full" = 2 arms (SWM, notes) × 3 seeds × n_test 20 = 1,680 episodes.
- "Lite" = 1 arm × 2 seeds × n_test 10 = 380 episodes.

| environment | c_act per episode | basis | full | lite |
|---|---:|---|---:|---:|
| SLB banking_l1 / l2 (dev) | $0.0011 | measured (F1; REPORT) | $2.15 | $0.52 |
| SLB retail_l1 (dev) | $0.0015 | measured acting; learner inferred | $2.88 | $0.69 |
| SLB banking_l3 (reserved) | $0.0013 | inferred from l2 | $2.48 | $0.59 |
| SLB retail_l2 / l3 (reserved) | $0.0025 | inferred (F1: 1.5-2× retail_l1) | $4.68 | $1.11 |
| AutomationBench | $0.035 | measured (F2, pilot) | $64.80 | $15.30 |
| AppWorld | $0.030 | inferred, ±2× | $56.40 | $13.40 |
| tau-bench retail (with user simulator) | $0.012 | inferred | $21.96 | $5.16 |
| ALFWorld | $0.012 | inferred, about 30 steps | $21.96 | $5.16 |
| ScienceWorld | $0.040 | inferred, about 70 steps | $69.00 | $15.80 |
| TextWorld cooking | $0.008 | inferred, about 20 steps | $15.24 | $3.64 |
| MiniHack (small) | $0.020 | inferred, about 50 steps | $35.40 | $8.20 |
| BabyAI | $0.004 | inferred, about 15 steps | $7.92 | $1.92 |
| ARC-AGI-3 | per action $0.0005-0.001 | inferred | see §8 | see §8 |

---

## 6. Human learning data

**Plain statement.** No public human *learning-curve* data exists for any of the tool-use environments (SLB, AB,
AppWorld, tau-bench, OSWorld, WebArena, Mind2Web).
- Their human figures are single-attempt success rates or times, or there are none.
- The nearest human onboarding data:
  - ApprenticeBench's best human tester: figure data only;
  - Brynjolfsson et al.'s customer-support agents: proprietary, aggregate.

  Neither allows a matched agent comparison.

| source | environment | what was measured | conditions | raw data / licence | matched agent comparison? |
|---|---|---|---|---|---|
| **ARC-AGI-3 human dataset** (ARC Prize, 2026; arXiv 2603.24621) | **ARC-AGI-3, the same 25 public games we run** | Levels completed and actions per level; solvability. The per-level baseline is the "upper median" first-time player | 458 participants in a controlled study (in person, San Francisco, 90-min sessions, about $130 plus $5 per solved game); first run, one attempt per game; same instructions and action set as the AI **[C]** | **342 step-by-step replays** of the 25 public games (link `dub.link/vfwCqvb`, rate-limited, HTTP 429, so not downloaded). Licence not stated. Per-level `baseline_actions` are in each game's `metadata.json` locally **[V]** | **Yes, directly.** The same observation and action space. Learning inside a game = actions per level against level index. Across games: first-run humans bring lifetime priors, so compare them with an *experienced* agent arm |
| Tsividis et al. 2017, "Human learning in Atari" (AAAI SSS) | Atari: Frostbite (n=71), Venture (18), Amidar (19), Star Gunner (19) | Score against play time (each point a human × time × score), compared with DDQN after 10, 25 and 200 M frames (46-920 h of play) | Novices, normal instructions; Frostbite manipulations (instructions, observation) **[C]** | Raw data not found publicly | Possible only with ALE and pixel play; costly; not text |
| Tsividis et al. 2021 (arXiv 2107.12544), EMPA | 90 VGDL games (27 core + variants), 4-6 levels each | Cumulative levels won against agent steps; efficiency κ | 300 MTurk participants, 6 games each, 20 per game; only "figure out how each game works"; colour-only rendering **[C]** | Promised at `github.com/tsividis/Theory-based-RL`; the repo now holds EMPA code only (MIT), **no human data [C, fetched]** | Feasible if the authors share the data; the VGDL games are playable online |
| NLD-NAO (Hambro et al., NeurIPS 2022) | Full NetHack (NLE runs here **[V]**) | 1.5 M human games, 2009-2020, xlogfile metadata (score, turns, death, date), pseudonymised players → per-player curves over many games | Self-selected online players **[C]** | Public download; NetHack GPL (from fork docs; verify) | Shape only. Full NetHack is far beyond current LLM agents, and the cost is high |
| Crafter human dataset (Hafner 2021) | Crafter (runs here **[V]**) | 100 episodes, score 50.5 ± 6.8% | 5 "domain-familiar" players: not novices | archive.org, **CC BY 4.0**, 132 MB **[V metadata]** | Weak: expert play, not a learning curve |
| H-ARC (LeGris et al., Sci Data 2025) | ARC-AGI-1 (static puzzles) | Up to 3 attempts per task with feedback; 15,744 attempts with action traces | 1,729 participants, 800 tasks **[C]** | Public (`arc-visualizations.github.io`) | Analogue for in-task trial and error with binary feedback; not interactive |
| Allen, Smith, Tenenbaum 2020 (PNAS), Virtual Tools | 2D physics puzzles | Solution rate against attempt number | Novices, 30 levels **[C]** | Project page `k-r-allen.github.io/tool-games`; data availability not confirmed | Analogue only |
| WCST / reversal and category learning (SHJ 1961; Nosofsky et al. 1994) | Card sorting with hidden rules and unannounced switches | Trials to criterion, perseverative errors | Binary feedback only | Norms published; no open trial-level WCST dataset confirmed in one search | **The closest structural analogue of SLB** (hidden rule, binary feedback, silent drift). A text WCST would cost about $0.0002 per trial, but it measures abstract rule learning, not tool use |
| Brynjolfsson, Li, Raymond (QJE 2025) | Customer-support chat (real firm) | Resolutions per hour against tenure; AI-assisted 2-month agents ≈ unassisted 6-month agents | 5,172-5,179 agents **[C]** | Proprietary | No |
| ApprenticeBench "best human tester" (NeoCognition blog) | Odoo accounts payable (unreleased) | Learning cost per task by month 7.68 → 8.76 → 7.21; success ≈ 0.51 | One tester **[C]** | Figure data only | No |
| WebArena / OSWorld / OSWorld 2.0 | Web / desktop | Success 78.24% / 72.36%; median about 1.6 h per task (OSWorld 2.0) | **Single attempt**, annotators | Paper numbers | Not learning curves |
| SLB, AB, AppWorld, tau-bench | — | **No human baseline at all** (SLB paper text: 0 hits for "human" **[V]**; READMEs **[V]**) | — | — | — |

---

## 7. Transfer test design

**Question.** Does an agent E that has learned across many environments learn an unfamiliar environment T faster
than an identical agent N without that experience?

**Design.**
- E and N run the same code, model and prompts. E starts T with the memory accumulated on its source sequence S;
  N starts T empty.
- Both then run LC-k on T (§5).
- Primary metric: AULC on T over k ∈ {0..100}. Secondary: jumpstart at k=0, k to threshold, the k=100 score, and
  cost per success.
- **Controls:**
  1. **Sham experience:** E′ carries an equally large memory built from shuffled or unrelated experience. This
     separates transfer from prompt-length effects.
  2. **Domain-stripped:** E keeps only domain-general knowledge and skills; environment-specific rules and map
     entries are removed. This tests *what* transfers.
  3. **Negative transfer:** score E on T with the source memory forced active, and re-test S after T (retention).
- Paired by seed and experience order; at least 3 seeds; T always comes from the reserved lists.

| # | source sequence S (development) | target T (reserved) | what transfers | runs now? | cost (lite / full) |
|---|---|---|---|---|---|
| T1 near, drift | SLB banking_l1 → banking_l2 → retail_l1 | **banking_l3** (numeric drift), **retail_l2 / retail_l3** (categorical drift) | Hypothesis-testing strategy, drift detection, tool map | yes | ≈ $0.6-1.1 / $2.5-4.7 per target |
| T2 unfamiliar apps | AB-DEV (431 public tasks, including the sibling helpdesk apps freshdesk / zendesk / intercom / zoho_desk, xero / wave, asana / trello / jira) | **AB-HO-APPS** (helpscout, hiver, reamaze, gorgias, helpcrunch, quickbooks, monday, notion) | API-map induction, endpoint discovery, cross-app skills | yes | ≈ $15 / $65 |
| T3 unseen apps, long procedures | AppWorld train + dev (5 apps) | **AppWorld test_challenge** (needs unseen apps) | Executable skills and their adaptation | yes | ≈ $13 / $56 |
| T4 cross-benchmark API | AB-DEV + AppWorld train/dev | AppWorld test_normal (or the reverse, with AB-HO-ID) | General API-agent skills (pagination, auth, search, verify) | yes | ≈ $15-30 |
| T5 mechanism discovery (with humans) | 10 development ARC-AGI-3 games | **15 reserved ARC-AGI-3 games**; compare with the 342 human first-run replays | Exploration and hypothesis-testing skills; predictive model | yes (offline) | §8 |
| T6 skill composition | ScienceWorld matter and measurement types (boil, melt, freeze, change-state, use-thermometer); ALFWorld heat / cool / clean; MiniHack Room / KeyRoom / skill tasks | ScienceWorld `measure-melting-point-unknown-substance`, `test-conductivity-of-unknown-substances`; ALFWorld valid_unseen; MiniHack Quest / River / LavaCross | Executable skills composed into new procedures | yes | ≈ $5-16 per target, lite |
| T7 many-to-one | BabyAI + MiniHack + TextWorld + ALFWorld + ScienceWorld development families | A held-out family from T6 | Domain-general "learning to learn" | yes | ≈ $20-40 |

Notes:
- T1 is the only transfer test that fits the current budget. It is a *near* transfer: same tools within a domain,
  and retail was learned in development.
- T2 and T3 are the cleanest "unfamiliar environment" tests on tool use.
- T5 is the only one with a human reference.
- A transfer claim needs T to be untouched (§4 log).

---

## 8. Recommended evaluation matrix

| tier | environment | development (engineering, functional tests) | reserved final evaluation | SWM components exercised | est. cost (off-peak) |
|---|---|---|---|---|---|
| A (core) | **SLB** | banking_l1 / l2, retail_l1; LLM-free GT-replay tests; free prequential curves from Phase I rows; lite LC-k ≈ $0.5 each | banking_l3, retail_l2, retail_l3 (official full stream, 3 seeds × SWM / notes, plus Blind and Oracle); pitch only with an agreed judge | knowledge, revision under drift, agenda, compression | final ≈ $9 (banking_l3) + $31 (retail_l2) + $22 (retail_l3) ≈ **$62**; LC-k panels +$2-5 per scenario |
| A (core) | **AutomationBench** | AB-DEV; `simple` for LLM-free skill and map tests | AB-HO-ID (in-distribution; learn on 100 from AB-DEV, test frozen at k=0 / 100) and AB-HO-APPS (T2) | map, executable skills, learning inside a task | ≈ $35 per held-out set (2 arms × 2 seeds + baseline); LC-k full $65 |
| A (core) | **AppWorld** | train + dev; LLM-free tests from ground-truth solution code (outputs stay outside the repo) | test_normal (165), test_challenge (417; sample 100, stratified by scenario) | long procedures, skill composition, unseen-app transfer | ≈ $30-60 |
| B (human comparison) | **ARC-AGI-3** | 10 development games | 15 reserved games, matched to human replays | predictive model, exploration, learning inside a task | ≈ $0.1-0.2 per failing game attempt; ≈ $1-2 per full playthrough. 15 games × 2 arms × 2 seeds ≈ **$6-60** |
| C (cheap, procedural) | ScienceWorld, ALFWorld, MiniHack, BabyAI, TextWorld | Development families; gold and expert traces → LLM-free tests of map induction, skill admission by replay and state-checked predictions | §4.5 reserved families (T6, T7) | skills, composition, predictive checks | lite ≈ $2-16 per environment |
| optional | tau-bench retail | Development only (two usage rules, §2.4) | airline test (50) if a dialogue target is wanted | — | ≈ $5 |

All costs in this matrix are [I]: bottom-up from measured per-episode costs (SLB, AB) or from step-count
estimates (everything else), ±2×.

**Within the current ≈ $1.6:**
1. All LLM-free functional tests on Tier A and C development material.
2. Free prequential curves from Phase I rows (banking_l1, banking_l2).
3. One lite LC-k on banking_l1 or banking_l2 (≈ $0.5).

The final matrix needs ≈ $150-250 off-peak: Tier A + B with 2-3 seeds. That is a budget decision for the lead.

---

## 9. Could not run, and why

- OSWorld-V2, WebArena / SkillWeaver, ACuRL: no KVM, no Docker daemon, 15-400 GB of images. I did not start
  `dockerd`. Whether a Docker daemon works here remains untested.
- ApprenticeBench: unreleased.
- Pitch scenarios: need an LLM judge; reserved anyway.
- ARC-AGI-3 human replays: the download link returned HTTP 429 (rate limited); not downloaded, licence unknown.
- Tsividis VGDL human data: not released.
- NLD-NAO: not downloaded (large); licence verified only from fork documentation.
- No LLM episodes were run. Every per-episode cost marked [I] is an estimate (±2×), not a measurement.
- AppWorld test-challenge app requirements were not inspected (reserved). The unseen-app claim rests on train/dev
  counts [V] plus the paper [C].
