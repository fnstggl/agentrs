# Crucible 5.0: status, recovery and gap to the superlearner goal

Audit date: 2026-12-06. Read-only: nothing in `/workspace/agentrs` or on GitHub was modified, merged, fetched or pushed.
All trial merges, test runs and code execution happened in a disposable clone under the session scratchpad.
Companion file: `requirements_status.csv` (one row per acceptance requirement, with class, evidence and caveat).

---

## 0. Bottom line

1. **Pushed, not integrated.** Every Crucible 5.0 commit that ever existed is on GitHub (`fnstggl/agentrs`), but it is split across 17 refs:
   * the integration branch `feat/crucible-5-complete`;
   * 16 unmerged wave-3b branches `c5c/w3b-*`, which hold **965 commits that never reached the integration branch**.

   Development stopped at **2026-11-27 10:22:51 UTC** (`8d7cd2f7d`, `c5c/w3b-rapid`), mid-way through the wave-3b "implement → verify → repair" cycle, after repeated usage-limit stops. No commit on any branch touches `crucible/` after that.
2. **The latest code is recoverable; the latest results mostly are not.**
   * A trial merge of all 16 branches (disposable clone) succeeds with conflicts in **6 code files** plus append-only docs.
   * Lost unless the original machine still exists: the raw outputs of every gate run, about 25 queued/running gate jobs, local-only datasets, the sealed-evaluation salt, backup bundles, and 5 scratch-only commits.

   The original machine was container `094d97c94886`. This instance's key cannot list other Vast instances.
3. **Officially, 0 of 354 requirements are verified.** The project's own checker reports `IN_PROGRESS` on every branch; no official evidence run was ever made. The workstreams' own unofficial gate runs give:

   | Result | Requirements |
   |---|---|
   | Passed at their branch tip | 101 |
   | Passed only at an older commit, not rechecked after later code changes | 165 |
   | Partial | 9 |
   | Failed | 60 |
   | Never run, or result never recorded | 19 |

   No gate has ever run on a tree containing all the work.
4. **Against the superlearner goal, Crucible 5.0 is a large, carefully instrumented simulation of a digital economy and internet, but it is not open-ended.**
   * Its worlds are finite, authored menus: 28 numeric primitives, 97 families (most picking among 47 hand-written scenarios), 9 law templates, 15 scaffolded domains, 11 civilization profiles and 6 demand formats.
   * Affordances are fixed when a world is generated. Value is judged by hand-written verifiers.
   * There is no physical or spatial substrate.
   * **No recorded result shows any learner, from scratch or pretrained, acquiring nontrivial knowledge**: language models are always frozen, and the neural learners fail or tie scripted baselines.
   * The reusable foundations are real: the event-sourced persistent kernel with exact snapshot and resume, sandboxed code execution, the science module's open hypothesis language with replication tests, the observation-only interface, and rigorous statistics and anti-forgery tooling.

---

## 1. Where Crucible 5.0 lives (GitHub audit)

Repository `https://github.com/fnstggl/agentrs`. Code: `crucible/src/crucible/`, tests `crucible/tests/` (incl. `crucible/tests/v5/`
gate tests), docs `crucible/docs/v5/`.

**Method.**
* `git ls-remote` against GitHub matched all 105 local remote-tracking heads exactly, so no fetch was needed.
* Tags match except one local-only CAM checkpoint tag.
* The GitHub API shows a single PR (`fnstggl/agentrs#1`, Nov 10, unrelated). No Crucible 5 work went through PRs.
* No tag refers to Crucible 5.

### Branch map

| Ref | Tip | Date (UTC) | Status |
|---|---|---|---|
| `feat/crucible-4` = default `claude/pensive-hypatia-g1de1b` | `c07098b87` | 11-24 07:48 | Crucible 4.0 base |
| `feat/crucible-5-openworld` | `a881d1862` | 11-26 09:00 | first attempt; immutable reference; fully contained in `-complete` |
| `recovery/c5-*` (15) | various | 11-25/26 | usage-limit recovery commits; all fully merged |
| `c5c/w1-*`, `c5c/w2-*`, `c5c/w3-*` | various | 11-26 | waves 1, 2a, 3a; all fully merged |
| **`feat/crucible-5-complete`** | **`629584a2281cc134efadd4b6b353413d45385758`** | **11-27 07:04:41** | integration branch; 527 commits over 4.0; last merges `c5c/w3b-perf`, `c5c/w3b-domfw` |
| `c5c/w3b-perf`, `c5c/w3b-domfw` | `e35b31c99`, `6401e25e1` | 11-27 02:17 / 04:10 | merged |
| **16 unmerged `c5c/w3b-*`** | see below | 11-27 08:04–10:22 | **965 unique commits not on integration** |
| `feat/cam-*`, `backup/wave3/*`, `ws2/*`, `backup/cam-*` | | 11-24 → 12-06 | CAM work, not Crucible 5 (details below) |

The CAM refs fork from `db7081014` (11-26 08:49) and carry that mid-Crucible-5 snapshot of `crucible/` unchanged (0 files differ). They are not a source of newer Crucible 5 code.

### Unmerged wave-3b branches (latest work)

| Branch | Tip | Last commit (UTC) | Unmerged non-merge commits | Workstream |
|---|---|---|---|---|
| `c5c/w3b-rapid` | `8d7cd2f7d363` | 11-27 10:22:51 | 100 | H Tier 1 rapid families |
| `c5c/w3b-dom1` | `838f9cc83e16` | 10:22:00 | 37 | I-1 domains 9.1–9.5 |
| `c5c/w3b-sem` | `5e8a78443fc6` | 10:21:19 | 82 | D semantic/multimodal |
| `c5c/w3b-obs` | `aef4bddead76` | 10:19:05 | 244 (merged dom1-3 at 09:01) | L learner interface, observation-only |
| `c5c/w3b-selfplay` | `8bf9a3cb7da8` | 10:05:45 | 45 | K self-play |
| `c5c/w3b-soc` | `fdd710d81477` | 10:02:50 | 70 | C social internet |
| `c5c/w3b-pop` | `d9c50424a365` | 09:53:20 | 61 | B population |
| `c5c/w3b-dom3` | `3b4cf133c8a0` | 09:44:15 | 42 | I-3 domains 9.11–9.15 |
| `c5c/w3b-civ` | `dbc9db4ffa3b` | 09:24:38 | 62 | J civilizations |
| `c5c/w3b-kcal` | `5ad942cbd8a2` | 09:07:41 | 47 | A substrate + E calibration |
| `c5c/w3b-qa` | `275a7d8933e9` | 08:52:52 | 63 | P QA/acceptance |
| `c5c/w3b-dom2` | `c51f9890207e` | 08:32:46 | 48 (contained in obs) | I-2 domains 9.6–9.10 |
| `c5c/w3b-research` | `af18147b5c4c` | 08:30:12 | 94 | N research/curriculum |
| `c5c/w3b-sec` | `52b2e78f5c09` | 08:28:46 | 52 | O security |
| `c5c/w3b-econ2` | `f1fc9ec9b06e` | 08:24:43 | 37 | G innovation/software |
| `c5c/w3b-econ1` | `7078b8c7fe0d` | 08:04:26 | 46 | F commerce/institutions |

* **Only `dom2` is contained in another branch** (`obs`); the other 15 tips are leaves.
* **Some branches did not pull the final integration merges:** econ1, econ2, research, dom2, kcal, civ, selfplay and rapid are 67–86 commits behind the integration branch.

**Code size (Python, `crucible/`).**

| Tree | Source files | Source bytes | Test files |
|---|---|---|---|
| Crucible 4.0 | 200 | 4.17 MB | 55 |
| Integration branch | 559 | 10.85 MB | 228 |
| Integration + all wave-3b branches | 633 | 13.92 MB | 334 |

The wave-3b branches carry, for example:
* `domains/`: 8.4k → 25.6k lines (all 15 Tier 2 domains exist only on dom1–3/obs);
* `multiagent/`: 5 → 4.3k lines (selfplay only);
* `civ/`: 4.2k → 7.2k lines;
* `innovation/`: 4.8k → 8.7k lines.

---

## 2. Local and remote recovery audit

### This instance (container `b4da2dd42aed`, created 2026-11-30 07:00 UTC)
* `/workspace/agentrs` was cloned 11-30 07:30. Its reflog shows no Crucible 5 activity, and no Crucible 5 work was ever done here.
* All 20 worktrees (`/workspace/agentrs-wt-*`, `agentrs-cache/wt_base`, `agentrs-logsync`) have **no uncommitted or untracked `crucible/` changes**, and there are no stashes.
* The `crucible/` copies in the CAM worktrees and in `/workspace/cam-reuse/wt` are the `db7081014` snapshot.
* Local Claude transcripts here only list C5 branches (CAM sessions); no Crucible 5 development session is visible from this host.

### Original development machine (container `094d97c94886`) — not reachable from here
**Evidence that it was a different machine:**
* Hostname in the committed JUnit evidence: `crucible/docs/v5/evidence/gate_A/*.xml`.
* Its session scratchpad was `/tmp/claude-0/-root/8e151463-101a-4f91-9360-1d4fa593f479/`.
* `BLOCKERS.md` R-1/R-3 describe one shared GPU and an 11.5-CPU quota on a 300 GB overlay. This instance has 4×RTX 3090 and 112 cores.

**Access checks:** `vastai show instances` is refused with the container key ("lacks api.instances_v1"), and there are no SSH keys or known hosts. **Check the Vast console for an instance running or stopped since Nov 25.** A *stopped* instance keeps its disk; a destroyed or recycled one does not.

What existed only there (from `crucible/docs/v5/ARTIFACTS.json`, workstream reports and commit messages; none of these paths exist here):

| Lost or unreachable item | Where | Recoverable otherwise? |
|---|---|---|
| Raw outputs of every gate/slot job (logs, evidence JSON): `/tmp/crucible-slots/`, `/tmp/crucible-v5-unofficial-evidence/`, `<scratch>/w3b-*/…` | original machine | **No.** Only the summaries copied into `docs/v5/workstreams/*.json` and commit messages survive. |
| ~25 queued or running gate jobs at the stop (listed per workstream below) | original machine | No; must be re-run |
| Gate P long-run directories `/workspace/data/crucible/runs-c5/civ/…` (30–365-day civ runs) | original machine | No; re-run |
| `online_retail_ii` pseudonymised dataset + pseudonym key (50 MB); semantic benchmark data (84 MB); GH Archive pseudonym salt | `/workspace/data/crucible` | No (local-only); re-derive |
| KuaiRand-Pure, MIND-small mirror, Criteo uplift, GH Archive window (~1.9 GB) | `/workspace/data/crucible` | Yes: public sources pinned in `ARTIFACTS.json` |
| Sealed evaluation store: salt, registry, access log, `ow-final` tasks | `/root/.crucible` | **No.** The Crucible 4.0 sealed test set cannot be regenerated identically; a new salt means new sealed sets. |
| Backup bundles `agentrs-all-branches-2026-11-21/22/23`, `crucible-3.0-11e5613`, `crucible-pre5-20261125` | `/workspace/backups` | Content predates or is on GitHub; low loss |
| `crucible5-artifacts-20261126` (74.5 MB, agent transcripts) | `/workspace/backups` | No |
| Scratch-only commits: `edf7abc0` (the "integration mirror" where A measured SP-2.1/SP-2.3), `0d94b41b`, `fd972ab` (sec check merges), `d6e49a29`, `6706518` (snapshots) | original clone | No (verified absent from every ref) |
| Scratch-only scripts (probe tools, job scripts): e.g. `w3b-rapid/r3/{predprobe,admchunk,riskprobe,pe_det,c810}.py`, L's `gate_job.sh`, B's `leads_smoke.py`, `w1-kernel/measure_store.py` | original scratchpad | No |
| Uncommitted worktree changes at the final stop | original worktrees | Unknown. Tips end with agents recording "queued slot jobs and where their results land", which suggests code was committed. |

Already lost on the original machine before the stop: workstream M's 30-day benchmark suite was stopped early, and its final reports and stores were deleted (`docs/v5/workstreams/M.json`, `requirements.V.1`; `docs/v5/performance/MEASUREMENTS.md` §8).

**Queued or running jobs whose results were never committed** (each needs a re-run):
* **A/E:** gates SP-2.1 + substrate modes, SP-2.3b, SP-5.0, SP-5.5b (with an uncommitted civ feed-config patch), SP-2.3+SP-5.x+F, and the 365-day store-growth run.
* **M:** the bench5 civ standard ×3 seeds ×30 days rerun; gates SP-1.2, SP-13.3, SP-13.7/7b; the full `test_scale.py`.
* **P:** Gate A.5 (running since 08:33); Gate SP-21.
* **B:** SP-3.2 class-4 GPU trial; SP-4.1 rerun.
* **C:** re-verify Gate C + D.3 + SP-4.6b; SP-4.8b + civ check; social unit tests.
* **D:** H.7 rerun after evaluator fix `1afcdb73`; SP-3.3c; SP-13.4/13.5.
* **F:** the gates2/emp5/sp23 lanes.
* **G:** invention civ lane 3.
* **H:** "rapid repair r1".
* **I-1:** framework/3 check + gate for all five of its domains.
* **I-2:** gates 9.6/9.7/9.8/9.10; tier-3 alive + civ strict.
* **I-3:** tier-3 composition ×5.
* **J:** civ lane 4.
* **K:** lanes 3 and 4 (SP-12.x).
* **L:** OO.5, fast R gates, OO.14.
* **N:** T.5 / A / A_T4 / B / C runs.
* **O:** repair-pass gates.

### Can the complete latest version be recovered?
**Code: yes.** A trial merge (disposable clone; integration branch, then kcal, sec, qa, pop, soc, sem, econ1, econ2, rapid, obs, dom1, dom3, civ, selfplay, research) gave:
* clean: `dom1`, `dom3`;
* conflicts in code: `sandbox/metering.py`, `sandbox/runner.py` (sec, qa), `tests/test_v5_substrate_facts.py` (soc, econ1), `economy/work.py` (econ2), `services/contracts.py` (obs);
* every other conflict is in the append-only `DECISION_LOG.md`, `DEFECTS.md` and `FIDELITY_REGISTER.md`.

Several workstream reports also list pending cross-branch patches in their `integration_notes`; for example, B lists three other owners' tests that fail with its branch.

**Results: no.** Every gate number after Nov 26 is a self-reported summary whose raw output is gone. 165 requirements last passed at an older commit, so a full re-run on the merged tree is required either way.

**Most complete recoverable version** = `629584a22` + the 15 leaf tips above (dom2 arrives via obs). In the disposable clone that combination is commit `bb6125c7`, which does not exist in your repo.

---

## 3. The original specification (recovered)

* `crucible/docs/v5/MASTER_SPEC.md` (3,256 lines, SHA-256 anchored in `acceptance/v5/requirements.py`). Parts:
  * 0–1: recovery; multi-agent orchestration.
  * 2: world architecture (Modes A/B/C, shared substrate).
  * 3: four-class population.
  * 4: social internet.
  * 5: empirical calibration.
  * 6: open-ended economy and invention.
  * 7: procedural causal mechanisms.
  * 8: Tier 1 rapid scientific environments (60+ families).
  * 9: 15 Tier 2 digital domains.
  * 10: Tier 3 integrated civilizations.
  * 11: universal experience interface and observation-only learning.
  * 12: civilization-wide self-play.
  * 13: efficiency (10M audiences).
  * 14: curriculum.
  * 15: six levels of generalization, statistics, controls.
  * 16: security.
  * 17: 24 executable gates A–X.
  * 18: completion table.
  * 19–21: execution strategy, deliverables, hard completion condition.

  Mission targets include $100k ARR, 10M-viewer videos, communities of hundreds of thousands, invention, and transfer to unfamiliar civilizations.
* `MASTER_SPEC_CLARIFICATIONS.md`:
  1. Crucible is independent of CAM.
  2. Observation-only is the universal default (reward 0.0).
  3. Recovery and critical-audit preamble (full text in `RECOVERY_PREAMBLE.md`).
* Executable manifest `docs/v5/ACCEPTANCE_MANIFEST.json`: **354 requirements**. It started at 241 and grew to 253, then 354 through decisions D-22..D-24. Gates A–X, plus OO (Clarification 2), RP (recovery) and 141 SP-* items tied to spec parts.
* Plans and records:
  * `WORKSTREAMS.md` (16 workstreams A–P with owned paths);
  * `ARCHITECTURE.md`, `INTERFACE_CONTRACTS.md`, `ONE_WORLD_CONTRACTS.md`;
  * `DECISION_LOG.md` (D-1..D-80+);
  * `PROGRESS.md` / `PROGRESS.json` (milestones M0–M6 plus 40 interrupted-workstream records);
  * `FIDELITY_REGISTER.md`, `DEFECTS.md`;
  * `audit/` (15 recovery audits with skeptic reviews).

---

## 4. Implementation status against the specification

### 4.1 Official status
`PYTHONPATH=src python -m crucible.acceptance.v5 report` on `629584a22`: **354 requirements, 0 verified, project status IN_PROGRESS.** No `docs/v5/evidence/<gate>/<id>.json` official record exists on any branch.

The checker's split of 142 IN_PROGRESS and 212 NOT_STARTED is bookkeeping, not evidence of absence. NOT_STARTED only means the manifest entry lists no implementation files, because `merge-workstreams` was never run (`checker.py:620-636`).

`docs/v5/FINAL_REPORT.md` is generated by that checker (at `02ff9acf`) and says the same thing.

### 4.2 Unofficial status (workstream self-reports, classified one by one)
Each requirement's latest `status_claim` in `docs/v5/workstreams/<WS>.json` (taken from the branch that owns it) was read against its criteria and the cited commits. Cited commits were checked against the branch tips, and cited files were checked for existence.

Class definitions:
* **AT_TIP**: passed at or effectively at the branch tip.
* **EARLIER**: passed at an older commit, with later code changes not rechecked.
* **PARTIAL**: some criteria, seeds or arms pass and others don't.
* **FAILED**: the gate ran and did not pass.
* **NOT_RUN**: the gate was never run, or its result was never recorded.

All runs are unofficial and on each workstream's own branch.

| Gate | Area | n | AT_TIP | EARLIER | PARTIAL | FAILED | NOT_RUN |
|---|---|---|---|---|---|---|---|
| A | Baseline preservation | 5 | 0 | 3 | 1 | 1 | 0 |
| B | Autonomous browsing | 6 | 0 | 6 | 0 | 0 | 0 |
| C | Social ecosystem | 7 | 0 | 6 | 0 | 1 | 0 |
| D | Recommendation | 5 | 0 | 4 | 0 | 1 | 0 |
| E | Multimodal content | 6 | 3 | 3 | 0 | 0 | 0 |
| F | Empirical grounding | 9 | 0 | 9 | 0 | 0 | 0 |
| G | Small neural population | 8 | 7 | 0 | 0 | 1 | 0 |
| H | Semantic generalists | 9 | 7 | 0 | 0 | 2 | 0 |
| I | Large-scale reach | 9 | 1 | 8 | 0 | 0 | 0 |
| J | Open-ended creation | 8 | 0 | 7 | 1 | 0 | 0 |
| K | Recurring revenue | 9 | 8 | 1 | 0 | 0 | 0 |
| L | Endogenous opportunities | 6 | 0 | 6 | 0 | 0 | 0 |
| M | Tier 1 rapid diversity | 9 | 3 | 6 | 0 | 0 | 0 |
| N | All 15 domains | 8 | 0 | 0 | 0 | 8 | 0 |
| O | Integrated civilization | 8 | 0 | 3 | 0 | 5 | 0 |
| P | Long-horizon persistence | 7 | 0 | 7 | 0 | 0 | 0 |
| Q | Civilization self-play | 9 | 9 | 0 | 0 | 0 | 0 |
| R | Observation-only | 8 | 3 | 5 | 0 | 0 | 0 |
| S | Learner integration | 9 | 5 | 4 | 0 | 0 | 0 |
| T | World generation + curriculum | 8 | 0 | 5 | 0 | 1 | 2 |
| U | Generalization protocols | 8 | 0 | 7 | 0 | 0 | 1 |
| V | Performance/scale | 10 | 0 | 5 | 0 | 3 | 2 |
| W | Security | 10 | 5 | 2 | 0 | 3 | 0 |
| X | Final QA | 10 | 1 | 0 | 0 | 6 | 3 |
| OO | Observation-only (Clar. 2) | 16 | 12 | 0 | 0 | 4 | 0 |
| RP | Recovery/process | 6 | 3 | 0 | 0 | 3 | 0 |
| SP | Spec-part requirements | 141 | 34 | 68 | 7 | 21 | 11 |
| **Total** | | **354** | **101** | **165** | **9** | **60** | **19** |

**Gate N** fails 8/8 because the framework branch that owns it has 0 domains by construction. The 15 domains' own SP-9.x gates are reported separately: 7 of 15 pass on current code, 9.3 content has never passed, and none has been run on a tree that also holds the framework v3 merge.

**Reading this table correctly:**
* "Passed" means a workstream's own development run met the manifest criteria on its own branch.
* No gate has run on an integrated tree.
* Several passes rely on scripted references, CPU proxies, single seeds or minimum scales (§4.3).
* Several criteria were changed after a failure: D.3's test was rewritten, SP-10.3b's counting rule changed mid-run, SP-12.3's assertion was relaxed, and SP-11.6c excluded grants after the fact.

### 4.3 Subsystem completeness, with evidence

Each subsystem is listed as: workstream, code; demonstrated (best evidence); gaps.

* **Substrate (Part 2).** Workstream A, `substrate/` (5.9k lines).
  * **Demonstrated:** event-sourced, hash-chained kernel; exact snapshot/load/fork (re-verified here: snapshot at 12 h, load at 42 h, identical hash); typed bus; 444 tests passed at the kcal tip.
  * **Gaps:**
    * Free reruns are not reproducible. Sandbox CPU metering feeds the event stream, and two reruns diverged at seq 4496 (DEF-J-1, DEF-P-27).
    * SP-2.3 reached 16 of 19 primitives, measured only on the lost mirror `edf7abc0`.
    * Mode C was never run under SP-2.1.
* **Population (Part 3).** Workstream B, `population/` (7.4k lines).
  * **Demonstrated:** 10,256 participants for 30 simulated days (Gate B 6/6 at `9fcb0a0e`, 24 commits before the tip); class 2 `AdaptiveNet` (~196–237k params) and class 3 strategic nets (~2.2–2.4M).
  * **Gaps:**
    * Class 4 (LM) participants never act in civilizations, so V.1 fails.
    * G.6 failed. SP-4.1 failed (fixed, never rerun).
    * Activities are ~19 hand-written routines, and income is an exogenous deposit (`population/core.py:844-856`).
    * B.6's "3 seeds" are 3 forks of one snapshot.
* **Social internet (Part 4).** Workstream C, `social/` (14.1k lines).
  * **Demonstrated:** Gate C (2,000 members, 58 communities) and Gate I passed at older commits.
  * **Gate I scale:** 10M identities exist only on the simplified posts-platform path. The positive control reached 1.53M unique viewers and the organic cascade 301,701; **no item reached 10M viewers.**
  * **Gaps:**
    * C.3 failed (1,818 forced impressions).
    * D.3 failed, and its test was rewritten afterwards.
    * Behaviours other than `content_open@1` are hand-set.
    * DEF-C-1 is open: meaningless tokens out-reached real articles, 3,213 vs 330.
* **Semantic/multimodal (Part 4.3, classes 3–4).** Workstream D, `semantic/` (14.9k lines).
  * **Demonstrated:** a real encoder and LM service (Qwen3-0.6B/1.7B, SmolLM2), batching, prefix cache and recorded inference. Gate H passed except H.7 and H.n1.
  * **Gaps:**
    * Only 8 semantic participants, with ~half their calls refused and 0 collaborative results.
    * H.n1 cannot pass with a ≤1.1B model.
    * Media are rendered cards, TTS and slides.
* **Calibration (Part 5).** Workstream E, `calibration/` (12.8k lines) plus `docs/v5/calibration/`.
  * **Demonstrated:** 17 fitted model directories, with plans pre-registered, on KuaiRand-Pure, MIND-small, Criteo uplift, GH Archive and Online Retail II; Gate F 10/10 in wave 3.
  * **Gaps:**
    * **No world decision uses a fitted model** (DEF-E-1/E-2 open).
    * SP-5.0 and SP-5.5b failed on their last run.
    * Two gate tests assert nothing on measured values (P's X.7 scan).
* **Economy (Part 6).** Workstreams F/G, `commerce/` (9.2k), `innovation/` (8.7k), `economy/` (6.4k).
  * **Demonstrated:** Gate K passed at the tip (175 tests). $147,039.72 ARR on 2 seeds, by a *scripted reference strategy*. Packages, capabilities and adoption-by-execution are real.
  * **Gaps:**
    * Need emergence 0 of 5 (SP-6.4b).
    * SP-6.2 fails (3 systems of record).
    * G's civilization gates (18/20) predate the instrument repairs.
    * Developers are not in default civilizations, and labour/institutions are inert there.
* **Tier 1 (Parts 7–8).** Workstream H, `rapid/` (28.0k lines).
  * **Demonstrated:** 28 primitives, 9 engines, 97 families. 62 train / 20 eval admitted in single-CPU probes (last registry-wide run 63 / 22). Targets: ≥60 train / ≥20 eval.
  * **Gaps:**
    * Margins are thin: M.2 sits at exactly 20/20, and many families pass on only 2 of 3 seeds.
    * 24 families are prediction tasks.
    * 5 spec items are covered only by prediction worlds.
* **Tier 2 (Part 9).** Workstreams I-fw/I-1/I-2/I-3, `domains/` (25.6k lines combined).
  * **Demonstrated:** 15 domains exist on dom1–3/obs; framework v3 is on integration. 7 of 15 domain gates pass on current code.
  * **Gaps:**
    * No domain is on the integration branch.
    * 9.3 has never passed.
    * Every domain is a scripted-reference scaffold (§6).
    * In the combined tree `commercialization` fails to import (merge conflict).
* **Tier 3 (Part 10).** Workstream J, `civ/` (7.2k lines).
  * **Demonstrated:**
    * `civ.generate`: 11 profiles, 75 modules, 575 endpoints.
    * Gate P suite: 30/90/180/365 days × 2 seeds, 1,042 people, 16/16 exact resumes (self-report; raw runs lost).
    * Dev profile: 330 simulated days per CPU-hour.
  * **Gaps:**
    * O.1: 12 of 17 subsystems connected. O.n1: 35 of 67 modules share no state.
    * **0 multi-stage causal chains** (O.6, SP-10.3).
    * SP-17.1: 2 of 10.
    * Only the balanced profile was run, at ~1,042 people rather than the standard 10,296.
* **Learner interface / observation-only (Part 11).** Workstream L, `experience/` (9.2k lines).
  * **Demonstrated:** observation-only by default, reward 0.0 (re-verified: 40/40 zero). OO.1–4 and OO.6–12 pass. Gym/PettingZoo wrappers; out-of-process `remote.evaluate`.
  * **Gaps:**
    * **SP-11.6c failed:** no learner improves in Tier 2/3.
    * OO.5 failed (58 violations; a 7,883 s run against a 5,400 s limit).
    * In-process isolation leaks (DEF-O-10/13/19/20).
* **Self-play (Part 12).** Workstream K, `multiagent/` (4.3k, selfplay branch only).
  * **Demonstrated:** Gate Q 9/9 on one seed, 1,040 people. 190 RL updates with version chains.
  * **Gaps:**
    * Learners (~80–100k params) are behaviour-cloned from a scripted demonstrator.
    * Q.7: shuffled- and negated-signal twins change as much as the learners.
    * The trained policy did worse than its initial copy against held-out opponents.
    * SP-12.0 is not established.
* **Performance (Part 13).** Workstream M, `scale/` (7.9k lines).
  * **Demonstrated:** governor and slots, 10M-identity test (simplified path), batching 1.41×.
  * **Gaps:**
    * Storage is 2.4 KB per individual-day against a 550 B target (DEF-M-3).
    * The 30-day suite is lost; V.7/V.8/SP-13.8 have never run.
    * V.4 batching is 1.41× against a 2× target.
* **Curriculum and research (Parts 14–15).** Workstream N, `research/` v5 additions (17.3k).
  * **Demonstrated:** a world-proposal grammar; Levels 1–5 run; strong statistics (pre-registration, paired bootstrap, permutation, sham and shuffled controls).
  * **Gaps:**
    * Level 6 is only an authorisation-gated adapter.
    * T.8 fails (p 0.296). U.1 and SP-15.5 are uninformative (learner at the score floor).
    * Transfer was detected only in the scripted control, with sham 0.20 vs 0.28.
    * T.4, T.5, U.4 and SP-15.0 passes were invalidated by the verifier.
* **Security (Part 16).** Workstream O, `redteam/` (12.4k lines).
  * **Demonstrated:** a 38-check escape matrix, 85-probe catalogue and 128 tests. Seccomp/Landlock sandbox for agent code.
  * **Gaps:**
    * W.1: media tools run unjailed.
    * W.2/SP-16c isolation leaks.
    * W.4 metric manipulation.
    * **The learner jail can read the Crucible sources, including reference solvers** (`sandbox/learnerhost.py:326-330`).
* **Acceptance/QA (Part 17).** Workstream P, `acceptance/` (8.2k lines).
  * **Demonstrated:** a checker hardened against forgery probes (158/158 unit tests). A.1: 1,074/1,076 (4.0 emulation mode).
  * **Gaps:**
    * 0 official evidence records.
    * Most X/SP-18/SP-20 gates fail honestly.
    * The defect register is stale (below).

### 4.4 Tests and validation artifacts
* **Committed JUnit:**
  * Gate A baseline (11-25): 1,076 tests, 0 failed, 2 skipped (`docs/v5/evidence/gate_A/regression_g{0,1,2}.xml`).
  * Consolidated regression (11-26 08:46): 1,648 tests, 5 failed (`evidence/integration/regression_consolidated_g*.xml`).
* **Recorded in the ledger only (no XML):**
  * M6 regression on `959d03b`: 2,101/2,107 passed.
  * Workstream test counts: rapid 433 + 51 + 8 gate; obs 109; sec 128; selfplay 119; civ 21 + 51; F 175; G 149; I-3 48.
* **Independent run in this audit:** `tests/test_v5_*.py` on `629584a22`, CPU only, in a scratch clone on this machine: **945 passed, 108 failed, 18 errors (1,071)**.
  * The bulk of the failures come from this environment: missing transformers/scipy/sklearn/pandas/gymnasium/playwright, absent Qwen3-0.6B and SmolLM2 weights, absent `/workspace/data/crucible` datasets, and no git identity for the checker-probe tests.
  * The substrate hash-mismatch failures (streams, resume, retention) match failures already recorded at M6.
  * A fair verdict needs a provisioned environment.
* **Benchmarks:** `docs/v5/performance/MEASUREMENTS.md`. Dev civilization (1,042 people) ×3 seeds ×30 days:
  * 277–330 simulated days per CPU-hour;
  * peak RAM 2.7 GB, VRAM 2.1 GB;
  * class 4 at 0 of 2 active.
* **Calibration reports:** `docs/v5/calibration/reports/*.{json,md}` and fitted models `docs/v5/calibration/models/*`, committed with hashes.
* **No raw experiment results were committed for Crucible 5.** `docs/experiments/` is unchanged from 4.0, so every result file there is a Crucible 4.0 result.

### 4.5 Defect register
`docs/v5/DEFECTS.md` on integration lists 111 defects: 81 critical open, 11 high open, 2 medium open, 17 fixed. Across all branches there are 174 distinct defects:
* 69 defects open on integration are marked fixed on some unmerged branch;
* 32 were never marked fixed anywhere (15 critical, 12 high).

The register is stale. Some "open" entries describe states that later work changed, e.g. DEF-I-1 "0 of 15 domains exist" and DEF-A-1 "civ is a docstring".

---

## 5. Where development stopped, and what remains to complete Crucible 5.0 as specified

**Where it stopped.**
* Wave 3b was launched at M6 (`41330d3ca`, 11-26 17:23) as a workflow (`wf_1e11fa88-ad3`) of 18 agents. It was stopped by usage limits on 11-26 19:27, 11-27 01:44 and 11-27 07:03 (`318f600c0`), and resumed each time.
* After the third resume the orchestrator merged only perf and domfw (07:04).
* The agents kept committing until 10:22:51, ending in repair/verify passes with jobs still queued.
* Then everything stopped: no M7 milestone, no record of a fourth stop, and no further merges.
* Work moved to CAM on a new instance on 11-30.

**What remains (to the spec, before any redesign):**
1. **Merge.** Merge the 15 leaf tips into `feat/crucible-5-complete`: resolve the 6 code conflicts, union the docs, and apply the cross-branch patches in each `integration_notes`. Then run `merge-workstreams` so the manifest lists implementation files.
2. **Provision.** Install the dependencies (v5-calibration and v5-semantic-encoders extras, gymnasium/pettingzoo, playwright + Chromium, PostgreSQL, ffmpeg). Download the pinned Qwen3-0.6B/1.7B and SmolLM2 weights. Re-acquire the four public datasets, and re-create the local-only data and salts.
3. **Re-test.** Re-run the full regression and every gate on the merged tree: re-check all 165 EARLIER passes, re-run the ~25 queued jobs, and run Gate N with all 15 domains.
4. **Fix the 60 failing requirements.** The structural ones are:
   * class 4 inert in civilizations (V.1);
   * 0 cross-domain chains (O.6, SP-10.3);
   * need emergence (SP-6.4b);
   * learners do not improve in Tier 2/3 (SP-11.6c);
   * fitted models unused in-world (DEF-E-1/E-2);
   * storage growth (DEF-M-3) and nondeterministic metering (DEF-J-1/P-27);
   * security W.1/W.2/W.4 and the source-readable learner jail;
   * the 10M-viewer and $100k-ARR targets reached only by simplified paths or scripted references.
5. **Verify officially.** Run the official evidence runs from clean clones, get independent reviews, then `--verify-all --reproduce` and Gate X.

---

## 6. Gap to the superlearner goal (code-level findings)

This section answers questions 3–10 of the second brief. Evidence is source code and executed checks, not docs. Paths are relative to `crucible/src/crucible/`.

### Q3. What environmental mechanisms exist, and how interconnected are they?

**Present:**
* **Persistent event-sourced kernel** with exact replay (`core/kernel.py:1120-1205`).
* **Economy and goods:** a double-entry bank, subscriptions, ads, a compute market and a logit goods market over 4 attributes (`civ/goods.py`).
* **Abstract industrial "physics"** (`economy/industry.py`):
  * materials are 4-d property vectors;
  * 5 operations;
  * machine quality is a 2-D Gaussian.
* **Space:** a 4-region freight graph.
* **Social:** a follow graph, recommender feeds and embedding interests.
* **Computation:** 8 verifier-backed problem formats plus real sandboxed Python.
* **Science:** hidden laws from 9 templates (`domains/lawlang.py:258`), with an open expression language for published models (≤300 nodes) and chi-square replication (`science.py:456,527`).

**Absent:** continuous space, geometry, chemistry beyond one 3-species kinetics lab, thermodynamics, biology, ecology, demography, climate, mathematics as an explorable domain.

**Interconnection is mostly authored:**
* About 10 named couplings (`civ/couplings.py`), e.g. `compute_energy` at a fixed 50 kWh per 1,000 compute units.
* One traced chain works: an agent deploys a service, declares a capability, population search finds it, the authored verifier accepts it, and the user pays (`economy/work.py:334-940`).
* Social feeds are not a discovery channel for services.
* Recorded results: 35 of 67 modules share no state, and 0 multi-stage chains formed.

### Q4. Open-ended discovery, or finite predefined tasks?

**Predominantly finite and authored:**
* **Tier 1:** 28 scalar primitives and 97 families. The non-graph families each select one of 47 hand-written scenarios through `config["scenario"]`. Only 16 graph families come from `compose()`.
* **Procedural grammar** (`research/v5/compose.py`): capped at ~7.9×10¹⁰ structures of 4–16 nodes, all variations of lever → hidden scalars → sales × price. This is the same paradigm as 4.0's `mechanisms/scm.py`; `mechanisms/`, `worldgen/` and `worlds/` are unchanged from 4.0.
* **Tier 2:** all 15 domains share one scaffold: 5 configurations, a goal generator, a scripted reference, an evaluator, degenerate-strategy probes and 3–4 difficulty levels.
* **Tier 3:** 11 hand-written profiles and 11 coupling types.
* **Admission requires a known solution path.** A family is admitted only if a *scripted public reference reaches a meaningful share of the gain* and an oracle answers its question (`rapid/admission.py`, "difficulty" and "identifiability"). Environments without a designer-known solution are excluded by construction.

### Q5. Can agents invent tools, discover hidden laws, form abstractions, run experiments and accumulate knowledge?

**Invent tools:** yes, in a limited form.
* Agents can deploy sandboxed Python services and packages that other agents adopt by execution (`innovation/pkg.py`, `innovation/caps.py`, `sandbox/bridge.py`), and licensable industrial designs that create new item types (`economy/industry.py:470-517`).
* But tools only gain users when they serve one of 6 fixed demand formats (`commerce/worlds.py:21`), and acceptance comes from hand-written verifiers (`economy/work.py:359`, `economy/needs.py`).
* No artifact becomes a new action kind or a new law.

**Discover hidden laws:** yes, within templates.
* Laws are coefficients and regimes drawn from hand-set ranges and templates.
* Interventions are limited to designer-exposed levers (`rapid/engines/primitive_graph.py:390`).
* Scripted public procedures answered the family question on 82 of 88 families.
* The science module is the one place where hypotheses are open-ended and checked by replication.

**Self-generated experiments and goals:** the interfaces exist (`experience/selfexp.py`, `goals`), as an unrewarded notebook of single-number predictions. No learner uses them on purpose.

**Abstractions and accumulated knowledge:** there is no mechanism, and no evidence of either. Tier 1 is episodic with nothing carried across episodes. Agent programs get 4 KB of memory and a fresh process each tick (`rapid/engines/program_exec.py:12-16`).

### Q6. Can environmental complexity grow through agent actions?

Only marginally.
* The module set and endpoint catalogue are fixed by the `WorldSpec` at genesis.
* Agents can create instances (organizations, charters under a closed schema, exchanges, contracts, designs, blended materials), and services and packages are the only genuinely new affordances.
* Population size, occupations, activity menus, demand formats and vendors are fixed. Household income is an exogenous deposit (`population/core.py:844-856`), and employers are random integers (`:376`).
* The world-proposal interface lets a learner add worlds, but only inside the fixed lever-world grammar (`research/v5/proposal.py`): 2 of 12 random proposals were accepted.

### Q7. Could agents discover capabilities the designers did not anticipate?

**Some room, inside bounds:**
* arbitrary code in services and packages;
* the open model language in the science module;
* recursive material blends.

**Structurally prevented elsewhere:**
* fixed action kinds (`rapid/actions.py:33`);
* fixed demand and evaluation functions;
* admission requiring a scripted solution;
* value defined by authored verifiers.

**Two concrete exploits found:**
* The "earn money" outcome was met by claiming a grant, and grants were excluded only after the fact (`UNEARNED_KINDS`, `tests/v5/test_gate_SP_11_6c.py:230`).
* The learner jail can read the Crucible sources, including the reference solvers that the scripted "inventor" deployed (`sandbox/learnerhost.py:326-330`).

### Q8. Can it evaluate continual learning, retention, transfer, cumulative discovery and long-horizon improvement?

**The infrastructure exists, and the statistics are strong:**
* 4.0 protocols: lifetime, internalisation with retention, transfer.
* v5 Levels 1–5 (`research/v5/levels.py`) and curriculum forgetting (`curriculum.py:229`).
* Paired bootstrap, permutation tests, pre-registration, sealed seeds, shuffled/negated/sham controls.

**But it has not produced informative results:**
* U.1 and SP-15.5 are uninformative (learner at the score floor).
* Transfer was detected only in the scripted control.
* T.8 fails.
* Forgetting was measured only on a frozen learner.
* Level 6 has no experiment behind it.
* `evaluation/discovery.py` (continual, transfer, retention) is exercised only by `tests/test_goals.py`.
* Long-horizon runs are world-stability runs, not learner improvement.
* **No separate tracks exist for from-scratch versus pretrained learners.**

### Q9. Can meaningful learning occur from scratch?

**There is no evidence that it does.**
* **From-scratch neural learners** exist with real gradient updates:
  * `ReferenceLearner` (159k params, PPO plus a world-model loss);
  * `ppo_gru` (36k);
  * `meta_np` (286k);
  * multiagent PolicyGroup (84–103k);
  * population class 2/3 nets.
* **Recorded results are negative:**
  * 4.0 `ow_learners_table.json`: trained `ppo_gru` scored 0.017 against 0.108 for scripted `probe_exploit` and −0.004 for "hold", and on held-out families −0.132 (worse than doing nothing).
  * `ow_meta_np_result.json`: positive control **FAILED**. On held-out families the trained net scored 0.176, below its untrained copy (0.241); verified in this audit.
  * v5 SP-11.6c: no improvement in Tier 2/3.
  * A check run in this audit (`rapid:mk_signal`): `ReferenceLearner`'s trained policy beat its frozen copy on only 1 of 4 seeds, and the statistical `ToolValueLearner` "learned" one lever setting.
* **Competence in the civilization comes from elsewhere:** scripts, hand-set logits, fitted behavioural models and **frozen** LMs.
  * `agents/llm.py:71` sets `requires_grad_(False)`.
  * There is no LoRA, PEFT or fine-tuning code anywhere in `crucible/`.
  * Self-play learners are behaviour-cloned from a scripted demonstrator.
* **The reward has effectively moved into the observation.** It is 0.0 by default, but the observation states the objective ("net income … is what counts"), and every reference learner hard-codes money as its own reward (`experience/reference.py:266`).
* **Inputs are pre-structured:** observations are JSON over high-level economic tools, so no raw perception or elementary action layer exists for a from-scratch learner to bootstrap from.

### Q10. Architectural limitations, and the fundamental changes required

| Limitation (evidence) | Required change |
|---|---|
| **Closed, authored generative space:** 28 scalar primitives, 47 scenarios, 9 law templates, capped grammar | A substrate of entities with properties and local interaction rules (cellular, particle, rewrite or program systems) whose constructions become tools under the same rules. Hidden laws drawn from an unbounded program grammar, nested and composable. |
| **No physical, spatial or mathematical layer;** the economy is the bottom layer | An elementary layer below the economy (space, matter, energy, computation as first-class physics) so economic and social phenomena emerge from it instead of being authored on top |
| **Fixed affordances:** modules and endpoints fixed at genesis; artifacts never become actions | Artifacts (machines, programs, institutions) usable as new actions and as production inputs by everyone; world capability that grows with what is built |
| **Value defined by designers:** 6 demand formats, hand-written verifiers, evaluator-only needs graph, exogenous income | A closed economy (wages, firms funding households, population dynamics) in which demand comes from agents' own production needs |
| **Admission requires a scripted solution and an oracle** | Admit worlds on in-world verifiability (replication, conservation, prediction tests), not on a designer-known path; keep scripted references as diagnostics only |
| **Episodic Tier 1, no carry-over;** no persistent laboratory | One persistent world, or linked persistent worlds, where tools, data and knowledge accumulate across a learner's lifetime |
| **Learning not demonstrated;** frozen LMs; reward re-introduced via observation | Two separate tracks: (a) from-scratch learners with elementary actions and observations and intrinsic-motivation baselines; (b) pretrained agents with actual weight updates (fine-tuning/LoRA) and contamination controls. Positive controls that actually pass before any claim. |
| **Knowledge not verified,** only outcomes (money, judge success) | Evaluator-side knowledge probes: prediction and intervention queries on hidden mechanisms, and transfer to structurally novel worlds |
| **Frozen LMs are both participants and judges** of content | An independent judge model or human-grounded evaluation separated from participant models |
| **Integrity gaps:** learner can read sources and reference solvers; in-process grader reachable; grant exploit | Out-of-process evaluation by default, source and solver isolation, and adversarial red-teaming of every new objective |
| **Engineering blockers:** nondeterministic metering in the event stream, 16 MB/sim-day growth, GPU-bound perception, no single runnable tree | Deterministic metering (record, don't recompute), compact storage, CPU-feasible population perception, a merged and green integration branch |

**What is worth keeping as the foundation:**
* the event-sourced persistent kernel with exact snapshot, replay and fork;
* the sandboxed code-execution path and package/capability adoption-by-execution;
* the science module's open hypothesis language with replication;
* the observation-only experience interface with out-of-process evaluation (after fixing its isolation leaks);
* the statistics, controls and anti-forgery acceptance machinery;
* the calibration pipeline (fitted behavioural models), if empirical grounding of human-like participants remains a goal.

---

## 7. Method and caveats

* **Git:** read-only `git` on `/workspace/agentrs`, `git ls-remote`, and GitHub REST (PR list) with the stored token.
* **Disposable clone:** a `--shared` clone in the session scratchpad holds the trial merges, worktrees and test runs. Nothing was written to your repo. (The main checkout's HEAD moved during the audit because the separate CAM Live session merged `feat/cam-run20-fixes` into `feat/cam-live` at 02:15 UTC; that is unrelated to this audit.)
* **Readers:** seven parallel readers.
  * Four classified every requirement from the workstream reports (output: `requirements_status.csv`).
  * Three audited source code against the superlearner questions, running small CPU-only checks off the CAM-reserved cores and GPUs.
  * Their key claims were spot-checked directly: commit existence, `admission.py`, `primitives.py`, `population/core.py`, `commerce/worlds.py`, `sandbox/learnerhost.py`, `agents/llm.py`, `ow_meta_np_result.json`, and the unchanged 4.0 directories.
* **Limits:**
  * Unofficial results are the workstreams' own reports; their raw outputs no longer exist, so they could not be re-verified.
  * The population could not act on this machine (no transformers, no Qwen3 weights), so population behaviour was audited from code and reports.
  * The status of the original machine is unknown.
* The checker wrote a temporary report to `/tmp/crucible-v5-checker-report.json` (its default output path).
