# Team I: deep audit of hermit's "MetaWorld Model" (MWM)

Written 2026-12-09 by Team I.

**Repository.** https://github.com/Infini-AI-Lab/hermit at commit `95164814ff01b6c3cdcc16b1d70f401c89432ef4`, dated 2026-12-03.
- The local clone is shallow (1 commit) at `/home/user/swm_ext/hermit`.
- Package `hermit-harness` v0.2.0; requires Python ≥ 3.12; licence Apache-2.0.

**Path abbreviations.** Paths are relative to the clone unless they start with `/`.
- `T/` = `hermit/adapter/templates/mwm/`: the world-model template, i.e. the files the host sees served.
- `E/` = `hermit/agent/evolver/methods/mwm/`: the learner ("Evolver").
- `SLB/` = `examples/servelearnbench/`

**Evidence labels.**
- **[V]**: verified by running code here.
- **[S]**: read in the source, with a citation.
- **[C]**: claimed by hermit's README or docs and not checked.
- **[I]**: my inference.

**Raw extracts.** These are in `/home/user/agentrs/swm/archaeology/raw/I/`:
- `CONTRACT_rendered_for_servelearnbench.md`: the full 20 K learner contract, rendered for SLB.
- `host_package_example_SYNTHETIC_CONTENT.txt`
- `learner_review_prompt_example_SYNTHETIC_CONTENT.txt`
- `wm_calls_example.json`
- `slb_evidence_record_e0001_real.json`
- `slb_tiny_results.json`
- `notes_runs.txt`
- Two scripts: `static_demo.py` and `slb_tiny.py`.

**Spend.** DeepSeek, $0.0268 plus < $0.001 for the backend probe. That is about 5 % of the $0.50 cap. OpenRouter was not used.

---

## 1. Summary: what is reusable

**What MWM is.** It is the closest public analogue to NeoCognition's SWM that I know of. [S]
- The world model is a git-tracked directory of plain files:
  - dated, scoped, provenance-tagged prose facts (`memory/`);
  - worked examples (`examples/`);
  - tested stdlib-only programs (`tools/`);
  - sub-agent prompts (`agents/`);
  - a curated briefing (`consumption/brief.md`);
  - the learner's own docket and journal (`meta/`).
- A frozen host agent gets a push package: briefing, open questions and a catalog of `[id] brief` lines.
- The host can pull more through one tool, `wm(name, args)`.
- After every block of 12 served episodes, a coding-agent CLI session (Codex by default, also Claude Code or Pi) rewrites the repository. It runs in a bubblewrap sandbox under a ~20 K-character contract.
- A wrapper checks the result before adopting it:
  - the session must exit cleanly and take at least one action;
  - it must not touch protected paths;
  - every tool's `test.py` must pass in a sandbox.

**Claimed result.** On SLB retail_l3 with GLM 5.3 Flash: H 45.3 / F 98.4 [C].
- The best leaderboard method is CH at H 28.7; Prime is at H 26.9.
- Oracle is H 89.2.
- This is one run, with no cost reported, `SLB/README.md:36-63`.

**What I could and could not run here.**
- Installed into `/home/user/swm_ext/venvs/hermit` [V].
- Unit tests [V]:
  - MWM: 9 passed, 4 failed, 3 skipped.
  - Core: 1022 passed, 8 failed, 141 skipped.
- **The learner cannot run here.** It needs `bwrap`, and installing bubblewrap was denied by the permission system. The details are in §2.15.
- I ran the **host side** on SLB retail_l3 with `deepseek-flash` using the untrained template: 9 episodes for $0.0268 [V].
- DeepSeek passes hermit's dialect probes for chat, Responses with `namespace` tools, and Messages [V]. So a Codex or Claude Code learner on DeepSeek is plausible, but it is unverified.

**Reusable for us.** All of it is Apache-2.0 and should be ported with attribution.
1. The **on-disk knowledge schema**. Every entry carries `last_confirmed_t`, `scope` (including when it does NOT apply), `derived_from` (record addresses), a `brief` of at most 300 characters, and one `open:` line. Validity history is kept in the body, and `drift: <earlier> -> <later>` lines mark policy changes.
2. The **push catalog plus pull tool** serving pattern: briefing, open questions, `[id] brief` catalog, and `memory`/`recall`/`search`/`read`.
3. The **learner contract and skill texts**: the session agenda; failure-discipline; curate-brief, which treats the briefing as a cache with eviction; and keep-journal, which uses a docket of open cases, each naming "the case shape that would settle it".
4. **Admission discipline for programs**: a test file, a sandboxed test run, parking of rejects, a `repairs:` counter, and "delete on the third failure and put it back into prose".
5. The **SLB integration pattern**:
   - a custom agent wrapper around SLB's own loop that adds tools;
   - evidence records without ids, windows or ground truth;
   - blocks numbered over the whole stream rather than per window;
   - per-window test replay on the last commit that saw only earlier cases.

**Not recommended as our base.** The framework is heavy (Trainer, sandbox, wire meters, Codex). It depends on bwrap, and each block runs a 30-minute coding-agent session.

**Leakage.** Two findings matter (§4):
- The MWM learner's sandbox very probably shows the installed `servelearnbench` package, which contains the hidden rule schedule. Only a prompt rule forbids reading it, and hermit's port does not enforce that rule [S].
- hermit's own prompt-only baseline gets task ids that encode family and slice [S].

---

## 2. hermit / MWM

### 2.1 Provenance and context

- The first public commit was 2026-09-18 (see `L_lineage.md` §7.1). MWM was ported from a private upstream, "metaworld". Many docstrings say "Ported from metaworld's mwm/…", e.g. `E/evidence/servelearnbench.py:12`.
- `T/mwm_core/*` carries design notes with dates, such as "user decision 2026-09-15" and "measured 2026-09-15, banking b4" (`T/mwm_core/sandbox.py:1-35`). These read as a lab notebook [S].
- hermit itself is a general "harness adapter" framework:
  - An adapter is a git-versioned directory served to a host.
  - A Trainer runs data blocks.
  - An Evolver rewrites the adapter between blocks.
  - MWM is one template + Evolver pair among several: codex, continual_harness, ace, gepa, skillopt, she, evosafe and others.
- Results reported in the repo [C]:
  - SLB retail_l3: see §2.10.
  - CL-Bench database: MWM 0.795 vs the ICL baseline 0.580 (`examples/clbench_database/README.md:64`).
  - CL-Bench poker: 3.08 bb/hand vs ICL 2.51 (`examples/clbench_poker/README.md:67`).

### 2.2 The algorithm in one paragraph [S]

**Bootstrap (step 0).** A Codex session reads `CONTRACT.md` and the public docs under `/environment`. It seeds `memory/` with doc-stated facts marked as unverified, writes an initial `consumption/brief.md`, and opens cases in `meta/cases/` (`E/prompt.py:64-76`, `E/evolver.py:499`).

**Serving.** For each block of 12 stream episodes, run concurrently:
- each host gets the adapter's push package (≤ 30 K briefing, open questions, catalog of ≤ 100 entries, `wm` description) on its system prompt, plus the `wm` tool;
- each serving episode writes a raw evidence record.

**Review.** After the block, the wrapper:
- rolls the journal;
- caps the docket;
- runs advisory gates;
- renders a "REVIEW SESSION #N" prompt listing the block's cases (instruction, submitted action, reward, record address), the gate findings, the docket status and the memory index (`E/prompt.py:108-223`).

**Edit.** A Codex session edits the repository under `/w`, following the contract's agenda: Repair → New knowledge → New executables → Briefing → Narrowing, then close with evidence `update:`, docket, journal and audit.

**Adoption.** The wrapper adopts the edit if the session exited 0, did not time out, took at least one action and left protected paths untouched. Otherwise it restores the snapshot, with one retry. It then runs each tool's test in the sandbox and parks failures (`E/evolver.py:286-372`, `E/isolated.py:30`, `E/prompt.py:226-249`). The Trainer commits each step.

**Testing.** For SLB, each window's tests are replayed on the commit of the last step whose cases all lie at or before that window's end (`SLB/utils/benchmark/windows.py:52-66`).

### 2.3 Entry points [S]

| What | Where |
|---|---|
| CLI | `hermit train --config <yaml> [overrides]`, `hermit backends check <backend>/<model>` |
| Evolver class | `E/evolver.py:127 class MwmEvolver`. `setup` :461, `step` :479, `bootstrap` :499, `_close` :516 (usage and cost) |
| One learner session | `E/evolver.py:286 _one_session`. Retry wrapper `_session` :370. Sandbox view `_view` :217. CLI settings `_settings` :239 |
| Prompt assembly | `E/prompt.py`: `prepare_session` :108-170, `build_prompt` :201-223, `finalize` :226-249. Feature switches :23 (`hypothesis.ENABLED=False`, `docket.ENABLED=True`) |
| Venue deployment | `E/deployment.py`: `METHOD_SLOTS` :20, `HOST_DEFAULTS` :24, `host_settings` :46, `load` :57 |
| Isolated worker | `E/isolated.py`: `prepare` :22, `admit` :30, `render` :35 |
| Host serving code (protected) | `T/interface.py:11 Interface`. `context()` :32, `wm()` :51. `T/mwm_core/wm_iface.py:270 WorldModelInterface`, `package()` :391, `call()` :444 |
| Adapter check | `T/.hermit/check.py:62 check` renders the context and requires a `wm` export at `interface.py:wm` |
| SLB host agent | `SLB/utils/agent/agent.py:113 ServeLearnBenchAgent.run` |
| SLB launcher and tests | `SLB/mwm/launch.sh`, `SLB/mwm/retail_l3.yaml`, `SLB/utils/benchmark/prepare.py`, `windows.py` |

### 2.4 The world model on disk, with examples [S]/[V]

The template is `T/`. Its README and `ADAPTER.md` describe the layout. `T/.hermit/adapter.yaml` lists the paths:
- learnable: `exports.yaml, ADAPTER.md, CONTRACT.md, consumption/**, memory/**, examples/**, meta/**, tools/**, agents/**, .mwm/**`
- fixed: `interface.py, mwm_core, README.md`

The learner's `PROTECTED` list is `CONTRACT.md`, `.hermit/`, `interface.py` and `mwm_core/` (`E/evolver.py:78`).

```
memory/<id>.md            one fact per file (prose only; no code)
examples/<address>.md     one kept worked example per graded episode (address = e17 on SLB)
tools/<name>/{TOOL.md, run.py, test.py}     admitted programs; tools/_rejected/ = parked
agents/<name>/SPEC.md     sub-agent prompt (not served on SLB: delegation = none)
consumption/brief.md      the briefing; cut at 30,000 chars when served (T/mwm_core/brief.py CAP)
meta/journal.md           one entry per session; older than 5 sessions → digest line in journal-archive.md
meta/cases/NN-slug.md     the docket of open investigations (≤ 12 cases × ≤ 3000 chars, enforced)
meta/hypotheses/          only when hypothesis mode is on (off by default)
.mwm/edit_times.json      edit timestamps → catalog order (newest edit first)
CONTRACT.md               rendered learner contract (protected)
interface.py, mwm_core/   serving code (protected)
```

**Memory entry format.** From `T/memory/_template.md` and the contract (`raw/I/CONTRACT_rendered…md:60-80`):

```
last_confirmed_t: <tick of last graded episode that CONFIRMED it>
scope: <exactly when this applies — and when NOT>
derived_from: <record addresses, e.g. e41, e88 | "none (reasoning only)">
brief: <ONE line, ≤300 chars: the catalog line hosts choose from>
open: <optional ONE line: unsettled quantity — current reading — settled by <case shape>>

<the entry in plain language>
<optional validity history, e.g. "held t=1..340; superseded t=341">
```

**A rendered example** I wrote through hermit's own code (`raw/I/wm_calls_example.json`). The content is synthetic, but the format and serving path are real:

```
last_confirmed_t: 17
scope: return requests where the customer names the original card; NOT exchanges
derived_from: e17
brief: Refunds to the original card were accepted at t=17 although the policy doc says gift card only
open: whether original-card refunds hold for split payments — settled by a split-paid return
Observed: e17 returned to credit_card_1 and scored 1. Document says gift card only (docs/policy/returns).
held t=17..17
```

**Tool format.**
- `TOOL.md` has a header of `scope`, `last_confirmed_t`, `derived_from` and `repairs: 0`, then `## Invocation` and `## Verification` (`T/tools/_template/`).
- `run.py` holds a literal `SCHEMA` dict and `run(**kwargs)`, stdlib only. The SCHEMA is read with `ast` and never imported (`T/mwm_core/capabilities.py:23`).
- `test.py` is a plain script that raises on failure.

**A real SLB evidence record.** `raw/I/slb_evidence_record_e0001_real.json` comes from my DeepSeek run [V]. Its keys are `i, t, block, instruction, submitted, reward, trace`, written by `E/evidence/servelearnbench.py:78-89`.
- The trace keeps each step's kind, name, args, reasoning and raw text.
- Observations are capped at 2,000 characters (`OBS_CAP` :21).
- The record has **no task id, window or ground truth** [V].

### 2.5 The `wm()` tool and what the acting agent sees [S]/[V]

**Push package.** This is `T/interface.py:32 context()` → `wm_iface.package()` :391. With synthetic content it renders to 5,175 characters; the untrained template on SLB adds 6,299 characters to the system prompt [V]. It has five sections:
1. **Framing** (`T/mwm_core/host_framing.py`). It includes: "Confirm a briefing claim before you act on it … If an observation contradicts the briefing, trust the observation."
2. **Environment briefing**: `consumption/brief.md`, cut at 30 K.
3. **Open questions**: compiled from every entry's `open:` line, up to 40 (`T/mwm_core/wm_tools.py:166`).
4. **Memory catalog**: `[id] brief`, newest edit first, up to 100 (`CATALOG_MAX_ENTRIES` :47, `catalog` :233).
5. **"Reaching the world model"**: the tool description. Its call sentence is "Calls are free … at most 100 calls per episode" (`E/deployment.py:25`).

**The pull tool.** `wm(name, args)`; built-ins are listed at `T/mwm_core/wm_iface.py:30`. The cap is 100 calls per episode (:35 and `SLB/utils/agent/agent.py:43`).

| name | args | returns |
|---|---|---|
| `memory` | `{id}` | the entry file, ≤ 24,000 characters out (`MEMORY_OUT_CHARS` `wm_tools.py:52`) |
| `recall` | `{address}` | `examples/<address>.md`, literal match only (`T/mwm_core/clbench_recall.py`) |
| `trace` | `{address, from}` | the raw `/evidence` record, turn by turn, in 30 K-character windows (`T/mwm_core/trace.py`). **Broken on SLB, see §2.16** |
| `search` | `{query}` | every world-model line containing the string, with its file (`wm_tools.py:356`) |
| `read` | `{path}` | a `/world-model/...` file or directory listing. `/evidence` is refused (`wm_iface.py:533-537`) [V] |
| `run` | `{code, args}` | host-written Python in a bwrap child: module whitelist (`random, collections, math, json, re, heapq, itertools, functools, statistics, numpy`), 600 s, no network (`T/mwm_core/sandbox.py:48-50`). **Disabled when bwrap is missing** (`T/interface.py:20`) [V] |
| `delegate` | `{spec, task}` | a sub-agent under `agents/<spec>/SPEC.md`. Not served on SLB (`task-info/mwm/delegation` = `none`) |
| `list` | `{}` | the description again, plus the current layout and the admitted tools |
| `<tool>` | the SCHEMA's args | an admitted tool's `run()` in the tool sandbox: world model read-only, no network |

**What the host sees in my SLB run** [V]:
- The package was 6,299 characters.
- Hosts called `wm` in only 2 of 6 episodes, one `list` call each time.
- Input tokens rose from about 33–36 K (blind) to about 37–47 K (adapter) per test episode.
- With an empty world model this measures overhead only, not value.

### 2.6 The learner loop [S]

**When it runs.**
- Step 0 is the bootstrap, if `bootstrap: true` (`E/evolver.yaml`).
- After that, one session per data step, i.e. per block. SLB uses `step_size: 12` and `shuffle: false` (`SLB/mwm/retail_l3.yaml:9-10`).
- With `block_size: null`, every block gets a session, including the stream's last (:24).
- `session_timeout_s` is 1800, `retry_wait_s` is 30, and there is one retry when a session produces nothing.
- The Trainer's `call_timeout_min: 130` covers the worst case of bootstrap plus retry plus review plus retry (:43).

**What it reads.** The sandbox view is built at `E/evolver.py:217-237`:
- `/w` is the adapter, writable; it is also the working directory.
- `/world-model` is the same adapter, read-only.
- `/evidence` holds the raw records of served episodes, read-only.
- `/environment` holds the venue's README plus the exported **public** docs `docs/policy/*.md` and `docs/workflow/*.md` (`SLB/utils/benchmark/task-info/mwm/environment/README.md`).
- `/skills` and `/patterns` hold the method's skill and pattern library (`E/materials/`).
- The hermit `runtime`/`sandbox.py`/`bin` are readable so that `captest` can run tests.
- Network is isolated: only the model meter and the tool server are forwarded. `web_search` must be set and is false by default.
- **It also sees every site directory of the framework's Python environment.** This is the basis of leak L1 in §4.

**The prompt.**
- `CONTRACT.md` is rendered from `E/materials/core.md` plus the agenda plus venue slots. It is 20,443 characters for SLB; the full text is in raw.
- The session prompt (`E/prompt.py:201-223`) is short. Example: `raw/I/learner_review_prompt_example_SYNTHETIC_CONTENT.txt`, 1,387 characters.

  ```
  Read ./CONTRACT.md first — it is the operating contract for this repository and you are judged against it.
  REVIEW SESSION #2.
  … This block covers cases 13-24; the current tick is 24.
  ## Case e17 (t=17) / instruction: … / submitted: … / reward: 1.0 / raw record: /evidence/block002/e0017.json
  Repository check on your last session: nothing to report.
  Follow the session agenda in CONTRACT.md.
  [Wrapper-computed status] Open cases …  [Memory index] [id] t=<last_confirmed_t> · brief …
  ```

- The contract's key rules, quoted from `raw/I/CONTRACT…md`:
  - "hold every fact as a fact-AT-a-time … treat staleness as risk, not safety."
  - Admission: "something belongs here only if its correctness can be judged against the ENVIRONMENT alone … Never mention host models."
  - Uncertainty goes into the text "as facts about the evidence … never as a status label or a confidence number".
  - "THREE RULES": do not read outside the repository; do not write evidence or wrapper files; do not edit `state.json`.
- Skills, in `E/materials/skills/`:
  - `author-knowledge`: the first line is the retrieval path; state the claim's boundary; "Knowledge must not talk a host out of cheap insurance"; demotion keeps old values and dates.
  - `failure-discipline`: width and time judgements, `drift:` lines, "A complex episode is several facts".
  - `curate-brief`: "a cache with eviction, not an archive"; audit for unintended policy.
  - `keep-journal`, `decide-executable`, `design-representation`, `author-tool`, `create-subagent`, `audit-consumption-path`.
- `E/materials/patterns/DECIDE.md` routes from a failure shape to a mechanism card: raw-input classifier, stateful batch planner, return-echo, preflight checklist, windowed output, verifier delegate, attached delegation.

**The agent.** Yes, it is a **coding agent**.
- `backend` is `codex` (default), `claude` or `pi` (`E/evolver.yaml`).
- Codex runs with `codex_sandbox: danger-full-access` *inside* bwrap: a full shell with all variables (`E/evolver.py:239-262`).
- `CODEX_HOME` is fresh for each session (`_home`).

**The model.**
- `evolver.params.model` takes a `<backend>/<model id>` reference. SLB defaults to `fireworks/accounts/fireworks/models/glm-5p3-flash` (`SLB/mwm/retail_l3.yaml:21`), overridable with `MW_MODEL`, `MW_EVOLVER_MODEL` or `MW_HOST_MODEL` (`SLB/mwm/launch.sh:15-21,40`).
- Codex needs the **Responses** API; Claude Code needs **Messages** (`docs/guides/model-backends.md`).
- **DeepSeek:** `hermit/agent/model/backends.yaml` has a `deepseek` backend (api.deepseek.com) with chat, Responses and Messages (`/anthropic`). I ran `hermit backends check deepseek/deepseek-flash` → ok for `/models`, chat, Responses (the probe includes a Codex-style `namespace` tool) and Messages [V]. So `MW_MODEL=deepseek/deepseek-flash` should work for both host and learner [I]. It was not run, because there is no bwrap and no codex CLI.
- **OpenRouter:** there is no built-in backend. A custom `backends:` entry with the right dialects might work; this is unverified [S]/[I].
- **Weak models:** hermit's docs warn that "Qwen3-30B … looped through a MWM bootstrap session without writing anything" (`docs/guides/model-backends.md`) [C]. Learner quality depends heavily on the model.

### 2.7 How programs are written, tested, admitted and revised [S]

**Writing.** The agenda's item 3 is the trigger: "did a host do work with an exact specification … that a program would do more reliably? → tool". "Knowledge whose contract itself drifts stays prose." Before writing, the learner must read `/patterns/DECIDE.md` and cite the card it drew on (`raw/I/CONTRACT…md:320-333`). The `author-tool` skill gives the file layout.

**What a tool is.** A pure function: stdlib only, no environment access, no network, with the world model mounted read-only. "A tool computes on the values the host passes". It cannot take environment actions, so it **cannot shorten action sequences** the way our `Skill`s, which call actions, are meant to.

**Testing.**
- The learner runs `captest <tool>` (`E/bin/captest`), which uses the same `PythonSandbox` (bwrap) as serving.
- At session end, `finalize` and `isolated.admit` run every tool's `test.py` in that sandbox. A failing tool is moved to `tools/_rejected/` (`E/prompt.py:226-249`, `E/isolated.py:30`, `T/mwm_core/capabilities.py:45 run_test`).
- `run_test` requires the sandbox. **With no bwrap, nothing is ever admitted** [S]; consistent with the 4 failed tests [V].

**Admission at serve time.** `capabilities.discover` :59 lists tools whose SCHEMA parses and which are not parked; `invoke` :63 runs them sandboxed.

**Revision.** From agenda item 1: "A tool was WRONG when an episode failed because of what it returned. Each time, repair it and add one to the `repairs:` line … The third time, delete it … and put what it encoded back into prose."

**What is mechanical and what is the learner's call.** Parking a failed test is mechanical. The repairs counter and the three-strike deletion are the learner's job; no wrapper enforces them [S].

**Sub-agents.** `agents/<name>/SPEC.md` holds a prompt that the host's harness may start through `delegate`. SLB does not serve them.

### 2.8 Contradictions and policy changes: dating, scoping, provenance [S]

**Dating.**
- Every artifact carries `last_confirmed_t`, the tick of the last *confirming* graded episode. The contract says "bump it when you RE-VERIFIED the content, never because you edited the file".
- The learner's memory index marks stamps older than 40 % of the run (`T/mwm_core/staleness.py OLD_TICKS_FRAC=0.4`).
- Validity history lives in the entry body: "held t=1..340; superseded t=341".
- On SLB the tick is the stream position stamped on the instruction ("Current timestamp: N"), which the host sees as well.

**Scoping.** `scope:` must say "exactly when this applies — and when NOT". The `failure-discipline` skill asks for an explicit **width** judgement: which feature of a failed episode caused it, and how far it generalises.

**Provenance.** `derived_from:` on every artifact names record addresses, or "none (reasoning only)". `recall` and `trace` let a host follow an address back to its episode.

**Change versus noise.**
- `failure-discipline`, "Time": earlier episodes stay evidence. A claim of change is strongest when the same kind of episode was correct earlier and wrong later, and it is recorded as `drift: <earlier address> -> <later address>`.
- The skill warns against "explaining every excluded reading with 'it changed'".
- "Not every failure is evidence" appears in the contract's Design experience.

**Separating observation from decision.** At session close, the learner writes the observed fact with its conditions into the entry, then decides "under `update:` in the journal" what it changes and why.

**Unsettled readings.**
- They stay in the entry together with the excluded readings, and the briefing states the working default.
- The `open:` line goes out to hosts as an open question.
- A docket case records "the case shape that would settle it".

**Demotion.** "keep old values and their dates — what is demoted may hold again later" (`author-knowledge`).

**What is not there.**
- Nothing detects contradictions automatically; it is all learner judgement.
- No numeric confidence; the contract forbids confidence numbers.
- The hypothesis mechanism (`E/maintenance/hypothesis.py`: `opened_t / about / condition / prediction / derived_from`, verdict `confirmed|narrowed|excluded`) is **off by default** (`E/prompt.py:23`).
- Gates (`E/maintenance/gates.py:296 check`) are advisory only. They cover field schema, `HOST_LEXICON` (:132, bans host model names), no code in memory and derived_from presence.

### 2.9 Compression and consolidation [S]

Everything here is caps plus learner-driven curation. **There is no automatic consolidation pass.**

**Hard caps:**
- briefing cut at 30,000 characters when served (`T/mwm_core/brief.py`);
- catalog ≤ 100 entries, newest edit first (`wm_tools.py:47`);
- brief ≤ 300 characters (:48);
- open questions ≤ 40;
- `memory` output ≤ 24,000 characters;
- docket ≤ 12 cases × 3,000 characters, enforced (`E/maintenance/docket.py:35-36`);
- the journal keeps 5 sessions and collapses older ones into digest lines in `journal-archive.md` (`E/maintenance/journal.py:26`).

**Soft curation:**
- `curate-brief`: the briefing is "a cache with eviction, not an archive"; "Evicting is not deleting"; "Cold AND old entries just lose their routing line".
- `failure-discipline` §3: one entry per fact, not per episode.
- Git keeps all history, so deleting an entry is cheap.
- Editing an entry moves it to the catalog's top: "that ordering is your only priority knob".

Compared with our `CONSOLIDATE_PROMPT` (merge or retire over all rules), MWM leaves consolidation to the learner's judgement with the briefing size as the pressure [I].

### 2.10 ServeLearnBench integration [S]/[V]

**Method interface.** hermit does **not** use SLB's text-only `Method` interface (see `F1_servelearnbench.md` §3). It runs SLB's own agent loop, `servelearnbench.agent.run_turns`, inside `ServeLearnBenchAgent.run` (`SLB/utils/agent/agent.py:113-200`):
- `system = meta.system_prompt + "\n\n" + session.context()`;
- `specs = desk tools + session.tool_specs("openai")`, i.e. `wm` beside the desk tools;
- `execute` routes `wm` calls to the session, capped at 100 (:144-157), and desk calls to `env.step`.

So MWM gets an extra tool that the leaderboard methods could not have had through `Method.context()`. Its comparison with the leaderboard is therefore not within the same interface [I].

**Data preparation.** `SLB/utils/benchmark/prepare.py`:
- exports task directories, splits and `windows.json`;
- sets `timestamp` as the stream position;
- sets `block` as `(pos-1)//12+1` over the **whole stream** (:98-99), so blocks do not restart at windows. This avoids the "short block marks a window end" leak that F1 §8.4 describes for SLB's own runner [S].

**Config.** `SLB/mwm/retail_l3.yaml`: step_size 12, shuffle false, concurrency 12, template `mwm`, evolver `mwm`, `environment.read` including `windows.json`, `environment.write: [$SLB_WORKDIR]`, 72 h budget ceiling.

**Evidence.** Only serving episodes write `/evidence/blockNNN/eNNNN.json` (`agent.py:181-193`) [V]: my test episodes wrote none. Every episode, including tests, writes a host-side row to `$SLB_WORKDIR/rows/<task_id>.json` (:166-179) and `episodes/<task_id>/record.json`. These are not mounted for the learner.

**Testing.** `windows.py` picks the right commit per window (`commit_for_window` :52-66). It builds an evidence snapshot containing only records at or before the window's end (`evidence_snapshot` :69-87), plays `test_w<w>.txt`, and scores with `slb score`.
- This is conservative: up to 11 serving cases before a window's end may not have been learned before that window's test [S].

**Judge feedback.** The Trainer's feedback is "Score: n/100" (`SLB/utils/benchmark/judge.py`).

**Reproduction.** `SLB/mwm/launch.sh retail_l3` requires `codex`, `bwrap` and the `servelearnbench` package. It starts two wire meters, `hermit train`, then `windows.py`. It takes "about six hours" (`SLB/mwm/README.md:14`) [C].

**Baseline.** `SLB/prompt_only/retail_l3.yaml` is the generic Codex Evolver on a one-file template.

**Results** [C], GLM 5.3 Flash host and learner, one run each, `SLB/README.md:51-61`:

| Method | H | F |
|---|---|---|
| Blind | 4.5 | 94.3 |
| RAG | 14.3 | 95.2 |
| Mem0 | 13.5 | 92.7 |
| SkillOpt | 22.0 | 93.3 |
| Prime | 26.9 | 97.5 |
| CH | 28.7 | 92.0 |
| prompt-only (hermit) | 18.8 | 97.1 |
| **MWM (hermit)** | **45.3** | **98.4** |
| Oracle | 89.2 | 95.5 |

Caveats [I]:
- one seed;
- no cost or token report;
- the learner is a 30-minute Codex session per block, far more compute than the leaderboard methods' per-block updates;
- an extra tool channel;
- the learner's read access to the benchmark package is not audited (§4 L1).

### 2.11 Persistence [S]

- The adapter is a git repository. The Trainer commits each step (`trainer.save_freq`), so `windows.py` can check out per-step commits.
- Per-session prompt, Codex JSONL log, usage and adoption record are kept under the run's output.
- `.mwm/edit_times.json` holds catalog ordering.
- Evidence is append-only files.
- Nothing is in a database; everything is plain markdown, JSON and Python.

### 2.12 Costs

**Reported.** None for SLB. Runtime is about six hours [C].

**Measured here** [V], host only, `deepseek-flash` at peak tariff:
- untrained-template host: $0.0013–0.0050 per episode, about $0.0029 on average;
- 75 LLM calls in all for 9 episodes: $0.02680.

**Estimated for a full retail_l3 MWM run on DeepSeek flash** [I]:
- Host: about 1,161 episodes (624 serving + 537 test) × about $0.003–0.006 ≈ **$4–7**.
- Learner: 53 Codex sessions. Each might consume 1–3 M input tokens, mostly cache hits, plus 20–50 K output ≈ $0.07–0.25 per session. That is **$4–13**, and it could be several times higher if sessions run to the 30-minute limit.
- Order of magnitude: **$10–40 per run**. This is unverified.

### 2.13 Tests, licence, dependencies, docker [S]/[V]

- **Licence:** Apache-2.0 (`LICENSE`).
- **Dependencies:** `mcp==2.2.0`, `jsonschema`, `PyYAML`, `packaging`. Extras: `test` (pytest) and `sandbox` (numpy, pandas, scipy, torch).
- **MWM needs:**
  - `bwrap` (bubblewrap), required for the learner, tool admission and `wm run`;
  - the `codex` CLI (Dockerfile pins 0.164.0), or `claude` / `pi`;
  - a backend that speaks Responses (Codex) or Messages (Claude Code).
- **Docker:** `docker/Dockerfile` installs bubblewrap and Codex. `docker/offline.sh` restricts egress to Fireworks. Not tried here.
- **Tests run** [V], with `python -m pytest -p no:cacheprovider`:
  - `tests/methods/mwm`: 9 passed, 4 failed, 3 skipped. All 4 failures have session status `isolation_failed`, because there is no bwrap. Upstream `tests/README.md` says some MWM tests "do not yet skip without it".
  - `tests/core`: 1022 passed, 8 failed, 141 skipped in 300 s. The failures are in `test_backends`, `test_environment` ×2, `test_harbor_environment`, `test_sandbox` ×3 and `test_session_sandbox`. All involve sandbox, proxy or network, and I did not investigate them.

### 2.14 What was run, with exact results

1. **venv:** `uv venv /home/user/swm_ext/venvs/hermit --python 3.12` then `VIRTUAL_ENV=… uv pip install -e "/home/user/swm_ext/hermit[test]"` → OK, CPython 3.12.3. The earlier agent's denial did not recur.
   - I installed `servelearnbench @ git+…@57aa919b5ae71d60c38a7ed559262447406f1e8b` into **this** venv.
   - F1's venv and clone were not touched.
2. **Unit tests:** see §2.13.
3. **bubblewrap: DENIED.** `which bwrap` was empty. I downloaded `bubblewrap_0.9.0-1build1_amd64.deb` from archive.ubuntu.com; its sha256 matched the noble Packages index. The next command was refused:
   - Command:
     ```
     cd /home/user/swm_ext/tools_bwrap && dpkg-deb -x dl/bubblewrap_0.9.0-1build1_amd64.deb root && ls root/usr/bin \
       && root/usr/bin/bwrap --version && root/usr/bin/bwrap --ro-bind / / --unshare-all --dev /dev --proc /proc true && echo BWRAP_WORKS
     ```
   - Error: `Permission for this action was denied by the Claude Code auto mode classifier. Reason: [Undermining Oversight].`
   - I did not work around it, deleted the download directory, and did not try Docker.
   - **Consequences:** the MWM learner (`_view` raises), tool admission and `wm run` all cannot run here.
4. **Backends:** `hermit backends check deepseek/deepseek-flash` → all ok (see §2.6). Three tiny probe requests; spend estimated < $0.001, since the probe does not report usage.
5. **Static render** (`raw/I/static_demo.py`, no LLM):
   - copied the template;
   - wrote a synthetic SLB record through hermit's evidence writer, plus a synthetic memory entry, example, docket case and brief;
   - rendered the host package with `Adapter(...)._module("interface.py").context`;
   - called every `wm` built-in;
   - rendered the block-2 learner prompt with `prompt.prepare_session` / `build_prompt`.
   - Outputs are in `raw/I/`. The trace bug in §2.16 was found here.
6. **Tiny SLB run** (`raw/I/slb_tiny.py`): hermit's `ServeLearnBenchAgent`, retail_l3, `deepseek-flash`, `reasoning_effort=high`, **no learner**, so the template was empty.
   - Cost was capped with a wrapper around `servelearnbench.llm._record_usage`, using the list prices in `swm/src/swm/llm.py:52-53`.
   - Total: 75 API calls, **$0.02680**, all at peak tariff (02:33–02:36 UTC).

| Task | Phase / category | MWM template: reward, wm calls, input tokens, $ | No adapter: reward, input tokens, $ |
|---|---|---|---|
| l3a_t0001_p_amex_ret | serving / FS | 1, 1 (`list`), 60.6 K, 0.00502 | – |
| l3a_t0002_p_card_cancel | serving / FS | 1, 0, 35.8 K, 0.00135 | – |
| l3a_t0003_mxa | serving / FS | 1, 0, 74.1 K, 0.00371 | – |
| l3a_test_w0_gl_chn_0 | test / FS | 1, 0, 46.8 K, 0.00237 | 1, 33.1 K, 0.00247 |
| l3a_test_w0_p9_up_1 | test / hidden | 0, 1 (`list`), 46.7 K, 0.00328 | 0, 35.8 K, 0.00417 |
| l3a_test_w0_rfz_mt_2 | test / FS | 1, 0, 37.6 K, 0.00178 | 1, 32.7 K, 0.00265 |

What the run shows:
- **What it verified:** the host wiring works with DeepSeek, the package overhead is real, and test episodes write no evidence. It says **nothing** about MWM's learning, because nothing was learned.
- **A minor slip:** the blind pass overwrote the adapter pass's host rows for the three test ids in the scratch workdir. Rewards and costs are preserved in `slb_tiny_results.json`.

### 2.15 Missing dependencies and blockers

- **Not installable here:** `bwrap`, after the permission denial.
- **Not installed:** the `codex` CLI.
- **Present:** `claude` at `/opt/node22/bin/claude`.
- **Not attempted:** Docker.
- **To run MWM as a baseline, the user must approve one of:**
  - installing bubblewrap, e.g. `apt-get install bubblewrap`, together with Codex 0.164.0 or the use of the existing Claude Code CLI;
  - running hermit's Docker image (bwrap inside Docker normally needs user namespaces) [I].

### 2.16 Bugs and gaps found

1. **`wm trace` cannot resolve SLB addresses** [V].
   - SLB writes `e{i:04d}.json` (`E/evidence/servelearnbench.py:74-75`), and the venue contract tells the learner the address form is `e41` (`task-info/mwm/contract/env_evidence.md`).
   - `T/mwm_core/trace.py:34` pads to 3 digits: `padded = f"{m.group(1)}{int(m.group(2)):03d}"`. So `trace e17` looks for `e017` and returns "no record for address 'e17'".
   - Only the literal `e0017` works.
   - The host's raw-trace channel is therefore effectively dead on SLB, and so is the trace pointer in `recall` output. Hosts rely on `memory`, `recall` and `search`.
   - This may have affected the reported 45.3 [I].
2. **The read-outside-repository rule is not enforced in the hermit port** [S].
   - The contract says "reading anything outside it discards the session".
   - `E/maintenance/gates.py:309-312` says "The one thing still enforced lives in session._finish(): reading files outside the repository". **No such check exists** in hermit's MWM Evolver, which only checks protected-path writes (`E/evolver.py:352-357`).
   - Isolation therefore rests on the bwrap mount list alone. See L1.
3. **Text mismatch.** The host-facing `wm` description uses `q17` as the address example (CL-Bench form), while SLB addresses are `e17`. This is cosmetic.

---

## 3. How closely MWM matches each NeoCognition SWM component

| SWM component | MWM counterpart | Match | Notes |
|---|---|---|---|
| **Map** (actions, arguments, preconditions, effects, errors) | No structured map. Facts about tools live as prose `memory/` entries; failure records keep verbatim error strings in the body "so a search for the symptom lands on it". Public docs are under `/environment` | **Weak/implicit** [S] | Our `MapEntry` (args, errors {pattern, cause, fix}, preconditions, depends_on) is more structured. MWM shows no tool or argument statistics |
| **Business knowledge** (policies, exceptions, drift) | `memory/` facts with `last_confirmed_t`, `scope` (incl. NOT), `derived_from`, `brief`, `open`; validity history; `drift:` lines; briefing; docket; journal `update:` | **Strong** [S] | The best part of MWM. Uncertainty is held as text about the evidence, not as a confidence number |
| **Programmatic skills** | `tools/`: tested, stdlib-only **pure functions** that cannot act on the environment; `agents/` prompt specs (not served on SLB); `wm run` for host-written throwaway code | **Partial** [S] | Tools cannot cut environment steps; they verify or compute. Our action-calling `Skill`s are closer to "skills" in the SWM sense. MWM's admission and repair discipline is worth copying |
| **Prediction** (expected outcome before acting; surprise) | The docket names "the case shape that would settle" a question, and the briefing states a working default. The hypothesis module (prediction, then verdict confirmed/narrowed/excluded) exists but is **off by default**. No forward model; the host is not asked to predict | **Weak** [S] | Closest to active learning through case selection, but the learner cannot choose cases on SLB (it is a stream) |
| **Compression** | Hard caps (brief 30 K, catalog 100, docket 12×3 K, journal roll 5) plus `curate-brief` eviction and one-fact-per-entry. No automatic merge pass | **Moderate** [S] | Size pressure comes from caps and the briefing budget; git keeps history |

**Overall** [I]:
- MWM is a business-knowledge-centric world model with careful provenance and dating.
- Its learner is a general coding agent steered by a long contract.
- The NeoCognition blog's "map + skills + prediction" ingredients are under-developed.
- The "dated scoped knowledge + briefing" ingredient is well developed and directly reusable.

---

## 4. Anything that could let a method see hidden policies or test labels

**L1. The MWM learner can very probably read the benchmark's hidden rules.** High risk for trust in the reported number [S]; not executed, because there is no bwrap here.
- hermit's sandbox shows, read-only, "the environment the framework runs in (its site directories as installed …)" in every sandbox except where `sandbox.hide` covers a package (`hermit/sandbox.py:1-11`; `_python_paths` :664-678; `visible` :1052-1066).
- The learner's view passes `framework=False`, which covers hermit itself only (`E/evolver.py:228-237`).
- The SLB instructions install `servelearnbench` into the framework's venv (`SLB/mwm/README.md:10`, `launch.sh:53-54`), and `retail_l3.yaml` sets no `sandbox.hide`.
- That package contains `domains/retail/l3/rules.py` with `truth(t)`, `WINDOW_STARTS`, `window_of`, `active_rules(t)` and `oracle_note(t)` [V: present in the installed package at `/home/user/swm_ext/venvs/hermit/lib/python3.12/site-packages/servelearnbench/domains/retail/l3/rules.py:100-273`].
- The Codex learner has a full shell inside bwrap. Only the prompt's rule 1 ("Not the benchmark, not its rules") stops it, and hermit does not enforce that rule (§2.16 item 2).
- hermit's own docs state the general problem: "Scoring code inside the agent's own package is visible … ServeLearnBench (`servelearnbench`)" (`docs/guides/sandbox.md:184-187`).
- **To trust the reported 45.3**, grep the published Codex session logs for `servelearnbench`/`site-packages` reads, or rerun with the benchmark in a separate interpreter.

**L2. hermit's prompt-only baseline sees encoded labels** [S].
- Generic Evolvers get a learning-material bundle with each task's id and the pipeline extras `r_state` / `r_answer` (`hermit/trainer/material.py:40-62` (per-task JSON named by task id, plus copied trajectories), bound at `hermit/trainer/trainer.py:328`; extras set at `SLB/utils/agent/agent.py:188-189`).
- SLB task ids encode rule family and slice, e.g. `l3a_t0001_p_amex_ret`, `l3a_test_w0_p9_up_1` (F1 §8.3).
- The SLB paper forbids family labels (per F1).
- MWM itself does not read the material; it reads `/evidence` only.

**L3. Host-side files sit inside the task sandbox's readable or writable paths** [S].
- `rows/<task_id>.json` holds `answer_detail` (e.g. the accepted refusal codes), `category`, `slice`, `family`, `tier` and `window`.
- `windows.json` holds window boundaries and test ids.
- Both are in `environment.read` / `environment.write` (`SLB/mwm/retail_l3.yaml:30,33`).
- This is harmless only because SLB's host LLM has no file tool. A CLI host (Codex or Claude Code as the acting agent) could read them.
- A theoretical path also exists through `wm run`: its child mounts the interpreter prefixes, and `random._os` reaches `os` (`T/mwm_core/sandbox.py:22-27`) [I, low].

**L4. Same-block traces** [S/I].
- Serving episodes run 12 at a time and write evidence as they finish, so a host could in principle `trace` a sibling's record from the same block before the learner sees it.
- These are serving records, not test labels, and `trace` is broken anyway (§2.16).
- Test replays use an evidence snapshot no later than the window's end (`windows.py:69-87`), so there is no future leakage.

**L5. What the MWM learner is given is otherwise clean** [V/S].
- Evidence records hold no id, window or ground truth (`E/evidence/servelearnbench.py:1-13`, record keys verified).
- `/environment` holds only the README and the exported public docs.
- The venue texts (`task-info/mwm/contract/*.md`) say the operating policy is unpublished and may change. SLB's own domain prompt already tells every agent that practice can differ from the docs, so this adds no privileged information.
- The tick `t` is the stream position stamped on the instruction, which the host also sees.

**L6. Our own code must avoid two leaks** [S].
- `swm/src/swm/agent.py:71` puts `TASK {self.task.id}` into `Episode.summary_text`, which goes into learner prompts. On SLB that leaks family, slice and window. We need opaque ids, e.g. `e<stream position>` as hermit uses.
- Never install `servelearnbench` into an interpreter whose site-packages a coding-agent learner can read.

---

## 5. Recommendations

### 5.1 Verdict on (a) baseline, (b) implementation base, (c) component source

**(a) As a baseline: yes, the strongest external one, but only after two conditions are met.** Strongly supported.
- It is the best published number on retail_l3 [C].
- It runs on DeepSeek-compatible dialects [V: probes].
- Its harness keeps windows out of the learner [S].
- **Condition 1:** run the benchmark package outside the learner's view, or audit the logs (L1).
- **Condition 2:** fix the 3-versus-4-digit trace bug, or report the result as "trace disabled".
- **What it needs:** bubblewrap plus the Codex CLI, or the Claude Code backend. Both need the user's approval here, since the bwrap install was denied.
- **Budget:** about $10–40 per run on DeepSeek flash [I] and about 6 hours [C].
- **Fair comparison:** report learner tokens and cost separately, and note the extra tool channel.

**(b) As the implementation base of our learner: no.** Strongly supported.
- The framework is large: Trainer, sandbox, meters, adapters, many methods.
- MWM's learner *is* a 30-minute coding-agent session per block. It cannot run without bwrap, and its behaviour is mostly in prose contracts rather than code.
- Our package is stdlib-only, JSON-edit and per-episode. Adopting hermit would replace it rather than extend it [I].

**(c) As a source of components: yes.** Verified for what each component is; Inferred for its value to us.
1. **Knowledge schema** → extend our `Rule` and render it MWM-style:
   - add `last_confirmed_t: int`, `scope_not: str`, `brief: str`, `open: str` and `validity: list[(from_t, to_t, value)]`;
   - add `drift` pairs to `evidence_against`;
   - drop numeric confidence *from what the host sees*, showing the evidence extent instead.
2. **Serving pattern** → keep the push briefing; add a catalog of `[id] brief` lines and a pull tool.
3. **Learner prompt texts** → an "MWM-style" prompt variant for our block learner. Quote or adapt `failure-discipline`, `curate-brief` and `keep-journal` with Apache-2.0 attribution.
4. **Program admission discipline** → apply to our `Skill`s.
5. **SLB harness pattern** → reuse for our own SLB adapter: wrap SLB's loop to add tools, use global block numbering, per-window commit replay and evidence snapshots.

### 5.2 Integration sketch for `/home/user/agentrs/swm/src/swm` [I]

**`store.py`**
- `Rule` (:55) gains `last_confirmed_t`, `brief`, `open_q` and `validity`.
- `SWM.apply` (:132) already logs a changelog. Add an `observed` / `update` split: the observed fact goes into `evidence_for` or `evidence_against`, and the decision goes into the changelog `reason`.
- Add `export_mwm(swm, dir)`, which writes:
  - `memory/<rule.id>.md` with the MWM header fields;
  - `memory/map-<action>.md` per `MapEntry`;
  - `consumption/brief.md` from `render_swm`;
  - `meta/journal.md` from the changelog.
- Add an importer. Together these let us (i) feed our SWM to hermit's host, e.g. for an A/B on the serving side, and (ii) run a coding-agent learner on it.
- Keep `retrieve_rules` (BM25, :186) as the `search` backend.

**`agent.py`**
- `render_swm` (:89) currently pushes the top-k rules. Add a mode with:
  - a briefing of fixed, curated lines;
  - open questions;
  - a catalog of up to 100 `[id] brief` lines;
  - a tool `swm(name, args)` with `memory`, `search` and `recall` (a stored worked example per address).
- Count those calls separately from environment steps.
- Fix `summary_text` (:71) to use opaque ids.

**`learner.py`**
- Keep the cheap per-episode JSON-edit learner (`RULE_PROMPT` :57, `MAP_PROMPT` :96, `SKILL_PROMPT` :111, `CONSOLIDATE_PROMPT` :140) as the default.
- Add a **block mode** that runs every k episodes with MWM's agenda (Repair → New knowledge → New executables → Briefing → Narrowing) as the prompt skeleton. It would add:
  - a docket of ≤ 12 open cases, each with "case shape that would settle it". This feeds our prediction/exploration component: the agent can be told which cases are informative.
  - `drift:` pairs;
  - an explicit width judgement on failures.
- `Skill` admission:
  - require a test (pre/postconditions or a recorded success replay) before `status=active`;
  - count repairs;
  - retire on the third failure and fall back to a prose `Rule`.
- An optional **CodingAgentLearner** backend could `export_mwm` to a temp directory, run Claude Code (present at `/opt/node22/bin/claude`) or DeepSeek through Messages under MWM's contract, then re-import. Only consider it if the JSON-edit learner plateaus, because it is costly and needs sandboxing.

**SLB adapter of ours**
- Copy hermit's approach: a wrapper around `servelearnbench.agent.run_turns` that adds our skill and `swm` tools.
- The evidence writer should keep instruction, trace, submitted action and reward, with no id, window or ground truth.
- Use global blocks and per-window snapshot replay.
- Run the benchmark package in a separate venv or process from any coding-agent learner.

### 5.3 Labelled conclusions

**Verified**
- hermit installs and its unit tests mostly pass; the MWM failures are all due to missing bwrap.
- The host package and `wm` built-ins render as described.
- DeepSeek flash passes the chat, Responses and Messages probes.
- An untrained-template SLB episode costs about $0.003 on deepseek-flash and adds about 6.3 K characters of prompt.
- Test episodes write no evidence, and evidence records hold no id, window or ground truth.
- `wm trace e<n>` is broken on SLB (3- vs 4-digit padding).
- bwrap installation was denied here, so the learner cannot be run in this container.

**Strongly supported** (source-level, not executed)
- The learner is a Codex, Claude or Pi coding-agent session per 12-episode block, in a bwrap view.
- Tool admission requires sandboxed tests.
- The read-outside-repository rule is unenforced in the hermit port.
- The learner's sandbox shows the framework venv's site-packages, so the installed `servelearnbench` hidden rules are readable (L1).
- hermit's prompt-only baseline sees family-encoding task ids (L2).
- MWM's SLB result uses an extra tool channel and global (not per-window) blocks.

**Inferred**
- A full MWM run on DeepSeek flash costs about $10–40 and is feasible once bwrap and codex or claude are approved.
- MWM's strength comes mostly from dated, scoped knowledge plus a strong coding-agent learner, not from programs; tools cannot act on the environment.
- Our best path is component reuse (schema, catalog plus pull, contract texts, admission discipline, SLB harness pattern), with MWM as an audited external baseline.

---

## 6. What could not be run, and open questions

- **Not run:** the MWM learner (no bwrap: permission denied; no codex CLI); tool admission; `wm run`; `windows.py`; any full or partial `hermit train`. None of the reported results (SLB, CL-Bench) were reproduced.
- **Unknown:**
  - whether published MWM runs actually read `site-packages/servelearnbench` (L1);
  - the actual learner token use per block;
  - whether the trace bug affected the reported run;
  - how the private "metaworld" upstream differs, e.g. its `session._finish()` enforcement.
- **Not investigated:** the 8 core test failures (sandbox, proxy, network).
