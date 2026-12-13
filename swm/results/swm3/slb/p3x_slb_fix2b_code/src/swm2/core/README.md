# swm2.core: the integrated SWM v2 system

`SWMv2` joins the knowledge repository (`swm2.knowledge`), the world model (`swm2.wm`), the skills slot and a run
journal into one learning loop:

- **L0** runs on every action and uses no LLM.
- **L1** is in-task. It makes one cheap learner call on a surprise or a repeated error.
- **L2** runs after each task.
- **L3** runs every K tasks: consolidation, briefings and the skills hook.

See `system.py` (`SWMv2`, `SWMConfig`), `plugins.py`, `skills_slot.py`, `metering.py`, `fakes.py` and `audit.py`.
The tests are under `swm/tests/swm2/core/`.

This file documents the APIs added in Phase II wave 2 for other teams and runners, and the Round-2 changes
(ARCHITECTURE_V2 §14).

## Protocol change R2.0 (2026-12-10): the executor runs under the benchmark's own budget

This is a harness change, not a learning change. It applies to every condition, including no-learning and plain
baselines. Results from before and after it are not comparable, and every baseline is re-run under it.

- **Before.** Round-1 acceptance runs on AutomationBench (live A, E, H and the A task-score ablation) gave the
  executor 20 turns and 40 primitive actions. That was a cost choice. 19 of 52 A episodes hit the turn cap.
- **Now, on AutomationBench by default.** `ABDev.protocol` = `swm2.envs.ab.AB_PROTOCOL`:
  - **50 turns.** `automationbench/scripts/eval.py` defaults `--max-steps` to 50 ("model responses per task"), and
    the sales system prompt says "~50 tool-using turns".
  - **No action cap.** One turn is one executor response. All parallel tool calls in a response are executed and cost
    one turn (verifiers `ToolEnv.env_response`; `MultiTurnEnv.max_turns_reached` is `len(trajectory) >= max_turns`).
  - **The last turn's tool calls are not executed.** The verifiers rollout checks its stop condition before the next
    `env_response`, so the calls in the 50th response never run. `run_task(..., execute_final_turn=False)` matches
    this.
  - Plugin tool calls (`wm`, `wm_predict`, skills) are executor responses too, and they count as turns.
- **Budget in every observation.** `SWMConfig.show_budget` defaults to True. Every tool result ends with a line like
  `[budget] 37 of 50 turns left (tool calls in the last turn are not executed); 12 actions used, no action cap.`
  (`swm2.runtime.budget_line`). It is appended to the message only; the world model's transition record does not
  contain it.
- **Configuration.**
  - `SWMConfig(max_turns=None, max_actions=None, execute_final_turn=None)` takes `dev.protocol`. Explicit values
    override it, and `max_actions=0` means no cap.
  - Environments without a protocol keep the generic 30 turns and 200 actions.
  - `SWMConfig.protocol(dev)` returns what a run gets. Each episode trace records it under `protocol`, and every
    acceptance `summary.json` records it too.
  - The acceptance harness takes `--max-turns` and `--max-actions`.
- **Cost.** About $0.011 per frozen executor task at most, against $0.0063 at 20 turns, extrapolated from live A's
  ledger (`experiments/p2/r2_cost_estimate.py`, `results/p2_dev/round2/cost_estimate_50turns.json`).

## Learned procedures (R2.1)

- **What a procedure is.** A `procedure` entry is written only by the learner, through the L2 tool
  `kn_write_procedure` (`swm2/learner/procedure_tools.py`; it joins the L2 tool list through
  `PostTaskLearner(extra_tools=...)`). It holds:
  - one-line rule text, the brief;
  - a payload with `trigger`, an optional `expect` and `k`, all in the DSL of `swm2/runtime/procedures.py`.
- **The DSL.**
  - It is parsed with `ast` and evaluated by a whitelist walker, with no `eval`, calls, attributes or subscripts.
  - Variables are computed from the running action trace: reads and writes, by the environment's `is_read`;
    errors; repeats; turns used and left; `budget_used`; and values named in the instruction that are still missing
    from writes.
- **At run time.**
  - `SWMv2.procedures_for(scope)` retrieves up to `procedure_k` active procedures by scope.
  - `ProcedurePlugin` evaluates their triggers after every action, with no LLM call.
  - When a trigger first fires, it injects the procedure's own text as a note. `k` actions later it logs whether
    `expect` held.
  - All of this is recorded in the episode trace under `procedures`: retrieved, fired, compliance, errors.
- **What the system never does.** It never writes a procedure itself. A repository with no procedures produces no
  procedure notes, and both properties are tested.
- **Not in the push catalog.** A procedure is shown only when its trigger fires.
- **Configuration.** `SWMConfig.procedures` (default True) switches the check off.

## L1 gate and chain scoring (R2.5)

- **No L1 call on a successful read, or on an error whose text already states its cause.** "States its cause" is
  generic phrasing such as "is required", "not found", "no … account …", "must be" or "already exists"
  (`swm2.learner.levels.error_states_cause`). Suppressed triggers are counted in `InTaskLearner.gated`.
- **L1 notes diagnose.**
  - The prompt asks for the likely cause only.
  - Sentences that tell the agent to create, update, send, re-run and so on are removed (`diagnostic_only`). They are
    kept in `note_dropped`.
- **Chains are scored by outcome.** `outcome` records:
  - `step_later_ok`: the triggering action key succeeded later;
  - `next_action_ok`;
  - `resolved`;
  - `episode_score`.

  The older `later.changed` field is still recorded.

## Knowledge write policy and episode-scoped retrieval (R2.2–R2.4 integration)

The knowledge-quality team's write policy is in `learner/tools.py` and `knowledge/hygiene.py`
(`archaeology/P2_round2_knowledge.md`). The core wires it in as follows:

- **`SWMConfig.knowledge_write_policy`**: `None` (default; the repository default, `"off"`), `"off"` or `"enforce"`.
  - It is written into `knowledge/repo.json` when the system creates its repository.
  - Under `"enforce"` every transaction (L0, L2, L3, external ingestion) is checked for promotions and for
    identifiers in briefs. The learner tools apply the full policy in either case.
  - The policy is fixed at creation. Opening an existing system with a config that asks for a different policy
    raises `ValueError`; a checkpoint written without the field loads unchanged.
  - Harness flag: `acceptance.py --write-policy enforce`. Each bundle records `write_policy` and `write_refusals`
    (refused learner writes by tag, with a sample).
- **Episode context.** `SWMv2.plugins(task, ..., episode=<evidence id>)` passes `situation(episode)`
  (`{"episode": "<env>:<epid>"}`, using the repository's `episode_scope_field`) to every retrieval: the briefing
  package, the `wm` pull channel (`WMSession(context=...)`) and `procedures_for(scope, context=...)`.
  - `run_task` passes the running episode, so an entry written with `episode_scoped=true` (`Scope.where.episode`) is
    served only in that episode.
  - `KnowledgePlugin(context=...)` records the context in `trace["knowledge"]["package"]["context"]`.
  - With no context (old callers, `digests`), nothing is filtered.
- **L3.** `Consolidator(dedup_method="signature")` (default) passes `method="signature"` to `find_near_duplicates`
  and `find_value_conflicts`.
  - A duplicate group that mixes fact and rule is merged in place (`merge` with the kept entry as the general one),
    because `deduplicate` needs one kind; the op is logged with `"kinds": "mixed"`.
  - Under `"enforce"`, a sibling-scope merge whose new general entry would be born `confirmed` without the support
    `promotion_check` asks for is kept as a hypothesis (`held_as_hypothesis` in the op).
  - `dedup_method="jaccard"` restores the round-1 finders.
- **L2 prompt.** It names each refusal tag (`[outcome]`, `[ids]`, `[duplicate]`, `[scope]`, `[promotion]`) and the
  response to each.
- **Procedures.** `kn_write_procedure` uses the public helpers (`Writer`, `scope_of`, `ids_of`, `obj_schema`,
  `one_line`), so it goes through the same policy.
  - It accepts `distinct_from`.
  - It refuses `episode_scoped`: a procedure is for later episodes, and an episode-scoped one would never be served.
- **Scopes stay `ab/<app>`.** Task-family scopes were considered and not adopted (`PREREG_round2.md`, "Scopes").

### Test fixtures under an enforced policy (round 2, criterion H)

`swm2.core.fixtures.fixture_transaction(repo, message, author="fixture:H")` inserts harness fixtures (H's synthetic
distractors) through the repository API, bypassing the learner write path. The git author must be of class
`fixture`. For that one transaction, the enforced write policy is suspended in memory; `repo.json` is unchanged and
every other `Transaction.validate` check applies. Entries keep their generated statuses, and `authorship_report`
counts the class `fixture` apart from human and learner content. Gap: the knowledge layer has no sanctioned fixture
insert under an enforced policy, so this adapter sets `Repository.config` in memory.

## System root

| path | content |
|---|---|
| `knowledge/` | the repository: a nested git repo, written only through transactions |
| `ckpt/` | world model and state, swapped atomically on `save()` |
| `journal.jsonl` | the run journal |
| `episodes/epNNNN.json` | one file per episode |
| `l3/` | L3 reports |

- `SWMv2.load(root, ...)` resumes from the checkpoint. It loads the world model and restores the repository to the
  checkpoint head with `mode="reset"`.
- Commits made after the last checkpoint are discarded, not reverted.
- The journal line `resume` records `repo_restored` (mode and discarded ref).

## Ingesting episodes run elsewhere: `ingest_episodes`, `ExternalEpisode`, `log`

Use this when another runner, such as the SLB harness, executes the episodes and SWM should learn from them.

```python
from swm2.core import SWMv2, ExternalEpisode

swm = SWMv2(root, config, executor_llm=..., learner_llm=..., l1_llm=..., is_read=env.is_read)
eps = [ExternalEpisode(evidence_id="slb-b1-07", t=7, instruction=text, reward=0.5,
                       transitions=[...],          # swm2.wm.Transition objects, observed here
                       scope="slb/banking")]       # or transition_ids=[...] already observed by the caller
rep = swm.ingest_episodes(eps, label="block 1", surprises=(), save=True)
# rep = {"label", "episodes", "entries", "transitions", "l0": {"commit", "docket"}, "n_surprises", "repo_head"}
swm.log("l2_external", label="block 1", note="L2 session run by the SLB harness")
```

- **What it does.** `ingest_episodes` is L0 only and uses no LLM:
  - it observes any `transitions` and checks that every transition id is in the world model;
  - it registers the evidence ids, so `swm.resolve(id)` returns True for them;
  - it advances `state` (`n_episodes`, `since_l3`, and `t` to the latest episode);
  - it writes one `learner/L0` transaction with one `episode` entry per episode plus the docket for the clustered
    surprises;
  - it writes a journal line `ingest`.
- **What stays with the caller.** L2 and L3: `learn` or `LearnSession`, and `consolidate`.
- **`log(kind, **data)`** is the public journal append for steps the caller runs itself.
- **Agent-visible material only:** instruction, actions and observations, and scalar reward. Never rubric,
  assertions or hidden state.
- **Errors.**
  - Evidence ids must be new and distinct, otherwise `ValueError`.
  - A `label` is required.

## Push-only briefing: `push_package`, `KnowledgePlugin(push_only=True)`

Use this when the agent should receive knowledge only as a pushed briefing, without the `wm` pull tool. One case is a
benchmark whose executor cannot call extra tools.

```python
from swm2.core.plugins import push_package
text, pkg = push_package(repo_or_view, task=instruction, scope="ab/sales", budget_tokens=1500, now_t=t)
```

- **What it builds.** The package has no reach section (`include_reach=False`). Lines that point to the pull channel
  are rewritten (`push_only_text`).
- **Checks.** These are asserted, not assumed:
  - the text is never over budget;
  - `mentions_pull(text)` is false;
  - the text is `""` when the package is empty.
- **Input.** `repo_or_view` may be a `Repository` or a `KnowledgeView`, for example `repo.view_at(sha)` for a
  frozen snapshot.
- **In the loop.** Set `SWMConfig(knowledge_push_only=True)`. The `KnowledgePlugin` then serves `push_package` text,
  offers no tools, and records `push_only` in its trace.

## Read-vs-write classification: `is_read`

- **Why.** The world model treats reads and writes differently. Reads do not change state, and their outcomes are
  not surprises about state.
- **The default** is the WM's name-prefix rule. Environments should pass their own classifier.
- **Passing it:**
  - `SWMv2(root, ..., is_read=fn)` passes `fn` to `WorldModel(is_read=fn)`.
  - It is code, not state, so pass the same function to `SWMv2.load(root, is_read=fn)`.
- **AutomationBench:** use `swm2.envs.ab.ab_is_read`, also available as `ABDev.is_read`.
  - `api_fetch` keys are `<method>_<service>/<route>`. A key is a read if and only if the method is GET, HEAD or
    OPTIONS.
  - `search_api` and `get_base64` are reads.
  - Every other key is a write.
- **AppWorld:** use `AppWorldDev.is_read`.
- **Brief inference.** `WorldModelRuntime.brief` builds `EpisodeState(is_read=wm.is_read)`, so briefings use the
  same rule.
- **Acceptance harness.** `experiments/p2/acceptance.py` passes `env_is_read(setup)` through `make_llms`.

## Shutdown: `close`, `close_all`, context manager

- **`swm.close()`** stops the world model's program sandbox worker (`WorldModel.close`).
  - It is idempotent.
  - The system stays usable; a worker starts again on the next program evaluation.
- **`SWMv2.close_all()`** closes every live system in the process and returns the count. It also runs at
  interpreter exit (`atexit`).
- **`with SWMv2(...) as swm:`** closes the system on exit.
- **Runners.** Call `close()` or `close_all()` when a system is done. The acceptance harness does this after each
  criterion.

## Audits: `swm2.core.audit`

These are read-only and take a `Repository` or a journal path.

- `op_counts(...)`: op name to count. `supersession` counts one per `supersede_old`/`supersede_new` pair; the legacy
  name `supersede` is also counted.
- `supersessions(...)`: one record per supersession (`id` = new, `replaces` = old, author, t, line).
- `authors_by_entry(...)`: entry id to the author of the transaction that first wrote it.

Criteria F and J of the acceptance harness use these functions.

## Cost-ledger pinning (runners under `experiments/p2/`)

Every paid call goes through `swm.llm.LLMClient`, which books to `swm.llm.DEFAULT_LEDGER`. When a runner imports a
frozen snapshot, `DEFAULT_LEDGER` would resolve inside the snapshot directory. Calls would then go unbooked, and the
spend guards would read nothing. So the runners pin the ledger.

- `acceptance.py` and `live_smoke.py` set `SWM_COST_LEDGER` (`setdefault`) to the track ledger
  `swm/results/cost_ledger.jsonl` before importing `swm.llm`.
- In live mode they **refuse to start** unless `DEFAULT_LEDGER` equals that file and the file exists.
- `a_task_ablation.py` refuses unless all of these hold:
  - `SWM_COST_LEDGER` is the track ledger and the file exists;
  - `DEFAULT_LEDGER` agrees;
  - the run id is `p2acc_live_Aabl_<date>`.
- Spend guards read the ledger by run id before every call: `prefix_spend`, the acceptance total cap and the ablation
  `Guard`.
- **For new runners:** set `SWM_COST_LEDGER` explicitly, check `DEFAULT_LEDGER` before the first call, and give every
  call an explicit `run_cap_usd`.
