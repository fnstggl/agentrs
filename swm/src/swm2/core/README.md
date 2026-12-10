# swm2.core: the integrated SWM v2 system

`SWMv2` joins the knowledge repository (`swm2.knowledge`), the world model (`swm2.wm`), the skills slot and a run
journal into one learning loop:

- **L0** runs on every action and uses no LLM.
- **L1** is in-task. It makes one cheap learner call on a surprise or a repeated error.
- **L2** runs after each task.
- **L3** runs every K tasks: consolidation, briefings and the skills hook.

See `system.py` (`SWMv2`, `SWMConfig`), `plugins.py`, `skills_slot.py`, `metering.py`, `fakes.py` and `audit.py`.
The tests are under `swm/tests/swm2/core/`.

This file documents the APIs added in Phase II wave 2 for other teams and runners.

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
