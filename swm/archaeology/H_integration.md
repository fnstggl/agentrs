# Team H — agentRS integration audit (read-only survey at repo HEAD c07098b)

Written by the orchestrator from Team H's report (an Explore agent that could not write files). Line references are
from that agent's reading; spot-check before relying on them.

## Findings
1. **No chat-completions API client exists in the repo.** `crucible/docs/LIMITATIONS.md:117`: "No API frontier models
   were run." `src/agentrs/harness/inference.py:137 OpenAICompatibleBackend` targets `/v1/completions` and has never
   been exercised. Decision: swm has its own stdlib client (`swm/src/swm/llm.py`) with a cost ledger.
   Reusable pattern: `crucible/src/crucible/agents/llm.py` (`LLMPolicy` L214 with a pluggable backend
   `.generate(messages, max_new_tokens, temperature, seed) -> GenResult`, `ReplayLLM` L134, `prompt_hash` L155).
2. **Environment interfaces**
   - agentrs `Environment` (`src/agentrs/environments/base.py:165`): reset/observe/available_actions/step/verify_outcome.
   - CAM2 `EnvironmentAdapter` (`src/agentrs/cam2/envs/base.py:54`): reset(TaskRef)/available_tools()/step(ToolCall)/evaluate().
   - AppWorld: `cam2/envs/appworld.py:205 AppWorldAdapter` plus a subprocess worker, AppWorld 0.1.3 in a separate venv.
     **Neither the venv nor the data is present in this container.** Earlier result: the frozen LLM and CAM both scored
     0/24 dev tasks, with 96% invalid calls (`docs/CAM2_EXPERIMENTS.md:77,316`).
   - Crucible `Policy` (`crucible/agents/base.py:18`): act(obs, tools) -> {tool, args}. The v4 LLM interface is
     `LLMPolicy(interface="v4")`, and `research/llm_eval.py` has `run_mechanism` (L984) and `run_open_economy` (L1130).
3. **Experience/logging**
   - `src/agentrs/data/schemas.py` (`Transition` L56, `EpisodeRecord` L113, `Provenance`/`Source`) is coupled to the web
     stack and torch.
   - Crucible `research/stats.py` (mean_ci, paired_diff, holm, auc, steps_to_threshold) and `research/accounting.py`
     depend only on numpy and are reusable.
4. **Memory/skills in agentrs** (`memory/episodic.py`, `memory/skills.py`): hand-coded options and n-gram mining. Useful
   as a design reference only; there is no symbolic induction.
5. **Crucible for a later rule-building learner**
   - `rig.hypothesize` (`mechanisms/module.py:428`) together with `mechanisms/evaluator.py:242 score_claims` scores
     explicit causal claims against ground truth (sign, lag, coverage, Brier). This is a ready metric for symbolic rule
     quality.
   - Usefulness families each draw a hidden rule. `ExampleInductor` (`usefulness/agents.py:245`) is a scripted
     rule-inducer control.
   - Protocols: lifetime/transfer/internalisation (`research/protocols.py`). A sealed-set mechanism also exists; the 4.0
     set is spent, so swm needs a new set.
   - OPENWORLD_REPORT: no learner beat the scripted experimenter on the sealed test. Frozen Qwen3-4B scored -0.001
     (idle level); it read gauges every turn and never set a lever.
6. **CAM hooks**
   - CAM2 has no input for demonstrations or external knowledge: it learns from on-policy PPO only, and its
     `Transition` holds recurrent state.
   - The existing injection path is `training/bc.py:106 train_bc` over `Transition(Source.TEACHER)`.
   - A hybrid would need an exporter from swm trajectories to `ToolCall` sequences, plus a new BC warm-start.
7. **Tests**
   - agentrs: pytest with `testpaths=tests`. crucible: a flat `crucible/tests/`.
   - Python >= 3.11 for both. The container runs Python 3.13; torch is not installed.

## Integration decisions (Original)
- swm imports nothing from `agentrs.*` (that would pull in torch and pydantic) and nothing from crucible in the core.
- Crucible is an optional later testbed, used via `PYTHONPATH=crucible/src` (numpy only). The swm agent would be wrapped
  as a Crucible `Policy`, and rules scored with `score_claims`.
- Leakage hygiene for Crucible: never put task ids or family names in prompts (they encode structure), and never call
  `Task.mechanism()` or `score()` inside the learner.
