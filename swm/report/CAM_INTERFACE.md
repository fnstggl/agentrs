# SWM ↔ CAM / Crucible integration interface

Status 2026-12-09: the bridge code exists and is tested on CAM2's own test fixture (plumbing only). No CAM training
run uses SWM data yet. Grades: **V** = verified in agentRS source or run here; **O** = our design.

## What CAM2 offers and what it lacks (Team H, V)
- `EnvironmentAdapter` (`src/agentrs/cam2/envs/base.py`): `reset(TaskRef)`, `observe()`, `available_tools()`,
  `step(ToolCall)`, `evaluate()`, optional `snapshot`/`restore`. Tools are `ToolSpec`s with at most one element, one
  enum and one text/json argument, and an `effect` of read | sandboxed | external.
- CAM2 learns on-policy with PPO. It has no input for symbolic knowledge, demonstrations or external memory. The only
  injection path is behaviour cloning, `training/bc.py:106 train_bc` over `Transition(Source.TEACHER)`.
- Earlier CAM2 result on AppWorld: the frozen LLM and CAM both scored 0/24 dev tasks, with 96% invalid calls
  (`docs/CAM2_EXPERIMENTS.md`).

## Bridge 1: SWM runs on any CAM2 environment (implemented, `swm/src/swm/adapters/cam2.py`, O)
- `CAM2Adapter(make_adapter)` is a swm harness `Adapter`. `CAM2Env` is a swm `ToolEnvironment`.
- `ToolSpec` → OpenAI function schema. Element args are strings holding an element id; enum args stay enums; text
  args are strings; json args are objects.
- A tool call is converted to a `ToolCall` and passed to `adapter.step()`. CAM2's own `validate_call` runs inside
  the adapter, so invalid calls never reach the environment, just as in CAM2.
- Observations are rendered as `[eid] role: text` lines plus feedback.
- Tools whose `effect` is `external` are refused, matching CAM2's ToolGate.
- Outcomes come from `adapter.evaluate()`, the benchmark's own evaluator, unchanged.
- Test: `swm/tests/test_cam2_bridge.py`, on `LookupFixtureAdapter`. That fixture is test-only by CAM2's own rule;
  no result is reported from it.
- Running the SWM on CAM2's real environments needs their runtimes. MiniWoB needs BrowserGym and Chromium.
  AppWorld needs its venv and data, which are not present in this container (Team H, V).

## Bridge 2: SWM as a teacher for CAM (interface defined, O)
- `export_bc_jsonl(episodes, path)` writes successful SWM-agent episodes as JSON lines:
  `{task, env, family, seed, instance, calls: [{tool, <arg>: value}], source: "swm_teacher"}`.
- On the CAM side, a converter (to write in agentrs, since it needs torch) replays each call sequence in the
  adapter. It records `Transition(Source.TEACHER)` with CAM's own pointer targets, then calls `train_bc` as the
  warm start before PPO.
- This is condition **J (hybrid)** of the brief: symbolic world model as teacher, sub-symbolic policy as student.
- **Caveat (G, F2 in the critique):** if a frontier model built the SWM, a CAM student trained on its trajectories
  is distillation. It must not be reported as small-model continual learning.

## Bridge 3: SWM rules scored by Crucible (design, O; Team H V for the Crucible side)
- Crucible's `rig.hypothesize` + `mechanisms/evaluator.py:242 score_claims` scores explicit causal claims (sign, lag,
  coverage, Brier) against ground truth. SWM `Rule`s with `kind="causal"` map onto claims, which gives a
  mechanism-recovery metric for the knowledge component.
- Leak rules: never put task ids or family names in prompts, and never call `Task.mechanism()` or `score()` inside
  the learner (Team H).
- The 4.0 sealed set is spent, so a new sealed set is needed before any reported Crucible result.

## What SWM can give CAM that CAM lacks (evidence from this track)
- An explicit, editable store of hidden business rules learned from scalar feedback. On ServeLearnBench, see
  `report/` results once the banking_l1 waves finish.
- An admission-gated skill library. Skills are replayed in a fresh copy of their source task before admission
  (`LearnerConfig.replay_gate`).
- A cost ledger and per-block learning logs, with the exact memory text injected, so the knowledge a CAM student
  was trained on can be audited.
