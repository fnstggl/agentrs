# Intake signal pilots (workstream EL, 2026-12-06; decision D6-22)

## What was built

* **Signal mode `intake`** (`crucible6/src/crucible6/env/signals.py`, both backends, declared like the other modes):
  per-tick net chemical energy credited to the agent by its own successful REACT, / 16. Computed from the two
  states as `agent_last_denergy + basal_cost + react_cost` on ticks with `agent_last_action == REACT` and
  `agent_last_ok == 1`; equal bit for bit to `crucible6.evalx.l1a2.react_attribution(...)["credited"]` (test on
  fuzzed stress worlds incl. cap spills, endothermic/catalysed reactions and deaths, ref and jaxb backends:
  `tests/test_env_vecenv.py::test_intake_equals_l1a2_attribution_bit_for_bit`). A reaction followed by its reverse
  nets exactly 0 (`test_intake_signal_nets_zero_on_reaction_cycles`). The VecEnv statistic `ep_chem_net` uses the same
  function. Layering note: `env` cannot import `evalx` (dependency order), so the definition lives in `env` and the
  equality is enforced by the test; suggestion for the lead: let `evalx.l1a2` import `env.signals.intake_energy`.
* **Resumable training checkpoints** (review R-K-4; `crucible6/src/crucible6/learn/checkpoint.py`, `FusedTrainer.run
  (ckpt_dir=...)`, `l1_run.py --ckpt-every`): the whole training carry (params, optimiser, learner extra state, update
  and rollout RNG, every world slot's state, last observations, episode-start flags, recurrent state) + curve +
  update count, atomic write (tmp + fsync + rename) with sha256, newest valid checkpoint loaded, world pool re-attached
  and verified by hash. Kill-and-resume is bit-identical to an uninterrupted run (toy task with fresh objects; real
  worlds with the pool) and torn/corrupt files are ignored (`tests/test_learn_checkpoint.py`).
* **Second exploration arm**: `crucible6/src/crucible6/learn/count.py` — episodic SimHash count bonus beta/sqrt(n)
  computed by the learner (counts restart every episode, so the bonus does not decay over training, unlike RND).

RESULTS_PLACEHOLDER
