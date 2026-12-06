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

## Pilot results (validation worlds only; L1-A2 statistics via crucible6.evalx.l1a2.decide)

15M agent-steps per seed (920 updates x 16,384), 4 XLA host devices on CPUs 80-95, L1 pilot PPO hyper-
parameters (ent_coef 0.05), signal `intake`. Level 0 validation pool: 64 worlds; level 3: the L1 pilot
validation set (128 worlds); 2 evaluation episodes per world; WAIT-only deterministic. Read-outs are pilot
diagnostics, not registered decisions.

| arm | seeds | net chem (trained) | survival (trained) | random | frozen | WAIT-only | Track D ceiling | fraction of ceiling |
|---|---|---|---|---|---|---|---|---|
| L0 PPO (intake) | 2 | +28.05 | 147.6 | +0.63 / 129 | +0.95 / 130 | +0.00 / 300 | +2109 / 492 | 1.33% |
| L3 PPO (intake) | 2 | -0.12 | 130.7 | -0.17 / 129 | -0.21 / 129 | +0.00 / 300 | +1154 / 365 | -0.01% |
| L0 PPO+count (intake) | 1 | +33.53 | 156.7 | +0.71 / 129 | +0.81 / 130 | +0.00 / 300 | +2109 / 492 | 1.59% |

L1-A2 tests (hierarchical bootstrap over seeds x worlds; pass = Holm p < 0.05 AND CI95 lower bound > the minimum effect: net chem 25, survival 10):

| arm | test | delta | CI95 | per-seed delta | pass |
|---|---|---|---|---|---|
| L0 PPO (intake) | ep_net_chem_vs_random | +27.41 | [+16.38, +39.53] | +24.5, +30.3 | False |
| L0 PPO (intake) | ep_net_chem_vs_frozen | +27.10 | [+16.50, +38.64] | +24.2, +30.0 | False |
| L0 PPO (intake) | ep_net_chem_vs_wait_only | +28.05 | [+16.70, +40.45] | +25.1, +31.0 | False |
| L0 PPO (intake) | ep_len_vs_wait_only | -152.36 | [-158.23, -146.15] | -154.8, -149.9 | False |
| L3 PPO (intake) | ep_net_chem_vs_random | +0.04 | [-0.73, +0.90] | +0.2, -0.1 | False |
| L3 PPO (intake) | ep_net_chem_vs_frozen | +0.09 | [-0.66, +0.93] | +0.2, -0.0 | False |
| L3 PPO (intake) | ep_net_chem_vs_wait_only | -0.12 | [-0.73, +0.59] | -0.0, -0.2 | False |
| L3 PPO (intake) | ep_len_vs_wait_only | -169.29 | [-171.57, -167.03] | -171.1, -167.5 | False |
| L0 PPO+count (intake) | ep_net_chem_vs_random | +32.82 | [+22.26, +44.17] | +32.8 | False |
| L0 PPO+count (intake) | ep_net_chem_vs_frozen | +32.71 | [+22.80, +43.58] | +32.7 | False |
| L0 PPO+count (intake) | ep_net_chem_vs_wait_only | +33.53 | [+22.86, +44.90] | +33.5 | False |
| L0 PPO+count (intake) | ep_len_vs_wait_only | -143.30 | [-148.10, -138.12] | -143.3 | False |

Training curves (episode-weighted means over 10 windows; training worlds):

* L0 PPO (intake) seed0 (net chem / survival): 1.5M: 3.3/132, 3.0M: 15.1/140, 4.5M: 21.4/146, 6.0M: 32.8/149, 7.5M: 42.0/151, 9.0M: 49.1/153, 10.6M: 54.3/154, 12.1M: 55.2/153, 13.6M: 62.9/157, 15.1M: 66.9/158
* L0 PPO (intake) seed1 (net chem / survival): 1.5M: 6.6/134, 3.0M: 19.4/146, 4.5M: 32.8/152, 6.0M: 41.3/153, 7.5M: 44.8/152, 9.0M: 52.2/158, 10.6M: 61.9/161, 12.1M: 66.3/161, 13.6M: 71.4/162, 15.1M: 69.1/161
* L3 PPO (intake) seed0 (net chem / survival): 1.5M: -0.3/128, 3.0M: -0.3/128, 4.5M: -0.3/131, 6.0M: 0.1/133, 7.5M: 0.1/134, 9.0M: -0.1/128, 10.6M: 0.0/132, 12.1M: -0.2/129, 13.6M: 0.0/127, 15.1M: 0.1/130
* L3 PPO (intake) seed1 (net chem / survival): 1.5M: -0.2/126, 3.0M: -0.1/123, 4.5M: -0.2/132, 6.0M: 0.2/135, 7.5M: -0.3/132, 9.0M: 0.0/134, 10.6M: 0.2/134, 12.1M: -0.1/131, 13.6M: 0.1/130, 15.1M: 0.2/131
* L0 PPO+count (intake) seed0 (net chem / survival): 1.5M: 2.3/143, 3.0M: 2.2/145, 4.5M: 12.2/150, 6.0M: 26.6/157, 7.5M: 32.1/159, 9.0M: 39.0/158, 10.6M: 48.0/162, 12.1M: 48.5/162, 13.6M: 47.1/162, 15.1M: 53.5/165

## Interpretation

* **Learning beyond the controls at level 0.** With the `intake` signal both PPO seeds acquire net chemical energy on
  unseen level-0 validation worlds (+25.1, +31.0 per agent-episode; random +0.6, frozen +1.0, WAIT-only 0): the
  paired hierarchical CI vs every control is far above 0 ([+16, +40]). The training curves rise monotonically and are
  still rising at 15M (training worlds: 67-69), with no collapse. The episodic count arm (1 seed) is a little
  higher (+33.5, CI vs random [+22, +44]) and learned faster early; one seed cannot separate it from PPO.
* **But not at the L1-A2 thresholds.** (1) Net chemical energy misses the preregistered minimum effect (CI lower
  bound +16 to +23 < 25). (2) Survival fails structurally: `intake` does not reward frugality, agents keep spending
  on actions (survival 145-157 < 300 = WAIT-only; survival <= E0 + net chem, so passing needs net chemical energy
  well above the energy spent on actions). The fraction of the Track D ceiling is 1.3% (PPO) and 1.6% (count).
* **Generalisation gap.** Training-world net chem (~67) is >2x the validation value (~28) with 256 training worlds:
  more training worlds are likely needed for an evaluation on sealed worlds.
* **Level 3: no learning** in 15M steps with `intake` either (net chem -0.1, CI vs random [-0.7, +0.9];
  ~0.1 successful REACTs per episode throughout): the default distribution remains beyond this learner and budget.

## Proposed L1-C (not registered, not run)

`python crucible6/scripts/l1c_register.py --level 0 --learner ppo_rnn --mode intake --budget-agent-steps 50000000
--cpu-hours-per-seed 25` (copy: `/workspace/crucible6-runs/intake/proposed_registry_entry_L1C_L0_intake.json`):
Track A, curriculum level 0 declared, signal `intake` declared (resource signal, not observation-only), L1-A2 metric,
rule and evaluator-only sealing verbatim, 5 seeds x 50M agent-steps (~144 CPU-hours), `l1_run.py --level 0 --mode
intake --train-only` with checkpoints. **Pilot prediction under the L1-A2 rule verbatim: FAIL** (survival vs WAIT-only
cannot pass under `intake`; net chemical energy is borderline vs the 25 minimum effect). Decisions needed before
registering: (a) whether the survival gate applies to an `intake` experiment (or a declared signal that also
prices frugality, e.g. viability + intake), (b) budget (curves still rising), (c) a larger level-0 training pool
(generalisation gap), (d) PPO vs the count arm as the treatment (a second count seed first).

## Artefacts

* code: `env/signals.py` (intake), `learn/checkpoint.py`, `learn/count.py`, `learn/train.py` (ckpt), `scripts/
  {l1_run.py (--mode/--ckpt-every/resume), intake_runs.sh, intake_report.py, l1c_register.py}`; tests:
  `test_env_signals.py`, `test_env_vecenv.py` (intake vs L1-A2, cycles), `test_learn_checkpoint.py`, `test_learn_count.py`
* runs: `/workspace/crucible6-runs/intake/{L0-ppo_rnn-intake, L3-ppo_rnn-intake, L0-ppo_count-intake}/` (manifest,
  curves, checkpoints, eval npz, SHA256SUMS) and `report_*.json`


## L1-C after the lead's rulings (supersedes the proposal above)

Entry: `crucible6/docs/status/EL_L1C_entry.json` (protocol `scripts/l1c_protocol.py`, sha256 pinned in the entry;
training code trees pinned). Primary metric ep_net_chem (single definition `env.signals.intake_energy`, used by
both the signal and the L1-A2 harness, which now cross-checks its own attribution every tick: `credit_mismatch` ->
INVALID); tests vs random, frozen and WAIT-only, each with minimum effect 25 (Holm, hierarchical bootstrap over
seeds x sealed worlds, L1-A2 code) PLUS >= 4 of 5 seeds individually positive vs random; survival reported, not
gating (intake does not reward frugality; the WAIT-only gate guarded against survival-by-inaction, which cannot
raise ep_net_chem). 5 seeds x 50M agent-steps, plain PPO, level-0 training pool of 1,024 worlds (built and cached;
pilot validation pool disjoint, not built by registered runs). Sealing as L1-A2: `scripts/l1c_seal.py mint` after
training (new salt, /root/.crucible6_sealed/l1c, level-0 selection over salt-derived candidates, spot checks of
selected AND skipped candidates); `scripts/l1c_score.py` in a separate process. Rehearsed end to end on a scratch
directory (8 worlds, pilot checkpoints, --dry-run): mint, verify, re-mint refused, valid scoring with zero credit
mismatches; the scratch seal was deleted. Launch (after registration only): `bash crucible6/scripts/l1c_launch.sh`
(run-A seeds 0 2 4 on CPUs 24-39, run-B seeds 1 3 on CPUs 40-55, resumable).
