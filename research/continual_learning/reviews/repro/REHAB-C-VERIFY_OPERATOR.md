# REHAB-C-VERIFY — claim 8: were REHAB-VERIFY's operator corrections applied (process-global RNGs, train/eval flags)?

Code read: `cam_rehab/C/rehab_c/rehab.py:501-557` (GovernorC), `cam_rehab/C/rehab_c/mechagent.py:73-107`,
`cam_rehab/B/rehab_b/adapter_a.py:60-90`, `cam_rehab/B/rehab_b/operator.py:158-340, 470-490` (all @ 2a3849285, unchanged
since 6669006ba); tests `tests/test_cam_rehab_c.py:102-146, 213-221`. Reviewer adversarial battery (own code):
`code/REHAB-C-VERIFY/adv_operator.py`, `adv_operator2.py`; outputs `results/cam_rehab/VERIFY-C/adv_operator{,2}.json`,
logs `code/REHAB-C-VERIFY/logs/adv_operator{,2}.log`. Method: drive a governed agent (seed 105) through public
episodes, re-seal (operator.adopt), make ONE write outside the operator, send the next public event; detected iff
BypassError. Each perturbation on a fresh agent. REHAB-C's own tests: 5/5 selected pass (`-k "global_rng or
empty_write_set or governed_equals or mech_gated_governed or rex_readout"`, CPU 98, 30 s,
`logs/pytest_rehab_c_subset.log`).

## Verdict: REPRODUCED-WITH-NARROWER-SCOPE

The two corrections are applied and work [CODE rehab.py:512-516; mechagent.py:83-85; EMP-ours adv_operator.json]:

| write outside the operator | governed rehab | governed mech |
|---|---|---|
| Python global RNG consumed (`random.random()`) | DETECTED | DETECTED |
| numpy global legacy RNG consumed | DETECTED | DETECTED |
| torch global RNG consumed | DETECTED (REHAB-B already sealed it) | DETECTED |
| model root `.training` flipped | DETECTED | n/a (no torch module) |
| one leaf submodule `.training` flipped | DETECTED | n/a |
| frozen reference snapshot `.training` flipped | DETECTED | n/a |
| parameter +1e-6 in place; optimiser lr x1.01 | DETECTED; DETECTED | — |
| betting state r_n += 1; ctx memory entry added | betting state: detected by REHAB-C's test (evaluation block) [CODE tests/test_cam_rehab_c.py:136-145]; ctx memory: NOT detected (below) | DETECTED; DETECTED |
| MechLearner NIG statistics h[0] += 1e-6 (after 20 episodes) | — | DETECTED |

REHAB-C's test covers only the Python RNG and `model.eval()` [CODE tests/test_cam_rehab_c.py:118-133]; the numpy /
torch and submodule cases above are the reviewer's additions and pass.

Coverage gaps (counterexamples, executable: `adv_operator.py`, `adv_operator2.py`) [EMP-ours]:

| write outside the operator (governed rehab) | detected? | why it matters |
|---|---|---|
| entry added to the kNN context-prior memory `agent.ctx` | **NO** | p_ctx is the base distribution of CAM's executed policy [CODE camrehab/agents.py:324]; one fabricated entry moved p_ctx by up to 0.50 probability mass on a fixed decision (0.158 -> 0.661 on candidate 0), undetected even across an evaluation block's seal checks |
| value of an existing context-memory entry modified | **NO** | same |
| entry added to the retrieval memory `agent.retr` | **NO** | used by `predict` / retrieval estimates |
| experience-store record modified in place (`goal[0] += 1`) | **NO** | the store feeds replay / anchors / retention sets |
| archived raw record modified in place (`Record.cands[0] += 1`) | **NO** | the archive's digest is `repr(GrowList)` = count + hash of item ids only [CODE rehab.py:70-89]; backfill / re-versioning reads the contents |
| `model_init` (param_init evaluation copy) `.training` flipped | **NO** | not in GovernorC._modules() [CODE rehab.py:519-524]; affects only the param_init evaluation policy |
| MechLearner config field changed (mech) | **NO** | `digest = ml.state_dict()` does not include cfg [CODE mechagent.py:75-76] |

So REHAB-C's methods sentence "one audited, hash-chained transaction per learning event over ALL learned state" is
not literally true for the rehab arm: the episodic memories that set its executed policy's prior, the experience
store, and the CONTENTS of archived records are outside the seal (MechAgent does register its memories). None of
these gaps is exercised by REHAB-C's code paths outside the operator as far as code reading shows (the bitwise
governed = ungoverned equivalence on markov seeds 0-4 holds), so no reported number is affected; the gap is in the
guarantee, which is what the operator is for.

Recommendation: register `ctx`, `retr` (as MechAgent does) and the experience store in GovernorC; digest archive item
contents (or freeze arrays with `flags.writeable = False`); add `model_init` to `_modules()`; extend the test to numpy /
torch RNGs and to the memories.
