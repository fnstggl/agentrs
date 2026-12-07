# C6-ISO-15: MEASURE noise keyed by a run noise key (WS-ISO, 2026-12-07)

Branch `c6/iso-mnoise`. Defect C6-ISO-15 (review R-E11v6-3): with `measure_noise = n > 0`, MEASURE drew
`u = rng.uniform_int(params["seed"], tick, STREAM_ENV, 2^30 + slot, 2n + 1)`. Matter on ROCK reads 0, so such a
reading was a deterministic function of the hidden world seed, and the seed generates the hidden laws.

Status: fixed on the branch, for the lead to review and merge. Whether noise may be enabled is still the lead's
decision (the gate in DECISION_LOG / ACCEPTANCE_MANIFEST is unchanged). The follow-ups below apply before any
experiment enables noise.

## Design

* **The draw.** `u = rng.uniform_int(noise_key, tick, STREAM_ENV, 2^30 + slot, 2n + 1)`. Only the first argument
  changed: the stream, the index range (`NOISE_INDEX`) and the bound are unchanged. The world seed is no longer in
  the draw.
* **Where the secret lives: orchestrator-side.** The run secret is at least 16 random bytes
  (`secrets.token_bytes(32)`). It is held with the run's sealed material outside the repository, like the evaluator
  salts. It never enters cfg, params, state, events, the run store, the registry or any repo file.
* **What the simulator gets.** Only the uint32 key `derive_noise_key(secret, label)` (in `ref/step4.py`). This is
  sha256 with a domain tag and a length-prefixed secret. The label is run-local and public (run id, world slot),
  never the world seed.
* **How the key is supplied.** It is an input to the simulator, like params:
  * ref: `ref.step(..., noise_key=k)` / `step4.step_v4(..., noise_key=k)`.
  * jaxb: a params-layout entry `m4spec.NOISE_KEY`, added by `params_to_jax(cfg, p, noise_key=k)`,
    `to_jax(..., noise_key=k)` or `with_noise_key` (shape [B] in a batch). It is a backend-layout entry like
    `rx_valid` / `src_valid`, not a schema param, so it is never hashed, serialised or stored, and `to_numpy` /
    `unpad_params` drop it.
  * kernel: `resolve_step(backend, noise_key=k)` binds the key for `runner.run` and
    `RunStore.replay / verify / resume` (all of which already take `step_fn`). The store writes nothing new.
* **Replay and restore (E1).** A tick is a pure function of (cfg, params, state, actions, utter, key). The same key
  therefore reproduces a run bit for bit, on either backend. The orchestrator supplies the key again from the sealed
  secret.
* **Isolation (E11 model).** The key sits with params on the simulator side:
  * it is in no state, event, param or observation layout;
  * `env.public.RUN_SECRETS = ("noise_key",)` is part of `WITHHELD`, so `public_params` strips it and `observe`
    refuses it;
  * a learner sees only noisy readings.
* **Fail closed.** With `measure_noise > 0` and no key:
  * ref raises `ValueError` at the first successful MEASURE. Ticks without a MEASURE need no key; this keeps the
    generator's no-agent admission run working.
  * jaxb, which cannot raise inside a traced step, refuses to trace.
  * Nothing falls back to the seed.

  With `measure_noise = 0` (every family), any key is ignored.
* **Evaluator side.** `gen.identify` (the N13 identifiability gate, run at admission) MEASUREs with a fixed
  `GATE_NOISE_KEY = 0`:
  * its readings never leave the evaluator;
  * the true program and each alternative are read on the same ticks by the same slot, so the noise is common-mode
    and the verdict does not depend on the key;
  * admission of a noisy family picks the same world as before the fix.

## Proposed contract amendment (lead)

* v4 3.4 / N1 / V4-5: "[OPT] `measure_noise = n > 0`: value + u - n, `u = rng.uniform_int(noise_key, tick,
  STREAM_ENV, 2^30 + slot, 2n + 1)`. `noise_key` is a uint32 run key derived by the orchestrator from a sealed run
  secret and supplied to the simulator only (it is not in cfg, params, state, events or the run store). A noisy
  MEASURE without a key is an error on both backends."
* v1.1 section 3: `step(cfg, params, state, actions[, utter], *, noise_key=None)`, ignored except by v4 worlds with
  `measure_noise > 0`. The jaxb params layout may carry `noise_key` (contract v1.1 "Params layouts").
* `env.public.WITHHELD` gains `RUN_SECRETS`.
* Optional, recommended before noise is enabled: the run meta records a commitment
  `sha256(tag || secret || label)` so replay can check that it was given the right secret (see residual 3).

## Evidence

* Tests: `tests/test_iso_measure_noise.py` (13). The noisy cases of `test_jaxb_v4`, `test_ref_v4` and
  `test_jaxb_obs_v4` now pass a throwaway key. Noise-0 tests are unchanged.
* Before/after check, base = origin `c823ab25c` against the branch, same scripts:
  * noise-0 worlds (3 v4 configs x 4 worlds, the 3 M4 families x 2 worlds, a v3 and a v2 config x 2 worlds):
    ref and jaxb trajectory digests over 40 ticks of random actions (40% v4 ids, MEASURE included), final state
    hashes, params hashes, spec hashes and jaxb layout keys are identical;
  * admission of M4-thermal (seed 7,000,001) at noise 0 and at noise 2: identical seed used, params and state hashes;
  * the reviewer's C18' MEASURE differential on M4-regulatory, noise 2: base `["seed"]`, branch with a fixed run key
    `[]`; noise 0 is `[]` on both.

## Residuals and follow-ups (not done here)

1. `env.VecEnv` and the E11 host (`iso/host.py`) take no key yet. A noisy world fails closed there until it is
   plumbed: per-world keys via `with_noise_key` on the pool's padded params (jax path) and
   `ref.step(..., noise_key=)` (ref path).
2. `ref/trackd4.py` (the Track D relay) has no key parameter. It raises on a noisy world.
3. Replay detects a wrong key only through a state hash taken right after a tick with a noisy MEASURE. At trace
   level 3 every tick is hashed, so the wrong key is caught at the first such tick (tested). Below level 3 it is
   caught only if a checkpoint or chunk end lands on such a tick: the reading is reset every tick, the noise has no
   physical effect, and events carry `measure_q` but not the value. A wrong key may therefore pass sparse
   checkpoints, which is why the commitment above is proposed.
4. The key is 32 bits wide and the counter hash is not cryptographic. A learner with offline compute could in
   principle recover the key from about 32 / log2(2n + 1) readings of a known quantity and cancel the noise. That
   reveals nothing about params or the secret (the key is a one-way function of the secret alone). Noise that cannot
   be cancelled would need a wider keyed PRF, which is a contract change.
5. The C18' MEASURE differential is not added to `iso/e11.py` (WS-O). Its step-level counterpart is in the tests
   above. Once a host carries keys, the E11 byte scan could also take the key's encodings as patterns.
6. Historical records keep the old formula: `docs/status/M.json`, `docs/status/CD.json`, and the reviewer's
   `measure_diff_v6.py`. That script reproduces the defect only on pre-fix code; at noise 2 it now raises for want of
   a key.
