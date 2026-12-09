# clr.evalx — independent evaluator, registry, resumable runner, §11 metrics, negative controls

Owner: EVAL-HARDEN (session 2); since Round 5 EVAL-P5. Contract: `PROTOCOL.md` (v1 by the coordinator) +
`CHANGELOG.md` (v1.1-v1.4). v1.4 adds evaluator-measured resources (`accounting.py`: persistent bytes measured from
the serialised state at every row, self-report check, byte budgets, learner-process CPU from /proc), prequential
scoring, capability tags, reference (oracle / Bayes / trivial) scores, paired sealed seeds, `tuned_from` /
`requires_ready` cells and a read-only learner bytecode cache.
Implements DIRECTIVE Part 5 §11 (A-H), §28 (hardened evaluation), §32 (artefacts). Tests: `tests/test_evalx.py`.

## One command

From `research/continual_learning`, with a manifest at `experiments/<EXP_ID>/manifest.json`:

```bash
export CLR_SEALED_DIR=<a directory OUTSIDE the repository>     # only needed for sealed seeds; mode 0700 is enforced
PYTHONPATH=src taskset -c <your CPUs> env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/<EXP_ID>/manifest.json --register
```

`--register` validates the manifest against DIRECTIVE §32, appends a `registered` event (manifest sha256, git
commit, dirty flag, code digest) to `experiments/REGISTRY.jsonl` and writes `MANIFEST.md`, then runs every
(config, seed) cell. Re-running the same command resumes: finished cells (DONE.json) are skipped, a failed cell is
retried once, then left FAILED. The coordinator commits the manifest; for a pre-registered run, register (and have it
committed) first:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python -m clr.evalx.registry register experiments/<EXP_ID>/manifest.json --runnable
PYTHONPATH=src /workspace/venvs/clr/bin/python -m clr.evalx.registry verify          # hash chain of the registry
PYTHONPATH=src /workspace/venvs/clr/bin/python -m clr.evalx.runner summarize experiments/<EXP_ID>/manifest.json
```

Metrics can be regenerated from the raw artefacts with the current code (writes `metrics.recomputed.json`, never
overwrites the run-time `metrics.json`; SUMMARY prefers the recomputed file):
`python -m clr.evalx.runner remetric experiments/<EXP_ID>/manifest.json`.

A manifest edited after registration is refused by the runner until a deviation is recorded:
`python -m clr.evalx.registry deviation experiments/<EXP_ID>/manifest.json --reason "..."`.

## Manifest (`manifest.json`)

All §32 fields are required: `exp_id, version, question, hypothesis, refutation, git_commit, architecture,
environment, seeds {dev: [ints < 2^31], sealed: n}, budget, dependencies, train_command, eval_command,
expected_outputs, status ("registered"), deviations []`. A runnable manifest adds `cells`:

```json
{"config": "cls-analytic",
 "episode": {"factory": "clr.evalx.episodes:stream_episode",            // or e.g. a clr.bench family wrapper
             "kwargs": {"family": "gaussian_class_incremental", "stream_kwargs": {"n_tasks": 20},
                        "batch_size": 16, "epochs": 5}},
 "learner": {"factory": "clr.evalx.learners:build",                    // factory(public_spec, **kwargs)
             "kwargs": {"key": "analytic", "kind": "relu", "width": 1024, "lam": 1.0}, "seed_from_cell": true},
 "eval": {"persistence": ["mid", "final"], "fresh_reference": true, "recovery_budget_events": 4},
 "seeds": {"dev": [0, 1, 2], "sealed": 1}}                              // optional per-cell override
```

The episode factory is called in the evaluator process as `factory(seed=<cell seed>, **kwargs)` and must return a
PROTOCOL §3 episode (`clr.bench.make` families or `clr.evalx.episodes.Episode`). The learner factory is called in the
learner process as `factory({"in_dim", "out_dim", "kind"}, **kwargs)`; `clr.evalx.learners.build` covers
`AnalyticLearner` (`key="analytic"`) and every `clr.neural.REGISTRY` key. `EvalConfig` fields: see `evaluator.py`.
`leak_answers_to` (opens an answer channel) is accepted only in cells marked `"negative_control": true`.

## What the evaluator guarantees (and what it does not)

- **Process separation.** The learner is a separate interpreter (`python -m clr.evalx.learner_proc`) with a scrubbed
  environment, its own scratch directory, and — when the evaluator runs as root — uid/gid 65534, so the sealed
  directory and the evaluator's files are unreadable at the OS level (`isolation: "uid"`, recorded per run; otherwise
  `"process"`). Messages are a pickle-free JSON + raw-array format (`codec.py`): nothing the learner sends can execute
  code in the evaluator. The learner receives only public training events (x, y, declared public fields), `end_task`
  when the setting declares boundaries, and evaluation inputs. Not a sandbox against a hostile learner with kernel
  exploits; no seccomp / namespaces in this unprivileged container.
- **Queries.** Every evaluation row sends all inputs of all capabilities and splits in one random permutation, cut
  into mixed-context batches, plus canary queries; a fixed per-capability subset is re-sent one sample at a time.
  Single-vs-mixed differences are reported bitwise and within tolerance (`B.batch_invariance`).
- **Failures are explicit.** A failing predict marks its capability cells NaN + `failed` with a failure record;
  nothing is substituted. A learner crash or a training exception fails the cell (FAILED.json, one retry).
- **Evaluator feedback.** A purity probe and the learner's state digest are taken before and after every
  evaluation; any change is flagged (`eval_impurity`).
- **Persistence (E-B11).** save → SIGKILL → fresh process → `load_state_dict` → identical query layout; bitwise and
  tolerance equality reported separately; training continues in the restored process.
- **Leak hygiene.** Static audit (`leakage.py`): undeclared event fields (error), private generator values in public
  fields (error), task-identity surrogate fields (C5 `family:seed` pattern), segment-constant input columns (context
  codes / task descriptors inside x), train/evaluation row overlap. Dynamic: canaries (random answers mixed into the
  answer table; agreement far above chance = the learner obtained answers by some channel).
- **Integrity (§11 A).** If the learner declares `integrity_manifest()`, the evaluator saves the state every row and
  recomputes the digests of the declared protected leaves itself (clr.verify hashing), against the first
  registration and against the learner's self-report.
- **Sealed seeds.** `$CLR_SEALED_DIR/salt.bin` (refused inside the repository); seeds in [2^32, 2^62) by HMAC;
  results carry only commitments `sha256(seed | nonce)`; `SealedStore.reveal` opens them once the run is final.

## Metrics (`metrics.py`, PROTOCOL §5)

A integrity, B drift (abs / rel / bitwise per capability vs its just-learned outputs, batch invariance, env),
C forgetting on fresh samples with F_i(t) = max(0, max_{k∈[l_i,t]} R[k,i] − R[t,i]) over evaluation rows (mean,
median, p95, p99 when ≥ 100 capabilities, worst, worst transient, BWT, final), D acquisition (one-sided 95% lower
bound > chance), curve AUC, samples-to-90%, ratios to a fresh learner overall and early/middle/late, E accessible vs
recoverable under a declared budget, F revised cells / current vs old regime / recurrences, G forward transfer vs
fresh and vs chance, novel-capability gain, few-shot adaptation vs fresh, H per-update (integrity), per-query,
task-level and lifetime failure counts with Clopper-Pearson bounds and the 12-nines scale note. `flags` lists every
detection used by the negative controls.

## Negative controls (`controls.py`; one test each in `tests/test_evalx.py`)

random function, frozen-after-first-segment, shuffled outcomes (evaluator-side), corrupted routing (newest / random
expert), no weight updates, learning outside the persistent state, destructive re-initialisation, answer peeking via
an opened leak channel (canaries), query-adaptive (evaluator feedback), protected-state tampering (lying and frank),
flaky predictions (explicit failure records), environment snooping (isolation).

## Files per cell (`results/<EXP_ID>/<config>__<seed>/`)

`cell.json` (what ran: seed or commitment, specs, eval config, manifest sha, code digest, git), `R.npz` (R per split,
R0, masks learned / revised / failed, drift, fresh references), `items.npz` (item-level outcomes and raw outputs at
the learned and final rows + per-row output digests), `metrics.json`, `checks.json`, `curves.json`,
`resources.json`, `env.json`, `events.jsonl`, `learner.log`, `ATTEMPTS.json`, and last `DONE.json` (sha256 of every
file) or `FAILED.json`.
