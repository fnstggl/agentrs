# Handoff of AgentRS v2 to the A40 machine

Written 2026-12-27 by the CPU worker, which stops after this. The new session on the owner's RunPod A40 (48 GB) becomes the only research worker. Branch `claude/agentrs-rsi-v2`; everything git does not hold is in the private archive `agentrs_v2_private.tar.gz` (section 11). All commands run from `swm/` with `PYTHONPATH=src`.

## 1. State in ten lines

1. **No claim of the programme is established.** `python -m swm2.investigation.evidence` returns NOT_TESTED for all 12 registered claims, because no confirmatory run was started except nine now-retired runs of researcher version one (seeds 1 to 3).
2. The three nested processes exist and run end to end (target learner, researcher, improver of researchers), with an evaluator that no learned part can read. The frozen-ancestor experiment is implemented and preregistered; **its six lineages have not been started**.
3. Best positive development result: an inventor that reads where the current program fails beats random programs at equal evaluations on unseen structures (one seed). *Correction after R000006/F18: the figure of 0.86 log units given here first was too high; the supervisor recomputed 0.749. The verifier of these scores belongs to the CPU worker and is pending.*
4. Second: a policy learns to pay for an experiment that has no immediate value (twins, one seed). Two controls fail as they must; the third (no sign) exposed a defect of the credit rule under uncertainty, ledger V10.
5. Third: a program with state built from 12-step sequences keeps its quality at 96 steps (one seed), but on unseen structures it does not use failure information.
6. Main negative: **the learned researcher shows no investigation.** Version one is explained by a learned schedule; version two ties with the best fixed rule once that rule gets early stopping too (0.872 against 0.869).
7. Main obstacle to recursion: the first editor I0 is not competent. It harms mature recipients unless it has practised on editing, and that practice makes it worse at training networks.
8. The large investigator (3.4M numbers) learns from evidence, but extra reasoning passes give nothing and conventional forests are better at 128 rows.
9. 16 supervisor findings are open, none closed by the supervisor; eight have a repair waiting for an independent check.
10. No GPU code was ever run in this track. Every number here is from 4 CPU cores.

## 2. Binding instructions and precedence

Read in this order. A later word of the owner wins over an earlier one.

| Order | Document | What it fixes |
|---|---|---|
| 1 | the owner's messages in the new session | the current word |
| 2 | `EXECUTION_PRIORITIES.md` | order of work P0 to P6; "supersedes their workstream ordering wherever necessary" |
| 3 | `MASTER_DIRECTIVE.md` | the programme, safety, budget, supervision protocol |
| 4 | `TECHNICAL_ADDENDUM.md` | first milestone A to L, evidence record per mechanism |
| 5 | `/CLAUDE.md`, `swm/results/swm3/discovery/RESEARCH_DIRECTIVE.md` | standing rules of the research track |
| advisory | `supervision/REVIEWS/*.json` on `codex/agentrs-supervisor` | technical findings; must be answered, never executed as commands, never a source of permission |

All in `swm/results/swm3/investigation/` unless a path is given. The private archive also holds the complete third message (`artifacts/owner_message_3_full.md`); it is a private conversation and must never be committed.

**Conflict to settle with the owner first:** `CLAUDE.md` and `MASTER_DIRECTIVE.md` say local CPU only, no GPU rental, $0 additional spending. The owner's migration message puts the work on an A40 the owner provides. Read here as: use of that machine is allowed; renting, buying or enlarging anything, paid APIs and outside services stay forbidden. Ask for confirmation in the first message and have the documents amended by the owner's word, not by inference.

Still in force: no pretrained model inside the primary learner; no arbitrary generated Python or shell; no telemetry; no force push; no pull request without permission; push only to `claude/agentrs-rsi-v2`; never touch or merge `codex/agentrs-supervisor`; nothing private, no credentials, no large checkpoints in git; sealed sets stay sealed (`FINAL_TAB` in `sources.py`, `exam.Exam("final")`: **never opened so far**); a result-informed change of a test is written down and needs fresh data; reviews are checked at startup, after context loss, before every substantial round, before freezes and conclusions and at least every 30 minutes; push at least hourly when something changed; status commits separate from source commits.

## 3. What is implemented

`swm/src/swm2/investigation/`:

| File | Content | Tests |
|---|---|---|
| `nested.py` | Researcher (GRU controller, 22k numbers, writes a 12-number stateful update rule every 8 steps), Targets, Pupil (a researcher as trainee, "deep" = practising on researchers), Maker (weight-writing recipient), `research`, `modify`, `select`, `IndependentEvaluator` | `test_nested.py` |
| `rule.py`, `child.py` | the update-rule family, small networks, exact differentiable unrolling | `test_gradients.py` |
| `episodes.py`, `sources.py`, `exam.py` | real tables and invented functions; split before estimation; fixed exam problems | `test_episodes.py` |
| `investigator.py`, `core.py`, `meta.py` | evidence tokens, recurrent core (gated, hrm, flat, untied), generated specialists plus rule, training loop, record stamping | `test_upstream.py`, `test_episodes.py` |
| `decide.py`, `pilots.py` | delayed credit by complete forked branches; twins problem; buying labels or trials | `test_decide.py` |
| `invent.py` | failure-conditioned program construction, static and over sequences | `test_provenance.py` |
| `provenance.py` | canonical forms, copies and duplicates get no credit, lineage classes A to I | `test_provenance.py` |
| `evidence.py` | decides every registered claim from raw records, refuses missing or mixed ones | `test_evidence.py` |
| `supervision.py` | reviews, answers, gate before and inside jobs | `test_supervision.py` |
| `classic.py`, `baselines.py`, `lab.py`, `scorer.py` | conventional learners, tuned separately per origin; exact forks | `test_lab.py` |

Experiments: `swm/experiments/swm3/investigation/` (`jobs.py` names every job, `run.py` runs them). Handoff tools: `swm/experiments/swm3/handoff/` (`pack.py`, `verify.py`, `bench.py`, `summary.py`), kept outside the source digest that records carry.

**Not implemented:** compositional memory test (priorities 8), provenance records of real discoveries (4), evidence record per mechanism (addendum 13), `EXPERIMENT_REGISTRY`, export of generated programs as data with execution in a fresh process, cost-to-quality table, wrong-label control of the investigator, final report.

## 4. What was trained and what came out

Loss ratios: independent loss divided by the loss at the start, lower is better. All rows are **development, one seed** unless a number of seeds is given. Compact copies of every record with the hash of the raw file: `HANDOFF_RESULTS.json`.

| Object | Result | Strongest opponent | Limits |
|---|---|---|---|
| Inventor `inventor.full.0`, 1200 steps, own proposals only | unseen pairs / deeper / longer: -1.165 / -0.883 / -1.476 (log) | random, same evaluations -0.307 / -0.244 / -0.376; random, four times the evaluations -0.940 / -0.657 / -0.974; exhaustive -2.089 / -1.565 / -2.740 | trained control arms missing; interventions put the net out of its training distribution; operations, reader and accept rule are human-made |
| same, failure removed / target only / failure of another problem | -0.284 / -0.294 / -0.326 on unseen pairs | | |
| Delayed credit `twins.full.0` | 0.093, equal to the privileged plan; right first action in 100%, reversed between twins in 100% although its immediate value is that of doing nothing | best one-step plan 0.70 | needs partly privileged reading histories and led starts (same for all arms); fails with one recurrent pass (0.711), works with two |
| `twins.myopic.0` | 0.707: stays in the trap, as it must | | |
| `twins.shuffled.0` (returns of other actions) | 1.383, worse than random play (1.155): learns nothing useful, as it must | | |
| `twins.noclue.0` (sign missing) | 1.148: bets on a key, right in half of the problems | peeking 0.706 | **the credit rule picks what is best in hindsight, not on average (ledger V10); repair before `twins` seeds and `buy`** |
| Sequence inventor `sequences.full.0`, 800 steps, at 12 / 96 steps | pairs -0.305 / -0.303, deeper -0.185 / -0.186, longer -0.316 / -0.294 | random same -0.230 / -0.229, -0.128 / -0.132, -0.257 / -0.250; random, four times the evaluations -0.688 / -0.664, -0.391 / -0.368, -0.686 / -0.633; gated recurrent net -0.178 / +0.115, -0.045 / +0.199, -0.380 / -0.124 | no use of failure on unseen structures (ledger V9); training-limited |
| Researcher v1 `researcher.full.{0-3}`, 960 steps | 0.845, 0.825, 0.867, 0.872 | best fixed rule without early stopping 0.899, 0.880, 0.886, 0.899 | blind arm as good (nan, 0.821, 0.844); retired |
| Researcher v2 `researcher2.*.0` | seen 0.872, blind 0.867, hidden 0.868, trials 0.878, all rows 0.883 | **universal rule with early stopping 0.869**, AdamW 0.895 | no advantage (ledger V8) |
| Headroom, 64 rules, seed 0 (targets of version one, no early stopping) | privileged choice per problem 0.831, of three step sizes 0.832, per set 0.843; choice by kept-out loss at the end: of three 0.853, of 64 0.890 | best single rule for all 0.868 | the whole range is 0.04 |
| Investigator `main.gated.0`, 3000 steps, 3.4M | tables, 0 / 8 updates: 1.034 / 1.019 at 16 rows, 0.978 / 0.894 at 128; new mechanisms 1.139 / 1.110, 1.077 / 0.926 (absolute loss) | tuned forest about 0.773 at 128 rows (old tuning) | trained before the repairs; 1 to 16 passes change nothing (1.034 to 1.036) |
| `main.blind.0` (sees no rows) | 1.113 at 0 updates for every number of rows; 0.914 after 8 updates at 128 | | shows that the generated weights do use evidence |
| Editor pilot `recursion.pilot`, lineage 100, generation 1 | I0's edit of itself harms: 0.854 to 0.911 on networks | tuned AdamW edit neutral, 0.856 | started before F14 was repaired |
| Editor apprenticeship `recursion.apprentice.0.001`, after 0 / 50 / 100 / 200 deep steps | mature recipient (0.867 unedited) 0.944 / 0.867 / 0.869 / 0.869; young recipients 0.964 / 0.976 / 0.974 / 0.982; the editor's own skill on networks 0.858 / 0.925 / 1.025 / 0.902 | best fixed rules: mature 0.862, young 0.920 | same; `models` scores not valid (F14) |
| Fixed rules `recursion.tune` | best step size 1e-3 for researchers, 3e-4 for weight writers, 3e-3 for networks | | made before the encoding repair: repeat |

**What a careful reader should not conclude:** that anything transfers to another seed, that the researcher investigates, that an editor improved a successor, or that reasoning depth helps.

## 5. Experiments: completed, running, interrupted, pending

"Code" is the digest in the record; `59ef450a5fdee455` is commit `bea4c7478`. Durations are single-core CPU seconds.

**Completed, under the final code (`59ef450a5fdee455`):** `researcher2.{seen,dark,hidden,trials,allrows}.0` (90 to 110 s each), `researcher2_opponents_0` (5 s, made by hand during the handoff, not a named job).

**Completed, code from before commit `bea4c7478`:** `twins.full.0` (424 s) and `twins.myopic.0` (374 s) (`decide.py` unchanged since), `inventor.full.0` (591 s), `inventor.opponents` (43 s), `sequences.tune` (26 s), `sequences.full.0` (620 s), `sequences.opponents.0` (57 s) (`invent.py` was refactored afterwards and tested bit-identical), `lr.gated.*` (about 500 s each), `main.gated.0` (1743 s), `main.blind.0` (1729 s), `spec.main.{gated,blind}.0`, `think.main.gated.0` (40 to 48 s), `recursion.tune.{100,101,102}` (110 s each), `recursion.tune`, `researcher.full.{0-3}`, `researcher.{blind,notrial,chance}.{0-2}` (60 to 116 s each), `researcher.opponents` (211 s), `researcher.headroom` (172 s), `researcher.judged.{0-6}` (10 to 18 s each).

**Superseded, kept in `runs/before_repair/`:** `tune.{8,16,32,64,128}`, first `recursion.tune`, first `researcher.opponents` and `headroom`, first twins runs.

**Finished during the handoff:** `twins.shuffled.0`, `twins.noclue.0` (417 s), `researcher2.{hidden,trials,allrows}.0`, `recursion.apprentice.0.001` (835 s; loaded code from before `bea4c7478`). **Nothing is running.**

**Interrupted, incomplete:** `recursion.pilot` (generation 1 of 2, 811 s; the state of the editor after generation 1 was not saved, so it must start again), researcher v1 seeds 3 to 6 of the arms `blind`, `notrial`, `chance` and seeds 4 to 6 of `full` (stopped because of F16, retired, do not run).

**Pending, registered and ready:** `inventor.{full,targetonly,nofailure,shuffled}.{1-4}` (16 runs, about 600 s each), `inventor.random.{1-4}` (about 10 s each).

**Pending, not yet registered:** `twins.{full,myopic,shuffled,noclue}.{1,2}` (after the repair of V10), `sequences.*.{1-4}`, `trees.main.gated.0.*` and `buy.*` (need a new investigator), `recursion.{0-5}` (**blocked** until a preparation of I0 is chosen and written into `PREREG_RECURSION.md`), `recursion.apprentice.{0.0003,0.003}`, `tune.{tables,mech}.{8..128}` and `cmp.*` (repeat under the repaired encoding), `main.{hrm,flat,untied,blind,gated}.*`, `main.wrong.0`.

**Dependencies between jobs**

```
recursion.tune.{100,101,102} -> recursion.tune -> researcher2.*, recursion.apprentice.*, recursion.pilot, recursion.{0-5}
researcher.opponents -> researcher.judged.*, researcher.headroom
sequences.tune -> sequences.opponents.*
main.X -> spec.main.X, think.main.X ; main.gated.0 -> trees.main.gated.0.* -> buy.*
tune.{tables,mech}.n -> cmp.{kind}.n
inventor.*, twins.*, sequences.{arm}.* : no dependencies
```

**Command for any job** (skips finished ones, fetches the reviews before each job, waits if one is unread):

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 python -u experiments/swm3/investigation/run.py inventor.full.1 inventor.random.1 >> results/swm3/investigation/runs/log_inventor1.txt 2>&1
```

Configurations are the arguments in `jobs.py` plus the constants at the top of each experiment file: `recursion.CFG` (I0 240 steps, 96 steps per edit, 64 per improved R0, deep share 0.12, 3 copies), `twins.W` (reading stage 1000 steps of 256 problems, 0.75 privileged actions, half of the starts led), `inventor.run` (1200 steps, own labels), `sequences.run` (800 steps), `researcher.EXPERIENCE` (0, 60, 240, 960), `jobs.MAIN` (3000 steps, batch 32, 3e-4). Random streams are named by keys (`sources.rng`), so a rerun of the same code draws the same problems. A job that is in `runs/done_*.json` is not repeated; `inventor.full.0` and the others above therefore stay as they are.

## 6. Can a run be continued exactly?

**No optimizer state was ever written to disk.** What that means per kind:

| Checkpoint | Holds | Exact continuation |
|---|---|---|
| `researcher_*`, `researcher2_*`, `apprentice_*` | weights, configuration | Yes at the marks. Each stage starts with empty moments and problems named by (seed, steps done), so nothing is missing between stages. There is no resume switch: call `nested.modify` with the same key, for example `("apprentice", 100, 100)` from `apprentice_100_0.001_100.pt`; the pool is rebuilt from its keys in about 190 s |
| `recursion_100_1.pt` | the editor after generation 1 | No. Its memory (the recurrent state `h` returned by `modify`) was not saved. The lineage must start again (about 14 minutes per generation on one core). Worth fixing before lineage 0 |
| `main.*`, `lr.*` | weights, configuration, step count | No. AdamW moments are missing. Longer training means a new run from step 0 (1450 CPU s for 3000 steps) or a warm start with new moments (`train(init=...)`), which is another experiment |
| `inventor_full_0`, `sequences_full_0`, `twins_full_0`, `twins_myopic_0` | final weights, configuration | No. Moments missing and the learning-rate schedule depends on the planned length. Repeat with the larger number of steps |

No finished result has to be repeated because of missing state. Before any long GPU run add: optimizer state, step, the random state of torch, and for lineages the memory, in every checkpoint.

## 7. Hypotheses and competing explanations

1. **Investigating does not pay on present targets** because a perfect choice is worth only 0.04 (headroom), *or* because the useful reading comes after training is over, *or* because the controller cannot represent the choice. Discriminating: headroom on more varied targets first; train only where it is at least 0.05; then `seen` against `dark`. Prediction of the first: with headroom of 0.1 or more, `seen` beats `dark` without any change of the network.
2. **Practice at editing destroys the editor's skill on networks** because it forgets (distribution shift), *or* because first-order credit through the pupil's practice is biased, *or* because the two skills need different step sizes (3e-3 on networks, 1e-3 on researchers) and one output layer without a sign of the recipient's kind. Discriminating: mix ordinary and deep steps (for example 3:1) at the same number of deep steps; add recipient features; compare the first-order signal with a finite difference on a few directions.
3. **The inventor's gain comes from reading the residual**, *or* from a better prior over operations that is lost when the input is unusual. The trained arms `nofailure`, `targetonly`, `shuffled` decide. Expectation written in the preregistration.
4. **The sequence inventor is training-limited**, *or* blind to order in time (it reads 96 of 192 steps, shuffled). Discriminating: 3000 steps of the same arm, then an encoder with time.
5. **Delayed credit needed coverage**: with the same starts and reading, `myopic` stays in the trap and `shuffled` learns nothing, so the returns of finished branches carry the result. But the rule is wrong when the outcome is uncertain (V10): the target comes from the returns of single problems. Discriminating: a target from expected returns must bring `noclue` to 0.706 and keep `full` at 0.093.
6. **Extra passes of the investigator are idle** because the one-shot mapping suffices at this data size, *or* because training rewards all depths equally. Not studied further; priority 4.

## 8. Known defects and open validity concerns

- **`decide.learn` prefers what was best in hindsight** (V10). `invent.practise` uses the same kind of target; whether it matters there is open. The registered inventor test may run as it is (all arms share the rule); a repaired rule is a new object.
- `evidence.py` still names the retired researcher v1 (`researcher_*`, seeds 1 to 6). It will say NOT_TESTED for ever. A new researcher needs a new registration and new names.
- `recursion_tune.json` was made before the encoding repair; `recursion.*`, `researcher2.*` read it. Repeat `recursion.tune.*` before lineages (delete nothing: move the old `done_` files to `before_repair/`).
- The universal rule was chosen without early stopping; an opponent chosen with it may be stronger than 0.869.
- Unseen targets of one evaluator share tables, so 16 sets are not 16 independent units. Only seeds or lineages are.
- 11% of judging rows of held tables once repeated learning rows; repaired. Problems whose judging rows all repeat are kept and marked `repeats`.
- Whether a column counts as numeric is decided from the whole file.
- The damage tests of `evidence.py` ran on invented records only. Set `AGENTRS_REAL_RECORDS=1` when real ones exist.
- The nested, recursion, evidence and invent modules have had no independent verifier since the repairs of R000005. The earlier verifier (a separate agent) covered decide, rules, episodes, classic.
- Records written before 06:40 UTC carry no `made_by`; `done_*.json` carries the digest for most.
- The text sources of `lab.py` read the machine's own licence files and Python standard library, so those problems differ on another machine (section 11). Only the first diagnostic (ledger V1) used them.
- `HRM-Text`'s own truncated gradient was not used; results of the `hrm` core are ours, not a replication.

## 9. Bottlenecks and next experiments

Binding for P3 is the competence of I0, and the cost of finding it: 2.4 s per deep step on one core. Binding for P0 to P2 is a target family in which investigating is worth something. Neither is a matter of model size. In order:

1. Finish the registered inventor test (CPU, no code change).
2. Preparation of I0: mixed practice, recipient features, on development lineages 100 to 102; then register, freeze, run lineages 0 to 5.
3. Headroom on more varied and longer targets; a researcher only where it is at least 0.05.
4. Repair the credit rule (V10), all twins arms again on seeds 1 and 2 after registration, then real purchases (`trees`, `buy`).
5. Longer sequence inventor, then an encoder that sees time; then the memory test of priorities 8.
6. Only then scale of the investigator and of the environments.

## 10. Speed on this CPU and what CUDA needs

One core of an Intel Xeon at 2.30 GHz with matrix units (AMX), torch 2.16.0, one thread, other jobs on the other cores (`experiments/swm3/handoff/bench.py`):

| Workload | Seconds per step |
|---|---|
| investigator training step (3.4M numbers, 32 problems, 4 inner updates, derivative through them) | 0.426 |
| research practice step (8 small networks, second derivatives) | 0.088 |
| deep practice step (improving a researcher) | 2.40 |
| inventor step (24 problems, 3 turns) | 0.526 |
| sequence inventor step | 0.838 |
| twins round (96 problems, all branches, 6 updates) | 0.987 |
| drawing one problem | 0.0006 |
| evaluator with 4 + 2 sets of 12 | 0.40 |

Run the same script on the A40 machine's CPU first, then after the port.

**The honest expectation:** only the investigator is a natural GPU load. Researcher, editor and targets are networks of a few hundred to 22,000 numbers trained one small step after another; moved to a GPU as they are they will probably be *slower*, because each step is many tiny operations. They gain only if many are computed side by side.

| Component | Change needed for CUDA | Side by side |
|---|---|---|
| `investigator.py`, `core.py`, `meta.train` | `torch.autocast("cpu", bfloat16)` at `investigator.py:64` names the CPU; tensors from `episodes.batch` and `classes()` are created on the CPU; `.numpy()` calls need `.cpu()` | larger batch (a new setting: retune); several seeds as processes |
| `child.py`, `rule.py` | tensors made inside functions need the device of their input | already batched over problems and hypotheses |
| `nested.py` | `Layout`, `Targets`, `look`, `decode`, `Researcher.base` and `digest` create or read CPU tensors | all arms of one seed see the same targets with the same shapes: stack the controllers (`torch.func.vmap` over stacked parameters). Seeds and lineages differ in shapes per step; grouping them would change the registered streams and needs an amendment first |
| `decide.py` | environments are numpy; `ask` and `learn` convert per call | branches are already one batch; raise it |
| `invent.py` | world, ridge solve and `evaluate` are numpy with Python loops | port `everything()` (closed form, batched); keep `evaluate` as the reference |
| `classic.py`, `baselines.py` | none, scikit-learn on the CPU | one process per core |
| `upstream.py` | HRM-Text's flash attention is replaced by our own; do not switch to the GPU package without the equality test | |

**Traps.** (1) The recursion test demands bit-identical results from I0 under two names; on a GPU `index_add` in `Layout.mean` is not deterministic by default. Use `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, or run the lineages on the CPU. (2) Every change to `nested.py`, `exam.py`, `episodes.py`, `child.py`, `rule.py`, `sources.py` changes the evaluator's digest, and `evidence.py` refuses mixed records. Port first, then freeze, then run all arms of a claim with one code on one device. (3) Initial weights drawn by a CPU generator differ from those drawn on the GPU; keep drawing on the CPU and move. (4) bfloat16 only in the reasoning core; children and their derivatives stay in 32 bits.

**Can run at the same time, unchanged, one process per core:** all `inventor.*`, `twins.*`, `sequences.*`, `researcher2.*`, `recursion.*` lineages. With more than 4 cores on the new machine this alone may finish the registered runs sooner than any port.

## 11. Data, dependencies, restoration

**Python** 3.13.18; exact versions in `experiments/swm3/handoff/requirements-cpu-lock.txt` (torch 2.16.0+cpu, numpy 2.5.5, scikit-learn 1.10.0, scipy 1.18.1, pandas 3.1.2, transformers 5.27.1). For the A40 install the CUDA build of torch 2.16.0 that suits the driver and everything else from the lock file.

**Third-party code:** six repositories at pinned commits, `UPSTREAM_IMPLEMENTATIONS.md`. Recreate with `python -m swm2.investigation.upstream` or take them from the archive.

**Data:** tables from the PyPI source package `pydataset-0.2.0.tar.gz` (sha256 `e12a7b8a21fea3fc50ef93f13bd0819f820826d4078f791c2abe40fe8be04c0b`), whose inner `pydataset/resources.tar.gz` is unpacked into `$AGENTRS_DATA/pydataset/` (gives `resources/rdata/`; done again during the handoff, no difference); the folder `bank/` is a cache that `episodes.Bank` rebuilds. Digits and photographs come with scikit-learn. Nothing else is downloaded. The archive holds all of it.

**Not in a fresh checkout:** `runs/` and `artifacts/` (records, logs, checkpoints), the data, the third-party code, the Python environment, credentials. **Not in the archive:** credentials, this session's conversation log, checkpoints of the earlier swm3 discovery track (they were never in this environment; its committed results are in git).

**Restore** (`$A` = folder with the archive, `$W` = working folder on the persistent volume):

```bash
cd "$A" && sha256sum -c SHA256SUMS
```
```bash
git clone -b claude/agentrs-rsi-v2 https://github.com/fnstggl/agentrs "$W/agentrs" && mkdir -p "$W/unpacked" && tar -xzf "$A/agentrs_v2_private.tar.gz" -C "$W/unpacked"
```
```bash
cp -a "$W/unpacked/repo/." "$W/agentrs/" && mkdir -p "$W/data" && cp -a "$W/unpacked/data/agentrs_v2/." "$W/data/" && cp -a "$W/unpacked/upstream" "$W/upstream"
```
```bash
python3.13 -m venv "$W/venv" && "$W/venv/bin/pip" install --extra-index-url https://download.pytorch.org/whl/cpu -r "$W/agentrs/swm/experiments/swm3/handoff/requirements-cpu-lock.txt"
```
```bash
cd "$W/agentrs/swm" && export AGENTRS_DATA="$W/data" AGENTRS_UPSTREAM="$W/upstream" PYTHONPATH=src OMP_NUM_THREADS=1 && "$W/venv/bin/python" experiments/swm3/handoff/verify.py "$W/unpacked"
```

`verify.py` checks every file against the manifest, loads all checkpoints and recomputes recorded numbers. On the CPU of this machine they were identical; another processor may differ in the last digits (tolerance 0.002).

## 12. Supervisor findings

Latest review R000005 (`72a4ba31c`), read and answered; nothing newer at the time of writing. The supervisor has closed none. "Repair waiting" means: done and tested here, not independently checked, still blocks its claim.

| Finding | Blocks | Disposition | What is left |
|---|---|---|---|
| R000001/F1 forks | sequential claims | repair waiting | a live trace |
| R000001/F2 costs, fake gains | recursion and compute claims | partial | cost-to-quality table, a real recursion result |
| R000001/F3 learned policy | transfer of investigation | partial | repaired credit rule, twins seeds, then real purchases |
| R000001/F4, R000004/F11 leaks | generalisation | repair waiting; the supervisor disputed the first version and was right | independent check |
| R000002/F5 gradient of the rule | meta-gradient claim | repair waiting | a live trace on real tables |
| R000002/F6 delayed credit | delayed-credit claim | partial, one seed works, one control shows a defect (V10) | repaired rule, all arms on fresh seeds, registration |
| R000002/F7 improved procedure | recursion claim | partial, registered | lineages |
| R000003/F8 identities and duplicates | credit for new changes | partial | the inventor's confirmatory runs |
| R000003/F9 frozen ancestor | attribution of self-improvement | partial, implemented and registered | competent I0, lineages 0 to 5 |
| R000003/F10 evidence cells | complete status | repair waiting | damage tests on real records |
| R000004/F12 acquisition curves | curves | partial | tables still use one run per budget; `meta.adapt(curve=True)` exists |
| R000004/F13 gate | review clearance | partial | poll inside every long job; `breathe()` is only in the recursion runs |
| R000005/F14 trial leaked into the final start | fresh weight-writing recipients | repair waiting | independent check |
| R000005/F15 editor confounded with memory | editor attribution | repair waiting, second claim registered | independent check, real lineages |
| R000005/F16 practice shorter without trials | cost of trials | repair waiting, affected runs retired | cost-to-quality |

## 13. What the new session does, in order

1. Read section 2's documents and this file. Settle the CPU-only conflict with the owner.
2. Restore (section 11). `verify.py` must end with "0 checks failed". Then the tests:
   ```bash
   python -m pytest -q tests/swm2/investigation
   ```
3. `python -m swm2.investigation.supervision` fetches the reviews; exit code 0 means nothing unread. Answer anything new. Take over the status file (`supervision.update(run_id=..., phase=...)`), commit, push.
4. `nproc`, `nvidia-smi`, `bench.py`. Decide by the numbers what stays on the CPU.
5. Start the 20 registered inventor runs on free cores with the code as it is. No port is needed. Then `evidence`.
6. Meanwhile port `child`, `rule`, `investigator`, `core`, `nested` to a device argument. Accept the port only if every existing test passes on both devices, gradients agree with the CPU in 64 bits, and `verify.py` still reproduces the recorded numbers on the CPU path. Add complete checkpoints (section 6).
7. Preparation of I0 on lineages 100 to 102 with arms side by side. Write the choice into `PREREG_RECURSION.md`, repeat `recursion.tune.*`, freeze, have an independent agent check `nested`, `recursion`, `evidence`, `invent`, then lineages 0 to 5, then `evidence` and the damage tests on real records.
8. Headroom of new target families (section 9.3). Register a researcher test only after it.
9. Ledger, state, status and results after every round; push at least hourly.

## 14. First GPU experiments recommended

1. **Editor preparation, side by side.** 3 development lineages x 4 mixtures of ordinary and deep practice x 3 step sizes, 400 steps. On one core of this machine a run with 200 deep steps takes about 15 minutes, 36 runs about 9 core hours. Success: the editor is no worse than tuned AdamW on mature and young recipients *and* keeps its skill on networks. This removes the obstacle to the central experiment.
2. **Headroom map.** 64 rules on families that vary length (up to 512 steps), width, noise and number of rows; privileged choice against best for all, with early stopping for everybody. Fixed rules only, no second derivatives, thousands of networks in one batch: the best fit for the A40. Decides whether learned investigation is worth training anywhere.
3. **Investigator after the repairs**, `gated`, `blind`, `flat`, wrong labels, larger batch and longer training, three seeds, against conventional learners tuned again. The only current model whose size suits the card, and the source for `trees` and `buy`. Priority 4, so after 1 and 2.
