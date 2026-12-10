# REPRODUCE — how to rerun every result of the CLR lab

This file is generated: edit `kb/tools/REPRODUCE_HEADER.md` (sections 1-8) and rerun
`python3 kb/tools/make_reproduce.py` (section 9 is built from every `experiments/*/manifest.json`).

Everything below runs on CPUs only (no GPU), offline, from the research root
`research/continual_learning/` of branch `research/cam-continual-learning`. Nothing here imports, runs or signals live
CAM: the CAM experiments use the byte-identical source copy in `cam_rehab/common/camlive_c8db8c48a/`
(`PROVENANCE.json`) and CAM's LabWorld copy in `cam_rehab/C/labworld_c8db8c48a/`.

## 1. Environment

- Python 3.12, `torch` 2.14.1+cpu, `numpy` 2.5.4, `scipy` 1.18.1. Full lock: `kb/tools/REPRODUCE_requirements.txt`
  (`pip install -r` it into a fresh venv; CPU wheels of torch).
- Always: `export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`
  and pin each process to one CPU (`taskset -c <cpu>`). Learners call `torch.set_num_threads(1)`. Several results
  (bitwise persistence, batch invariance, the RES-F fresh-process test) are only claimed under one thread per
  process; with more threads, expect tolerance-level rather than bitwise agreement.
- Commands in manifests name the lab's interpreter `/workspace/venvs/clr/bin/python`; substitute your own.

## 2. Tests (run first)

```bash
PYTHONPATH=src taskset -c <cpu> python -m pytest -q -p no:cacheprovider tests
```

The suite covers the evaluator and its negative controls (`test_evalx.py`), benchmark generators, baselines,
candidates, routing / protection, the mechanism library, the CAM rehabilitation components and the Observatory.
`tests/test_cam_rehab_c.py` takes ~85 s on one CPU.

## 3. Sealed seeds — what can and cannot be reproduced bitwise

Sealed evaluation episodes (all `R5-SCREEN-*`, `EVALX-VALIDATION`, the sealed parts of RES-*) draw their seeds as
HMAC-SHA256(salt, …) from `$CLR_SEALED_DIR/salt.bin`, a 32-byte salt kept OUTSIDE the repository (mode 0700, never
committed; the learner process never sees it). Results record only a hiding + binding commitment per seed
(`cell.json` → `seed.commitment`, `salt_id`).

- **Independent replication** (recommended): set `CLR_SEALED_DIR` to a fresh empty directory of your own (`SealedStore`
  creates it, mode 0700, with a new random salt on first use; a directory inside a git checkout is refused). You get new, equally sealed episodes from the same generators; compare
  distributions and paired differences, not bitwise values.
- **Bitwise re-execution** of the lab's own sealed cells needs the original salt (held by the coordinator, outside
  the repository). Once an experiment is declared final, `clr.evalx.sealed.SealedStore.reveal()` publishes (seed, nonce)
  pairs so anyone can check the commitments with `clr.evalx.sealed.check_opening`.
- Dev / tuning seeds are public (< 2^31) and reproduce bitwise.

## 4. Round 5 decisive comparisons (the main empirical result)

```bash
# tuning (dev seed 1000, 8 configs per arm) then sealed screening (5 paired sealed seeds), resumable, many workers:
CLR_SEALED_DIR=<your sealed dir> CLR_LEARNER_PYCACHE_PREFIX=<cache dir> CPUS="<cpu> <cpu> ..." bash experiments/R5-PLAN/launch_workers.sh
PYTHONPATH=src python experiments/R5-PLAN/drive.py status   $(cat experiments/R5-PLAN/ORDER.txt)
PYTHONPATH=src python experiments/R5-PLAN/drive.py finalize $(cat experiments/R5-PLAN/ORDER.txt)
PYTHONPATH=src python reviews/R5/make_report.py          # -> reviews/R5/REPORT.md (every number from raw files)
```

One worker per listed CPU. Order and dependencies (`requires_ready`, `tuned_from`)
are enforced by `drive.py`; a screening cell waits for its family's tuning selection
(`results/R5/tuning/<FAM>/SELECTION.json`). Pre-registered predictions: `reviews/R5/predictions/` (verbatim index)
and `reviews/R5/prediction_rules.py` (machine-checkable readings written before any sealed result).

## 5. CAM Live learning rehabilitation (Part 6)

Stage A (faithful research copy, failure modes), B (unified operator, information gate, analytic head, lineage gate,
fresh-process persistence) and C (rehabilitated CAM, Stage F usefulness arms, REX-CAM / mechanism arms, warm-start
drift) each have a manifest per experiment (section 9) and a generated report:
`cam_rehab/A/RESULTS.md`, `cam_rehab/B/RESULTS.md`, `results/cam_rehab/C/REPORT.md`
(`python cam_rehab/C/scripts/analyze_c1.py && python cam_rehab/C/scripts/analyze_c2.py && python cam_rehab/C/scripts/make_report.py`).
Independent re-runs: `reviews/repro/REHAB-VERIFY_INDEX.md`, `reviews/repro/REHAB-C-VERIFY_INDEX.md`.

## 6. Files that are not in the repository (and how to regenerate them)

| not committed | why | regenerate |
|---|---|---|
| `results/**/items.npz` (item-level outcomes) | size (~0.3 GB) | rerun the cell (section 9); every other per-cell file is committed |
| `results/R5-TUNE-*/**/`, `results/R7-TUNE-*/**/` `{R.npz,checks.json,curves.json,events.jsonl,learner.log}` | size; only `metrics.json`, `cell.json`, `DONE.json` and the selections are needed downstream | rerun the tuning manifest |
| `results/R7-*/**/resources.json`, `results/R7-CONF-EB4LONG*/**/events.jsonl` | size (121 MB; long-stream cells 0.3-0.7 MB each); the R7 report reads bytes from `metrics.json`, and `DONE.json` keeps each file's sha256 | rerun the cell (section 9) |
| `results/cam_rehab/B/CAM-REHAB-B5/*/state.npz`, `results/cam_rehab/C/CAM-REHAB-C2/**/run*.npz` | weight snapshots (incompressible, ~0.25 GB) | rerun B5 / C2; the summaries record the derived statistics |
| `observatory/site/` | generated | `PYTHONPATH=src python -m observatory.build` |
| `reviews/repro/code/REPRO-2/x3/libs/` | third-party code fetched for a reproduction | see `reviews/repro/REPRO-2_X3_VFML.md` |

## 7. Reports, knowledge base and Observatory

```bash
PYTHONPATH=src python -m observatory.build               # offline site from raw results (observatory/README.md)
python3 kb/tools/merge_kb.py <team>/KB_ENTRIES.md         # idempotent merge of staged claims / questions / disagreements
python3 kb/tools/dedup.py                                 # literature index -> kb/papers_dedup.jsonl, kb/lit_matrix.csv
python3 kb/tools/make_reproduce.py                        # this file
```

## 8. Integrity of what you reproduce

- Every evalx cell writes `DONE.json` LAST and atomically, with sha256 of each artefact; a cell without it never
  counts. Failures are kept as `FAILED*.json` and are reported as failures of the learner (e.g. REX-C on E-B9).
- `experiments/REGISTRY.jsonl` is a hash chain (`clr.evalx.registry`): manifests are registered before their first
  run; deviations are appended as events. The first 35 lines predate the chain and are unchained (known).
- Bitwise claims are bitwise only under the conditions stated next to them (one thread, same platform, same wheels).

## 9. Every registered experiment (generated by `kb/tools/make_reproduce.py`)

Commands are quoted exactly as registered in each manifest. `<cpu>` = one CPU of your lane; `<dir outside the repository>` = your own sealed-salt directory (section 3). Run from the research root unless the command starts with `cd`.

### Round 5 decisive comparisons (evalx, sealed seeds)

**R5-SCREEN-EB1** — `experiments/R5-SCREEN-EB1/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB1/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-SCREEN-EB12** — `experiments/R5-SCREEN-EB12/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB12/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-SCREEN-EB3-IMPLB** — `experiments/R5-SCREEN-EB3-IMPLB/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB3-IMPLB/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-SCREEN-EB3** — `experiments/R5-SCREEN-EB3/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB3/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-SCREEN-EB4** — `experiments/R5-SCREEN-EB4/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB4/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-SCREEN-EB5** — `experiments/R5-SCREEN-EB5/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB5/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-SCREEN-EB6** — `experiments/R5-SCREEN-EB6/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB6/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-SCREEN-EB7-IMPLB** — `experiments/R5-SCREEN-EB7-IMPLB/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB7-IMPLB/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-SCREEN-EB7** — `experiments/R5-SCREEN-EB7/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB7/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-SCREEN-EB8** — `experiments/R5-SCREEN-EB8/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB8/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-SCREEN-EB9** — `experiments/R5-SCREEN-EB9/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-SCREEN-EB9/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-TUNE-EB1** — `experiments/R5-TUNE-EB1/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB1/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-TUNE-EB3-IMPLB** — `experiments/R5-TUNE-EB3-IMPLB/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB3-IMPLB/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-TUNE-EB3** — `experiments/R5-TUNE-EB3/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB3/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-TUNE-EB4** — `experiments/R5-TUNE-EB4/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB4/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-TUNE-EB5** — `experiments/R5-TUNE-EB5/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB5/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-TUNE-EB6** — `experiments/R5-TUNE-EB6/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB6/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-TUNE-EB7-IMPLB** — `experiments/R5-TUNE-EB7-IMPLB/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB7-IMPLB/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-TUNE-EB7** — `experiments/R5-TUNE-EB7/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB7/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-TUNE-EB8** — `experiments/R5-TUNE-EB8/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB8/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

**R5-TUNE-EB9** — `experiments/R5-TUNE-EB9/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> PYTHONPATH=src taskset -c <cpu> python -m clr.evalx.runner run experiments/R5-TUNE-EB9/manifest.json --actor EVAL-P5 [--only <regex>]
```

- eval_command: the evaluator scores inside the run; tables: python reviews/R5/make_report.py

### Round 6 byte-matched confirmation (evalx, 10 new sealed seeds; `bash experiments/R6-PLAN/launch6.sh`, report `python reviews/R6/make_report6.py`)

**R6-CONF-EB3** — `experiments/R6-CONF-EB3/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6 PYTHONPATH=src taskset -c <cpu> python experiments/R6-PLAN/drive6.py work --worker <k> $(cat experiments/R6-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R6/make_report6.py

**R6-CONF-EB4** — `experiments/R6-CONF-EB4/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6 PYTHONPATH=src taskset -c <cpu> python experiments/R6-PLAN/drive6.py work --worker <k> $(cat experiments/R6-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R6/make_report6.py

**R6-CONF-EB6** — `experiments/R6-CONF-EB6/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6 PYTHONPATH=src taskset -c <cpu> python experiments/R6-PLAN/drive6.py work --worker <k> $(cat experiments/R6-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R6/make_report6.py

**R6-CONF-EB7** — `experiments/R6-CONF-EB7/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6 PYTHONPATH=src taskset -c <cpu> python experiments/R6-PLAN/drive6.py work --worker <k> $(cat experiments/R6-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R6/make_report6.py

**R6-TUNE-EB3L** — `experiments/R6-TUNE-EB3L/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6 PYTHONPATH=src taskset -c <cpu> python experiments/R6-PLAN/drive6.py work --worker <k> $(cat experiments/R6-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R6/make_report6.py

**R6-TUNE-EB4L** — `experiments/R6-TUNE-EB4L/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r6 PYTHONPATH=src taskset -c <cpu> python experiments/R6-PLAN/drive6.py work --worker <k> $(cat experiments/R6-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R6/make_report6.py

### Round 7 E-B4 follow-up (evalx, new sealed seeds; `bash experiments/R7-PLAN/launch7.sh`, finalize `python experiments/R7-PLAN/drive7.py finalize <exps>`, report `python reviews/R7/make_report7.py`)

**R7-CONF-EB4** — `experiments/R7-CONF-EB4/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py

**R7-CONF-EB4H** — `experiments/R7-CONF-EB4H/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py

**R7-CONF-EB4HPH** — `experiments/R7-CONF-EB4HPH/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py

**R7-CONF-EB4LONG** — `experiments/R7-CONF-EB4LONG/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py

**R7-CONF-EB4LONGPH** — `experiments/R7-CONF-EB4LONGPH/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py

**R7-CONF-EB4PH** — `experiments/R7-CONF-EB4PH/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py

**R7-TUNE-EB4PH** — `experiments/R7-TUNE-EB4PH/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py

**R7-TUNE-EB4X** — `experiments/R7-TUNE-EB4X/manifest.json`

- train_command:

```bash
CLR_SEALED_DIR=<dir outside the repository> CLR_LEARNER_PYCACHE_PREFIX=/tmp/clr-pycache-r7 PYTHONPATH=src taskset -c <cpu> python experiments/R7-PLAN/drive7.py work --worker <k> $(cat experiments/R7-PLAN/ORDER.txt)
```

- eval_command: the evaluator scores inside the run; tables: PYTHONPATH=src python reviews/R7/make_report7.py

### CAM Live learning rehabilitation (Part 6; research copies only)

**CAM-REHAB-A1** — `experiments/CAM-REHAB-A1/manifest.json`

- train_command:

```bash
CAMREHAB_CPU=102 taskset -c 102 python cam_rehab/A/scripts/a1_lifetime.py --seeds 0,1,2 --arms sparse,informative
```

- eval_command:

```bash
python cam_rehab/A/scripts/analyze_a1.py
```

**CAM-REHAB-A2** — `experiments/CAM-REHAB-A2/manifest.json`

- train_command:

```bash
CAMREHAB_CPU=102 taskset -c 102 python cam_rehab/A/scripts/a2_usefulness.py --seeds 0,1,2,3,4
```

- eval_command:

```bash
python cam_rehab/A/scripts/analyze_a2.py
```

**CAM-REHAB-A3** — `experiments/CAM-REHAB-A3/manifest.json`

- train_command:

```bash
CAMREHAB_CPU=102 taskset -c 102 python cam_rehab/A/scripts/a3_plasticity.py --seeds 0,1,2
```

- eval_command:

```bash
python cam_rehab/A/scripts/analyze_a3.py
```

**CAM-REHAB-A4** — `experiments/CAM-REHAB-A4/manifest.json`

- train_command:

```bash
CAMREHAB_CPU=102 taskset -c 102 python cam_rehab/A/scripts/a4_ablation.py --seeds 0,1,2
```

- eval_command:

```bash
python cam_rehab/A/scripts/analyze_a4.py
```

**CAM-REHAB-B1** — `experiments/CAM-REHAB-B1/manifest.json`

- train_command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b1_operator.py --seeds 0 1 2 --block 32
```

- eval_command: (in the same script)

**CAM-REHAB-B2** — `experiments/CAM-REHAB-B2/manifest.json`

- train_command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b2_evidence.py --regime sparse; OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b2_evidence.py --regime dense --strategies cam gate_info scale_lr_info sgd
```

- eval_command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/analyze.py B2
```

**CAM-REHAB-B3** — `experiments/CAM-REHAB-B3/manifest.json`

- train_command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b3_analytic.py --seeds 0 1 2 3 4 --runs 5 --block 64
```

- eval_command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/analyze.py B3
```

**CAM-REHAB-B4** — `experiments/CAM-REHAB-B4/manifest.json`

- train_command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b4_lineage.py --seeds 0 1 2
```

- eval_command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/analyze.py B4
```

**CAM-REHAB-B5** — `experiments/CAM-REHAB-B5/manifest.json`

- train_command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b5_fresh.py --seeds 0 1 2
```

- eval_command: (fresh process spawned by the same script)

**CAM-REHAB-B6** — `experiments/CAM-REHAB-B6/manifest.json`

- train_command:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 103 /workspace/venvs/clr/bin/python cam_rehab/B/scripts/exp_b6_a_census.py --seeds 0 1
```

- eval_command: (in the same script)

**CAM-REHAB-C0** — `experiments/CAM-REHAB-C0/manifest.json`

- train_command:

```bash
taskset -c 100 python cam_rehab/C/scripts/c0_gate.py
```

- eval_command: (same script; summary in results/cam_rehab/C/CAM-REHAB-C0/summary.json)

**CAM-REHAB-C1** — `experiments/CAM-REHAB-C1/manifest.json`

- train_command:

```bash
REHABC_CPU=<cpu> taskset -c <cpu> python cam_rehab/C/scripts/c1_usefulness.py --lane <cpu>
```

- eval_command:

```bash
python cam_rehab/C/scripts/analyze_c1.py
```

**CAM-REHAB-C2** — `experiments/CAM-REHAB-C2/manifest.json`

- train_command:

```bash
REHABC_CPU=<cpu> taskset -c <cpu> python cam_rehab/C/scripts/c2_randomwalk.py --lane <cpu>
```

- eval_command:

```bash
python cam_rehab/C/scripts/analyze_c2.py
```

**CAM-REHAB-VC1** — `experiments/CAM-REHAB-VC1/manifest.json`

- train_command:

```bash
cd research/continual_learning && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 taskset -c 96 /workspace/venvs/clr/bin/python reviews/repro/code/REHAB-C-VERIFY/vc1_run.py --phase primary --seeds 100-119 (then --phase secondary, then optionally --phase markov)
```

- eval_command:

```bash
cd research/continual_learning && taskset -c 96 /workspace/venvs/clr/bin/python reviews/repro/code/REHAB-C-VERIFY/vc1_analyze.py
```

**CAM-REHAB-VC2** — `experiments/CAM-REHAB-VC2/manifest.json`

- train_command:

```bash
cd research/continual_learning && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 99 /workspace/venvs/clr/bin/python reviews/repro/code/REHAB-C-VERIFY/vc2_run.py --phase persist; then --phase rex --seeds 100-119
```

- eval_command:

```bash
cd research/continual_learning && PYTHONPATH=src taskset -c 98 /workspace/venvs/clr/bin/python reviews/repro/code/REHAB-C-VERIFY/vc_analyze.py
```

**CAM-REHAB-VC3** — `experiments/CAM-REHAB-VC3/manifest.json`

- train_command:

```bash
cd research/continual_learning && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=src taskset -c 98 /workspace/venvs/clr/bin/python reviews/repro/code/REHAB-C-VERIFY/vc3_run.py --seeds 100-119
```

- eval_command:

```bash
cd research/continual_learning && PYTHONPATH=src taskset -c 98 /workspace/venvs/clr/bin/python reviews/repro/code/REHAB-C-VERIFY/vc3_analyze.py
```

### Round 1-3 research teams (RES-E mechanisms, RES-F protection/routing, RES-G components)

**RES-E-CAL** — `experiments/RES-E-CAL/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 98 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-E-CAL/run.py <seed>
```

- eval_command:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-E-report/make_report.py
```

**RES-E-EB10** — `experiments/RES-E-EB10/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 98 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-E-EB10/run_proxy.py <seed> [levels]; experiments/RES-E-EB10/run_control.py <seed> [levels]
```

- eval_command:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-E-report/make_report.py
```

**RES-E-EB4** — `experiments/RES-E-EB4/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 98 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-E-EB4/run.py <seed>
```

- eval_command:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-E-report/make_report.py
```

**RES-E-EB6** — `experiments/RES-E-EB6/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 98 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-E-EB6/run.py <seed>
```

- eval_command:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-E-report/make_report.py
```

**RES-E-EB9** — `experiments/RES-E-EB9/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 98 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-E-EB9/run.py <seed>
```

- eval_command:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-E-report/make_report.py
```

**RES-E-EVALX** — `experiments/RES-E-EVALX/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 98-99 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-E-EVALX/manifest.json --results results/RES-E/EVALX
```

- eval_command:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python -m clr.evalx.runner summarize experiments/RES-E-EVALX/manifest.json --results results/RES-E/EVALX
```

**RES-F-EB3** — `experiments/RES-F-EB3/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-F-EB3/manifest.json --results results/RES-F/EB3
```

- eval_command:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-F-EB3/analyze.py
```

**RES-F-H3BOTH** — `experiments/RES-F-H3BOTH/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-F-H3BOTH/run.py queue
```

- eval_command:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-F-H3BOTH/analyze.py
```

**RES-F-INTEGRITY** — `experiments/RES-F-INTEGRITY/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-F-INTEGRITY/run.py
```

- eval_command: (in-run)

**RES-F-MOMENTS** — `experiments/RES-F-MOMENTS/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-F-MOMENTS/run.py
```

- eval_command: (metrics computed in-run with clr.metrics.summarize; summary by experiments/RES-F-MOMENTS/analyze.py)

**RES-F-ROUTE-EVALX** — `experiments/RES-F-ROUTE-EVALX/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-F-ROUTE-EVALX/manifest.json --results results/RES-F/ROUTE-EVALX
```

- eval_command:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python -m clr.evalx.runner summarize experiments/RES-F-ROUTE-EVALX/manifest.json --results results/RES-F/ROUTE-EVALX
```

**RES-F-ROUTE** — `experiments/RES-F-ROUTE/manifest.json`

- train_command:

```bash
PYTHONPATH=src taskset -c 51 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-F-ROUTE/run.py all
```

- eval_command:

```bash
PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-F-ROUTE/analyze.py
```

**RES-G-EB7** — `experiments/RES-G-EB7/manifest.json`

- train_command:

```bash
cd research/continual_learning && PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-G-EB7/manifest.json
```

- eval_command:

```bash
cd research/continual_learning && PYTHONPATH=src taskset -c 48 /workspace/venvs/clr/bin/python experiments/RES-G-EB7/analyze.py
```

**RES-G-G** — `experiments/RES-G-G/manifest.json`

- train_command:

```bash
cd research/continual_learning && PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/RES-G-G/manifest.json
```

- eval_command:

```bash
cd research/continual_learning && PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-G-G/analyze.py
```

**RES-G-SOLVERS** — `experiments/RES-G-SOLVERS/manifest.json`

- train_command:

```bash
cd research/continual_learning && PYTHONPATH=src taskset -c 48 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/RES-G-SOLVERS/run.py
```

- eval_command:

```bash
cd research/continual_learning && PYTHONPATH=src /workspace/venvs/clr/bin/python experiments/RES-G-SOLVERS/analyze.py
```

### Benchmark generator manifests and E-A1/E-A1b

**E-A1b** — `experiments/E-A1b/manifest.json`

- train_command:

```bash
bash experiments/E-A1b/run_all.sh
```

- eval_command:

```bash
PYTHONPATH=src taskset -c 52 /workspace/venvs/clr/bin/python experiments/E-A1b/analyze.py
```

**E-B1** — `experiments/E-B1/manifest.json` (generator / protocol manifest; no run command)

**E-B10** — `experiments/E-B10/manifest.json` (generator / protocol manifest; no run command)

**E-B11** — `experiments/E-B11/manifest.json` (generator / protocol manifest; no run command)

**E-B12** — `experiments/E-B12/manifest.json` (generator / protocol manifest; no run command)

**E-B2** — `experiments/E-B2/manifest.json` (generator / protocol manifest; no run command)

**E-B3** — `experiments/E-B3/manifest.json` (generator / protocol manifest; no run command)

**E-B4** — `experiments/E-B4/manifest.json` (generator / protocol manifest; no run command)

**E-B5** — `experiments/E-B5/manifest.json` (generator / protocol manifest; no run command)

**E-B6** — `experiments/E-B6/manifest.json` (generator / protocol manifest; no run command)

**E-B7** — `experiments/E-B7/manifest.json` (generator / protocol manifest; no run command)

**E-B8** — `experiments/E-B8/manifest.json` (generator / protocol manifest; no run command)

**E-B9** — `experiments/E-B9/manifest.json` (generator / protocol manifest; no run command)

### Evaluator validation (negative controls)

**EVALX-VALIDATION** — `experiments/EVALX-VALIDATION/manifest.json`

- train_command:

```bash
cd research/continual_learning && PYTHONPATH=src CLR_SEALED_DIR=<dir outside the repository> taskset -c 55 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 /workspace/venvs/clr/bin/python -m clr.evalx.runner run experiments/EVALX-VALIDATION/manifest.json
```

- eval_command:

```bash
cd research/continual_learning && PYTHONPATH=src taskset -c 55 env OMP_NUM_THREADS=1 /workspace/venvs/clr/bin/python experiments/EVALX-VALIDATION/compare.py
```

