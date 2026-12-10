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
