# Reconstructing the monitor study

From the evidence directory use CPython 3.12.14, NumPy 2.5.4,
PyTorch 2.15.0+cpu and GNU C++ 14.2.0. The measured host reported
AMD EPYC 9V74, four CPU equivalents and 32 GiB. No GPU. The initial
specification, follow-ups and implementation versions are tracked
separately. Use the commits listed in the append-only attempt
record for the source associated with each result.

## Check the archives

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/gauge
g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared gauge/pool.cpp -o work/.cache/gauge/pool.so
python -m gauge.results
python -m gauge.outcomes
python -m work.attempt
python -m work.route
python roadmap.py next "$PWD/work/ACTIVE.jsonl"
```

The first two commands after compilation compare complete recomputed
tables against the archived canonical JSON. The extended table
requires the independent grade checksum. The archive under
`outcomes.json.gz` has group values in fractions and mean points
for every new solver, plus auxiliary panels, replay, workload and
K summaries. The last three entries of each effect are mean, lower
and upper in points. For savings the units are hundredths of the
five-second budget. The effect compares .8 times alternative CPU
to retained CPU. All original contrasts remain in `paired.json.gz`.
Timing fields reproduce only from the original archives.

## Regenerate the untracked priors

The following commands rebuild only the private local caches of
arrays from the public simulator and fixed seeds. The first 100
rows of a repetition run come from the corresponding live source.
Use a separate checkout with an empty cache. Keep one writer per
cache. Do not replace a historical archive. With recovered arrays
the independent readers can replay the complete learned path.

```sh
groups="0 1 2 3 4 5 6 7"
for arm in live repeat shift
do
    python -m gauge.train "$arm" 100 $groups
done
python -m gauge.returns $groups
python -m gauge.rank $groups
for g in $groups
do
    python -m gauge.isolate "$g"
done
python -m gauge.probe $groups
python -m gauge.action $groups
python -m unittest $(printf '%s\n' gauge/test*.py gauge/review/test*.py | sed 's/\.py$//;s|/|.|g')
```

For a new independent production run use a source-only copy
without producer measurement files or cached work. Leave the
independent review files available for comparison. Collect each
training arm with `python -m gauge.train collect live` and the
analogous repeat and shift commands. Run the returns, rank,
isolate, probe and action modules without group arguments to
collect their respective summaries. The parity and adequacy
modules reproduce the resumption and scale diagnostics. Cached
archives intentionally prevent rewriting. Expect costs and hashes
of time-bearing records to differ across machines.

```sh
python -m gauge.host
python -m gauge.buyer uniform cycle info
python -m gauge.ask horizon myopic scrambled blind variance joint
for b in uniform cycle info horizon myopic scrambled blind variance joint
do
    python -m gauge.solve "$b"
    python -m gauge.grade fit "$b"
    python -m gauge.generate "$b"
    python -m gauge.release "$b"
    python -m gauge.preserve "$b"
    python -m gauge.freeze "$b"
done
for stage in solve generate preserve
do
    python -m "gauge.$stage" again-info again-horizon
done
for panel in common twins
do
    python -m gauge.later "$panel"
    python -m gauge.reopen "$panel"
done
python -m gauge.bind
python -m gauge.receive
python -m gauge.service horizon info
python -m gauge.deliver horizon info
python -m gauge.curve fit horizon info
python -m gauge.curve score horizon info
python -m gauge.results --save
python -m gauge.outcomes --save
```

The reader notes under [review](review/) cover exact arithmetic,
coverage, optimizer paths, edited rankings, paid histories,
deployment and controls. Each reader was written by a separate
internal reviewer for that part of the producer. Readers reuse
earlier independent routines and the same tensor library. They
cannot verify the origin of clocks or process isolation.

## Resource ledger

* The previous [practice and first repair](initial.md) bought
  25,600,000 and 5,632,000 actions plus 32,000 for the separate
  scale block. Repetition and displaced training reuse paid data.
  The [probe study](review/action_review.md) adds 3,072,000.
  For one corresponding practice group this totals 4,288,000
  actions before the common scale block. Amortizing across the
  five paired cases of one primary deployment gives 857,600
  practice actions per case before the 320 live actions. Shared
  installations and control policies do not multiply the number
  of independent histories.
* Original and new purchase schedules used 38,400 and 76,800
  deployment actions. Reopening uses these same observations.
  The paired late challenge adds 20,480 and receiver installations
  6,400. Programs and service replays reuse existing data. The
  nine-byte transfer pays for binding on top of discovery.
* Across all six new schedules acquisition and its audit used
  71.59 and 62.33 CPU seconds. Conventional fitting, original
  induction and edit assembly measured 99.59, 58.43 and 59.99
  CPU seconds across their alternatives. Execution and calibration
  in the separate graders were 12.61, 91.18 and 82.63 seconds.
  Per-arm cap totals repeat shared setup. Never add those to
  these block costs. Direct primary solver replays used 35.68 CPU
  seconds on Horizon and 33.30 on Info.
* Repeated and final-only service together used 59.47 CPU seconds,
  at most 340,756 KiB process high water and 40,826 bytes variable
  storage. Total delivered size was 141,487,062 bytes. The
  [service reader](review/service_read.md) separates simultaneous
  feature duplicates from reuse over time. The [early reader](review/curve_read.md)
  checks censored outcomes and the different accounting for
  calibration in the early and original endpoints. Five controls
  crossed .95 on the shared one-order fallback then fell below it
  at every later checkpoint. Every variant averaged 281.25 capped
  actions across all 40 cases per schedule. Rational equality
  recovered 774 early matches absent from the floating comparison.
* Setup, design, verification, auxiliary examination and file
  access costs are incomplete. Preserve the original offline
  selector overruns. The measured deployments are eligible.
  These bills cannot establish an end-to-end efficiency advantage.
