# Reading and regenerating the development results

Use one thread from the evidence directory. The separate dependency
directory contains SciPy 1.16.3 and the project environment provides
NumPy 2.5.4 and CPU PyTorch 2.15.0. Set the Python path if SciPy is installed
there. The following checks use only committed measurements, with
the native synthetic tests requiring the shared libraries.

```sh
export PYTHONPATH="$PWD/work/.cache/survey-deps:$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/survey
for name in rival phase phase_relation
do
  g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared "survey/$name.cpp" -o "work/.cache/survey/$name.so"
done
python -m survey.check
python -m survey.overall
python -m survey.paired
python -m survey.review.active_effects | cmp - survey/review/active_effects.json
python -m survey.review.read_rebind | cmp - survey/review/read_rebind.json
python -m unittest $(printf '%s\n' survey/test*.py survey/review/test*.py survey/{rival_fixtures,phase_tests,phase_relation_tests}.py|sed 's/\.py$//;s|/|.|g')
```

In overall, solver rows are paired within buyer, law and deadline.
Buyer rows are paired within law, deadline and arm. The last four
fields give eight signed differences in hits, their mean in percentage
points, and the clipped lower and upper endpoints. In paired, each
grade difference is the first named arm less the second. CPU entries
use 80 percent of the alternative less retained, in points of the
five-second budget. Successful service at 32 uses a fresh program,
distinct from frozen structural refitting.

## Regenerate local learned parameters

Training histories are versioned by group. Run these in a fresh cache
to recreate the missing weights, or resume an interrupted group with
the same invocation. The archived timers will differ. The commands
for checking practice updates and transfer are in the
[training](review/practice_read.md), [deployment](review/waypoint_readback.md),
[relation](review/relation_readback.md), [posterior](review/project_readback.md),
[value](review/returns_read.md), [acquisition](review/active_readback.md),
[revision](review/late_read.md), [recipient](review/read_rebind.md)
and [service](review/service_read.md) reports.

```sh
for kind in live scramble
do
  python -m survey.train "$kind" 100 0 1 2 3 4 5 6 7
done
```

For a new generation of the measured stages use an isolated copy of
the source without generated survey archives or checkpoints, keeping
the independent comparison summary for checking. Do not overwrite
old evidence. These are the generation commands, in dependency
order. Archivers consume a completed stage if present. Audits above
reconstruct instead. The unpriced wall time of model loading,
verification and compilation will vary. The original pilot and
excess-work studies have separate receipts.

```sh
for kind in live scramble
do
  python -m survey.train collect "$kind"
done
python -m survey.adequacy
python -m survey.calibrate 0 1 2 3 4 5 6 7
python -m survey.calibrate
python -m survey.value 0 1 2 3 4 5 6 7
python -m survey.value
python -m survey.policy
python -m survey.acquire goals
for b in scatter strips mesh adapt rival
do
  python -m survey.acquire "$b"
  python -m survey.acquire "repeat-$b"
  python -m survey.solve plain "$b"
  python -m survey.solve again-plain "$b"
done
python -m survey.correct
for b in scatter strips mesh adapt rival delayed short blindpath spread miscredit dissent
do
  case "$b" in
    delayed|short|blindpath|spread|miscredit|dissent)
      python -m survey.investigate "$b"
      python -m survey.solve plain "$b"
      python -m survey.active_fit "$b"
      ;;
  esac
  python -m survey.solve rival "$b"
  for stage in plain rival phase
  do
    python -m survey.grade "$stage" "$b"
  done
  python -m survey.reason "$b"
  python -m survey.release learn "$b"
  python -m survey.relate "$b"
  python -m survey.relation_grade "$b"
  python -m survey.project fit "$b"
  python -m survey.project grade "$b"
done
python -m survey.solve again-plain delayed
python -m survey.reason again-rival again-delayed
python -m survey.late rival strips
python -m survey.late_grade rival strips
python -m survey.rebind
python -m survey.recipient_grade
python -m survey.service fit delayed rival
python -m survey.service grade delayed rival
python -m survey.curve fit rival delayed
python -m survey.curve grade rival delayed
python -m survey.overall --save
python -m survey.paired --save
```

Check score and program commitments across runs. Compare numerical
checksums only with the recorded backends. Raw archive bytes include
times and memory. The early phase comparison and relation table
remain under their original hashes.
