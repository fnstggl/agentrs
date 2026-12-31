# Reconstruct the span experiments

Use CPython 3.12.14, NumPy 2.5.4, PyTorch 2.15.0+cpu and GNU C++
14.2.0. Original hardware reported AMD EPYC 9V74 with four CPU
equivalents and 32 GiB. The service kernel needs x86 POPCNT.
Keep the working directory at evidence. Sources under marking/review
are independent internal readbacks of the corresponding producer
measurements, using shared libraries and earlier internal readers.
They are not external sign-off. The [main decision](decision.md)
describes the limitations of the scores.

## Read-only reconstructions

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work/.cache/marking
g++ -std=c++17 -O3 -fPIC -shared marking/enumerate.cpp -o work/.cache/marking/scan.so
g++ -std=c++17 -O3 -fPIC -shared marking/sweep.cpp -o work/.cache/marking/sweep.so
g++ -std=c++17 -O3 -mpopcnt -fPIC -shared marking/loss.cpp -o work/.cache/marking/loss.so
g++ -std=c++17 -O3 -fPIC -shared marking/review/span_scan.cpp -o work/.cache/marking/span_check.so
g++ -std=c++17 -O3 -fPIC -shared marking/review/value_path.cpp -o work/.cache/marking/value_path.so
g++ -std=c++17 -O3 -fPIC -shared marking/review/whole_path.cpp -o work/.cache/marking/whole_path.so
python -m marking.results
python -m marking.curves
python -m marking.refee
python -m marking.review.identify_check | cmp - marking/review/identify_check.json
python -m marking.review.span_read | cmp - marking/review/span_read.json
python -m marking.review.search_read archive | cmp - marking/review/search_read.json
python -m marking.review.late_read archive | cmp - marking/review/late_read.json
python -m unittest $(printf '%s\n' marking/test*.py marking/review/test*.py | sed 's/\.py$//;s|/|.|g')
python -m work.attempt
python -m work.route
python roadmap.py next "$PWD/work/ACTIVE.jsonl"
```

The summary commands reconstruct complete outcome and curve files
from their individual measurements. Supplemental fee display uses
the retained charges. The independent reader notes provide other
commands, dependency limits and alternative mathematical checks.
Use matching CPU libraries for bitwise training comparisons.

## Local practice regeneration

No parameter snapshots are published. The following rebuild the
private numeric arrays locally from the public algorithms. Keep
the files under work/.cache/marking on one machine. Do not write
simultaneously to the same group. Each practice or intervention
block has one complete immutable save. Optimizer groups are
committed by checkpoint with parity checks on restart.

```sh
groups="0 1 2 3 4 5 6 7"
python -m marking.practice $groups
python -m marking.value $groups
python -m marking.learn $groups
python -m marking.extend $groups
python -m marking.review.learn_read --hashes-only
python -m marking.review.scale_read --hashes-only
python -m marking.review.search_read
python -m marking.review.whole_read
python -m marking.review.receiver_read
python -m marking.review.late_read
```

Running a numbered group command with no group arguments collects
a public summary. Use collection only on a fresh source-only copy
without historical producer archives. This includes practice,
value, learn and extend. Other commands that rediscover existing
archives verify membership and keep earlier values. Independent
time-bearing records will have different digests across machines.
All steps below describe new production on that separate copy.

```sh
python -m marking.host
python -m marking.cover
python -m marking.adaptive
python -m marking.partition ent disagree
buyers="uniform persistent cover adaptive ent disagree"
python -m marking.solve $buyers
python -m marking.grade $buyers
python -m marking.search uniform ent
python -m marking.search again-uniform again-ent
python -m marking.judge uniform ent
python -m marking.full uniform ent
python -m marking.finish uniform ent
python -m marking.transfer
python -m marking.recipient
for panel in common pairs
do
    python -m marking.late "$panel"
    python -m marking.recheck "$panel"
done
python -m marking.refee --save
python -m marking.service uniform
python -m marking.service ent
python -m marking.delivery uniform ent
python -m marking.results --save
python -m marking.early
python -m marking.curves --save
```

Each compressed JSON archive is readable with the ordinary gzip
reader. Stage files contain individual cases keyed by group and
law. Input orders, display bits, commitments, decoded instruction
records, fitted signs, predictions and exact error counts are
separate. The field named future in bounded-search nominations is
a commitment to the vector of fitting-prefix losses. It contains
no future feedback. The effects file contains all main, auxiliary
and timing comparisons. Values are eight paired differences in
fractions, followed by mean and simultaneous limits in percentage
points. Service savings use hundredths of the five-second budget.
The learning file adds the early cost contrasts. Streams report
hits in reused orders summed over sites. Check the reader for
distinct reuse counts.
