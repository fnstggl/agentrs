# Reconstruct the priority experiment

Use the evidence directory on the development branch.
The CPU measurements used Python 3.12.14, NumPy 2.5.4 and
GCC 14.2.0 on x86-64 AMD EPYC 9V74 with a shared four-core
quota and 32 GiB limit. Each worker uses one numerical thread.
Search and fit timings are observations. Independent builds,
architectures and numerical libraries can change times,
tied choices and exact numerical digests.

The public data contain response tapes, terminal proposals,
issued graphs, cost records, packed goal hits and practice
commitments. Optimizer states and numerical weights are
local. Regenerate them from the practice scripts. A completed
stage reads its existing archive. A partial stage continues
from its matching local unit files. Use a fresh scratch copy
with generated archives moved aside for a full new run.
Do not mix partial runs across versions.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p work/.cache/precedence
for unit in search features guide preserve partial review/rival
do
    g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC precedence/$unit.cpp -o work/.cache/precedence/${unit##*/}.so || exit 1
done
python -m precedence.buy plain review probe active
python -m precedence.fit plain review probe active
python -m precedence.rivals plain review probe active
python -m precedence.grade fit plain review probe active
python -m precedence.grade rivals plain review probe active
python -m precedence.train 0,1,2,3,4,5,6,7 10000
python -m precedence.train collect
python -m precedence.learn plain active
python -m precedence.grade learn plain active
python -m precedence.bank plain active
python -m precedence.rebuild plain review probe active
python -m precedence.preserve plain active
python -m precedence.grade preserve plain active
python -c "from precedence.bank import run; [run('preserve', b, ['anchor','paid','no-info','anchor-cold']) for b in ('plain','active')]"
python -m precedence.gatetrain 0,1,2,3,4,5,6,7 1000
python -m precedence.gatetrain collect
python -m precedence.gates plain active
python -m precedence.grade gates plain active
python -m precedence.gate_bank plain active
python -m precedence.late fit
python -m precedence.late grade
python -m precedence.receive fit
python -m precedence.receive grade
python -m precedence.late fit narrow
python -m precedence.late grade narrow
python -m precedence.service
python -m precedence.service_grade
python -m precedence.results
python -m unittest $(find precedence -name 'test*.py' -o -name '*_test.py' -o -name '*_tests.py' | sed 's#/#.#g;s/.py$//') work.test_route work.test_regression
```

On the original run, generate the primary practice and gate
histories in shards, then collect the committed output once.
If using the tracked practice archives to reconstruct the
local parameter files, **skip both collect commands**.
Those archives include the original clocks and are immutable.
The numerical snapshot hashes are checked on loading.
The original first Plain population call attempted to load
the library while the separate compile was incomplete. The
loader raised OSError on the first structural case after
three saved controls. No structural fit or grade came from
that interrupted call. Once compilation finished the same
stage resumed from those controls. Compile before running.

The [mathematical checks](review/identity.md),
[conventional challenge](review/rival.md),
[acquisition and deployment reader](review/precedence_read.md)
and [subset reader](review/gate_review.md) and [diagnostic reader](review/follow_read.md) give independent
commands and limits. Readers use the supplied search endpoints
where indicated. Timing, historical order of processes and
private file isolation cannot be certified by a numerical
reconstruction.

## Reading the measurements

Decompress scores.json.gz as JSON. Quality is indexed by
schedule, rule, deadline and arm. The units field keeps
the eight group scores in increasing order. In contrasts.json.gz
the final two method names identify the subtraction, left
minus right. Entries contain the paired fractional vector,
mean in percentage points and simultaneous lower and upper
bounds. Buyer contrasts hold the method fixed. CPU contrasts
test .8 times the competitor minus retained work as a share
of five seconds, capped per method at one. Local late grades
use each branch's own available head data. Common grades
use the actual 32 reports in every final calibration.
All checks are exploratory. No receipt enters a promotion
predicate.
