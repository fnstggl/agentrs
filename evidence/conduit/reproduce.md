# Reproduce the routing study

Use the evidence directory. The run used Python 3.12.14,
NumPy 2.5.4, GCC 14.2 and Linux x86-64. These were separate
single-threaded workers on a shared four-core CPU allocation.
No learned weights or native binaries are needed from an
external service. Compiler choices can change floating-point
decisions. Keep the flags for byte comparisons. Key source
locks were 3572bc56 for the split, 47604614 for blind fitting,
ee2880dc for the adaptive challenger, b130c8f8 for moment
learning, a0578412 for the optimizer, a40f6118 for the first
release, e5589344 and 130ae71a for survival learning, ff90311a
for guided exchanges, 03a6a340 and 2e0485ec for conditional
search. The [attempt chain](../work/attempts.jsonl) links
measurements and readers. These are development data only.

## Build and test

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
mkdir -p work/.cache/conduit
for name in search guide
do
  c++ -std=c++17 -O3 -ffp-contract=off -mpopcnt -fPIC -shared "conduit/$name.cpp" -o "work/.cache/conduit/$name.so"
done
c++ -std=c++17 -O3 -march=native -fPIC -shared conduit/review/design.cpp -o work/.cache/conduit/design.so
c++ -std=c++17 -O3 -march=native -fPIC -shared conduit/bank.cpp -o work/.cache/conduit/bank.so
python -m work.route
python roadmap.py next "$PWD/work/ACTIVE.jsonl"
```

Use the explicit module names. The checks also include
the gate routing and archived regression.

```sh
python -m unittest $(find conduit -name 'test*.py' | sed 's#/#.#g;s/\.py$//') work.test_route work.test_regression
```

## Read the measurements

```sh
python -m conduit.results
python -m conduit.review.support | cmp - conduit/review/support.json
python -m conduit.review.fixed_capacity | cmp - conduit/review/fixed_capacity.json
python -m conduit.review.certificates | cmp - conduit/review/certificates.json
python -m conduit.review.conduit_pilot_read | cmp - conduit/review/conduit_pilot_read.json
python -m conduit.review.conduit_pilot_read --stage pool | cmp - conduit/review/conduit_pool_read.json
python -m conduit.review.projection_check | cmp - conduit/review/projection_check.json
python -m conduit.review.transfer_read | cmp - conduit/review/transfer_read.json
python -m conduit.review.late_read | cmp - conduit/review/late_read.json
```

The aggregate command compares uncompressed canonical bytes
when the outputs already exist. Read any score or contrast
using the public files.

```sh
python - <<'PY'
from conduit.records import path,gzip,json
s=json.loads(gzip.decompress(path('scores').read_bytes()))
c=json.loads(gzip.decompress(path('contrasts').read_bytes()))
print(s['quality']['main/design/Through/16']['block-guided'])
print(s['units']['main/design/Staged/32']['long-guided-cold'])
print(c['main/design/Staged/32/block-guided/long-center-cold'])
PY
```

Contrasts store eight paired differences on the unit scale
and the mean and simultaneous endpoints in percentage points.
The service contrast keys containing `seconds` scale CPU by
the five-second entitlement. Their point estimates are
percentage points **of that cap**. Raw values in seconds are
under `service_cpu`. The two raw arms named random are separate.
The aggregate keeps the pilot random assignment arm as random
and calls the learned weight shuffle scramble. The first
aggregation caught the duplicate by checking group count before
any scores were written. The distinction changed no grade.

## Regenerate practice for the independent readers

```sh
python -m conduit.train 0,1,2,3,4,5,6,7 1000
python -m conduit.train 0,1,2,3,4,5,6,7 10000
python -m conduit.teach 0,1,2,3,4,5,6,7 1000
python -m conduit.review.practice_read | cmp - conduit/review/practice_read.json
python - <<'PY'
from pathlib import Path
from conduit.review.strip_read import run,p
data=run(Path('conduit'),None)
saved=p.json.loads(Path('conduit/review/strip_read.json').read_bytes())
del saved['counts']['checkpoints']
assert p.canon(data)==p.canon(saved)
PY
python -m conduit.review.conduit_learn_read | cmp - conduit/review/conduit_learn_read.json
python -m conduit.review.bank_read | cmp - conduit/review/bank_read.json
```

The snippet replays the entire deletion training and omits only
the optional historical file-chain count. The strict local
checkpoint comparison in strip_read includes the original clocks.

Initial training used three workers sharing no histories.
The groups were 0,3,6 and 1,4,7 and 2,5. Later training
used one worker. Both resume at increments of 100 with the
optimizer buffers and retained tensors. The recorded training
files include historical timers. Regeneration must preserve
inputs, predictions, loss histories and weights. It will not
recreate the clocks or predecessor hashes that include clocks.
Only run the collect commands with the corresponding local
checkpoints in a new output workspace. See the independent
[practice](review/practice_read.md), [stripping](review/strip_read.md),
[threshold](review/parity_limit.md), [guide](review/guide_read.md)
and [bank](review/bank_read.md) notes for their exact scope.

## Acquisition through release

Existing archives are immutable. Running these commands against
the published tree reads completed stages and resumes any missing
ones. For new measurements use an isolated disposable copy
containing the sources and no generated archives or cached units.
Do not overwrite historical data. Archive producers operate
at one complete installation or batch at a time. Exact parity
under interruption is tested on small disjoint examples.

```sh
python -m conduit.buy uniform density design
python -m conduit.fit uniform density design
python -m conduit.grade fit uniform density design
python -m conduit.pool uniform density design
python -m conduit.grade pool uniform density design
python -m conduit.rebuild design uniform density
python -m conduit.train collect
python -m conduit.learn uniform design
python -m conduit.grade learn uniform design
python -m conduit.diagnose
python -m conduit.teach collect
python -m conduit.revise uniform design
python -m conduit.grade revise uniform design
python -m conduit.conditional design uniform
python -m conduit.grade conditional design uniform
python -m conduit.recover
python -m conduit.recipient fit
python -m conduit.recipient grade
python -m conduit.late fit
python -m conduit.late grade
python -m conduit.service fit
python -m conduit.service grade
python -m conduit.results
```

Build, solving, replay, fresh readout, synthetic comparison
and scoring costs have different meanings. Solver records
include rejection costs. Each selector is charged the full
cost of its shared generation. Do not sum these charges as
time spent to create the archive. Compressed output, readback,
development and review overhead are outside the deployed
method's cost. This is not a full systems efficiency claim.
