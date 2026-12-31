# Reproduction notes

All commands run under Bash from the evidence directory,
on Python 3.12 with NumPy 2.5.4 and GCC 14.2. Use a
disposable clean archive of this revision. Numerical
library versions, architecture, and reduction order
matter for exact byte replay. Do not replace established
evidence with newly timed results.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p work/.cache/snap
time g++ -std=c++17 -Wall -Wextra -O3 -march=native -fPIC -shared snap/locate.cpp -o work/.cache/snap/locate.so
time g++ -O3 -std=c++17 -march=native -shared -fPIC snap/review/solver.cpp -o work/.cache/snap/solver.so
time g++ -std=c++17 -Wall -Wextra -O3 -march=native -fPIC -shared snap/sculpt.cpp -o work/.cache/snap/sculpt.so
g++ -std=c++17 -O3 -march=native -fPIC -shared snap/review/solver_checks.cpp -o work/.cache/snap/solver_checks.so
g++ -std=c++17 -O3 -fPIC -shared snap/review/read_trajectory.cpp -o work/.cache/snap/reader.so
g++ -O3 -std=c++17 -march=native -fPIC -shared -ffp-contract=off snap/review/read_sculpt.cpp -o work/.cache/snap/palette.so
export SNAP_STATIC_READ=work/.cache/snap/reader.so SNAP_TRAJECTORY_READ=work/.cache/snap/reader.so SNAP_SCULPT_READ=work/.cache/snap/palette.so
python -B -m unittest $(find snap -name "test_*.py" -print |sort)
```

## Read the existing evidence

The measured archives are immutable, so most production
entry points first check for existing results. Use
[schedule and grade reconstruction](review/read.md),
[practice replay](review/read_practice.md) and
[exact small cases](review/geometry.md) to check those
records. Recover local sufficient statistics from the
recorded answers before checking [decisions](review/read_criteria.md),
[construction](review/read_sculpt.md) and [service](review/read_service.md).
No new practice requests are needed. Geometry kernels
for the independent readers are separate from production.

```sh
python -B -m snap.restore
python -B -m snap.review.read_secondary
python -B - <<'PY'
from snap.records import path, pack
from snap.results import primary, STAGES
from snap.supplement import collect
for tag, stages, name in [('',STAGES,'choose.paired'),
        ('final_',STAGES+('project',),'project.protected')]:
    s,c=primary(stages,name)
    assert pack(s)==path(tag+'scores').read_bytes()
    assert pack(c)==path(tag+'contrasts').read_bytes()
assert pack(collect())==path('supplement').read_bytes()
PY
```

For a complete fresh run, use a separate copy with just
the source code and empty output and checkpoint directories.
Start the native builds there. The following commands are
in dependency order. Avoid running the score writers in a
directory containing an existing summary. Training
checkpoints stay in the local cache. If interrupted,
resume with the same command. An already completed
history is read with the restore command above.

```sh
buyers=(plain cover local active rival)
python -B -m snap.exposure
python -B -m snap.buy "${buyers[@]}"
python -B -m snap.fit "${buyers[@]}"
python -B -m snap.grade base "${buyers[@]}"
python -B -m snap.alternative "${buyers[@]}"
python -B -m snap.grade alt "${buyers[@]}"
python -B -m snap.opportunity "${buyers[@]}"
python -B -m snap.limits
python -B -m snap.train 0 1 2 3 4 5 6 7
python -B -m snap.choose "${buyers[@]}"
python -B -m snap.grade choose "${buyers[@]}"
python -B -m snap.results
python -B -m snap.project "${buyers[@]}"
python -B -m snap.grade project "${buyers[@]}"
python -B -m snap.final_results
python -B -m snap.literal
python -B -m snap.cuts
python -B -m snap.reuse
python -B -m snap.late
python -B -m snap.late_trace
python -B -m snap.service
python -B -m snap.supplement
```

Hardware and timing can change resource records. The
archived practice parent commitments include those charges.
A new timed run has different parents even if all proposals,
forecasts, fitted parameters and decisions match.
