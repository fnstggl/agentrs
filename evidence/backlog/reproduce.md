# Replay the queue development study

Run from the evidence directory with Python 3.12.14, NumPy
2.5.4 and GNU C++ 14.2 on the recorded CPU architecture.
No training package, credentials or external dataset required.
The run used one thread per process on AMD EPYC 9V74,
a four-core quota and a 32 GiB cgroup. For the existing
published evidence use the independent readers below. They
need no local parameters. Do not run fresh training against
existing timed records. The writers refuse replacement.

For a new run, copy the code into a separate working area,
leaving out measured deployment and training archives.
The following setup keeps the import path of other public
modules and creates new unit locks under the temporary root.
Run both blocks in the same shell.

```sh
original=$PWD
scratch=$(mktemp -d)
export PYTHONPATH="$original:${PYTHONPATH:-}"
mkdir -p "$scratch/backlog" "$scratch/work"
cp backlog/*.py backlog/*.cpp "$scratch/backlog/"
cp -R backlog/review "$scratch/backlog/"
cp work/route.py "$scratch/work/"
cd "$scratch"
```

New timers and cost digests will differ. The last checks
use the original directory for the time-independent witness.
For exact table checks against the recorded timers, run
those commands on the published archives.

```sh
set -eC
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
dir=work/.cache/backlog
mkdir -p "$dir"
build_queue_library() {
    g++ -std=c++17 -O3 -march=native -ffp-contract=off -shared -fPIC "$1" -o "$dir/$2.so"
}
build_queue_library backlog/review/rival.cpp rival
patch -o "$dir/reset.cpp" backlog/review/rival.cpp < backlog/review/rival_reset.patch
build_queue_library "$dir/reset.cpp" reset
for lib in offers binding integrate
do
    build_queue_library "backlog/$lib.cpp" "$lib"
done
schedules='plain cover repeat active corrected'
python -B -m unittest backlog.test_source backlog.test_learn backlog.test_binding backlog.test_mass
python -B -m backlog.buy plain cover repeat active
BACKLOG_RIVAL_LIB="$dir/reset.so" python -B -m backlog.buy corrected
python -B -m backlog.fit base $schedules
python -B -m backlog.scale $schedules
python -B -m backlog.fit challenge $schedules
python -B -m backlog.direct
python -B -m backlog.grade direct repeat
for stage in base scale challenge
do
    python -B -m backlog.grade "$stage" $schedules
done
python -B -m backlog.train
python -B -m backlog.learned $schedules
python -B -m backlog.grade learned $schedules
python -B -m backlog.surgery $schedules
python -B -m backlog.grade surgery $schedules
python -B -m backlog.frontier $schedules
python -B -m backlog.retune
python -B -m backlog.rebind $schedules
python -B -m backlog.grade rebind $schedules
python -B -m backlog.refront $schedules
python -B -m backlog.reweight
python -B -m backlog.mix $schedules
python -B -m backlog.grade mix $schedules
python -B -m backlog.later
python -B -m backlog.late_rival
python -B -m backlog.reopen
python -B - <<'PY'
from backlog.grade import run_stage
from backlog.later import START
for branch in ('late','neutral'):
    run_stage('reopen',branch,START)
run_stage('pooled','late',START)
PY
python -B -m backlog.recipient
python -B -m backlog.send $schedules
python -B -m backlog.delivery $schedules
python -B -m backlog.service $schedules
python -B -m backlog.service_grade $schedules
python -B -m backlog.failure | cmp - "$original/backlog/failure.json"
python -B -m backlog.table buy check base scale challenge learned surgery frontier > backlog/first.json
python -B -m backlog.table rebind refront > backlog/binding.json
python -B -m backlog.table mix > backlog/mixture.json
python -B -m backlog.results
```

For a reconstruction of the existing files without regenerating
the training ensembles, use the public commands in
[identifiability](review/queue_limits.md),
[conventional inference](review/read.md),
[Repeat bound](review/bound_read.md),
[learning](review/read_practice.md),
[binding](review/read_binding.md),
[mixture](review/read_mixture.md),
[late revision](review/read_reopen.md) and
[transfer](review/read_fragment.md). For the initial coverage
and restored predictions run
`python -B -m backlog.review.read_model | cmp - backlog/review/read_model.json`.
These internal checks use the same numerical environment.
They cannot provide external confirmation or authenticate
historical resource measurements.
