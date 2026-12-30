# Reproduce the routing screen

From the evidence directory with Python 3.12.14, NumPy 2.5.4,
uv and GCC 14.2. [Runtime receipt](runtime.json) records the actual
kernel, library and solver hashes from this workspace. It supplements
the acquisition keys, which pin Python sources but omit the native
kernel and SAT binary. These hashes were measured after execution.
A rebuild on a different system can have different binary bytes.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p shuttle/.cache
uv pip install --python "$(command -v python)" --target shuttle/.cache/solver --only-binary :all: python-sat==1.9.dev28 six==1.17.0
export PYTHONPATH="$PWD/shuttle/.cache/solver:$PWD"
export SHUTTLE_JOIN_LIB="$PWD/shuttle/.cache/join.so"
g++ -std=c++17 -fPIC -O3 -shared shuttle/join.cpp -o "$SHUTTLE_JOIN_LIB"
python -m unittest shuttle.test_factor shuttle.test_shuttle_sat shuttle.review.test_routing_check shuttle.review.test_panel_check
python -m shuttle.calibration | cmp - shuttle/calibration.json
python -m shuttle.review.routing_check | cmp - shuttle/review/routing_check.json
python -m shuttle.review.range_check | cmp - shuttle/review/range_check.json
python -m shuttle.ambiguity | cmp - shuttle/ambiguity.json
python -m shuttle.shuttle_sat_smoke | cmp - shuttle/shuttle_sat_smoke.json
python -m shuttle.report | cmp - shuttle/report.json
python -m shuttle.extended | cmp - shuttle/extended.json
```

Read the [independent verification](review/panel_check.md). The public
archive is compressed JSON, including the original timing fields,
compiled graphs, purchases, candidates, grades and deletion witnesses.

```sh
archive=$(mktemp -d)
python -m shuttle.archive unpack "$archive"
python -m shuttle.review.panel_check "$archive/pilot" "$archive/scores" | cmp - shuttle/review/panel_check.json
python -m shuttle.review.panel_buy "$archive/pilot" | cmp - shuttle/review/panel_buy.json
```

Regenerate into a different empty directory. The final comparison skips
only the original timing and memory fields. Reissuing each job against
the same matching checkpoint directory skips completed units. Start
from a new directory on code changes.

```sh
out=$(mktemp -d)
python -m shuttle.acquire "$out/pilot" uniform fixed --limit 3
python -m shuttle.acquire "$out/pilot" uniform fixed adaptive dispute
python -m shuttle.acquire "$out/pilot" uniform fixed adaptive dispute --engine factor
python -m shuttle.evaluate "$out/pilot" "$out/scores" uniform fixed adaptive dispute
python -m shuttle.evaluate "$out/pilot" "$out/scores" uniform fixed adaptive dispute --engine factor
python -m shuttle.delete_trials "$out/pilot" "$out/deletion"
python -m shuttle.archive match "$out"
```
