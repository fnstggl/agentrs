# Strong pooled solver, development only

Freeze both minimum profile error and a separate approximate posterior
decision on all three pilot tapes and the flood purchases. Use all 160
cases, each at 16 and 32 from scratch. Supply just ordered commands
and meter readings. The input distribution and costs are public.
Keep the two mass orientations on the same executable with a signed
refit. Keep every control. Save profile and sampling work separately.
The posterior routine can fall back to profile and can consume more
than three CPU seconds. Report actual costs, cap excursions and sampling
exhaustion. This is a frontier, with no equal resource claim. Include
both arms and any stronger solver in future comparisons regardless
of their outcomes. The authors of the two new competitors worked
independently without access to each other's choices.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export RUNOFF_ENVELOPE_LIB="$PWD/work/.cache/runoff/envelope.so"
g++ -std=c++17 -O3 -march=native -fopenmp-simd -fno-math-errno -ffp-contract=off -mprefer-vector-width=512 -Wall -Wextra -pedantic -shared -fPIC runoff/review/envelope.cpp -o "$RUNOFF_ENVELOPE_LIB"
python -m runoff.rival lock work/.cache/runoff/strong
python -m runoff.rival grade work/.cache/runoff/strong
```

GCC 14.2 here. Each unit can run in isolation using optional
start, stop, stride arguments. The lock is saved after each prefix.
Only then allow a separate launch to score the two graphs. No new
measurements. Compare compiled bytes and fresh fits to the original
paired deployment path. Inputs, lock and scores are independently
addressable. CPU and memory fields depend on hardware and order.
