# Reproduce Finding A

Run from the engineering/finding_a directory of this branch. This study used Python 3.12, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8 for the optional chart. No GPU is required. Use a fresh output directory. Do not run with Python assertions disabled.

## Inspect the published results without retraining

The three evidence files include measurements rounded to nine decimal places. The analysis unit for the new primary comparisons is the paired mean in an independent training and test stream. Full precision per-task data for the old-panel substitutions can be regenerated. The compact panel stores the means per training seed. The replay scripts rebuild the original study and verify model hashes. Digests and timing can vary across numerical libraries.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python3 audit.py
python3 -m unittest -v test_finding alt.test_stack
python3 compact.py tables
python3 tabulate.py tables/original.json
python3 tabulate.py tables/repeat.json tables/replay.json
python3 tabulate.py tables/gate.json
python3 tabulate.py tables/span.json
```

The tabulator reports the left method's error minus the right method's error. Positive differences favor the right method. The optional command `python3 plot.py` regenerates learning.svg from calibration_evidence.json.

## Recreate the runs

Use the thread settings above. These commands start up to six CPU processes and run independently of the worker branches. The old study writes into a fresh directory. The new scripts use exclusive creation for their results.

```bash
mkdir rerun
python3 ../study.py --output rerun/study.json
python3 forensics/replay.py rerun/study.json rerun/details.json
python3 forensics/intervene.py rerun/study.json rerun/arms.json
python3 alt/stack.py --output rerun/development.json
python3 replay_panel.py rerun/study.json rerun/panel.json
python3 benchmark.py rerun/original.json
python3 mismatch.py rerun/mismatch.json
python3 repeat.py rerun/repeat.json
python3 replay_control.py rerun/replay.json
python3 gate.py rerun/gate.json
python3 run_span.py rerun/span.json
python3 scramble.py rerun/scrambled.json
python3 tabulate.py rerun/original.json
python3 tabulate.py rerun/repeat.json rerun/replay.json
python3 tabulate.py rerun/gate.json
python3 tabulate.py rerun/span.json
```

The pilot modes are separate. Run `python3 moments.py` for the one-seed kernel pilot and `python3 calibrate.py 3998 random` for the random spline pilot. The other development choices for the latter are original, broad and recurring. For a fresh evidence bundle in a clean directory, copy compact.py there and put details.json and arms.json under forensics, development.json under alt, and the other JSON outputs at its top level. Run compact.py with no arguments. It does not overwrite the published files.

## Cost accounting

| Script | Total measured CPU seconds for the indicated runs |
|---|---:|
| benchmark.py | 487.0 |
| repeat.py | 419.3 |
| gate.py | 403.9 |
| run_span.py | 147.2 |
| mismatch.py | 140.8 |
| replay_control.py | 40.0 |
| scramble.py | 45.8 |

Costs include training and scoring all arms in those scripts, including negative results. They omit earlier pilots, replay of the original study, other diagnostics and development work. They measure CPU process time, not accelerator cost or matched latency. For the comparison in repeat.py, 8,192 prior investigations cost on average 356,465 training labels and 8.53 CPU seconds for one related-law fit including the residual variant. Gate.py retrains each information condition independently. No total-cost superiority is established. The tests use deterministic seeds and fresh recipients. Because these are known public equations, no amount of repetition makes a blindly held-out test family.
