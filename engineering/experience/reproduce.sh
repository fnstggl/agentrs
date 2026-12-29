#!/usr/bin/env bash
# Use a fresh disposable Linux environment. This study uses fixed /tmp paths.
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest -v test_experience
for s in {11..17}; do
  python train.py full "$s"
  if (( s<=13 )); then
    for arm in once blind static absolute replay; do python train.py "$arm" "$s"; done
  fi
  if (( s==11 )); then python train.py narrow 11; python train.py wide 11; fi
  python evaluate.py "$s" --b 128
  python hybrid.py "$s"
  if (( s<=14 )); then python bridge.py "$s"; fi
done
for s in {31..42}; do
  python skills.py "$s" --b 128
  python continual.py "$s" --b 128
done
python external.py
python repair.py
for s in {92..107}; do
  python one_trial.py "$s"
  python revision.py "$s"
  python adapt.py "$s"
done
python collect.py
python summary.py
