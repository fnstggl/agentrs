#!/usr/bin/env bash
# Run in a clean copy. This writes local study outputs and replaces generated reports.
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest -q
(cd order && python -m unittest -q && python report.py --verify && python reject.py --verify)
if [ "${1:-}" = "--verify" ]; then
    python reduce.py --verify
    python summarize.py --verify
    python summarize_local.py --verify
    exit 0
fi
mkdir -p results
for s in {7220..7227}; do python study.py "$s" 64 "results/study_$s.json"; done
for s in {8210..8217}; do python adaptive.py "$s" 48 "results/adaptive_$s.json"; done
for s in {9130..9137}; do python compose.py "$s" 48 "results/compose_$s.json"; done
for s in {31700..31711}; do python binding_run.py "$s" 32 "results/binding_$s.json"; done
for s in {41200..41207}; do python continual.py "$s" "results/continual_$s.json"; done
for s in {51100..51107}; do python decision.py "$s" "results/decision_$s.json"; done
for s in {62000..62011}; do python abstraction.py "$s" "results/abstraction_$s.json"; done
for s in {73000..73011}; do
    python local.py "$s" "results/local_$s.json" --primary
    python local.py "$s" "results/extra_$s.json"
done
python reduce.py
python summarize.py
python summarize_local.py
