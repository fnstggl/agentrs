#!/usr/bin/env bash
# From evidence/ run with bash revise/reproduce.sh <new-directory>
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
D=$1
mkdir "$D"
python -m unittest discover -s revise -t .
python -m revise.scope >"$D/screen.json"
python -m revise.experiment "$D/panel1"
python -m revise.buy "$D/buyers"
python -m revise.extend "$D/final1" "$D/panel1"
python -m revise.extend "$D/final2" "$D/buyers"/{learned,credit,planning,fixed,shuffled}
python -m revise.transfer "$D/panel1" >"$D/transfer.jsonl"
python -m revise.reuse "$D/reuse"
python -m revise.challenge "$D/reuse" >"$D/eight.jsonl"
python -m revise.calibrate "$D/reuse/units.jsonl" "$D/eight.jsonl" >"$D/decisions.jsonl"
python -m revise.falsify "$D/reuse/units.jsonl" "$D/eight.jsonl" >"$D/lesions.jsonl"
python -m revise.live >"$D/live.jsonl" 2>"$D/live.log"
python -m revise.report --panels --run "$D" | tee "$D/report.txt"
python -m revise.compare "$D"
