#!/usr/bin/env bash
# F1 smoke run: banking_l1, window 0, deepseek-flash. Blind then RAG.
set -uo pipefail
cd /home/user/swm_ext/F1_smoke
PY=/home/user/swm_ext/venvs/servelearn/bin/python
TESTS=bank_3d14aaf5e1,bank_bccc69f3bc,bank_f4cae32bfd,bank_0ad68a61c6,bank_1e4d2e9278,bank_626bdb1249,bank_0758eec450,bank_bc10d15a27,bank_bea882a4b8,bank_9cbb97f9af,bank_3219941d50,bank_287875f4e3
date -u
$PY smoke.py --scenario banking_l1 --method blind --windows 0 --n-serving 0 --test-ids $TESTS \
  --cap-usd 0.08 --out results/banking_l1_blind_smoke.jsonl --usage-log results/usage_blind.jsonl
date -u
$PY smoke.py --scenario banking_l1 --method rag --windows 0 --n-serving 24 --test-ids $TESTS \
  --cap-usd 0.40 --out results/banking_l1_rag_smoke.jsonl --usage-log results/usage_rag.jsonl
date -u
$PY -m servelearnbench score results/banking_l1_blind_smoke.jsonl results/banking_l1_rag_smoke.jsonl
