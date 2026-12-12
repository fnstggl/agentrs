#!/bin/zsh
# Launch diagnostic D1 (PREREG: results/swm3/diag1/PREREG.md). Key is read from a local file, never from argv.
M=/Users/beckettzahedi/Projects/agentrs/swm
cd /Users/beckettzahedi/Projects/agentrs-swm3-diag/swm
export DEEPSEEK_API_KEY=$(grep -o "sk-[a-f0-9]*" /Users/beckettzahedi/.claude/projects/-Users-beckettzahedi-Projects-agentrs/memory/swm_credentials.md | head -1)
export SWM_AB_ROOT=$M/ext/AutomationBench SWM_COST_LEDGER=$M/results/cost_ledger.jsonl
N=${1:-6}; LIMIT=${2:-0}
for i in $(seq 0 $((N-1))); do
  $M/ext/AutomationBench/.venv/bin/python experiments/swm3/diag.py run --reps 2 --shard $i --nshards $N --limit $LIMIT \
    --run-id p3x_diag_d1_20261212 --cap 3.50 --ref-base results/swm3/bases/AR5 --out results/swm3/diag1 \
    --arms plain20=plain@20/40 fresh20=fresh@20/40 r5_20=learned:results/swm3/bases/AR5@20/40 \
           r1_20=learned:results/swm3/bases/R1@20/40 fresh50=fresh r1_50=learned:results/swm3/bases/R1 \
    > results/swm3/diag1/shard$i.stdout 2>&1 &
done
wait
