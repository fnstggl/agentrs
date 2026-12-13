#!/bin/bash
# Third seed of the equal-budget banking_l1 rerun (robustness; LEDGER entry after the 20:06 result).
cd /home/user/agentrs
PY=/home/user/swm_ext/venvs/servelearn/bin/python
for m in swm notes_consolidated; do
  tag=$([ $m = swm ] && echo swm || echo notesc)
  cap=$([ $m = swm ] && echo 0.55 || echo 0.70)
  rid=slb_b1eq_${tag}_s2
  mkdir -p swm/results/slb/$rid
  PYTHONPATH=swm/src nohup $PY swm/experiments/run_slb.py --scenario banking_l1 --method $m --run-id $rid \
    --seed 2 --learn-max-tokens 32000 --learn-retries 0 --cap $cap --provider-margin 0.4 --workers 6 \
    > swm/results/slb/$rid/stdout.log 2>&1 &
done
wait
